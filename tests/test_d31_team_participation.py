"""D31 synthetic contract tests: team participation and starter evidence.

All fixtures are synthetic/contract-only; no real outcomes or network access.
"""
from __future__ import annotations

import gzip
import json
import unittest
from datetime import timedelta, date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from . import final_coverage as fc
from . import final_resolution, import_integrity, player_outputs, revision_store
from . import schedule as schedule_model
from . import service, sources

T0 = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
T1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
T2 = T1 + timedelta(hours=1)
T3 = T1 + timedelta(hours=2)


def _pt(minutes):
    if isinstance(minutes, str):
        return minutes
    return f"PT{float(minutes):.4f}M".replace(".0000M", "M")


def _stats(minutes="PT48M", points=0, fgm=0, fga=0):
    return {
        "minutes": _pt(minutes), "points": points,
        "fieldGoalsMade": fgm, "fieldGoalsAttempted": fga,
        "threePointersMade": 0, "threePointersAttempted": 0,
        "freeThrowsMade": 0, "freeThrowsAttempted": 0,
        "reboundsOffensive": 0, "reboundsDefensive": 0,
        "assists": 0, "steals": 0, "blocks": 0, "turnovers": 0,
        "foulsPersonal": 0,
    }


def _played(pid, minutes=48, starter="1", *, points=0, fgm=0, fga=0):
    row = {"personId": pid, "played": "1",
           "statistics": _stats(minutes, points, fgm, fga)}
    if starter is not None:
        row["starter"] = starter
    return row


def _dnp(pid, reason="Coach's Decision"):
    return {"personId": pid, "played": "0",
            "notPlayingDescription": reason}


def _schedule(game_id="g1", day="2026-12-01", *, status=3, home="teamA",
              away="teamB"):
    return {"gameId": game_id, "date": day, "tipoff": f"{day}T23:00:00Z",
            "status": status, "homeTeamId": home, "awayTeamId": away,
            "home": "H", "away": "A", "source": "nba_official_schedule"}


def _payload(game_id, home_players, away_players, *, home_id="teamA",
             away_id="teamB", period=4, include_period=True):
    game = {"gameId": game_id, "gameStatus": 3,
            "homeTeam": {"teamId": home_id, "players": list(home_players)},
            "awayTeam": {"teamId": away_id, "players": list(away_players)}}
    if include_period:
        game["period"] = period
    return {"game": game}


def _regulation(prefix, minutes=None, *, starters=5, points=0):
    minutes = minutes or [48] * 5
    return [_played(f"{prefix}{i + 1}", value,
                    "1" if i < starters else "0",
                    points=points if i == 0 else 0,
                    fgm=points // 2 if i == 0 else 0, fga=points // 2 if i == 0 else 0)
            for i, value in enumerate(minutes)]


def _row_body(db, game, player):
    got = db.execute("SELECT body FROM appearances WHERE game=? AND player=?",
                     (game, player)).fetchone()
    return json.loads(gzip.decompress(got[0])) if got else None


def _coverage(db, game):
    cov = fc.load_coverage(db, game)
    if not cov:
        return None
    out = {key: cov.get(key) for key in (
        "coverage_status", "verified_final", "box_complete",
        "dnp_status_complete", "player_coverage_complete",
        "final_known_from", "final_source")}
    out["reasons"] = json.loads(cov.get("unresolved_reasons") or "[]")
    out["gaps"] = json.loads(cov.get("optional_gaps") or "[]")
    out["evidence"] = json.loads(cov.get("evidence_summary") or "{}")
    return out


def _box_row(game, pid, team, opponent, minutes, day="2026-12-01", *,
             starter=True, quarter=None):
    row = {
        "game": game, "player": pid, "date": day, "team": team,
        "opponent": opponent, "min": float(minutes), "status": "played",
        "pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0, "ftm": 0,
        "fta": 0, "oreb": 0, "dreb": 0, "ast": 0, "stl": 0, "blk": 0,
        "tov": 0, "pf": 0, "tf": 0, "ff": 0, "starter": starter,
        "statusSource": "player_game_logs",
    }
    if quarter is not None:
        row["quarter"] = quarter
    return row


def _complete_archive_rows(game="0022600001", day="2026-12-01", *,
                           overtime=False):
    rows = []
    duration = 53.0 if overtime else 48.0
    quarter = None
    if overtime:
        quarter = [{"seconds": 720.0, "attempts": [0, 0, 0],
                    "makes": [0, 0, 0]} for _ in range(4)] + [
            {"seconds": 300.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
    for team, opponent, prefix in (("1", "2", "h"), ("2", "1", "a")):
        for index in range(5):
            rows.append(_box_row(game, f"{prefix}{index + 1}", team, opponent,
                                 duration, day, starter=index < 5,
                                 quarter=quarter))
    return rows


def _team_rows(game, day="2026-12-01"):
    return [{"game": game, "team": "1", "opponent": "2", "date": day},
            {"game": game, "team": "2", "opponent": "1", "date": day}]


def _record_archive(db, season, rows, team_rows, now=T1, **overrides):
    kwargs = dict(
        db=db, season=season, rows=rows, team_rows=team_rows,
        closing_evidence=[], now=now,
        available_partitions=["player_game_logs", "team_game_logs"],
        required_partitions=["player_game_logs", "team_game_logs"],
        missing_partitions=[])
    kwargs.update(overrides)
    return fc.record_archive_success(**kwargs)


class D31OfficialParticipationTest(unittest.TestCase):
    def test_official_rejects_impossible_player_minutes_and_blocks_grade(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-99.db")
            try:
                home = _regulation(
                    "h", [99, 36, 35, 35, 35])
                away = _regulation("a", [48] * 5)
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.apply_official_final(
                        db, _schedule("g1"),
                        _payload("g1", home, away), T1)
                self.assertEqual(raised.exception.code,
                                 "invalid_player_duration")
                self.assertIn("99.0", str(raised.exception))
                self.assertIn("48.5", str(raised.exception))
                self.assertIsNone(fc.load_coverage(db, "g1"))
                # Normal import path records the failure and keeps the game
                # pending without a verified grade in the grading consumer.
                summary = fc.catch_up_finals(
                    db, [_schedule("g1")], T1,
                    fetch=lambda game: _payload("g1", home, away))
                self.assertEqual(summary["status"], "partial")
                self.assertEqual(summary["missing"][0]["reason"],
                                 "invalid_player_duration")
                cov = _coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "failed")
                self.assertEqual(cov["verified_final"], 0)
                self.assertEqual(
                    (fc.load_backlog(db, "g1") or {})["state"], "pending")
                grading = final_resolution.resolve_completion_for_grading(
                    db, "g1", "h1", T1)
                self.assertFalse(grading["eligibleForGrading"])
                self.assertFalse(grading["verifiedFinal"])
                self.assertEqual(grading["reason"], "verified_final_failed")
            finally:
                db.close()

    def test_official_tolerance_tiny_stint_and_verified_overtime_duration(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-tol.db")
            try:
                # A legitimate tiny positive stint with a complete team.
                fc.apply_official_final(
                    db, _schedule("g-tiny"),
                    _payload("g-tiny",
                             _regulation("h", [0.1, 48, 48, 48, 48, 47.9]),
                             _regulation("a", [48] * 5)), T1)
                tiny = _coverage(db, "g-tiny")
                self.assertEqual(tiny["coverage_status"], "complete")
                self.assertEqual(tiny["verified_final"], 1)
                self.assertEqual(tiny["evidence"]["duration"]["periods"], 4)
                self.assertEqual(
                    tiny["evidence"]["participation"]["status"], "complete")

                # Rounded-minute tolerance accepts 48.4/team 242.0 and rejects
                # 48.6 per player and 237.5 team minutes.
                fc.apply_official_final(
                    db, _schedule("g-round"),
                    _payload("g-round",
                             _regulation("h", [48.4] * 5),
                             _regulation("a", [48] * 5)), T1)
                self.assertEqual(
                    _coverage(db, "g-round")["coverage_status"], "complete")
                with self.assertRaises(fc.FinalCoverageError) as player_bad:
                    fc.apply_official_final(
                        db, _schedule("g-p48"),
                        _payload("g-p48",
                                 _regulation("h", [48.6, 47.85, 47.85, 47.85,
                                                   47.85]),
                                 _regulation("a", [48] * 5)), T1)
                self.assertEqual(player_bad.exception.code,
                                 "invalid_player_duration")
                with self.assertRaises(fc.FinalCoverageError) as team_bad:
                    fc.apply_official_final(
                        db, _schedule("g-t48"),
                        _payload("g-t48",
                                 _regulation("h", [47.5] * 5),
                                 _regulation("a", [48] * 5), home_id="teamA"),
                        T1)
                self.assertEqual(team_bad.exception.code,
                                 "invalid_team_participation")
                self.assertIn("team_minutes_mismatch",
                              {item["code"] for item in
                               team_bad.exception.details["issues"]})

                # Overtime line above 48 that fits its verified duration.
                fc.apply_official_final(
                    db, _schedule("g-ot"),
                    _payload("g-ot", _regulation("h", [53] * 5),
                             _regulation("a", [53] * 5), period=5), T1)
                overtime = _coverage(db, "g-ot")
                self.assertEqual(overtime["coverage_status"], "complete")
                duration = overtime["evidence"]["duration"]
                self.assertEqual(duration["periods"], 5)
                self.assertEqual(duration["durationMinutes"], 53.0)
                self.assertEqual(duration["maxPlayerMinutes"], 53.5)
                self.assertEqual(duration["status"], "verified")

                # A period-4 payload with a 53-minute line is rejected; no
                # overtime period is inferred from the impossible total.
                with self.assertRaises(fc.FinalCoverageError) as no_ot:
                    fc.apply_official_final(
                        db, _schedule("g-no-ot"),
                        _payload("g-no-ot", _regulation("h", [53] * 5),
                                 _regulation("a", [53] * 5), period=4), T1)
                self.assertIn(no_ot.exception.code,
                              {"invalid_player_duration",
                               "invalid_team_participation"})
                details = no_ot.exception.details
                self.assertIn("implausible_player_minutes",
                              {item["code"] for item in details["issues"]})
                self.assertEqual(details["duration"]["periods"], 4)
                self.assertEqual(details["duration"]["status"], "verified")

                # Malformed periods are rejected; missing period keeps the
                # documented assumed-regulation compatibility default.
                for bad_period in (3, "4.9", True, 0):
                    with self.assertRaises(fc.FinalCoverageError) as bad:
                        fc.apply_official_final(
                            db, _schedule("g-period"),
                            _payload("g-period", _regulation("h"),
                                     _regulation("a"), period=bad_period), T1)
                    self.assertEqual(bad.exception.code,
                                     "invalid_game_duration")
                fc.apply_official_final(
                    db, _schedule("g-noperiod"),
                    _payload("g-noperiod", _regulation("h"), _regulation("a"),
                             include_period=False), T1)
                missing = _coverage(db, "g-noperiod")
                self.assertEqual(missing["coverage_status"], "complete")
                self.assertEqual(missing["evidence"]["duration"]["status"],
                                 "assumed_regulation")
                self.assertIn("participation:duration_assumed_regulation",
                              missing["gaps"])
            finally:
                db.close()

    def test_official_normal_import_rejects_dnp_only_team_precisely(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-dnp.db")
            try:
                home = _regulation("h", [48] * 5)
                away = [_dnp("a1"), _dnp("a2")]
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.apply_official_final(
                        db, _schedule("g1"), _payload("g1", home, away), T1)
                self.assertEqual(raised.exception.code,
                                 "invalid_team_participation")
                codes = {item["code"] for item in
                         raised.exception.details["issues"]}
                self.assertIn("missing_team_participation", codes)
                summary = fc.catch_up_finals(
                    db, [_schedule("g1")], T1,
                    fetch=lambda game: _payload("g1", home, away))
                self.assertEqual(summary["status"], "partial")
                self.assertEqual(summary["missing"][0]["reason"],
                                 "invalid_team_participation")
                cov = _coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "failed")
                self.assertEqual(cov["verified_final"], 0)
                row = fc.load_coverage(db, "g1")
                self.assertIn("no played participation", row["last_error"])
                self.assertEqual(
                    (fc.load_backlog(db, "g1") or {})["state"], "pending")
                grading = final_resolution.resolve_completion_for_grading(
                    db, "g1", "h1", T1)
                self.assertFalse(grading["eligibleForGrading"])
                self.assertFalse(grading["verifiedFinal"])

                # Fewer than five played players and short team totals both
                # produce explicit diagnostics.
                four = _regulation("h", [48, 48, 48, 48])
                with self.assertRaises(fc.FinalCoverageError) as short:
                    fc.apply_official_final(
                        db, _schedule("g2"),
                        _payload("g2", four, _regulation("a")), T1)
                self.assertEqual(short.exception.code,
                                 "invalid_team_participation")
                codes = {item["code"] for item in
                         short.exception.details["issues"]}
                self.assertIn("insufficient_team_players", codes)
                self.assertIn("team_minutes_mismatch", codes)
            finally:
                db.close()

    def test_official_missing_status_and_truncated_fetch_are_not_dnp(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-status.db")
            try:
                home = _regulation("h")
                away = [_played("a1", 48, "1"), _played("a2", 48, "1"),
                        _played("a3", 48, "1"), _played("a4", 48, "1"),
                        {"personId": "a5", "played": None,
                         "statistics": None}]
                with self.assertRaises(fc.FinalCoverageError) as missing_status:
                    fc.apply_official_final(
                        db, _schedule("g1"), _payload("g1", home, away), T1)
                self.assertEqual(missing_status.exception.code,
                                 "incomplete_status_roster")
                summary = fc.catch_up_finals(
                    db, [_schedule("g1")], T1,
                    fetch=lambda game: _payload("g1", home, away))
                self.assertEqual(summary["status"], "partial")
                self.assertEqual(summary["missing"][0]["reason"],
                                 "incomplete_status_roster")
                self.assertEqual(
                    _coverage(db, "g1")["coverage_status"], "failed")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM final_player_coverage WHERE game='g1'"
                ).fetchone()[0], 0)

            finally:
                db.close()
            # Truncated first fetch (missing away roster) then a complete
            # retry repairs the game and resolves the backlog.
            db = service.connect(Path(tmp) / "d31-truncated.db")
            try:
                home = _regulation("h")
                truncated = {"game": {
                    "gameId": "g2", "gameStatus": 3, "period": 4,
                    "homeTeam": {"teamId": "teamA", "players": home}}}
                calls = {"n": 0}

                def fetch(game):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return truncated
                    return _payload("g2", home, _regulation("a"))
                first = fc.catch_up_finals(db, [_schedule("g2")], T1,
                                          fetch=fetch)
                self.assertEqual(first["status"], "partial")
                self.assertEqual(
                    (fc.load_backlog(db, "g2") or {})["state"], "pending")
                second = fc.catch_up_finals(
                    db, [_schedule("g2")], T1 + timedelta(minutes=10),
                    fetch=fetch)
                self.assertEqual(second["status"], "ok")
                cov = _coverage(db, "g2")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["verified_final"], 1)
                self.assertEqual(
                    (fc.load_backlog(db, "g2") or {})["state"], "resolved")
            finally:
                db.close()

    def test_official_failed_refetch_preserves_earlier_valid_final(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-refetch.db")
            try:
                fc.apply_official_final(
                    db, _schedule("g1"),
                    _payload("g1", _regulation("h"), _regulation("a")), T1)

                def failing(game):
                    raise OSError("temporary official feed outage")
                summary = fc.catch_up_finals(
                    db, [_schedule("g1")], T2, fetch=failing)
                self.assertEqual(summary["status"], "partial")
                cov = _coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "failed")
                grading = final_resolution.resolve_completion_for_grading(
                    db, "g1", "h1", T2)
                self.assertTrue(grading["eligibleForGrading"])
                self.assertTrue(grading["verifiedFinal"])
                self.assertEqual(grading["completionState"],
                                 "complete_failed_refetch_fallback")
                self.assertTrue(
                    grading["failedRefetchFallback"]["applied"])
                self.assertEqual(
                    grading["failedRefetchFallback"]["effectiveFinalKnownFrom"],
                    T1.isoformat())
                without = final_resolution.resolve_completion_for_grading(
                    db, "g1", "h1", T2, allow_failed_refetch_fallback=False)
                self.assertFalse(without["eligibleForGrading"])
                self.assertEqual(without["reason"], "verified_final_stale")
                history = fc.coverage_history(db, game="g1")["game"]
                self.assertEqual(len(history), 2)
                self.assertEqual(history[0]["change_reason"],
                                 "official_final:first")
                self.assertEqual(history[0]["coverage_status"], "complete")
                self.assertEqual(history[1]["change_reason"],
                                 "attempt_failed:fetch_error")
                self.assertEqual(history[1]["coverage_status"], "failed")
            finally:
                db.close()

    def test_official_six_starters_conflict_withholds_role_evidence(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-starters.db")
            try:
                home = _regulation("h", [40] * 6, starters=6)
                away = _regulation("a", [40] * 6, starters=6)
                fc.apply_official_final(
                    db, _schedule("g1"), _payload("g1", home, away), T1)
                cov = _coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["verified_final"], 1)
                self.assertEqual(cov["box_complete"], 1)
                self.assertEqual(
                    cov["evidence"]["participation"]["status"], "complete")
                self.assertEqual(cov["evidence"]["starter"]["status"],
                                 "conflict")
                self.assertEqual(
                    cov["evidence"]["starter"]["conflictTeams"],
                    ["teamA", "teamB"])
                self.assertFalse(
                    cov["evidence"]["starter"]["currentSourceComplete"])
                self.assertIn("starter:conflict", cov["gaps"])
                for player in ("h1", "a1"):
                    body = _row_body(db, "g1", player)
                    self.assertNotIn("starter", body)
                    self.assertTrue(body["starterConflict"])
                    self.assertTrue(body["starterWithheld"])
                    self.assertEqual(body["starterRaw"], "1")
                    self.assertEqual(body["starterEvidenceStatus"], "conflict")
                rows = revision_store.appearance_rows_at(
                    db, T1, player="h1")
                role = player_outputs.role_comparison(
                    rows, {"pts": 1.0}, as_of=T1.isoformat(),
                    cutoff_date="2026-12-01")
                self.assertEqual(role["recent"]["starts"], 0)
                self.assertEqual(role["recent"]["startStatusKnown"], 0)
                self.assertEqual(role["recent"]["missingStarterLabels"], 1)
            finally:
                db.close()

    def test_official_five_starters_plus_bench_and_partial_starter_coverage(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-bench.db")
            try:
                # Five verified starters plus one bench player (240 team minutes).
                home = _regulation("h", [40] * 6, starters=5)
                fc.apply_official_final(
                    db, _schedule("g1"),
                    _payload("g1", home, _regulation("a", [40] * 6)), T1)
                cov = _coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["evidence"]["starter"]["status"],
                                 "verified")
                self.assertTrue(
                    cov["evidence"]["starter"]["currentSourceComplete"])
                self.assertNotIn("starter:conflict", cov["gaps"])
                starters = [_row_body(db, "g1", f"h{i}")["starter"]
                            for i in range(1, 7)]
                self.assertEqual(starters,
                                 [True, True, True, True, True, False])
                rows = revision_store.appearance_rows_at(db, T1, player="h1")
                role = player_outputs.role_comparison(
                    rows, {"pts": 1.0}, as_of=T1.isoformat(),
                    cutoff_date="2026-12-01")
                self.assertEqual(role["recent"]["starts"], 1)
                self.assertEqual(role["recent"]["startStatusKnown"], 1)

                # Partial starter coverage cannot establish a team count.
                partial = _regulation("p", [40] * 6, starters=3)
                partial[4]["starter"] = "0"
                del partial[5]["starter"]
                fc.apply_official_final(
                    db, _schedule("g2"),
                    _payload("g2", partial, _regulation("a", [40] * 6)), T1)
                cov = _coverage(db, "g2")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["evidence"]["starter"]["status"],
                                 "partial")
                self.assertFalse(cov["evidence"]["starter"]["conflict"])
                self.assertFalse(
                    cov["evidence"]["starter"]["currentSourceComplete"])
                self.assertIn("starter:partial", cov["gaps"])
                self.assertIs(_row_body(db, "g2", "p1")["starter"], True)
                self.assertIs(_row_body(db, "g2", "p4")["starter"], False)
                self.assertNotIn("starter", _row_body(db, "g2", "p6"))
            finally:
                db.close()

    def test_official_normalization_distinguishes_flag_states(self):
        payload = {"game": {
            "gameId": "gX", "gameStatus": 3, "period": 4,
            "homeTeam": {"teamId": "A", "players": [
                _played("p1", "PT48M", "1"),
                _played("p2", "PT48M", "0"),
                _played("p3", "PT48M", None),
                _played("p4", "PT48M", "garbled"),
                _played("p5", "PT48M", 2),
            ]},
            "awayTeam": {"teamId": "B", "players": [_dnp("q1", "Injury")]},
        }}
        records = {row["player"]: row for row in sources.final_box_records(
            payload, {"id": "gX", "date": "2026-12-01"})}
        self.assertIs(records["p1"]["starter"], True)
        self.assertEqual(records["p1"]["starterEvidenceStatus"], "verified")
        self.assertEqual(records["p1"]["starterRaw"], "1")
        self.assertIs(records["p2"]["starter"], False)
        self.assertEqual(records["p2"]["starterEvidenceStatus"], "verified")
        self.assertNotIn("starter", records["p3"])
        self.assertEqual(records["p3"]["starterEvidenceStatus"], "missing")
        self.assertNotIn("starter", records["p4"])
        self.assertTrue(records["p4"]["starterMalformed"])
        self.assertEqual(records["p4"]["starterRaw"], "garbled")
        self.assertEqual(records["p4"]["starterEvidenceStatus"], "malformed")
        self.assertNotIn("starter", records["p5"])
        self.assertTrue(records["p5"]["starterMalformed"])
        self.assertEqual(records["p5"]["starterRaw"], 2)
        self.assertNotIn("starter", records["q1"])
        self.assertEqual(records["q1"]["starterEvidenceStatus"],
                         "not_applicable")

    def test_official_missing_and_malformed_starter_with_prior_archive_value(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-missing-starter.db")
            try:
                prior = []
                for team, opponent, prefix in (("teamA", "teamB", "h"),
                                               ("teamB", "teamA", "a")):
                    for index in range(5):
                        prior.append(_box_row(
                            "g1", f"{prefix}{index + 1}", team, opponent,
                            48.0, starter=index == 0))
                service._save_appearances(
                    db, prior, (T0 - timedelta(hours=1)).isoformat(),
                    source="archive")
                db.commit()
                # Later official box omits h1's starter flag.
                home = [_played(f"h{i + 1}", 48,
                                None if i == 0 else ("1" if i < 4 else "0"))
                        for i in range(5)]
                away = [_played(f"a{i + 1}", 48, "1") for i in range(5)]
                fc.apply_official_final(
                    db, _schedule("g1"), _payload("g1", home, away), T1)
                body = _row_body(db, "g1", "h1")
                self.assertIs(body["starter"], True)
                self.assertTrue(body["starterFallback"])
                self.assertEqual(body["starterSource"], "player_game_logs")
                self.assertEqual(body["starterEvidenceStatus"], "fallback")
                self.assertEqual(body["starterInheritedFromKnownFrom"],
                                 (T0 - timedelta(hours=1)).isoformat())
                cov = _coverage(db, "g1")
                starter = cov["evidence"]["starter"]
                self.assertEqual(starter["status"], "partial")
                self.assertFalse(starter["currentSourceComplete"])
                self.assertEqual(
                    starter["teams"]["teamA"]["fallbackPlayers"], ["h1"])
                recon = cov["evidence"]["reconciliation"]["h1"]
                self.assertIn("starter_fallback", recon["preserved"])
                self.assertIn(
                    "starter_evidence_missing_inherited_predecessor",
                    recon["reasons"])
                # The fallback label is not counted as current-source coverage.
                self.assertEqual(
                    starter["teams"]["teamA"]["verifiedFlagPlayers"],
                    ["h2", "h3", "h4", "h5"])
                self.assertEqual(
                    starter["teams"]["teamA"]["verifiedFlagPlayers"] and
                    [p for p in starter["teams"]["teamA"]["verifiedFlagPlayers"]
                     if _row_body(db, "g1", p).get("starter") is True],
                    ["h2", "h3", "h4"])

                # A later official box carries a malformed populated flag.
                home[0] = _played("h1", 48, "garbled")
                fc.apply_official_final(
                    db, _schedule("g1"), _payload("g1", home, away), T2)
                body = _row_body(db, "g1", "h1")
                self.assertNotIn("starter", body)
                self.assertTrue(body["starterMalformed"])
                self.assertEqual(body["starterRaw"], "garbled")
                self.assertEqual(body["starterEvidenceStatus"], "malformed")
                withheld = body["starterPriorEvidenceWithheld"]
                self.assertIs(withheld["starter"], True)
                self.assertIn("knownFrom", withheld)
                self.assertTrue(withheld["source"])
                cov = _coverage(db, "g1")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["evidence"]["starter"]["status"],
                                 "malformed")
                self.assertIn("starter:malformed", cov["gaps"])
                recon = cov["evidence"]["reconciliation"]["h1"]
                self.assertIn("starter", recon["invalidated"])
                self.assertIn("starter_evidence_malformed",
                              recon["reasons"])
            finally:
                db.close()

    def test_official_played_starter_to_dnp_correction_history_and_role(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-correct.db")
            try:
                fc.apply_official_final(
                    db, _schedule("g1"),
                    _payload("g1", _regulation("h"), _regulation("a")), T1)
                self.assertIs(_row_body(db, "g1", "h1")["starter"], True)
                corrected_home = [
                    _dnp("h1"),
                    _played("h2", 48, "1"), _played("h3", 48, "1"),
                    _played("h4", 48, "1"), _played("h5", 48, "0"),
                    _played("h6", 48, "1"),
                ]
                fc.apply_official_final(
                    db, _schedule("g1"),
                    _payload("g1", corrected_home, _regulation("a")), T2)
                current = _row_body(db, "g1", "h1")
                self.assertEqual(current["status"], "dnp")
                self.assertEqual(current["min"], 0)
                self.assertNotIn("starter", current)
                self.assertEqual(current["starterEvidenceStatus"],
                                 "not_applicable")
                cov = _coverage(db, "g1")
                recon = cov["evidence"]["reconciliation"]["h1"]
                self.assertIn("starter", recon["invalidated"])
                self.assertIn("starter_evidence_dropped_for_nonappearance",
                              recon["reasons"])
                # Historical cutoff still returns the played starter revision.
                mid = T1 + timedelta(minutes=30)
                rows_mid = revision_store.appearance_rows_at(
                    db, mid.isoformat(), player="h1")
                self.assertEqual(len(rows_mid), 1)
                self.assertEqual(rows_mid[0]["status"], "played")
                self.assertIs(rows_mid[0]["starter"], True)
                self.assertAlmostEqual(rows_mid[0]["min"], 48.0)
                rows_after = revision_store.appearance_rows_at(
                    db, T3.isoformat(), player="h1")
                self.assertEqual(rows_after[0]["status"], "dnp")
                self.assertNotIn("starter", rows_after[0])
                resolved_mid = fc.resolve_player_coverage_at(
                    db, "g1", "h1", mid)
                self.assertEqual(resolved_mid["statusCanonical"], "played")
                self.assertEqual(resolved_mid["available"], 1)
                player_history = fc.coverage_history(
                    db, game="g1", player="h1")["player"]
                self.assertEqual(len(player_history), 2)
                self.assertEqual(player_history[0]["available_from"],
                                 T1.isoformat())
                self.assertEqual(player_history[0]["status_canonical"],
                                 "played")
                self.assertEqual(player_history[1]["available_from"],
                                 T2.isoformat())
                self.assertEqual(player_history[1]["status_canonical"], "dnp")
                role_mid = player_outputs.role_comparison(
                    rows_mid, {"pts": 1.0}, as_of=mid.isoformat(),
                    cutoff_date="2026-12-01")
                self.assertEqual(role_mid["recent"]["starts"], 1)
                self.assertEqual(role_mid["recent"]["startStatusKnown"], 1)
                role_after = player_outputs.role_comparison(
                    rows_after, {"pts": 1.0}, as_of=T3.isoformat(),
                    cutoff_date="2026-12-01")
                self.assertEqual(role_after["recent"]["playedGames"], 0)
                self.assertEqual(role_after["recent"]["starts"], 0)
                self.assertEqual(role_after["recent"]["startStatusKnown"], 0)
            finally:
                db.close()

    def test_official_corrects_existing_incomplete_archive_final(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-correct-incomplete.db")
            try:
                short_rows = [
                    _box_row("g1", "h1", "teamA", "teamB", 48.0),
                    _box_row("g1", "a1", "teamB", "teamA", 43.0),
                ]
                team_rows = [{"game": "g1", "team": "teamA",
                              "opponent": "teamB", "date": "2026-12-01"},
                             {"game": "g1", "team": "teamB",
                              "opponent": "teamA", "date": "2026-12-01"}]
                _record_archive(db, 2027, short_rows, team_rows, now=T0)
                first = _coverage(db, "g1")
                self.assertEqual(first["coverage_status"], "incomplete")
                self.assertEqual(first["final_source"], "archive")
                fc.apply_official_final(
                    db, _schedule("g1"),
                    _payload("g1", _regulation("h"), _regulation("a")), T2)
                second = _coverage(db, "g1")
                self.assertEqual(second["coverage_status"], "complete")
                self.assertEqual(second["verified_final"], 1)
                self.assertEqual(second["final_source"], "nba_final_box")
                self.assertEqual(second["final_known_from"], T2.isoformat())
                history = fc.coverage_history(db, game="g1")["game"]
                self.assertEqual(len(history), 2)
                before_repair = fc.resolve_game_coverage_at(
                    db, "g1", T1.isoformat())
                self.assertEqual(before_repair["coverageStatus"], "incomplete")
                after_repair = fc.resolve_game_coverage_at(
                    db, "g1", T3.isoformat())
                self.assertEqual(after_repair["coverageStatus"], "complete")
                self.assertEqual(
                    (fc.load_backlog(db, "g1") or {})["state"], "resolved")
            finally:
                db.close()

    def test_official_scorecard_and_lock_in_cutoff_reads(self):
        from . import lock_in, scorecard
        from . import test_finalization_asof as asof_tests
        from . import test_projections as projections_tests
        with TemporaryDirectory() as tmp:
            # Scorecard: valid complete final grades; rejected final does not.
            db = service.connect(Path(tmp) / "d31-scorecard.db")
            try:
                snapshot = projections_tests.lock_snapshot(
                    "2026-11-30T12:00:00+00:00",
                    {"p1": [projections_tests.lock_game(
                        "gS", week=8, day="2026-12-01",
                        tipoff="2026-12-01T12:00:00+00:00",
                        draws=(10.0, 20.0),
                        issued_at="2026-11-30T12:00:00+00:00")]},
                    weights={"pts": 1.0})
                projections_tests.lock_save_snapshot(
                    db, "2026-11-30T12:00:00+00:00", snapshot)
                home = [_played("p1", 48, "1", points=10, fgm=5, fga=5)] + [
                    _played(f"h{i}", 48, "1") for i in range(2, 6)]
                fc.apply_official_final(
                    db, _schedule("gS"),
                    _payload("gS", home, _regulation("a")), T2)
                scorecard.update_scorecard(
                    db, "1", now=T2 + timedelta(minutes=10))
                self.assertEqual(
                    scorecard.scorecard(db, "1")["recordCount"], 1)
                self.assertEqual(db.execute(
                    "SELECT actual_fpts FROM scorecard_records").fetchone()[0],
                    10.0)
            finally:
                db.close()
            db = service.connect(Path(tmp) / "d31-scorecard-bad.db")
            try:
                projections_tests.lock_save_snapshot(
                    db, "2026-11-30T12:00:00+00:00", snapshot)
                bad_home = [_played("p1", 48, "1", points=10, fgm=5, fga=5),
                            _dnp("h2")]
                fc.catch_up_finals(
                    db, [_schedule("gS")], T2,
                    fetch=lambda game: _payload(
                        "gS", bad_home, _regulation("a")))
                scorecard.update_scorecard(
                    db, "1", now=T2 + timedelta(minutes=10))
                self.assertEqual(
                    scorecard.scorecard(db, "1")["recordCount"], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
            finally:
                db.close()

            # Lock-In cutoff-visible read through the official importer.
            db = service.connect(Path(tmp) / "d31-lockin.db")
            try:
                asof_tests._store_schedule(
                    db, "0022600901",
                    known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-10")
                decision = asof_tests._record(db, "0022600901")
                gid = "0022600901"
                final_time = datetime(2026, 12, 12, 6, 0,
                                      tzinfo=timezone.utc)
                game = {"gameId": gid, "date": "2026-12-10",
                        "tipoff": "2026-12-10T23:00:00Z", "status": 3,
                        "homeTeamId": "1610612748",
                        "awayTeamId": "1610612741", "home": "MIA",
                        "away": "CHI", "source": "nba_official_schedule"}
                home = [_played("p1", 48, "1", points=4, fgm=2, fga=2)] + [
                    _played(f"h{i}", 48, "1") for i in range(2, 6)]
                fc.apply_official_final(
                    db, game, _payload(gid, home, _regulation("a"),
                                       home_id="1610612748",
                                       away_id="1610612741"), final_time)
                before = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T05:59:59+00:00")
                self.assertEqual(before["gradeStatus"], "pending")
                graded = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T06:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertEqual(graded["games"][0]["status"], "played")
                self.assertEqual(graded["games"][0]["realizedFpts"], 4.0)
                self.assertFalse(graded["beat"])
            finally:
                db.close()
            db = service.connect(Path(tmp) / "d31-lockin-bad.db")
            try:
                asof_tests._store_schedule(
                    db, "0022600902",
                    known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-10")
                decision = asof_tests._record(db, "0022600902")
                gid = "0022600902"
                game = {"gameId": gid, "date": "2026-12-10",
                        "tipoff": "2026-12-10T23:00:00Z", "status": 3,
                        "homeTeamId": "1610612748",
                        "awayTeamId": "1610612741", "home": "MIA",
                        "away": "CHI", "source": "nba_official_schedule"}
                fc.catch_up_finals(
                    db, [game],
                    datetime(2026, 12, 12, 6, 0, tzinfo=timezone.utc),
                    fetch=lambda game: _payload(
                        gid, _regulation("h"), [_dnp("a1"), _dnp("a2")],
                        home_id="1610612748", away_id="1610612741"))
                pending = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T07:00:00+00:00")
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertIsNone(pending["beat"])
            finally:
                db.close()


def _write_archive_fixture(directory, season, games):
    """Write a concise synthetic multi-game archive (PyArrow only)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    box_fields = ("tov", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                  "oreb", "dreb", "ast", "stl", "blk", "pf")
    zero_box = {key: 0 for key in box_fields}
    player_rows, event_rows, rotation_rows, team_rows = [], [], [], []
    for spec in games:
        game_id = spec["id"]
        day = date.fromisoformat(spec["day"])
        duration = spec.get("duration", 2880.0)
        periods = spec.get("periods", 4)
        home, away = spec.get("home", "1"), spec.get("away", "2")
        for pid, team, opponent, minutes in spec["players"]:
            player_rows.append({
                "game_id": game_id, "player_id": pid, "team_id": team,
                "game_date": day, "opp_team_id": opponent,
                "min": float(minutes), **zero_box})
            if spec.get("rotations", True):
                rotation_rows.append({
                    "game_id": game_id, "player_id": pid, "in_time": 0.0,
                    "out_time": float(minutes) * 60.0,
                    "matches_box_score": True})
        if spec.get("events", True):
            common = {"game_id": game_id, "home_team_id": home,
                      "away_team_id": away, "matches_box_score": True,
                      "description": "", "sub_type": None,
                      "is_field_goal": False, "shot_value": None,
                      "person_id": None, "shot_result": None, "pts": 0}
            action = 0
            for period in range(1, periods + 1):
                start = (period - 1) * 720.0 if period <= 4 else (
                    2880.0 + (period - 5) * 300.0)
                action += 1
                event_rows.append({
                    **common, "action_id": action, "action_number": action,
                    "period": period, "time": start, "home_score": 0,
                    "away_score": 0, "action_type": "period"})
                if period == 4 and periods == 4:
                    continue
            action += 1
            event_rows.append({
                **common, "action_id": action, "action_number": action,
                "period": periods, "time": duration, "home_score": 0,
                "away_score": 0, "action_type": "period"})
        if spec.get("team_logs", True):
            for team, opponent in ((home, away), (away, home)):
                team_rows.append({
                    "game_id": game_id, "team_id": team,
                    "opp_team_id": opponent, "game_date": day,
                    "pace": 100.0, "off_rating": 110.0,
                    "def_rating": 108.0, "poss": 100.0, "fga": 45.0,
                    "fgm": 20.0, "fta": 10.0, "tov": 12.0})
    pq.write_table(pa.Table.from_pylist(player_rows),
                   directory / f"fantasy-player_game_logs-{season}.parquet")
    if event_rows:
        pq.write_table(pa.Table.from_pylist(event_rows),
                       directory / f"fantasy-game_events-{season}.parquet")
    if rotation_rows:
        pq.write_table(pa.Table.from_pylist(rotation_rows),
                       directory / f"fantasy-game_rotations-{season}.parquet")
    if team_rows:
        pq.write_table(pa.Table.from_pylist(team_rows),
                       directory / f"fantasy-team_game_logs-{season}.parquet")
    return directory


class D31ArchiveParticipationTest(unittest.TestCase):
    def test_archive_parquet_two_player_fixture_passes_rows_not_certified(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = _write_archive_fixture(tmp / "archive", 2027, [{
                "id": "0022600001", "day": "2026-12-01",
                "players": [("p1", "1", "2", 48.0), ("p2", "2", "1", 43.0)],
            }])
            paths = {table: archive / f"fantasy-{table}-2027.parquet"
                     for table in sources.TABLES}
            paths = {table: path for table, path in paths.items()
                     if path.is_file()}
            rows, _, _, _ = sources.load_archive(paths, T1, set(),
                                                 return_evidence=True)
            import_integrity.validate_archive_rows(rows)
            db = service.connect(tmp / "import.db")
            try:
                _, states = service._import_archive(
                    db, (2027,), T1, archive, False, set())
                self.assertEqual(states[0]["status"], "partial")
                cov = _coverage(db, "0022600001")
                self.assertEqual(cov["coverage_status"], "incomplete")
                self.assertEqual(cov["box_complete"], 0)
                self.assertEqual(cov["dnp_status_complete"], 0)
                self.assertIn("insufficient_team_players:1", cov["reasons"])
                self.assertIn("team_minutes_mismatch:1", cov["reasons"])
                self.assertIn("insufficient_team_players:2", cov["reasons"])
                self.assertIn("team_minutes_mismatch:2", cov["reasons"])
                # Both rows remain independently usable.
                self.assertEqual(cov["player_coverage_complete"], 1)
                player_rows = db.execute(
                    "SELECT player, available, box_complete FROM "
                    "final_player_coverage WHERE game='0022600001' "
                    "ORDER BY player").fetchall()
                self.assertEqual(player_rows, [("p1", 1, 1), ("p2", 1, 1)])
                self.assertFalse(fc.archive_source_settled(db, 2027))
                self.assertEqual(
                    (fc.load_backlog(db, "0022600001") or {})["state"],
                    "pending")
                resolved_game = fc.resolve_game_coverage_at(
                    db, "0022600001", T1)
                self.assertEqual(resolved_game["coverageStatus"], "incomplete")
                self.assertEqual(resolved_game["verifiedFinal"], True)
            finally:
                db.close()

    def test_archive_regulation_overtime_and_rounded_minute_tolerance(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-archive-tol.db")
            try:
                result = _record_archive(
                    db, 2027, _complete_archive_rows(),
                    _team_rows("0022600001"))
                self.assertEqual(result["observationStatus"], "ok")
                self.assertEqual(result["completeGames"], 1)
                self.assertTrue(fc.archive_source_settled(db, 2027))
                cov = _coverage(db, "0022600001")
                self.assertEqual(cov["coverage_status"], "complete")
                duration = cov["evidence"]["duration"]
                self.assertEqual(duration["periods"], 4)
                self.assertEqual(duration["status"], "assumed_regulation")

                # Overtime duration is verified from quarter exposure, not
                # from an oversized player total.
                ot_rows = _complete_archive_rows(
                    "0022600011", "2026-12-02", overtime=True)
                result = _record_archive(
                    db, 2027, ot_rows, _team_rows("0022600011", "2026-12-02"), now=T1 + timedelta(hours=1))
                cov = _coverage(db, "0022600011")
                duration = cov["evidence"]["duration"]
                self.assertEqual(duration["periods"], 5)
                self.assertEqual(duration["status"], "verified")
                self.assertEqual(duration["durationMinutes"], 53.0)
                self.assertEqual(cov["coverage_status"], "complete")

                # Rounded-minute tolerance: 5 x 48.4 = 242.0 is within the
                # 2.0 team tolerance and each player is within 0.5.
                round_rows = _complete_archive_rows(
                    "0022600012", "2026-12-02")
                for row in round_rows:
                    if row["team"] == "1":
                        row["min"] = 48.4
                _record_archive(
                    db, 2027, round_rows,
                    _team_rows("0022600012", "2026-12-02"), now=T1 + timedelta(hours=2))
                self.assertEqual(
                    _coverage(db, "0022600012")["coverage_status"], "complete")

                # Team minutes outside tolerance are rejected.
                short_rows = _complete_archive_rows(
                    "0022600013", "2026-12-02")
                for index, row in enumerate(short_rows):
                    if row["team"] == "1" and row["player"] == "h5":
                        row["min"] = 43.0
                _record_archive(
                    db, 2027, short_rows,
                    _team_rows("0022600013", "2026-12-02"), now=T1 + timedelta(hours=3))
                short_cov = _coverage(db, "0022600013")
                self.assertEqual(short_cov["coverage_status"], "incomplete")
                self.assertIn("team_minutes_mismatch:1", short_cov["reasons"])

                # A player above the player-duration tolerance is rejected.
                tall_rows = _complete_archive_rows(
                    "0022600014", "2026-12-02")
                for row in tall_rows:
                    if row["player"] == "h1":
                        row["min"] = 48.6
                _record_archive(
                    db, 2027, tall_rows,
                    _team_rows("0022600014", "2026-12-02"))
                tall_cov = _coverage(db, "0022600014")
                self.assertEqual(tall_cov["coverage_status"], "incomplete")
                self.assertIn("implausible_player_minutes:h1",
                              tall_cov["reasons"])
            finally:
                db.close()

    def test_archive_missing_side_repair_and_complete_final_protection(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31-archive-repair.db")
            try:
                rows = _complete_archive_rows()
                side_one = [row for row in rows if row["team"] == "1"]
                first = _record_archive(
                    db, 2027, side_one, _team_rows("0022600001"))
                self.assertEqual(first["incompleteGames"], 1)
                cov = _coverage(db, "0022600001")
                self.assertEqual(cov["coverage_status"], "incomplete")
                self.assertIn("missing_team_coverage:2", cov["reasons"])
                self.assertIn("missing_team_participation:2", cov["reasons"])
                self.assertEqual(
                    (fc.load_backlog(db, "0022600001") or {})["state"],
                    "pending")
                repaired = _record_archive(
                    db, 2027, rows, _team_rows("0022600001"), now=T2)
                self.assertEqual(repaired["observationStatus"], "ok")
                self.assertEqual(
                    _coverage(db, "0022600001")["coverage_status"], "complete")
                self.assertEqual(
                    (fc.load_backlog(db, "0022600001") or {})["state"],
                    "resolved")
                self.assertTrue(fc.archive_source_settled(db, 2027))
            finally:
                db.close()
            db = service.connect(Path(tmp) / "d31-protect.db")
            try:
                rows = _complete_archive_rows()
                _record_archive(db, 2027, rows, _team_rows("0022600001"))
                before = _coverage(db, "0022600001")
                weak = []
                for row in rows:
                    row = dict(row)
                    if row["player"] == "h5":
                        row.update(min=0.0, status="dnp")
                    weak.append(row)
                service._save_appearances(
                    db, weak, T2.isoformat())
                db.commit()
                protected = _record_archive(
                    db, 2027, weak, _team_rows("0022600001"), now=T2)
                self.assertEqual(protected["observationStatus"], "ok")
                self.assertEqual(protected["completeGames"], 1)
                self.assertEqual(protected["incompleteGames"], 0)
                self.assertIn("0022600001",
                              protected["protectedCompleteGames"])
                after = _coverage(db, "0022600001")
                self.assertEqual(after["coverage_status"], "complete")
                self.assertEqual(after["verified_final"], 1)
                self.assertEqual(after["final_known_from"],
                                 before["final_known_from"])
            finally:
                db.close()

    def test_archive_third_team_order_verified_identity_and_trade_control(self):
        with TemporaryDirectory() as tmp:
            for order in ("forward", "reversed"):
                db = service.connect(Path(tmp) / f"d31-t3-{order}.db")
                try:
                    rows = _complete_archive_rows()
                    extra = _box_row("0022600001", "x1", "3", "1", 48.0)
                    if order == "forward":
                        payload_rows = rows + [extra]
                    else:
                        payload_rows = [extra] + list(reversed(rows))
                    result = _record_archive(
                        db, 2027, payload_rows,
                        _team_rows("0022600001"))
                    self.assertEqual(result["observationStatus"], "ok")
                    cov = _coverage(db, "0022600001")
                    self.assertEqual(cov["coverage_status"], "complete")
                    participation = cov["evidence"]["participation"]
                    self.assertEqual(
                        participation["status"],
                        "complete_with_rejected_participation")
                    self.assertEqual(
                        [item["player"]
                         for item in participation["rejectedPlayers"]],
                        ["x1"])
                    self.assertEqual(
                        participation["rejectedPlayers"][0]["reason"],
                        "extra_team_participation")
                    self.assertIn("participation:rejected_extra_team",
                                  cov["gaps"])
                finally:
                    db.close()

            # Without verified two-team identity three inferred teams are
            # ambiguous and never silently truncated to two.
            db = service.connect(Path(tmp) / "d31-t3-ambiguous.db")
            try:
                rows = _complete_archive_rows() + [
                    _box_row("0022600001", "x1", "3", "1", 48.0)]
                result = _record_archive(db, 2027, rows, [])
                self.assertEqual(result["incompleteGames"], 1)
                cov = _coverage(db, "0022600001")
                self.assertEqual(cov["coverage_status"], "incomplete")
                self.assertEqual(cov["box_complete"], 0)
                participation = cov["evidence"]["participation"]
                self.assertEqual(participation["status"],
                                 "ambiguous_team_identity")
                self.assertEqual(participation["expectedTeams"],
                                 ["1", "2", "3"])
                self.assertIn("ambiguous_team_identity", cov["reasons"])
                self.assertIn("extra_team_participation:1,2,3",
                              cov["reasons"])
                self.assertFalse(fc.archive_source_settled(db, 2027))
            finally:
                db.close()

            # Control: one player changes teams between different games.
            db = service.connect(Path(tmp) / "d31-trade.db")
            try:
                g1, g2 = "0022600001", "0022600002"
                rows = _complete_archive_rows(g1, "2026-12-01")
                for index in range(1, 5):
                    rows.append(_box_row(g2, f"h{index}", "1", "2", 48.0,
                                         "2026-12-02"))
                rows.append(_box_row(g2, "h6", "1", "2", 48.0, "2026-12-02"))
                for index in range(1, 5):
                    rows.append(_box_row(g2, f"a{index}", "2", "1", 48.0,
                                         "2026-12-02"))
                rows.append(_box_row(g2, "h5", "2", "1", 48.0, "2026-12-02"))
                teams = (_team_rows(g1, "2026-12-01")
                         + _team_rows(g2, "2026-12-02"))
                result = _record_archive(db, 2027, rows, teams)
                self.assertEqual(result["observationStatus"], "ok")
                self.assertEqual(result["completeGames"], 2)
                for game_id in (g1, g2):
                    cov = _coverage(db, game_id)
                    self.assertEqual(cov["coverage_status"], "complete")
                    self.assertEqual(
                        cov["evidence"]["participation"]["status"], "complete")
                    self.assertEqual(
                        cov["evidence"]["participation"]["rejectedPlayers"], [])
                self.assertTrue(fc.archive_source_settled(db, 2027))
            finally:
                db.close()

    def test_archive_partition_settlement_expected_games_and_legacy_reuse(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # No observation is not settled.
            db = service.connect(tmp / "d31-settled-empty.db")
            try:
                self.assertFalse(fc.archive_source_settled(db, 2099))
            finally:
                db.close()

            # Both partitions present with one incomplete required game.
            db = service.connect(tmp / "d31-partition.db")
            try:
                complete = _complete_archive_rows("0022600001", "2026-12-01")
                short = [
                    _box_row("0022600002", "p1", "1", "2", 48.0, "2026-12-02"),
                    _box_row("0022600002", "p2", "2", "1", 43.0, "2026-12-02"),
                ]
                teams = (_team_rows("0022600001", "2026-12-01")
                         + _team_rows("0022600002", "2026-12-02"))
                result = _record_archive(db, 2027, complete + short, teams)
                self.assertEqual(result["observationStatus"], "partial")
                self.assertEqual(result["completeGames"], 1)
                self.assertEqual(result["incompleteGames"], 1)
                self.assertEqual(result["missingCoverageGames"], [])
                self.assertFalse(fc.archive_source_settled(db, 2027))
                self.assertEqual(
                    _coverage(db, "0022600001")["coverage_status"], "complete")
                pending = _coverage(db, "0022600002")
                self.assertEqual(pending["coverage_status"], "incomplete")
                self.assertEqual(
                    (fc.load_backlog(db, "0022600002") or {})["state"],
                    "pending")
                # Already imported rows remain independently usable.
                rows = db.execute(
                    "SELECT player, available FROM final_player_coverage "
                    "WHERE game='0022600002' ORDER BY player").fetchall()
                self.assertEqual(rows, [("p1", 1), ("p2", 1)])

                # Complete archive settles; a failed later refetch clears it.
                ok = _record_archive(db, 2027, complete,
                                     _team_rows("0022600001"), now=T2)
                self.assertEqual(ok["observationStatus"], "ok")
                self.assertTrue(fc.archive_source_settled(db, 2027))
                fc.record_archive_failure(db, 2027, RuntimeError("timeout"),
                                          T3)
                self.assertFalse(fc.archive_source_settled(db, 2027))
                self.assertEqual(
                    fc.load_observation(db, "archive:2027")["status"],
                    "failed")
                # Legacy observation lacking coverage evidence is not settled.
                fc._upsert_observation(
                    db, unit_id="archive:2027", game=None, season="2027",
                    kind="archive", source=fc.ARCHIVE_SOURCE, status="ok",
                    source_revision="archive:2027:legacy",
                    payload_hash="legacy", observed_at=T3.isoformat(),
                    known_from=T3.isoformat(), available_at=T3.isoformat(),
                    required_partitions=["player_game_logs",
                                         "team_game_logs"],
                    available_partitions=["player_game_logs",
                                          "team_game_logs"],
                    missing_partitions=[], row_count=11, error=None,
                    details={"games": 1})
                self.assertFalse(fc.archive_source_settled(db, 2027))
                self.assertFalse(service._archive_coverage_settled(db, 2027))
            finally:
                db.close()

    def test_archive_schedule_expected_games_and_missing_player_coverage(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Expected eligible final set comes from the verified schedule
            # and the team partition, not only keys present in player rows.
            db = service.connect(tmp / "d31-expected.db")
            try:
                schedule_model.store_schedule_revision(
                    db, {"season": "2027", "games": [
                        {"gameId": "0022600010", "date": "2026-12-01",
                         "tipoff": "2026-12-01T23:00:00Z", "status": 3,
                         "homeTeamId": "1", "awayTeamId": "2",
                         "home": "H", "away": "A"},
                        {"gameId": "0022600011", "date": "2026-12-05",
                         "tipoff": "2026-12-05T23:00:00Z", "status": 3,
                         "homeTeamId": "1", "awayTeamId": "2",
                         "home": "H", "away": "A"},
                        {"gameId": "0022600012", "date": "2026-12-01",
                         "tipoff": "2026-12-01T18:00:00Z", "status": 1,
                         "homeTeamId": "1", "awayTeamId": "2",
                         "home": "H", "away": "A"},
                    ]}, source="nba_official_schedule",
                    known_from="2026-11-30T00:00:00Z", season="2027")
                rows = _complete_archive_rows("0022600010", "2026-12-01")
                result = _record_archive(
                    db, 2027, rows, _team_rows("0022600010", "2026-12-01"))
                self.assertEqual(result["expectedGames"], 1)
                self.assertEqual(result["observationStatus"], "ok")
                # Final after cutoff and scheduled nonfinal stay outside.
                self.assertIsNone(fc.load_coverage(db, "0022600011"))
                self.assertIsNone(fc.load_coverage(db, "0022600012"))
            finally:
                db.close()

            # Team-partition-only game: explicit missing-player diagnostic,
            # repair eligibility, and no fabricated DNP rows.
            db = service.connect(tmp / "d31-team-only.db")
            try:
                rows = _complete_archive_rows("0022600010", "2026-12-01")
                teams = (_team_rows("0022600010", "2026-12-01")
                         + _team_rows("0022600020", "2026-12-01"))
                result = _record_archive(db, 2027, rows, teams)
                self.assertEqual(result["expectedGames"], 2)
                self.assertEqual(result["completeGames"], 1)
                self.assertEqual(result["incompleteGames"], 1)
                self.assertEqual(result["missingCoverageGames"],
                                 ["0022600020"])
                cov = _coverage(db, "0022600020")
                self.assertEqual(cov["coverage_status"], "incomplete")
                self.assertEqual(cov["reasons"], ["missing_player_coverage"])
                self.assertIn("participation:missing_player_coverage",
                              cov["gaps"])
                self.assertEqual(
                    (fc.load_backlog(db, "0022600020") or {})["state"],
                    "pending")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances WHERE game='0022600020'"
                ).fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM final_player_coverage "
                    "WHERE game='0022600020'").fetchone()[0], 0)
                # Targeted repair through the public entry point.
                repair_game = _schedule("0022600020", "2026-12-01",
                                        home="1", away="2")
                repaired = service.repair_final_coverage(
                    db, ["0022600020"], now=T2,
                    schedule_games=[_schedule("0022600020", "2026-12-01",
                                              home="1", away="2")],
                    fetch=lambda game: _payload(
                        "0022600020", _regulation("h"), _regulation("a"),
                        home_id="1", away_id="2"))
                self.assertEqual(repaired["status"], "ok")
                cov = _coverage(db, "0022600020")
                self.assertEqual(cov["coverage_status"], "complete")
                self.assertEqual(cov["verified_final"], 1)
                self.assertEqual(
                    (fc.load_backlog(db, "0022600020") or {})["state"],
                    "resolved")
            finally:
                db.close()

    def test_archive_starter_policy_is_scoped_per_game(self):
        g1, g2 = "0022600001", "0022600002"
        rows = (_complete_archive_rows(g1, "2026-12-01")
                + _complete_archive_rows(g2, "2026-12-01"))
        teams = (_team_rows(g1, "2026-12-01")
                 + _team_rows(g2, "2026-12-01"))
        prepared = fc.prepare_archive_rows(rows, teams)
        self.assertEqual(len(prepared), 20)
        self.assertTrue(all(row.get("starter") is True for row in prepared))
        self.assertFalse(any(row.get("starterConflict") for row in prepared))

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "d31b-starters.db")
            try:
                games = []
                for game in (g1, g2):
                    game_rows = [row for row in rows if row["game"] == game]
                    games.append({
                        "id": game, "day": "2026-12-01",
                        "players": [(row["player"], row["team"],
                                     row["opponent"], row["min"])
                                    for row in game_rows],
                    })
                archive = _write_archive_fixture(
                    tmp / "starters-archive", 2027, games)
                status_rows = [{
                    "game_id": row["game"], "player_id": row["player"],
                    "team_id": row["team"], "played": True,
                    "in_box_score": True, "starter": True,
                    "status": "played", "reason": None,
                } for row in rows]
                pq.write_table(
                    pa.Table.from_pylist(status_rows),
                    archive / "fantasy-player_game_status-2027.parquet")
                _, states = service._import_archive(
                    db, (2027,), T1, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                for row in rows:
                    stored = _row_body(db, row["game"], row["player"])
                    self.assertIs(stored.get("starter"), True)
                for game in (g1, g2):
                    cov = _coverage(db, game)
                    self.assertEqual(cov["coverage_status"], "complete")
                    self.assertEqual(
                        cov["evidence"]["starter"]["status"], "verified")

                # One disputed team in one game withholds only that team's
                # flags; the other game and the opposing team stay intact.
                changed = (_complete_archive_rows(g1, "2026-12-01")
                           + _complete_archive_rows(g2, "2026-12-01"))
                for row in changed:
                    if row["game"] == g2 and row["team"] == "1":
                        row["min"] = 40.0
                changed.append(_box_row(
                    g2, "h6", "1", "2", 40.0, "2026-12-01", starter=True))
                prepared_conflict = fc.prepare_archive_rows(changed, teams)
                g1_rows = [row for row in prepared_conflict
                           if row["game"] == g1]
                g2_one = [row for row in prepared_conflict
                          if row["game"] == g2 and row["team"] == "1"]
                g2_two = [row for row in prepared_conflict
                          if row["game"] == g2 and row["team"] == "2"]
                self.assertEqual(len(g1_rows), 10)
                self.assertTrue(all(row.get("starter") is True
                                    for row in g1_rows))
                self.assertEqual(len(g2_one), 6)
                self.assertTrue(all("starter" not in row
                                    and row.get("starterConflict") is True
                                    for row in g2_one))
                self.assertEqual(len(g2_two), 5)
                self.assertTrue(all(row.get("starter") is True
                                    for row in g2_two))

            finally:
                db.close()

            # Persist the disputed-team control through the same importer.
            db = service.connect(tmp / "d31b-starters-conflict.db")
            try:
                games = []
                for game in (g1, g2):
                    game_rows = [row for row in changed
                                 if row["game"] == game]
                    games.append({
                        "id": game, "day": "2026-12-01",
                        "players": [(row["player"], row["team"],
                                     row["opponent"], row["min"])
                                    for row in game_rows],
                    })
                archive = _write_archive_fixture(
                    tmp / "starters-conflict-archive", 2027, games)
                status_rows = [{
                    "game_id": row["game"], "player_id": row["player"],
                    "team_id": row["team"], "played": True,
                    "in_box_score": True, "starter": True,
                    "status": "played", "reason": None,
                } for row in changed]
                pq.write_table(
                    pa.Table.from_pylist(status_rows),
                    archive / "fantasy-player_game_status-2027.parquet")
                _, states = service._import_archive(
                    db, (2027,), T1, archive, False, set())
                self.assertIsNotNone(states[0].get("sourceRevision"))
                for row in changed:
                    stored = _row_body(db, row["game"], row["player"])
                    if row["game"] == g1 or row["team"] == "2":
                        self.assertIs(stored.get("starter"), True)
                    else:
                        self.assertNotIn("starter", stored)
                        self.assertIs(stored.get("starterConflict"), True)
            finally:
                db.close()

        # Multi-team archive partition: expected teams come from each game's
        # own rows/team evidence, not the archive-wide team set.
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31b-partition.db")
            try:
                rows = []
                for game, home, away, prefix in (
                        (g1, "1", "2", "h"),
                        (g2, "2", "3", "m")):
                    for team, opponent, side in (
                            (home, away, prefix),
                            (away, home, prefix + "a")):
                        offset = 0 if team == "2" and game == g2 else 6
                        if team == "2" and game == g2:
                            # Six flagged starters are restricted to game 2's
                            # home side.
                            for index in range(6):
                                rows.append(_box_row(
                                    game, f"{side}{index + 1}",
                                    team, opponent, 40.0, "2026-12-01",
                                    starter=True))
                        else:
                            for index in range(5):
                                rows.append(_box_row(
                                    game, f"{side}{index + 1}",
                                    team, opponent, 48.0, "2026-12-01",
                                    starter=True))
                teams = [
                    {"game": g1, "team": "1", "opponent": "2",
                     "date": "2026-12-01"},
                    {"game": g1, "team": "2", "opponent": "1",
                     "date": "2026-12-01"},
                    {"game": g2, "team": "2", "opponent": "3",
                     "date": "2026-12-01"},
                    {"game": g2, "team": "3", "opponent": "2",
                     "date": "2026-12-01"},
                ]
                prepared = fc.prepare_archive_rows(rows, teams)
                self.assertTrue(all(row.get("starter") is True
                                    for row in prepared
                                    if row["game"] == g1 or
                                    row["team"] == "3"))
                disputed = [row for row in prepared
                            if row["game"] == g2 and row["team"] == "2"]
                self.assertEqual(len(disputed), 6)
                self.assertTrue(all("starter" not in row
                                    and row.get("starterConflict") is True
                                    for row in disputed))
            finally:
                db.close()

        # One game missing starter metadata stays missing (never invented or
        # marked conflicting) while the other game's flags survive.
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "d31b-missing-starter.db")
            try:
                rows = (_complete_archive_rows(g1, "2026-12-01")
                        + _complete_archive_rows(g2, "2026-12-01"))
                for row in rows:
                    if row["game"] == g2:
                        row.pop("starter", None)
                prepared = fc.prepare_archive_rows(rows, teams)
                self.assertTrue(all(row.get("starter") is True
                                    for row in prepared
                                    if row["game"] == g1))
                self.assertTrue(all("starter" not in row
                                    and "starterConflict" not in row
                                    for row in prepared
                                    if row["game"] == g2))
                games = []
                for game in (g1, g2):
                    game_rows = [row for row in rows
                                 if row["game"] == game]
                    games.append({
                        "id": game, "day": "2026-12-01",
                        "players": [(row["player"], row["team"],
                                     row["opponent"], row["min"])
                                    for row in game_rows],
                    })
                archive = _write_archive_fixture(
                    tmp / "missing-starter-archive", 2027, games)
                status_rows = [{
                    "game_id": row["game"], "player_id": row["player"],
                    "team_id": row["team"], "played": True,
                    "in_box_score": True, "starter": True,
                    "status": "played", "reason": None,
                } for row in rows if row["game"] == g1]
                pq.write_table(
                    pa.Table.from_pylist(status_rows),
                    archive / "fantasy-player_game_status-2027.parquet")
                _, states = service._import_archive(
                    db, (2027,), T1, archive, False, set())
                self.assertIsNotNone(states[0].get("sourceRevision"))
                for row in rows:
                    stored = _row_body(db, row["game"], row["player"])
                    if row["game"] == g1:
                        self.assertIs(stored.get("starter"), True)
                    else:
                        self.assertNotIn("starter", stored)
                        self.assertNotIn("starterConflict", stored)
            finally:
                db.close()

    def test_archive_coverage_honors_schedule_observation_cutoff(self):
        scheduled_game = "0022600010"
        cutoff = "2026-12-02T12:00:00Z"
        after = "2026-12-04T12:00:00Z"
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "d31b-schedule-cutoff.db")
            try:
                for known_from, status in (
                        ("2026-12-01T12:00:00Z", 1),
                        ("2026-12-04T12:00:00Z", 3)):
                    row = _schedule(scheduled_game, status=status,
                                    home="1", away="2")
                    schedule_model.store_schedule_revision(
                        db, {"season": "2027", "games": [row]},
                        known_from=known_from, season="2027")
                stored = schedule_model.latest_schedule_revision(
                    db, season="2027", cutoff=cutoff)
                self.assertEqual(
                    stored["payload"]["games"][0]["status"], 1)
                latest = schedule_model.latest_schedule_revision(
                    db, season="2027")
                self.assertEqual(
                    latest["payload"]["games"][0]["status"], 3)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM schedule_revisions "
                    "WHERE season='2027'").fetchone()[0], 2)

                g1 = "0022600001"
                rows = _complete_archive_rows(g1, "2026-12-01")
                teams = _team_rows(g1, "2026-12-01")
                first = _record_archive(db, 2027, rows, teams, now=cutoff)
                self.assertEqual(first["expectedGames"], 1)
                self.assertEqual(first["completeGames"], 1)
                self.assertEqual(first["incompleteGames"], 0)
                self.assertEqual(first["observationStatus"], "ok")
                self.assertIsNone(fc.load_coverage(db, scheduled_game))
                self.assertIsNone(fc.load_backlog(db, scheduled_game))
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM final_game_coverage "
                    "WHERE game=?", (scheduled_game,)).fetchone()[0], 0)

                second = _record_archive(db, 2027, rows, teams, now=after)
                self.assertEqual(second["expectedGames"], 2)
                self.assertEqual(second["completeGames"], 1)
                self.assertEqual(second["incompleteGames"], 1)
                self.assertEqual(second["observationStatus"], "partial")
                self.assertEqual(second["missingCoverageGames"],
                                 [scheduled_game])
                self.assertEqual(second["incompleteReasons"],
                                 {"missing_player_coverage": 1})
                cov = _coverage(db, scheduled_game)
                self.assertEqual(cov["verified_final"], 1)
                after_iso = "2026-12-04T12:00:00+00:00"
                cutoff_iso = "2026-12-02T12:00:00+00:00"
                self.assertEqual(cov["final_known_from"], after_iso)
                self.assertEqual(cov["reasons"],
                                 ["missing_player_coverage"])
                self.assertEqual(
                    (fc.load_backlog(db, scheduled_game) or {})["state"],
                    "pending")
                row = db.execute(
                    "SELECT final_revision, final_known_from "
                    "FROM final_game_coverage WHERE game=?",
                    (scheduled_game,)).fetchone()
                self.assertEqual(row[0], second["sourceRevision"])
                self.assertEqual(row[1], after_iso)
                observation = fc.load_observation(db, "archive:2027")
                self.assertEqual(observation["source_revision"],
                                 second["sourceRevision"])
                self.assertEqual(observation["known_from"], cutoff_iso)

                # Once verified evidence is visible, the normal repair path
                # resolves the scheduled game's missing-player backlog.
                repaired = service.repair_final_coverage(
                    db, [scheduled_game], now="2026-12-05T12:00:00Z",
                    schedule_games=[_schedule(
                        scheduled_game, "2026-12-01", home="1", away="2")],
                    fetch=lambda game: _payload(
                        scheduled_game, _regulation("h"),
                        _regulation("a"), home_id="1", away_id="2"))
                self.assertEqual(repaired["status"], "ok")
                self.assertEqual(
                    _coverage(db, scheduled_game)["coverage_status"],
                    "complete")
                self.assertEqual(
                    (fc.load_backlog(db, scheduled_game) or {})["state"],
                    "resolved")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
