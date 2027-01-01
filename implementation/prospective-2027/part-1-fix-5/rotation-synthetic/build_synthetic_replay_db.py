#!/usr/bin/env python3
"""Build a compact SYNTHETIC replay coverage DB for the Fix 5a rehearsal.

This is NOT the real replay archive and produces NO release or confirmation
evidence.  It exists because ``data/eval/20261229/dec16-29/working/
coverage.sqlite3`` is absent from this checkout, so the fixed Part II.5
builder cannot be rerun on real replay data.  The synthetic DB lets the
version-2 builder run end-to-end (into temp/new paths) and exercises the
corrected OT-period inference on zero, one and two overtime periods.

How it is built from retained evidence
--------------------------------------
* Target games (10 games on 2025-12-02/03/09), their teams, rosters, report
  statuses and played/DNP/unverified structure come from the archived
  ``implementation/prospective-2027/part-2-task-5/{cases.jsonl, case-meta.json,
  outcomes.jsonl}`` (read-only).  Played target rows reuse the archived actual
  minutes and box scores.  The two unmodelled participants in
  ``0022501202`` use the archived fallback player ids and the exact remainder
  minutes that bring both teams to 240 (NYK 73 s; TOR 149 s + 149 s).  Because
  synthetic prior rosters are the union of each team's target-game players,
  the two TOR ids (1630639, 1642918; modelled in 0022500319) are modelled in
  the synthetic 0022501202 run instead of falling back; only NYK 1641755 has
  no synthetic prior history and falls back.  This also lifts the synthetic
  cohort from the archived 338 to 347 modelled player-games (see
  ``syntheticCohortNote``).
* Target actual OT: ``0022500321`` is 1OT (archived actual, both teams 265
  min).  ``0022500324`` is deliberately assigned a **synthetic 2OT** box
  (top-five players +10 min each; team total 290) so the 2OT path is exercised
  end-to-end; the archived actual for that game was 0OT.
* Prior/league games (14 dates 2025-10-22..2025-11-30, 7 games/date with a
  rotating bye among the same 15 target teams; each team plays 13-14 prior
  games) are fully synthetic: 12-player rotations at 240 regulation
  minutes (34/32/30/28/26/22/18/14/12/10/8/6 with zero-sum core variation),
  plus 25 team player-minutes per OT period on the first five players.
  Quarter cells are ``quarter[:4]`` regulation (equal quarters) and
  ``quarter[4]`` overtime, so both teams are quarter-complete for normal
  games.  One last-10 game (``9012060000`` = 2025-11-27 slot 6, 1OT) omits
  quarter cells on purpose so the team-minutes fallback is exercised.
* League OT prior: dates 2025-10-22..2025-11-30 include one 3OT game (folds
  to 2 in the {0,1,2} support), and every team's last-10 prior games (ending
  2025-11-30) contain at least one 1OT and one 2OT game.
* Availability fit window 2025-11-01..2025-11-30: synthetic report statuses
  (available/questionable/probable/out) are added around the synthetic
  rotations so ``_fit_availability`` has non-empty status cells.

Usage::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      model/.venv/bin/python \
      implementation/prospective-2027/part-1-fix-5/rotation-synthetic/\
build_synthetic_replay_db.py \
      --db /tmp/fix5-synthetic/coverage.sqlite3 \
      --summary /tmp/fix5-synthetic/build-summary.json

The builder script is deterministic; the DB size is ~1 MB.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_rotation as cr  # noqa: E402

ARCHIVED_EVIDENCE = ROOT / "implementation/prospective-2027/part-2-task-5"
BUILDER_PATH = ARCHIVED_EVIDENCE / "build_diagnostic.py"
SYNTHETIC_SCHEMA = "fix5-synthetic-replay-db-1"

PRIOR_DATES = [date(2025, 10, 22) + timedelta(days=3 * index) for index in range(14)]
LAST_TEN_FIRST_INDEX = 4  # 2025-11-03 .. 2025-11-30 (latest ten prior games)
MINUTES_TEMPLATE = [34.0, 32.0, 30.0, 28.0, 26.0, 22.0, 18.0, 14.0,
                    12.0, 10.0, 8.0, 6.0]
TEAM_SECONDS_PER_OT = 25.0 * 60.0
REGULATION_TEAM_SECONDS = 240.0 * 60.0
# Synthetic target-game OT assignment.  0022500321 is the archived actual 1OT
# game; 0022500324 is a deliberate synthetic 2OT override (archived actual 0OT).
TARGET_ACTUAL_OT = {"0022500321": 1, "0022500324": 2}
SYNTHETIC_OVERRIDE_GAMES = {"0022500324"}
# Unmodelled participants in 0022501202 (archived fallback player ids and the
# exact seconds needed to reach 240 team minutes).
UNMODELLED_TARGET_SECONDS = {
    "0022501202": {
        "1610612752": [("1641755", 73.0)],
        "1610612761": [("1630639", 149.0), ("1642918", 149.0)],
    },
}
# Quarter cells omitted for this synthetic last-10 game (minutes fallback test).
QUARTER_MISSING_GAME = (12, 6)  # 2025-11-27 slot 6 (last game), 1OT
# League-only OT games before the last-10 window: 3OT, 2OT, 1OT.
LEAGUE_ONLY_OT = {(0, 0): 3, (1, 0): 2, (2, 0): 1}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "ii5_build_diagnostic_synthetic", BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_archived():
    cases = [row for row in (
        json.loads(line) for line in
        (ARCHIVED_EVIDENCE / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip())]
    outcomes = {row["playerGameKey"]: row for row in (
        json.loads(line) for line in
        (ARCHIVED_EVIDENCE / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip())}
    case_meta = {row["playerGameKey"]: row for row in json.loads(
        (ARCHIVED_EVIDENCE / "case-meta.json").read_text(encoding="utf-8"))}
    return cases, outcomes, case_meta


def _gzip_body(payload: dict) -> bytes:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw, mtime=0)


def _quarter_cells(reg_minutes: float, ot_minutes: float) -> list[dict]:
    cells = []
    for _ in range(4):
        cells.append({"seconds": float(reg_minutes) * 15.0,
                      "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    cells.append({"seconds": float(ot_minutes) * 60.0,
                  "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    return cells


def _box_counts(minutes: float, salt: int) -> dict:
    """Deterministic plausible canonical 16-count box line for synthetic rows."""
    fga = max(1, int(round(minutes * 0.85)) + (salt % 3))
    fg3a = min(fga, max(0, int(round(fga * 0.35))))
    fgm = min(fga, max(0, int(round(fga * 0.45))))
    fg3m = min(fg3a, fgm, max(0, int(round(fg3a * 0.40))))
    fta = max(1, int(round(minutes * 0.15)))
    ftm = min(fta, max(0, int(round(fta * 0.75))))
    pts = 2 * (fgm - fg3m) + 3 * fg3m + ftm
    return {
        "pts": pts, "fga": fga, "fg3a": fg3a, "fgm": fgm, "fg3m": fg3m,
        "fta": fta, "ftm": ftm,
        "ast": int(round(minutes * 0.18)),
        "oreb": int(round(minutes * 0.05)),
        "dreb": int(round(minutes * 0.15)),
        "stl": int(round(minutes * 0.04)),
        "blk": int(round(minutes * 0.02)),
        "tov": int(round(minutes * 0.07)),
        "pf": max(1, int(round(minutes * 0.07))),
        "tf": 0, "ff": 0,
    }


def _appearance_row(player: str, team: str, game: str, day: str, *,
                    minutes: float, reg_minutes: float, ot_minutes: float,
                    status: str = "played", quarter: bool = True,
                    counts: dict | None = None) -> dict:
    row = {
        "player": player, "team": team, "game": game, "date": day,
        "status": status, "min": float(minutes),
        "fga": 0, "fg3a": 0, "fgm": 0, "fg3m": 0, "fta": 0, "ftm": 0,
        "pts": 0, "ast": 0, "oreb": 0, "dreb": 0, "stl": 0, "blk": 0,
        "tov": 0, "pf": 0, "tf": 0, "ff": 0,
        "quarter": (_quarter_cells(reg_minutes, ot_minutes) if quarter else None),
        "disciplineVerified": True,
    }
    if counts:
        row.update(counts)
    return row


def _prior_schedule(teams: list[str]):
    """Return (games, game_teams, last_ten) for the 15 target teams.

    Each of the 14 prior dates has 7 games (14 teams) and one rotating bye, so
    every team plays 13 or 14 prior games; its last-ten prior games include a
    game on/after 2025-10-31 (d=3) when it has a bye inside 2025-11-03..11-30.
    """
    n = len(teams)

    def game_id(d: int, k: int) -> str:
        return f"9{d:03d}{k:02d}0000"

    games = []
    for d, day in enumerate(PRIOR_DATES):
        bye = teams[d % n]
        remaining = [team for team in teams if team != bye]
        for k in range(n // 2):
            games.append({
                "gameId": game_id(d, k), "date": day.isoformat(),
                "home": remaining[k], "away": remaining[k + n // 2],
                "dateIndex": d, "slot": k,
            })
    game_teams = {game["gameId"]: [game["home"], game["away"]] for game in games}
    team_games: dict[str, list[str]] = {team: [] for team in teams}
    for game in games:
        for team in (game["home"], game["away"]):
            team_games[team].append(game["gameId"])
    last_ten = {team: team_games[team][-10:] for team in teams}
    return games, game_teams, last_ten


def _assign_prior_ot(teams, game_teams, last_ten):
    """Deterministic OT assignment covering 0/1/2/3 with full history coverage."""
    def gid(d: int, k: int) -> str:
        return f"9{d:03d}{k:02d}0000"

    assigned: dict[str, int] = {}
    history_counts: dict[str, Counter] = {team: Counter() for team in teams}

    def assign(game: str, periods: int, *, in_history: bool) -> None:
        assigned[game] = periods
        if in_history:
            for team in game_teams[game]:
                history_counts[team][periods] += 1

    for (d, k), periods in LEAGUE_ONLY_OT.items():
        assign(gid(d, k), periods, in_history=False)
    # Deliberate quarter-missing 1OT game inside the last-10 window.
    fallback_game = gid(*QUARTER_MISSING_GAME)
    assign(fallback_game, 1, in_history=True)

    # Every team's last-10 history must contain at least one 1OT and one 2OT
    # game; prefer games where both teams still need the period.
    for target_ot in (1, 2):
        for team in teams:
            if history_counts[team][target_ot] >= 1:
                continue
            candidates = []
            for game in last_ten[team]:
                if game in assigned:
                    continue
                opponent = next(other for other in game_teams[game] if other != team)
                opponents_need = 1 if history_counts[opponent][target_ot] < 1 else 0
                candidates.append((0 if opponents_need else 1, game))
            if candidates:
                candidates.sort()
                assign(candidates[0][1], target_ot, in_history=True)
        # If a team is still short because all its last-10 games were already
        # assigned, upgrade one of its 1OT games to 2OT.
        for team in teams:
            if history_counts[team][target_ot] >= 1:
                continue
            if target_ot != 2:
                raise AssertionError(f"could not cover 1OT history for {team}")
            for game in last_ten[team]:
                if assigned.get(game) == 1:
                    old = assigned[game]
                    for other in game_teams[game]:
                        history_counts[other][old] -= 1
                    assign(game, 2, in_history=True)
                    break
            if history_counts[team][target_ot] < 1:
                raise AssertionError(f"could not cover 2OT history for {team}")
    return assigned, fallback_game


def _write_db(db_path: Path, prior_games, prior_ot, prior_rows,
              target_games, target_rows, target_reports, prior_reports):
    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path))
    connection.executescript(
        """
        PRAGMA page_size = 4096;
        PRAGMA journal_mode = OFF;
        CREATE TABLE final_game_coverage (
            game TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            verified_final INTEGER NOT NULL,
            box_complete INTEGER NOT NULL,
            player_coverage_complete INTEGER NOT NULL,
            coverage_status TEXT NOT NULL
        );
        CREATE TABLE appearances (
            game TEXT NOT NULL,
            player TEXT NOT NULL,
            date TEXT NOT NULL,
            body BLOB NOT NULL,
            PRIMARY KEY (game, player)
        );
        CREATE INDEX idx_appearances_player_date ON appearances(player, date);
        CREATE INDEX idx_appearances_game ON appearances(game);
        CREATE TABLE injury_report_player_statuses (
            game_id TEXT NOT NULL,
            player_id TEXT NOT NULL,
            team TEXT,
            normalized_status TEXT,
            raw_status TEXT,
            published_at TEXT NOT NULL,
            PRIMARY KEY (game_id, player_id, published_at)
        );
        CREATE INDEX idx_injury_game_published
            ON injury_report_player_statuses(game_id, published_at);
        """)
    coverage_rows = []
    for game in prior_games:
        coverage_rows.append((game["gameId"], game["date"], game["home"],
                              game["away"], 1, 1, 1, "complete"))
    for game in target_games:
        coverage_rows.append((game["gameId"], game["date"], game["home"],
                              game["away"], 1, 1, 1, "complete"))
    connection.executemany(
        "INSERT INTO final_game_coverage VALUES (?,?,?,?,?,?,?,?)",
        sorted(coverage_rows))
    appearances = []
    for row in prior_rows + target_rows:
        appearances.append((row["game"], row["player"], row["date"],
                            _gzip_body(row)))
    connection.executemany(
        "INSERT INTO appearances VALUES (?,?,?,?)", sorted(appearances))
    reports = []
    for row in prior_reports + target_reports:
        reports.append((row["gameId"], row["playerId"], row["team"],
                        row["status"], row["rawStatus"], row["publishedAt"]))
    connection.executemany(
        "INSERT INTO injury_report_player_statuses VALUES (?,?,?,?,?,?)",
        sorted(reports))
    connection.commit()
    connection.close()
    return db_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="output SQLite path")
    parser.add_argument("--summary", default=None, help="optional build summary JSON")
    args = parser.parse_args(argv)

    builder = _load_builder()
    cases, outcomes, case_meta = _load_archived()
    cases_by_game_team: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for case in cases:
        cases_by_game_team[(case["gameId"], case["team"])].append(case)
    roster_by_team: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        roster_by_team[case["team"]].append(case["playerId"])
    roster_by_team = {team: sorted(set(players))
                      for team, players in roster_by_team.items()}
    teams = sorted(roster_by_team)
    assert len(teams) == 15, len(teams)

    # --- target games and rosters ----------------------------------------
    target_games = []
    target_game_teams = {}
    for target_date in sorted(builder.TARGET_DATES):
        for game_id in builder.TARGET_DATES[target_date]:
            present = sorted({case["team"] for case in cases
                              if case["gameId"] == game_id})
            assert len(present) == 2, (game_id, present)
            target_games.append({
                "gameId": game_id, "date": target_date,
                "teams": present,
            })
            target_game_teams[game_id] = present

    # Home/away: archived fixture metadata for the two fixture games, else a
    # deterministic sorted order (OT and budgets are symmetric across teams).
    fixture_manifest = json.loads((
        ROOT / "model/fixtures/prospective-2027/rotation/manifest.json").read_text(
            encoding="utf-8"))
    archived_home_away = {
        item["gameId"]: (item["homeTeam"], item["awayTeam"])
        for item in fixture_manifest["metadata"]["realGames"]}
    for game in target_games:
        home, away = archived_home_away.get(
            game["gameId"], tuple(sorted(game["teams"])))
        assert {home, away} == set(game["teams"])
        game["home"], game["away"] = home, away

    # --- synthetic prior schedule and OT assignment ----------------------
    prior_games, game_teams, last_ten = _prior_schedule(teams)
    prior_ot, fallback_game = _assign_prior_ot(teams, game_teams, last_ten)
    prior_ot = {game["gameId"]: int(prior_ot.get(game["gameId"], 0))
                for game in prior_games}
    prior_game_by_id = {game["gameId"]: game for game in prior_games}
    team_history = {
        team: [prior_ot[game] for game in last_ten[team]] for team in teams}
    for team, history in team_history.items():
        assert 1 in history and 2 in history, (team, history)

    # --- build synthetic prior/league rows -------------------------------
    prior_rows = []
    prior_reports = []
    legacy_ot = {}
    for game in prior_games:
        d, k, gid = game["dateIndex"], game["slot"], game["gameId"]
        periods = prior_ot[gid]
        quarter = (d, k) != QUARTER_MISSING_GAME
        for team in (game["home"], game["away"]):
            roster = roster_by_team[team]
            core, pool = roster[:8], roster[8:]
            assert len(pool) >= 4, (team, len(roster))
            extras = [pool[(d * 4 + j) % len(pool)] for j in range(4)]
            rotation = core + extras
            offsets = [((d + i) % 3) - 1 for i in range(7)]
            offsets.append(-sum(offsets))
            minutes = list(MINUTES_TEMPLATE)
            for i in range(8):
                minutes[i] += offsets[i]
            assert abs(sum(minutes) - 240.0) < 1e-9
            assert min(minutes) > 0
            for position, player in enumerate(rotation):
                ot_minutes = 5.0 * periods if position < 5 else 0.0
                reg_minutes = minutes[position]
                row = _appearance_row(
                    player, team, gid, game["date"],
                    minutes=reg_minutes + ot_minutes,
                    reg_minutes=reg_minutes, ot_minutes=ot_minutes,
                    quarter=quarter,
                    counts=_box_counts(reg_minutes + ot_minutes, d * 31 + position))
                prior_rows.append(row)
            # Synthetic report statuses for the availability fit window.
            if d >= LAST_TEN_FIRST_INDEX:
                published = (
                    date.fromisoformat(game["date"]) - timedelta(days=1)
                ).isoformat() + "T23:30:00Z"
                non_rotation = [p for p in roster if p not in set(rotation)]
                assert len(non_rotation) >= 2, (team, roster)
                report_specs = [
                    (extras[0], "available", True),
                    (extras[1], "questionable", True),
                    (non_rotation[0], "out", False),
                    (non_rotation[1], "probable", False),
                ]
                if len(non_rotation) >= 3:
                    report_specs.append((non_rotation[2], "available", False))
                for player, status, _played in report_specs:
                    prior_reports.append({
                        "gameId": gid, "playerId": player, "team": team,
                        "status": status, "rawStatus": status.capitalize(),
                        "publishedAt": published,
                    })
    # Legacy (version-1) inference for the rehearsal comparison: both teams'
    # quarter[4:] seconds divided by 25 team-minutes per period.
    for game in prior_games:
        gid = game["gameId"]
        rows = [row for row in prior_rows if row["game"] == gid]
        total_seconds = math.fsum(
            cell["seconds"] for row in rows
            for cell in ((row.get("quarter") or [])[4:]
                         if isinstance(row.get("quarter"), list) else []))
        legacy_ot[gid] = int(round(total_seconds / 60.0 / 25.0))

    # Self-check: the shared helper recovers the intended OT count for every
    # prior game (including the quarter-missing fallback game).
    for game in prior_games:
        gid = game["gameId"]
        rows = {row["player"]: row for row in prior_rows if row["game"] == gid}
        inferred = cr.infer_ot_periods(rows, played=builder._is_played)
        assert inferred == prior_ot[gid], (gid, inferred, prior_ot[gid])

    # --- build target rows from archived evidence ------------------------
    target_rows = []
    target_reports = []
    target_summaries = []
    for game in target_games:
        game_id, target_date = game["gameId"], game["date"]
        periods = TARGET_ACTUAL_OT.get(game_id, 0)
        for team in game["teams"]:
            team_cases = cases_by_game_team[(game_id, team)]
            report_rows = []
            played = {}
            for case in team_cases:
                key = case["playerGameKey"]
                meta, outcome = case_meta[key], outcomes[key]
                status = meta["reportStatus"]
                if status != "unknown":
                    target_reports.append({
                        "gameId": game_id, "playerId": case["playerId"],
                        "team": team, "status": status,
                        "rawStatus": status.capitalize(),
                        "publishedAt": (
                            date.fromisoformat(target_date) - timedelta(days=1)
                        ).isoformat() + "T23:30:00Z",
                    })
                if outcome["outcomeState"] == "verified_played":
                    played[case["playerId"]] = {
                        "actualSeconds": float(outcome["actualMinutes"]) * 60.0,
                        "box": dict(outcome["boxScore"]),
                    }
                elif outcome["outcomeState"] == "verified_dnp":
                    row = _appearance_row(
                        case["playerId"], team, game_id, target_date,
                        minutes=0.0, reg_minutes=0.0, ot_minutes=0.0,
                        status=str(outcome.get("appearanceStatus") or "dnp"),
                        quarter=False)
                    row.update({"fga": 0, "fg3a": 0, "fgm": 0, "fg3m": 0,
                                "fta": 0, "ftm": 0, "pts": 0})
                    target_rows.append(row)
                # unverified -> no target appearance row
            unmodelled = UNMODELLED_TARGET_SECONDS.get(game_id, {}).get(team, [])
            unmodelled_seconds = math.fsum(seconds for _, seconds in unmodelled)
            modelled_seconds = math.fsum(
                item["actualSeconds"] for item in played.values())
            target_seconds = REGULATION_TEAM_SECONDS + TEAM_SECONDS_PER_OT * periods
            is_override = game_id in SYNTHETIC_OVERRIDE_GAMES
            if abs(modelled_seconds - target_seconds) <= 1e-6:
                include_actual_ot = True
            elif abs(modelled_seconds + unmodelled_seconds - target_seconds) <= 1e-6:
                include_actual_ot = True
                assert periods == 0
            elif is_override and abs(modelled_seconds - REGULATION_TEAM_SECONDS) <= 1e-6:
                include_actual_ot = False  # add OT minutes on top of archived box
            else:
                raise AssertionError(
                    (game_id, team, modelled_seconds, unmodelled_seconds,
                     target_seconds))
            order = sorted(played, key=lambda pid: (
                -played[pid]["actualSeconds"], pid))
            overtime_players = set(order[:5])
            for case in team_cases:
                player = case["playerId"]
                if player not in played:
                    continue
                item = played[player]
                actual_minutes = item["actualSeconds"] / 60.0
                if periods == 0:
                    reg_minutes, ot_minutes = actual_minutes, 0.0
                elif include_actual_ot:
                    ot_minutes = (5.0 * periods
                                  if player in overtime_players else 0.0)
                    reg_minutes = actual_minutes - ot_minutes
                else:
                    ot_minutes = (5.0 * periods
                                  if player in overtime_players else 0.0)
                    reg_minutes = actual_minutes
                assert reg_minutes >= 0.0, (game_id, team, player, reg_minutes)
                row = _appearance_row(
                    player, team, game_id, target_date,
                    minutes=reg_minutes + ot_minutes,
                    reg_minutes=reg_minutes, ot_minutes=ot_minutes,
                    status="played", quarter=True, counts=item["box"])
                target_rows.append(row)
            for index, (player, seconds) in enumerate(unmodelled):
                reg_minutes = seconds / 60.0
                row = _appearance_row(
                    player, team, game_id, target_date,
                    minutes=reg_minutes, reg_minutes=reg_minutes,
                    ot_minutes=0.0, status="played", quarter=True,
                    counts=_box_counts(reg_minutes, 900 + index))
                target_rows.append(row)
            team_total_seconds = math.fsum(
                row["min"] * 60.0 for row in target_rows
                if row["game"] == game_id and row["team"] == team
                and builder._is_played(row))
            assert abs(team_total_seconds - target_seconds) <= 1e-6, (
                game_id, team, team_total_seconds, target_seconds)
            target_summaries.append({
                "gameId": game_id, "team": team, "date": target_date,
                "actualOt": periods,
                "syntheticOtOverride": is_override,
                "targetMinutes": round(target_seconds / 60.0, 6),
                "unmodelledParticipants": [player for player, _ in unmodelled],
                "unmodelledSeconds": unmodelled_seconds,
                "archiveModelledPlayed": len(played),
                "extraPlayedRows": [player for player, _ in unmodelled],
                "archiveModelledDnp": sum(
                    1 for case in team_cases
                    if outcomes[case["playerGameKey"]]["outcomeState"]
                    == "verified_dnp"),
                "archiveModelledUnverified": sum(
                    1 for case in team_cases
                    if outcomes[case["playerGameKey"]]["outcomeState"]
                    == "unverified"),
                "officialZero": sum(
                    1 for case in team_cases
                    if case_meta[case["playerGameKey"]]["officialZero"]),
            })

    # Self-check: target team quarter rows infer the intended OT count.
    for game in target_games:
        gid = game["gameId"]
        rows = {row["player"]: row for row in target_rows if row["game"] == gid}
        inferred = cr.infer_ot_periods(rows, played=builder._is_played)
        expected = TARGET_ACTUAL_OT.get(gid, 0)
        assert inferred == expected, (gid, inferred, expected)
        # Legacy formula over the same rows.
        total_seconds = math.fsum(
            cell["seconds"] for row in rows.values()
            if builder._is_played(row) and isinstance(row.get("quarter"), list)
            for cell in row["quarter"][4:])
        legacy_ot[gid] = int(round(total_seconds / 60.0 / 25.0))

    # --- write and summarise ---------------------------------------------
    db_path = _write_db(
        Path(args.db), prior_games, prior_ot, prior_rows,
        target_games, target_rows, target_reports, prior_reports)
    # Verify read-only access through the same accessors the builder uses.
    connection = sqlite3.connect(
        "file:" + str(db_path.resolve()) + "?mode=ro&immutable=1", uri=True)
    db_counts = {
        "finalGameCoverage": connection.execute(
            "SELECT COUNT(*) FROM final_game_coverage").fetchone()[0],
        "appearances": connection.execute(
            "SELECT COUNT(*) FROM appearances").fetchone()[0],
        "injuryReportStatuses": connection.execute(
            "SELECT COUNT(*) FROM injury_report_player_statuses").fetchone()[0],
        "targetGames": connection.execute(
            "SELECT COUNT(*) FROM final_game_coverage WHERE date >= '2025-12-01'"
        ).fetchone()[0],
        "priorGames": connection.execute(
            "SELECT COUNT(*) FROM final_game_coverage WHERE date < '2025-12-01'"
        ).fetchone()[0],
    }
    connection.close()
    summary = {
        "schemaVersion": SYNTHETIC_SCHEMA,
        "synthetic": True,
        "notRealReplayData": True,
        "note": ("Compact synthetic replay DB for the Fix 5a end-to-end "
                 "rehearsal; target rosters/report statuses/played minutes and "
                 "box scores come from archived Part II.5 evidence, prior/league "
                 "games and availability reports are synthetic. Never use as "
                 "real replay evidence or for Part II.6 re-pinning."),
        "dbPath": str(db_path),
        "dbSha256": _sha256_file(db_path),
        "dbBytes": db_path.stat().st_size,
        "counts": db_counts,
        "targetActualOt": {game["gameId"]: TARGET_ACTUAL_OT.get(game["gameId"], 0)
                           for game in target_games},
        "targetOtOverrides": {
            "0022500324": {
                "syntheticActualOt": 2,
                "archivedActualOt": 0,
                "reason": ("deliberate synthetic 2OT box (+10 min for the top "
                           "five players, team total 290) so realized/budget "
                           "2OT is exercised end-to-end"),
            },
        },
        "priorOtDistribution": {
            str(periods): count for periods, count in sorted(Counter(
                prior_ot[game["gameId"]] for game in prior_games).items())},
        "leagueOtDistributionFixed": {
            str(periods): count for periods, count in sorted(Counter(
                list(prior_ot.values()) + [
                    TARGET_ACTUAL_OT.get(game["gameId"], 0)
                    for game in target_games]).items())},
        "teamLastTenOtHistories": team_history,
        "fallbackQuarterMissingGame": {
            "gameId": fallback_game,
            "date": prior_game_by_id[fallback_game]["date"],
            "expectedOt": prior_ot[fallback_game],
            "fixedInference": cr.infer_ot_periods(
                {row["player"]: row for row in prior_rows
                 if row["game"] == fallback_game},
                played=builder._is_played),
            "legacyInference": legacy_ot[fallback_game],
            "note": "quarter cells omitted; fixed helper falls back to team minutes",
        },
        "legacyVsFixedInference": {
            "games": len(prior_games) + len(target_games),
            "legacyDiffers": sum(
                1 for game_id, fixed in (
                    [(g["gameId"], prior_ot[g["gameId"]]) for g in prior_games]
                    + [(g["gameId"], TARGET_ACTUAL_OT.get(g["gameId"], 0))
                       for g in target_games])
                if legacy_ot.get(game_id, 0) != fixed),
            "legacyFormula": "round(sum(all rows quarter[4:].seconds)/60/25)",
            "fixedFormula": "model.challenger_rotation.infer_ot_periods",
            "legacyOtByGame": {k: legacy_ot[k] for k in sorted(legacy_ot)},
            "fixedOtByGame": {
                **{g["gameId"]: prior_ot[g["gameId"]] for g in prior_games},
                **{g["gameId"]: TARGET_ACTUAL_OT.get(g["gameId"], 0)
                   for g in target_games}},
        },
        "targetTeamGames": target_summaries,
        "syntheticCohortNote": (
            "Prior rosters are the synthetic union of each team's target-game "
            "modelled players, so players absent from one target game's "
            "modelled roster but rostered in another are modelled in both: "
            "the synthetic run has 347 modelled player-games (219 "
            "verified_played, 42 verified_dnp, 86 unverified) vs the archived "
            "338 (217/42/79). Only NYK 1641755 falls back to a pooled-teammate "
            "profile (archived: 3 fallback players: 1641755, 1630639, "
            "1642918)."),
        "sources": {
            "archivedEvidence": {
                name: _sha256_file(ARCHIVED_EVIDENCE / name)
                for name in ("cases.jsonl", "outcomes.jsonl", "case-meta.json")},
            "builder": _sha256_file(BUILDER_PATH),
            "helperModule": _sha256_file(ROOT / "model/challenger_rotation.py"),
            "helperVersion": cr.OT_INFERENCE_VERSION,
        },
    }
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "dbPath": summary["dbPath"], "dbSha256": summary["dbSha256"],
        "dbBytes": summary["dbBytes"], "counts": summary["counts"],
        "priorOtDistribution": summary["priorOtDistribution"],
        "fallback": summary["fallbackQuarterMissingGame"],
        "legacyDiffers": summary["legacyVsFixedInference"]["legacyDiffers"],
        "targetOt": summary["targetActualOt"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
