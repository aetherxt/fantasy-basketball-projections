#!/usr/bin/env python3
"""Part II.5 bounded retrospective diagnostic + feasible-rotation fixture builder.

What this script does
---------------------
1. Selects a predeclared bounded set of real team-games from the read-only
   replay coverage DB (development evidence role, two ISO weeks: 2025-12-02,
   2025-12-03 and 2025-12-09; 10 games / 20 team-games).
2. Builds origin-known team specs at an evening-before origin
   (``E1 = targetDate-1 T23:45:00Z``): official injury-report statuses
   published at or before the origin (publication-only archive basis, see
   below), the team's last 10 completed games before the origin, per-player
   appearance rates, prior OT-period distribution, and a residual rotation
   bucket estimated from unmodelled prior minutes.
3. Runs the two main arms through the same simulator and the shared runner
   (``model.prospective_eval.evaluate_forecasts``):

   * ``independent_exposure`` - existing ``online_role_eval.simulate_profile``
     per player (no team budget/scenario);
   * ``feasible_rotation`` - origin-known team scenario + feasible projection
     onto ``240 + 25*otPeriods`` + exposure-conditional coherent lines.

4. Runs the realized-lineup oracle-exposure simulation as a *separate*
   upper-bound diagnostic (never mixed into the main arms).
5. Writes compact diagnostic artifacts under
   ``implementation/prospective-2027/part-2-task-5/diagnostic-2/`` (version-2
   evidence; the version-1 evidence stays archived directly under
   ``implementation/prospective-2027/part-2-task-5/``) and the feasible
   rotation fixture for Part II.6 under
   ``model/fixtures/prospective-2027/rotation/``.

Fix 5a / version 2 (rotation OT counts)
---------------------------------------
Version 1 double-counted overtime periods: ``_game_ot_periods`` summed both
teams' OT player-seconds and divided by 25 team-minutes per period instead of
50, so drawn OT was ``{0, 2}`` instead of ``{0, 1, 2}``.  Version 2 delegates
all OT inference to the DB-free, unit-tested
``model.challenger_rotation.infer_ot_periods`` (both-team 50-minute rule,
one-complete-team 25-minute rule, explicit verified period evidence, team
minutes fallback) and emits a new fixture identity
(``rotation-fixture-2`` / ``prospective-2027-rotation-fixture-2``) and a new
diagnostic edition (``part-2-task-5-team-rotation-diagnostic-2``).  Replacing
the archived version-1 fixture requires ``--replace-fixture``; version-1
fixture/evidence bytes are never silently reused or overwritten by a default
run.

Evidence labels
---------------
* Development block / ``development`` evidence role; all target dates are
  already-inspected development-window games (2025-12-02, 2025-12-03,
  2025-12-09).  This is a retrospective diagnostic, never confirmation or
  release evidence.
* Official injury-report statuses for the target game are published at
  23:30 UTC the day before (known before the E1 origin) but were ingested into
  the replay archive later (``observed_at`` in Dec 2026).  Under the strict
  durable replay policy they are therefore *not* strict origin-known evidence;
  the main diagnostic consensus uses them as publication-only
  diagnostic availability evidence (``publication_only_archive_ingested_later``)
  to exercise the unchanged Doubtful/Out policy.  A strict-evidence no-status
  sensitivity run (appearance-rate availability only, dropping the archived
  statuses) was **not** run in this bounded pass; it remains an open follow-up
  and is not accepted as a CLI/artifact path.  Both the status-based diagnostic
  and any future strict variant are labelled retrospective diagnostic; neither
  is release evidence.
* No realized lineup / target-game box information enters the main arms; the
  realized-lineup diagnostic is computed separately and reported separately.
  The realized oracle is a point mass at ``round(actual minutes, 6)``; its
  minutes coverage is a strict-equality/rounding artifact, not interval
  calibration, and is footnoted as such (version 1 reported 0.359/0.359 =
  78/217; version 2 computes the counts dynamically).
* Fixture serialization: minutes and residual minutes are written at 6 decimal
  places in ``team-games.json`` / ``draws.jsonl``, so re-summed serialized
  team totals deviate from ``240 + 25*OT`` by at most half a rounding unit
  (0.5e-6) per minute bucket (players + residual).  Version 1 observed
  5.0e-6 over 18 buckets and documented a 1e-5 tolerance; version 2 derives
  ``serializedToleranceMinutes = max(1e-5, bucketCountMax * 0.5e-6 + 1e-9)``
  from the fixture's actual bucket count and records it in
  ``constraints.serializedFixture`` (so a 21-player + residual team-game can
  need 1.1e-5).  In-memory constraints remain pre-rounding at tolerance
  1e-6 (version 1 max abs error 1.42e-13).  Version 1 fixture bytes are not
  re-serialized; version 2 emits a new fixture with new pinned hashes.

Usage (version-2 regeneration requires the replay coverage DB)::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      implementation/prospective-2027/part-2-task-5/build_diagnostic.py \
      --replace-fixture

    # reproducibility check (no writes; compares recomputed artifacts):
    ... build_diagnostic.py --check

    # offline rehearsal on a synthetic replay DB (never the archived real paths):
    ... build_diagnostic.py --db /tmp/synthetic-coverage.sqlite3 \
      --out /tmp/v2-evidence --fixture-root /tmp/v2-fixture
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_rotation as cr  # noqa: E402
from model import model  # noqa: E402
from model import online_role_eval as oe  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402
from model import scoring_line  # noqa: E402

DB_PATH = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-5"
# Version-1 evidence is archived directly under EVIDENCE_DIR and is left
# untouched; version-2 output goes to this versioned subdirectory.
EVIDENCE_DIR_V2 = EVIDENCE_DIR / "diagnostic-2"
FIXTURE_ROOT = cr.FIXTURE_ROOT
EDITION = "part-2-task-5-team-rotation-diagnostic-2"
SEASON = "2025"
LEAGUE = cr.PRIMARY_LEAGUE
DRAW_COUNT = cr.DRAW_COUNT
REGULATION = cr.REGULATION_MINUTES
OT_PER_PERIOD = cr.OT_MINUTES_PER_PERIOD
BOOTSTRAP_SEED = 20261220
BOOTSTRAP_REPLICATES = 2000

# Predeclared bounded diagnostic window: development block (2025-11-22 ..
# 2026-01-15), two ISO weeks, all complete/verified games on the chosen dates.
TARGET_DATES = {
    "2025-12-02": ["0022500318", "0022500319", "0022500320",
                   "0022500321", "0022500322"],
    "2025-12-03": ["0022500324", "0022500325", "0022500326"],
    "2025-12-09": ["0022501201", "0022501202"],
}
FIXTURE_GAMES = ["0022500318", "0022500320"]
SLOT_NAME = "E1"
ORIGIN_TIME = "23:45:00"
LEAGUE_OT_START = "2025-10-21"
LEAGUE_OT_END = "2025-11-30"  # known before the earliest origin (2025-12-01T23:45Z)
PRIOR_TEAM_GAMES = 10
AVAILABILITY_FIT_START = "2025-11-01"
AVAILABILITY_FIT_END = "2025-11-30"
INJURY_EVIDENCE_BASIS = "publication_only_archive_ingested_later"

# Main arms and the separate upper-bound diagnostic.
ARM_INDEPENDENT = "independent_exposure"
ARM_FEASIBLE = "feasible_rotation"
ARM_REALIZED = "realized_lineup_oracle"

SCORING_REVISION = pc.SCORING_REVISION
PRIMARY_WEIGHTS = dict(oe.PRIMARY_WEIGHTS)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamped_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


# ---------------------------------------------------------------------------
# Read-only replay DB access


class ReplayDB:
    """Read-only accessors over the replay coverage database (bounded caches)."""

    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.connection = sqlite3.connect(
            "file:" + str(self.path.resolve()) + "?mode=ro&immutable=1", uri=True)
        self.connection.execute("PRAGMA query_only = ON")
        self._appearances: dict[str, dict[str, dict]] = {}
        self._player_rows: dict[str, list[dict]] = {}
        self._team_players: dict[tuple[str, str], list[str]] = {}

    def close(self) -> None:
        self.connection.close()

    def game_meta(self, game_id: str) -> dict:
        row = self.connection.execute(
            "SELECT game, date, home_team, away_team, verified_final, box_complete, "
            "player_coverage_complete, coverage_status FROM final_game_coverage "
            "WHERE game=?", (game_id,)).fetchone()
        if row is None:
            raise KeyError(f"game not in coverage DB: {game_id}")
        return {"gameId": row[0], "date": row[1], "homeTeam": row[2],
                "awayTeam": row[3], "verifiedFinal": bool(row[4]),
                "boxComplete": bool(row[5]), "playerCoverageComplete": bool(row[6]),
                "coverageStatus": row[7]}

    def appearances(self, game_id: str) -> dict[str, dict]:
        if game_id not in self._appearances:
            rows = {}
            for player, body in self.connection.execute(
                    "SELECT player, body FROM appearances WHERE game=?", (game_id,)):
                rows[str(player)] = json.loads(gzip.decompress(body).decode("utf-8"))
            self._appearances[game_id] = rows
        return self._appearances[game_id]

    def prior_team_games(self, team: str, through_date: str,
                         limit: int = PRIOR_TEAM_GAMES) -> list[dict]:
        rows = self.connection.execute(
            "SELECT game, date, home_team, away_team FROM final_game_coverage "
            "WHERE date <= ? AND verified_final=1 AND (home_team=? OR away_team=?) "
            "ORDER BY date DESC, game DESC LIMIT ?",
            (through_date, team, team, int(limit))).fetchall()
        return [{"gameId": row[0], "date": row[1], "homeTeam": row[2],
                 "awayTeam": row[3]} for row in rows]

    def player_rows(self, player_id: str, through_date: str) -> list[dict]:
        if player_id not in self._player_rows:
            rows = []
            for game, day, body in self.connection.execute(
                    "SELECT game, date, body FROM appearances WHERE player=? AND date <= ? "
                    "ORDER BY date, game", (player_id, through_date)):
                row = json.loads(gzip.decompress(body).decode("utf-8"))
                rows.append(row)
            self._player_rows[player_id] = rows
        return self._player_rows[player_id]

    def player_latest_team(self, player_id: str, through_date: str) -> str | None:
        rows = self.player_rows(player_id, through_date)
        if not rows:
            return None
        return str(rows[-1].get("team")) if rows[-1].get("team") is not None else None

    def player_appearances(self, player_id: str, through_date: str,
                           team: str | None = None) -> list[dict]:
        rows = self.player_rows(player_id, through_date)
        played = [row for row in rows
                  if _is_played(row) and float(row.get("min", 0) or 0) > 0]
        if team is not None:
            played = [row for row in played if str(row.get("team")) == str(team)]
        return played

    def injury_statuses(self, game_id: str, origin: str) -> dict[str, dict]:
        """Latest archived status per player published at or before origin."""
        latest: dict[str, dict] = {}
        for player_id, team, normalized, raw_status, published in self.connection.execute(
                "SELECT player_id, team, normalized_status, raw_status, published_at "
                "FROM injury_report_player_statuses WHERE game_id=? AND published_at <= ? "
                "ORDER BY published_at ASC, player_id", (game_id, origin)):
            latest[str(player_id)] = {
                "playerId": str(player_id), "team": None if team is None else str(team),
                "status": str(normalized or "").strip().casefold(),
                "rawStatus": raw_status, "publishedAt": published,
            }
        return latest

    def games_between(self, start: str, end: str) -> list[dict]:
        rows = self.connection.execute(
            "SELECT game, date, home_team, away_team FROM final_game_coverage "
            "WHERE date BETWEEN ? AND ? AND verified_final=1 ORDER BY date, game",
            (start, end)).fetchall()
        return [{"gameId": row[0], "date": row[1], "homeTeam": row[2],
                 "awayTeam": row[3]} for row in rows]

    def league_ot_histories(self, start: str, end: str) -> list[int]:
        games = [row[0] for row in self.connection.execute(
            "SELECT game FROM final_game_coverage WHERE date BETWEEN ? AND ? "
            "AND verified_final=1 ORDER BY date, game", (start, end))]
        return [_game_ot_periods(self.appearances(game)) for game in games]


def _is_played(row: dict) -> bool:
    status = str(row.get("statusRaw") if row.get("statusRaw") is not None
                 else row.get("status") or "").strip().casefold()
    if status in ("played", "play"):
        return True
    return str(row.get("statusCanonical") or "").strip().casefold() == "played"


def _game_ot_periods(appearances: dict[str, dict]) -> int:
    """OT periods inferred from appearance rows (game-level, shared helper).

    Delegates to ``model.challenger_rotation.infer_ot_periods``.  Contract:
    each OT period is 5 minutes per team = 25 team player-minutes (1500
    player-seconds) per team and **50 team player-minutes (3000 player-seconds)
    across both teams**; both teams' complete quarter OT seconds are therefore
    divided by 50, or one complete team by 25.  Version 1 summed both teams'
    seconds and divided by 25, double-counting periods (drawn OT ``{0, 2}``);
    the ``_team_ot_seconds`` helper that implemented the per-team 25-minute
    rule correctly was dead code and is now folded into the shared helper.
    """
    return int(cr.infer_ot_periods(appearances, played=_is_played))


def _realized_team_minutes(appearances: dict[str, dict], team: str) -> tuple[dict[str, float], int]:
    """Actual participants and their minutes for a team; actual OT periods.

    Participants and their ``min`` are the oracle exposure target for one
    team.  The realized OT count is inferred from that team's own played rows
    via ``infer_ot_periods``: complete quarter evidence uses the 25
    player-minute/period rule (1500 player-seconds, never the both-team
    total), and partial/absent quarter data falls back to
    ``round-half-up((teamMinutes - 240) / 25)``.  Using one team's total keeps
    the realized budget ``240 + 25*OT`` matched to that team's actual total;
    both teams of a verified game infer the same actual OT in complete data.
    """
    participants = {}
    team_rows: dict[str, dict] = {}
    for player_id, row in appearances.items():
        if str(row.get("team")) != str(team) or not _is_played(row):
            continue
        minutes = float(row.get("min", 0) or 0)
        if minutes > 0:
            participants[str(player_id)] = minutes
            team_rows[str(player_id)] = row
    ot_periods = int(cr.infer_ot_periods(team_rows, played=_is_played))
    return participants, ot_periods


def _box_from_appearance(row: dict) -> dict:
    return {key: int(row.get(key, 0) or 0) for key in model.COUNTS if key in row}


def _origin_for(target_date: str) -> tuple[str, str]:
    """Return (origin UTC string, originSlot) for an E1 evening-before origin."""
    day = date.fromisoformat(target_date)
    previous = day - timedelta(days=1)
    origin = f"{previous.isoformat()}T{ORIGIN_TIME}Z"
    return origin, f"{SLOT_NAME}@{origin}"


def _known_bound(target_date: str) -> str:
    """Last game date known at an E1 origin (strict date rule, noon-UTC rule)."""
    return (date.fromisoformat(target_date) - timedelta(days=2)).isoformat()


# ---------------------------------------------------------------------------
# Candidate team-game construction (origin-known inputs only)


def _synthetic_rows(player_id: str, team: str, minutes: float = 30.0,
                    count: int = 14, start: date = date(2026, 12, 1)) -> list[dict]:
    """Deterministic synthetic donor rows for the audit-case fixture."""
    rows = []
    for index in range(count):
        day = start + timedelta(days=index)
        value = float(minutes) + ((index % 3) - 1)
        remaining = float(value)
        cells = []
        for _ in range(4):
            piece = max(0.0, min(remaining, 12.0))
            cells.append({"seconds": round(piece * 60.0, 3),
                          "attempts": [0, 0, 0], "makes": [0, 0, 0]})
            remaining -= piece
        cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
        rows.append({
            "player": player_id, "team": team, "game": f"{player_id}-s{index}",
            "date": day.isoformat(), "status": "played", "min": value,
            "fga": 12 + (index % 4), "fg3a": 4, "fgm": 5 + (index % 2),
            "fg3m": 1 + (index % 2), "fta": 4, "ftm": 3,
            "pts": 2 * (5 + (index % 2) - (1 + (index % 2))) + 3 * (1 + (index % 2)) + 3,
            "ast": 3 + (index % 3), "oreb": 1, "dreb": 4 + (index % 3),
            "stl": 1, "blk": index % 2, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
            "quarter": cells, "disciplineVerified": True,
        })
    return rows


def _synthetic_profile(player_id: str, team: str, minutes: float = 30.0) -> dict:
    rows = _synthetic_rows(player_id, team, minutes)
    profile = model.make_profile(rows, team, date(2026, 12, 20))
    if profile is None:
        raise RuntimeError(f"could not build synthetic profile for {player_id}")
    return profile


def _synthetic_player(player_id: str, target, *, status: str = "available",
                      bounds: tuple[float, float] = (0.0, 48.0),
                      play_probability: float = 1.0, absence: bool = False,
                      n: int = DRAW_COUNT) -> dict:
    if isinstance(target, (int, float)):
        minutes = [float(target)] * n
    else:
        minutes = [float(value) for value in target]
    payload = {
        "playerId": player_id, "status": status, "bounds": list(bounds),
        "targetMinutes": minutes, "playProbability": float(play_probability),
    }
    if absence:
        payload["absence"] = True
    return payload


# ---------------------------------------------------------------------------
# Real team-game construction


def _build_real_team_game(
    db: ReplayDB,
    game_id: str,
    target_date: str,
    team: str,
    opponent: str,
    *,
    origin: str,
    known_bound: str,
    availability_rates: dict | None = None,
) -> dict:
    """Build origin-known spec, targets, independent arm and realized inputs."""
    meta = db.game_meta(game_id)
    prior_games = db.prior_team_games(team, known_bound)
    n_prior = len(prior_games)

    # Prior team-game appearances: appearance counts and OT history.
    prior_apps: dict[str, dict[str, dict]] = {}
    team_ot_history: list[int] = []
    prior_team_minutes: dict[str, float] = {}
    for prior in prior_games:
        apps = db.appearances(prior["gameId"])
        prior_apps[prior["gameId"]] = apps
        # Fix 5a: game-level OT count via the shared helper (50 team-minutes
        # per period across both teams; 0/1/2/... preserved), not the
        # version-1 both-teams-divided-by-25 formula.
        team_ot_history.append(_game_ot_periods(apps))
        prior_team_minutes[prior["gameId"]] = sum(
            float(row.get("min", 0) or 0) for row in apps.values()
            if str(row.get("team")) == str(team) and _is_played(row))

    # Appearance counts for the team's players over the prior games.
    appearance_counts: Counter[str] = Counter()
    for game_apps in prior_apps.values():
        for player_id, row in game_apps.items():
            if str(row.get("team")) == str(team) and _is_played(row) \
                    and float(row.get("min", 0) or 0) > 0:
                appearance_counts[str(player_id)] += 1

    # Origin-known roster: injury-report entries for this game/team plus
    # players who appeared for the team in its last 10 completed games.
    report = db.injury_statuses(game_id, origin)
    report_team = {pid: entry for pid, entry in report.items()
                   if entry["team"] == str(team)}
    recent_team_players = set()
    for player_id in appearance_counts:
        latest_team = db.player_latest_team(player_id, known_bound)
        if latest_team == str(team):
            recent_team_players.add(player_id)
    roster = sorted(set(report_team) | recent_team_players)

    model_players: list[dict] = []
    unmodeled: list[dict] = []
    profiles: dict[str, dict] = {}
    independent: dict[str, dict] = {}
    for player_id in roster:
        in_report = player_id in report_team
        latest_team = db.player_latest_team(player_id, known_bound)
        if not in_report and latest_team != str(team):
            # Traded away / stale prior appearance, not on the origin roster.
            continue
        status = report_team[player_id]["status"] if in_report else "unknown"
        official_zero = cr.is_official_zero(status)
        played_rows = db.player_appearances(player_id, known_bound)
        # Profile rows: played rows dated on/before the strict known bound.
        history = [row for row in played_rows
                   if str(row.get("date", ""))[:10] <= known_bound]
        profile = None
        if history:
            profile = model.make_profile(history, team, date.fromisoformat(target_date))
        case_seed = cr.stable_seed("part2-task5-independent", SEASON, game_id, player_id)
        entry = {
            "playerId": player_id,
            "playerGameKey": cr.player_game_key(SEASON, game_id, player_id),
            "status": "out" if (official_zero and status in ("out", "doubtful")) else status,
            "reportStatus": status,
            "officialZero": bool(official_zero),
            "inReport": bool(in_report),
            "recentTeamAppearances": int(appearance_counts.get(player_id, 0)),
            "priorTeamGames": int(n_prior),
            "playProbability": 1.0,
            "profile": profile,
            "caseSeed": int(case_seed),
            "historyGames": len(history),
            "statusPublishedAt": report_team.get(player_id, {}).get("publishedAt"),
        }
        if official_zero:
            # Official Doubtful/Out policy unchanged: zero in both arms.
            entry["playProbability"] = 0.0
            entry["targetMinutes"] = [0.0] * DRAW_COUNT
            entry["independent"] = {
                "status": "official_status_zero",
                "reason": f"OFFICIAL_{status.upper()}",
                "minutes": [0.0] * DRAW_COUNT,
                "fpts": [0.0] * DRAW_COUNT,
                "basis": "official_status_zero",
            }
            model_players.append(entry)
            continue
        if profile is None:
            unmodeled.append({"playerId": player_id, "reason": "no_playable_profile",
                              "reasonDetail": "no played donor rows before origin"})
            continue
        play_probability = cr.availability_play_probability(
            availability_rates, int(appearance_counts.get(player_id, 0)), n_prior,
            status=status)
        result = oe.simulate_profile(
            profile, player_id=player_id, team=team,
            game={"gameId": game_id, "targetDate": target_date, "week": 0},
            weights=PRIMARY_WEIGHTS, seed=case_seed, n=DRAW_COUNT)
        basis = str(result.get("forecastBasis") or "unknown")
        minutes_draws = np.asarray(result.get("_minutesDraws") or [], dtype=float)
        fpts_draws = np.asarray(result.get("_draws") or [], dtype=float)
        lines = (result.get("_research") or {}).get("lines") or []
        if basis != "assumes_playing" or len(minutes_draws) != DRAW_COUNT \
                or len(fpts_draws) != DRAW_COUNT or not np.all(np.isfinite(minutes_draws)) \
                or not np.all(np.isfinite(fpts_draws)):
            unmodeled.append({"playerId": player_id, "reason": "independent_simulator_unavailable",
                              "basis": basis,
                              "reasonCodes": list(result.get("reasonCodes") or [])})
            continue
        entry["playProbability"] = float(play_probability)
        entry["targetMinutes"] = [float(value) for value in minutes_draws]
        entry["independent"] = {
            "status": "issued",
            "reason": None,
            "minutes": [float(value) for value in minutes_draws],
            "fpts": [float(value) for value in fpts_draws],
            "basis": basis,
            "lines": lines,
        }
        profiles[player_id] = profile
        model_players.append(entry)

    if not model_players:
        raise RuntimeError(f"no modelled players for {game_id} {team}")

    # Residual rotation bucket: minutes taken by players outside the modelled
    # roster in the team's last 10 completed games known before the origin.
    modeled_ids = {player["playerId"] for player in model_players}
    residual_minutes: list[float] = []
    for prior in prior_games:
        apps = prior_apps[prior["gameId"]]
        unmodeled_minutes = sum(
            float(row.get("min", 0) or 0) for player_id, row in apps.items()
            if str(row.get("team")) == str(team) and _is_played(row)
            and player_id not in modeled_ids)
        residual_minutes.append(float(unmodeled_minutes))
    residual_mean = float(np.mean(residual_minutes)) if residual_minutes else 0.0
    residual_sd = float(np.std(residual_minutes, ddof=1)) if len(residual_minutes) > 1 else 0.0
    residual_sd = max(0.0, residual_sd)

    spec_players = []
    for entry in model_players:
        spec_players.append({
            "playerId": entry["playerId"],
            "playerGameKey": entry["playerGameKey"],
            "status": entry["status"],
            "bounds": [0.0, cr.REGULATION_PLAYER_MAX],
            "targetMinutes": entry["targetMinutes"],
            "playProbability": entry["playProbability"],
        })
    team_game_id = cr.team_game_id(SEASON, game_id, team)
    spec = {
        "teamGameId": team_game_id,
        "season": SEASON,
        "gameId": game_id,
        "team": team,
        "opponent": opponent,
        "targetDate": target_date,
        "originSlot": f"{SLOT_NAME}@{origin}",
        "drawCount": DRAW_COUNT,
        "seed": cr.stable_seed("part2-task5-rotation", team_game_id, target_date),
        "players": spec_players,
        "residual": {"id": f"residual|{team_game_id}", "bounds": [0.0, None],
                     "mean": round(residual_mean, 6), "sd": round(residual_sd, 6),
                     "weight": 1.0},
        "regulationMinutes": REGULATION,
        "otMinutesPerPeriod": OT_PER_PERIOD,
    }
    return {
        "teamGameId": team_game_id,
        "team": team,
        "opponent": opponent,
        "gameId": game_id,
        "targetDate": target_date,
        "origin": origin,
        "knownBound": known_bound,
        "apps": db.appearances(game_id),
        "meta": meta,
        "players": model_players,
        "profiles": profiles,
        "spec": spec,
        "residual": {"mean": residual_mean, "sd": residual_sd,
                     "priorGames": len(residual_minutes),
                     "priorUnmodeledMinutes": residual_minutes},
        "teamOtHistory": team_ot_history,
        "priorGames": [prior["gameId"] for prior in prior_games],
        "appearanceCounts": dict(appearance_counts),
        "unmodeled": unmodeled,
        "reportTeam": report_team,
    }


def _fit_availability(db: ReplayDB, start: str = AVAILABILITY_FIT_START,
                      end: str = AVAILABILITY_FIT_END) -> dict:
    """Fit status/appearance availability rates on an earlier chronological fold.

    Earlier fold: verified games dated 2025-11-01..2025-11-30 (strictly before
    every diagnostic origin, 2025-12-01T23:45Z and later).  For each team and
    game, the candidate roster is the union of the box-score participants /
    documented nonappearances and the origin-known report entries; each
    player-game yields (status, appearances in the team's prior 10 completed
    games, team-games, played).  The fitted mapping is frozen before the
    diagnostic window.
    """
    from collections import deque
    games = db.games_between(start, end)
    team_last: dict[str, deque] = defaultdict(lambda: deque(maxlen=PRIOR_TEAM_GAMES))
    observations: list[dict] = []
    for game in games:
        game_id, day = game["gameId"], game["date"]
        prior = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        origin = f"{prior}T{ORIGIN_TIME}Z"
        apps = db.appearances(game_id)
        report = db.injury_statuses(game_id, origin)
        for team in (game["homeTeam"], game["awayTeam"]):
            last = team_last[team]
            roster = {pid for pid, row in apps.items() if str(row.get("team")) == str(team)}
            roster |= {pid for pid, entry in report.items()
                       if entry["team"] == str(team)}
            for player_id in roster:
                row = apps.get(player_id)
                is_play = bool(row is not None and _is_played(row)
                               and float(row.get("min", 0) or 0) > 0)
                appearances = sum(1 for _, played_set in last if player_id in played_set)
                entry = report.get(player_id)
                status = entry["status"] if entry is not None else "unknown"
                observations.append({
                    "gameId": game_id, "team": team, "playerId": player_id,
                    "status": status, "appearances": appearances,
                    "teamGames": len(last), "played": is_play,
                })
        for team in (game["homeTeam"], game["awayTeam"]):
            played_set = {pid for pid, row in apps.items()
                          if str(row.get("team")) == str(team) and _is_played(row)
                          and float(row.get("min", 0) or 0) > 0}
            team_last[team].append((game_id, played_set))
    rates = cr.fit_availability_rates(observations)
    rates["fitWindow"] = {"start": start, "end": end,
                          "games": len(games), "observations": len(observations)}
    return rates


def _league_ot_prior(db: ReplayDB) -> list[int]:
    """League OT history over 2025-10-21..2025-11-30 (verified games only).

    Game-level inference goes through ``_game_ot_periods`` -> shared helper
    (both-team 50-minute rule with complete-team/minutes fallbacks).
    ``estimate_ot_probabilities(max_periods=2)`` folds counts above 2 (for
    example a 3OT game) into the 2-period bucket.
    """
    return db.league_ot_histories(LEAGUE_OT_START, LEAGUE_OT_END)


def _game_ot_probabilities(team_blocks: list[dict], league_ot: list[int]) -> list[float]:
    histories: list[int] = []
    for block in team_blocks:
        histories.extend(block["teamOtHistory"])
    return cr.estimate_ot_probabilities(histories, league_histories=league_ot,
                                        prior_strength=8.0, max_periods=2)


# ---------------------------------------------------------------------------
# Realized-lineup upper-bound diagnostic


def _realized_lineup(
    db: ReplayDB,
    game_id: str,
    target_date: str,
    team: str,
    opponent: str,
    origin: str,
    cases: list[dict],
    profiles: dict[str, dict],
    fallback_profile: dict,
) -> dict:
    """Oracle-exposure realized-lineup simulation (separate diagnostic)."""
    appearances = db.appearances(game_id)
    participants, realized_ot = _realized_team_minutes(appearances, team)
    realized_total = sum(participants.values())
    budget = REGULATION + OT_PER_PERIOD * realized_ot
    base = {
        "teamGameId": cr.team_game_id(SEASON, game_id, team),
        "season": SEASON, "gameId": game_id, "team": team,
        "opponent": opponent, "targetDate": target_date,
        "originSlot": f"{SLOT_NAME}@{origin}", "drawCount": DRAW_COUNT,
    }
    spec = cr.realized_lineup_spec(base, realized_minutes=participants,
                                   realized_ot_periods=realized_ot,
                                   draw_count=DRAW_COUNT)
    realized_profiles: dict[str, dict] = {}
    fallback_players: list[str] = []
    for player_id in participants:
        if player_id in profiles:
            realized_profiles[player_id] = profiles[player_id]
        else:
            history = [row for row in db.player_appearances(player_id, _known_bound(target_date))]
            profile = None
            if history:
                profile = model.make_profile(history, team, date.fromisoformat(target_date))
            if profile is None:
                profile = fallback_profile
                fallback_players.append(player_id)
            realized_profiles[player_id] = profile
    result = cr.simulate_team_rotation(spec, profiles=realized_profiles,
                                       keep_box_lines=False)
    if result["status"] != cr.ISSUED_STATUS:
        raise RuntimeError(f"realized-lineup simulation failed: {result.get('reason')}")
    realized_players = {player["playerId"]: player for player in result["players"]}
    max_exposure_deviation = 0.0
    cap_clipped: list[dict] = []
    for player in result["players"]:
        realized = float(participants[player["playerId"]])
        cap = cr.player_effective_cap(cr.REGULATION_PLAYER_MAX + cr.OT_PERIOD_PLAYER_MINUTES * realized_ot,
                                      realized_ot)
        if realized > cap + 1e-9:
            cap_clipped.append({"playerId": player["playerId"],
                                "realizedMinutes": realized, "cap": cap})
        deviations = np.abs(np.asarray(player["minutes"]) - realized)
        max_exposure_deviation = max(max_exposure_deviation,
                                     float(deviations.max()) if len(deviations) else 0.0)
    # Forecast mapping for the modeled case players.
    forecast: dict[str, dict] = {}
    official_zero_override = []
    for entry in cases:
        player_id = entry["playerId"]
        if player_id in realized_players:
            # Oracle exposure: the realized lineup says the player participated,
            # even in the rare case where the origin-known official status said
            # Out (the upper-bound diagnostic reflects realized participation).
            if entry["officialZero"]:
                official_zero_override.append({
                    "playerId": player_id,
                    "playerGameKey": entry["playerGameKey"],
                    "originStatus": entry["status"],
                    "realizedMinutes": float(participants[player_id]),
                })
            player = realized_players[player_id]
            forecast[entry["playerGameKey"]] = {
                "status": "issued", "reason": None,
                "fpts": player["fpts"], "minutes": player["minutes"],
                "diagnostic": True, "provenanceKind": "retrospective_diagnostic",
            }
        elif entry["officialZero"]:
            forecast[entry["playerGameKey"]] = {
                "status": "official_status_zero", "reason": "OFFICIAL_STATUS_ZERO",
                "fpts": [0.0] * DRAW_COUNT, "minutes": [0.0] * DRAW_COUNT,
                "diagnostic": True, "provenanceKind": "retrospective_diagnostic",
            }
        else:
            forecast[entry["playerGameKey"]] = {
                "status": "abstained", "reason": "REALIZED_NONPARTICIPANT",
                "diagnostic": True, "provenanceKind": "retrospective_diagnostic",
            }
    return {
        "teamGameId": spec["teamGameId"],
        "team": team,
        "participants": participants,
        "realizedOtPeriods": realized_ot,
        "realizedTotalMinutes": realized_total,
        "budget": budget,
        "budgetResidual": realized_total - budget,
        "fallbackProfilePlayers": fallback_players,
        "officialZeroOverridePlayers": official_zero_override,
        "capClippedParticipants": cap_clipped,
        "maxExposureDeviation": max_exposure_deviation,
        "constraints": result["constraints"],
        "forecast": forecast,
        "result": result,
    }


# ---------------------------------------------------------------------------
# Serialized-fixture and artifact-manifest helpers
# ---------------------------------------------------------------------------


def _serialized_fixture_stats(fixture_root: Path) -> dict:
    """Re-sum serialized fixture team totals and document the rounding tolerance.

    ``team-games.json`` / ``draws.jsonl`` store minutes and residual minutes at
    6 decimal places (<= 0.5e-6 error per minute bucket), so re-summed
    serialized team totals deviate from the ``240 + 25*OT`` budget by up to
    ``bucketCountMax * 0.5e-6``.  Version 1 observed 5.0e-6 over 18 buckets
    and documented 1e-5; version 2 derives the tolerance from the actual
    bucket count (up to 22 buckets -> 1.1e-5).  In-memory constraints are
    computed pre-rounding at tolerance 1e-6 (version 1 max abs error
    1.42e-13).
    """
    team_games_path = Path(fixture_root) / "team-games.json"
    if not team_games_path.exists():
        return {"serializedFixtureAvailable": False}
    team_games = json.loads(team_games_path.read_text(encoding="utf-8"))["teamGames"]
    deviations: list[float] = []
    max_buckets = 0
    for game in team_games:
        residual = [float(value) for value in game["residualBucket"]["minutes"]]
        players = [[float(value) for value in player["minutes"]]
                   for player in game["players"]]
        max_buckets = max(max_buckets, len(players) + 1)
        for draw in range(int(game["drawCount"])):
            total = math.fsum([residual[draw]] + [values[draw] for values in players])
            budget = 240.0 + 25.0 * float(game["otPeriods"][draw])
            deviations.append(abs(total - budget))
    draw_count = len(deviations)
    half_rounding = int(sum(1 for value in deviations if value >= 5e-7))
    at_least_1e6 = int(sum(1 for value in deviations if value >= 1e-6))
    # Each minute bucket is rounded to 6 dp (<= 0.5e-6 error per bucket).
    # Version 1 observed 5.0e-6 over 18 buckets and documented 1e-5; version 2
    # derives the bound from the actual bucket count so consumers never rely
    # on a tolerance smaller than the serialization allows.
    rounding_bound = round(max_buckets * 5e-7, 12) if max_buckets else 0.0
    serialized_tolerance = max(1e-5, round(rounding_bound + 1e-9, 12))
    return {
        "serializedFixtureAvailable": True,
        "draws": draw_count,
        "serializedPrecisionDecimals": 6,
        "inMemoryToleranceMinutes": cr.TEAM_TOTAL_TOLERANCE,
        "serializedToleranceMinutes": serialized_tolerance,
        "bucketCountMax": int(max_buckets),
        "roundingBoundMinutes": rounding_bound,
        "maxAbsBudgetDeviation": float(max(deviations)) if deviations else 0.0,
        "drawsAtLeastHalfRoundingUnit": half_rounding,
        "drawsAtLeast1e-6": at_least_1e6,
        "note": (f"Serialized fixture only: each player minute and residual "
                 f"bucket is stored at 6 dp (<= 0.5e-6 error per bucket), so "
                 f"re-summed team totals can deviate from 240+25*OT by up to "
                 f"{max_buckets}*0.5e-6 = {rounding_bound:.6g} "
                 f"({half_rounding}/{draw_count} draws exceed 5e-7; "
                 f"{at_least_1e6}/{draw_count} exceed 1e-6; max observed "
                 f"{(float(max(deviations)) if deviations else 0.0):.6g}; "
                 "counts depend on the OT draw mix and summation order). Use "
                 f"serializedToleranceMinutes={serialized_tolerance:g} for "
                 "serialized fixture sums (version 1 observed 5.0e-6 over 18 "
                 "buckets and documented 1e-5); in-memory constraints and "
                 "embedded per-team-game constraints are pre-rounding at 1e-6."),
    }


def _parse_sha256sums(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        digest, name = line.split(None, 1)
        entries.append((name.strip().lstrip("*"), digest.lower()))
    return entries


def _write_artifact_manifests(out_dir: Path, fixture_root: Path) -> dict:
    """Write fixture/evidence SHA256SUMS plus a structured ``hashes.json``.

    * fixture ``SHA256SUMS``: every file directly in the fixture directory
      except ``SHA256SUMS`` itself (entries relative to the fixture directory;
      standard ``sha256  name`` lines, verified by ``model.fixture_integrity``).
    * evidence ``SHA256SUMS``: every file under the evidence directory except
      ``SHA256SUMS`` itself (including ``hashes.json``), relative to that dir.
    * ``hashes.json``: structured project-relative entries for evidence,
      fixture, code and report files, grouped by role, with fixture hashes and
      an ``artifactDigest`` over the entries.
    """
    out_dir = Path(out_dir).resolve()
    fixture_root = Path(fixture_root).resolve()
    fixture_files = sorted(
        path for path in fixture_root.iterdir()
        if path.is_file() and path.name != "SHA256SUMS")
    fixture_lines = [f"{sha256_file(path)}  {path.name}" for path in fixture_files]
    (fixture_root / "SHA256SUMS").write_text("\n".join(fixture_lines) + "\n",
                                             encoding="utf-8")

    evidence_files = sorted(
        path for path in out_dir.rglob("*")
        if path.is_file() and path.name not in ("SHA256SUMS", "hashes.json")
        and "__pycache__" not in path.parts)
    evidence_lines = [f"{sha256_file(path)}  {path.relative_to(out_dir).as_posix()}"
                      for path in evidence_files]

    code_files = [
        ROOT / "model/challenger_rotation.py",
        ROOT / "tests/test_challenger_rotation.py",
        ROOT / "implementation/prospective-2027/part-2-task-5/build_diagnostic.py",
    ]
    report_files = sorted({
        path for pattern in ("part-2-task-5-team-rotation-*.md",
                             "part-1-fix-5-rotation-*.md")
        for path in (ROOT / "implementation").glob(pattern)})
    entries: dict[str, dict] = {}

    def _hash_key(path: Path) -> str:
        """Project-relative key; absolute only for out-of-tree rehearsal paths."""
        resolved = path.resolve()
        try:
            return resolved.relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return resolved.as_posix()

    def _add(path: Path) -> None:
        if not path.exists():
            return
        relative = _hash_key(path)
        entries[relative] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}

    for path in evidence_files:
        _add(path)
    for path in fixture_files:
        _add(path)
    for path in code_files:
        _add(path)
    for path in report_files:
        _add(path)
    groups = {
        "evidence": [_hash_key(path) for path in evidence_files],
        "fixture": [_hash_key(path) for path in fixture_files],
        "code": [_hash_key(path) for path in code_files if path.exists()],
        "reports": [_hash_key(path) for path in report_files],
    }
    fixture_manifest = json.loads((fixture_root / "manifest.json").read_text(encoding="utf-8"))
    payload = {
        "manifestVersion": "part2-task5-artifact-hashes-1",
        "generatedAtUtc": utc_now(),
        "fixtureId": fixture_manifest.get("fixtureId"),
        "fixtureManifestSha256": sha256_file(fixture_root / "manifest.json"),
        "fixtureDataSha256": fixture_manifest.get("fixtureDataSha256"),
        "hashPolicy": ("SHA-256 of file bytes; entries are project-relative "
                       "(absolute only for out-of-tree rehearsal paths)"),
        "groups": groups,
        "entries": entries,
        "artifactDigest": hashlib.sha256(json.dumps(
            entries, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }
    (out_dir / "hashes.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    evidence_lines.append(f"{sha256_file(out_dir / 'hashes.json')}  hashes.json")
    (out_dir / "SHA256SUMS").write_text("\n".join(sorted(evidence_lines)) + "\n",
                                        encoding="utf-8")
    return {
        "hashesJson": str(out_dir / "hashes.json"),
        "artifactDigest": payload["artifactDigest"],
        "entries": len(entries),
        "evidenceFiles": len(evidence_files) + 1,
        "fixtureFiles": len(fixture_files) + 1,
        "fixtureSha256sums": str(fixture_root / "SHA256SUMS"),
    }


def _verify_artifact_manifests(out_dir: Path, fixture_root: Path) -> dict:
    """Verify fixture/evidence SHA256SUMS and the structured ``hashes.json``."""
    out_dir = Path(out_dir).resolve()
    fixture_root = Path(fixture_root).resolve()
    problems: list[str] = []
    fixture_checksums = fixture_root / "SHA256SUMS"
    if not fixture_checksums.exists():
        problems.append("fixture SHA256SUMS missing")
    else:
        for name, digest in _parse_sha256sums(fixture_checksums):
            target = fixture_root / name
            if not target.exists() or sha256_file(target) != digest:
                problems.append(f"fixture SHA256SUMS mismatch: {name}")
    evidence_checksums = out_dir / "SHA256SUMS"
    if not evidence_checksums.exists():
        problems.append("evidence SHA256SUMS missing")
    else:
        for name, digest in _parse_sha256sums(evidence_checksums):
            target = out_dir / name
            if not target.exists() or sha256_file(target) != digest:
                problems.append(f"evidence SHA256SUMS mismatch: {name}")
    hashes_path = out_dir / "hashes.json"
    entries = 0
    if not hashes_path.exists():
        problems.append("hashes.json missing")
    else:
        payload = json.loads(hashes_path.read_text(encoding="utf-8"))
        for relative, meta in (payload.get("entries") or {}).items():
            entries += 1
            target = ROOT / relative
            if not target.exists() or sha256_file(target) != meta.get("sha256"):
                problems.append(f"hashes.json mismatch: {relative}")
        expected_digest = hashlib.sha256(json.dumps(
            payload.get("entries") or {}, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest()
        if payload.get("artifactDigest") != expected_digest:
            problems.append("hashes.json artifactDigest mismatch")
    return {"ok": not problems, "entries": entries, "problems": problems}


# ---------------------------------------------------------------------------
# Main diagnostic run


def run_diagnostic(*, write: bool = True, out_dir: Path = EVIDENCE_DIR_V2,
                   fixture_root: Path = FIXTURE_ROOT,
                   target_dates: dict[str, list[str]] | None = None,
                   db_path: Path | str | None = None,
                   allow_replace_fixture: bool = False) -> dict:
    started = time.time()
    target_dates = dict(target_dates or TARGET_DATES)
    report_dir = Path(out_dir)
    fixture_root = Path(fixture_root)
    db_file = Path(db_path) if db_path is not None else DB_PATH
    if write and fixture_root.is_dir():
        existing_manifest = fixture_root / "manifest.json"
        if existing_manifest.exists():
            existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
            existing_id = existing.get("fixtureId")
            if existing_id != cr.FIXTURE_ID and not allow_replace_fixture:
                raise RuntimeError(
                    f"existing rotation fixture at {fixture_root} has fixtureId "
                    f"{existing_id!r}; this runner emits {cr.FIXTURE_ID!r}. "
                    "Pass --replace-fixture to replace the archived prior-version "
                    "fixture with the version-2 regeneration.")
    report_dir.mkdir(parents=True, exist_ok=True)

    db = ReplayDB(db_file)
    league_ot = _league_ot_prior(db)
    print(f"[ii5] league OT prior over {len(league_ot)} games "
          f"({LEAGUE_OT_START}..{LEAGUE_OT_END})", flush=True)
    availability_rates = _fit_availability(db)
    print("[ii5] fitted availability rates on earlier fold "
          f"{AVAILABILITY_FIT_START}..{AVAILABILITY_FIT_END}: "
          f"unknown={availability_rates['unknown']} "
          f"questionable={availability_rates['status'].get('questionable')} "
          f"probable={availability_rates['status'].get('probable')}", flush=True)

    blocks: list[dict] = []
    for target_date in sorted(target_dates):
        origin, origin_slot = _origin_for(target_date)
        known_bound = _known_bound(target_date)
        for game_id in target_dates[target_date]:
            meta = db.game_meta(game_id)
            if not (meta["verifiedFinal"] and meta["boxComplete"]
                    and meta["playerCoverageComplete"]):
                raise RuntimeError(f"game {game_id} is not complete/verified: {meta}")
            home, away = meta["homeTeam"], meta["awayTeam"]
            home_block = _build_real_team_game(
                db, game_id, target_date, home, away, origin=origin,
                known_bound=known_bound,
                availability_rates=availability_rates)
            away_block = _build_real_team_game(
                db, game_id, target_date, away, home, origin=origin,
                known_bound=known_bound,
                availability_rates=availability_rates)
            blocks.append({"gameId": game_id, "targetDate": target_date,
                           "origin": origin, "originSlot": origin_slot,
                           "knownBound": known_bound, "home": home_block,
                           "away": away_block})
    print(f"[ii5] built {len(blocks)} games / {2 * len(blocks)} team-games, "
          f"origins {sorted({b['origin'] for b in blocks})}", flush=True)

    # --- run both main arms per game (shared game-level OT draw) -----------
    team_results: dict[str, dict] = {}
    game_ot: dict[str, dict] = {}
    fixture_team_game_ids: list[str] = []
    for block in blocks:
        game_id = block["gameId"]
        target_date = block["targetDate"]
        home, away = block["home"], block["away"]
        ot_probabilities = _game_ot_probabilities([home, away], league_ot)
        profiles = {**home["profiles"], **away["profiles"]}
        keep_lines = game_id in FIXTURE_GAMES
        game_seed = cr.stable_seed("part2-task5-game-ot", game_id, target_date)
        game = cr.simulate_game_rotation(
            home["spec"], away["spec"], profiles=profiles,
            ot_probabilities=ot_probabilities, seed=game_seed,
            draw_count=DRAW_COUNT, keep_box_lines=keep_lines)
        game_ot[game_id] = {
            "otProbabilities": ot_probabilities,
            "otPeriods": game["otPeriods"],
            "otSource": game["otSource"],
            "homeOtHistory": home["teamOtHistory"],
            "awayOtHistory": away["teamOtHistory"],
        }
        for team_block, result in ((home, game["home"]), (away, game["away"])):
            assert result["teamGameId"] == team_block["teamGameId"]
            team_results[team_block["teamGameId"]] = result
            if keep_lines:
                fixture_team_game_ids.append(team_block["teamGameId"])
        print(f"[ii5] game {game_id} {target_date}: OT mean "
              f"{np.mean(game['otPeriods']):.3f}, draws {DRAW_COUNT}, "
              f"keep_lines={keep_lines}", flush=True)

    # --- assemble canonical cases, outcomes and arm mappings --------------
    cases: list[dict] = []
    outcomes: dict[str, dict] = {}
    forecasts: dict[str, dict[str, dict]] = {
        ARM_INDEPENDENT: {}, ARM_FEASIBLE: {}, ARM_REALIZED: {}}
    case_meta: list[dict] = []
    realized_summaries: list[dict] = []
    for block in blocks:
        game_id, target_date = block["gameId"], block["targetDate"]
        origin, origin_slot = block["origin"], block["originSlot"]
        home, away = block["home"], block["away"]
        appearances = db.appearances(game_id)
        fallback_rows: list[dict] = []
        for team_block in (home, away):
            for player in team_block["players"]:
                if player["profile"] is not None:
                    fallback_rows.extend(player["profile"].get("rows") or [])
        fallback_profile = model.make_profile(fallback_rows, home["team"],
                                              date.fromisoformat(target_date))
        for team_block, opponent in ((home, away["team"]), (away, home["team"])):
            team = team_block["team"]
            result = team_results[team_block["teamGameId"]]
            result_players = {player["playerId"]: player for player in result["players"]}
            realized = _realized_lineup(
                db, game_id, target_date, team, opponent, origin,
                team_block["players"], team_block["profiles"], fallback_profile)
            realized_summaries.append({
                "teamGameId": team_block["teamGameId"],
                "team": team,
                "realizedOtPeriods": realized["realizedOtPeriods"],
                "realizedTotalMinutes": realized["realizedTotalMinutes"],
                "budget": realized["budget"],
                "budgetResidual": realized["budgetResidual"],
                "fallbackProfilePlayers": realized["fallbackProfilePlayers"],
                "officialZeroOverridePlayers": realized["officialZeroOverridePlayers"],
                "capClippedParticipants": realized["capClippedParticipants"],
                "maxExposureDeviation": realized["maxExposureDeviation"],
                "constraints": realized["constraints"],
            })
            for entry in team_block["players"]:
                player_id = entry["playerId"]
                player_key = entry["playerGameKey"]
                canonical = pc.build_case(
                    season=SEASON, gameId=game_id, playerId=player_id,
                    league=LEAGUE, scoringRevision=SCORING_REVISION,
                    slotName=SLOT_NAME, scheduledOriginUtc=origin,
                    targetDate=target_date)
                case = {
                    **canonical,
                    "canonicalCase": canonical,
                    "caseKey": canonical["caseKey"],
                    "playerGameKey": player_key,
                    "outcomeId": pc.outcome_id(target_date, game_id, player_id),
                    "season": SEASON,
                    "gameId": game_id,
                    "playerId": player_id,
                    "team": team,
                    "opponent": opponent,
                    "origin": origin,
                    "scheduledOriginUtc": origin,
                    "scheduledTipoffUtc": None,
                    "targetDate": target_date,
                    "leadOffsetDays": 0,
                    "leadHours": None,
                    "caseWeight": 1.0,
                    "seed": entry["caseSeed"],
                    "block": "development",
                    "evidenceRole": "development",
                    "strata": {"role": "modelled_roster", "team": team},
                }
                cases.append(case)
                app = appearances.get(player_id)
                if app is None:
                    outcome = {
                        "outcomeState": pc.OUTCOME_UNVERIFIED,
                        "reason": "no_appearance_record_for_origin_roster_player",
                        "playerGameKey": player_key,
                    }
                elif _is_played(app) and float(app.get("min", 0) or 0) > 0:
                    box = _box_from_appearance(app)
                    actual_fpts = float(model.score(box, PRIMARY_WEIGHTS))
                    outcome = {
                        "outcomeState": pc.OUTCOME_VERIFIED_PLAYED,
                        "actualMinutes": float(app.get("min")),
                        "actualFpts": actual_fpts,
                        "boxScore": {key: int(box.get(key, 0)) for key in model.COUNTS},
                        "playerGameKey": player_key,
                    }
                else:
                    outcome = {
                        "outcomeState": pc.OUTCOME_VERIFIED_DNP,
                        "reason": "DOCUMENTED_NONAPPEARANCE",
                        "appearanceStatus": app.get("status"),
                        "playerGameKey": player_key,
                    }
                outcomes[player_key] = outcome
                # Independent exposure arm (existing simulator, no team budget).
                indep = entry["independent"]
                if indep["status"] == "official_status_zero":
                    forecasts[ARM_INDEPENDENT][case["caseKey"]] = {
                        "status": "official_status_zero",
                        "reason": indep["reason"],
                        "fpts": [0.0] * DRAW_COUNT,
                        "minutes": [0.0] * DRAW_COUNT,
                        "diagnostic": True,
                        "provenanceKind": "retrospective_diagnostic",
                    }
                else:
                    forecasts[ARM_INDEPENDENT][case["caseKey"]] = {
                        "status": "issued",
                        "reason": None,
                        "fpts": indep["fpts"],
                        "minutes": indep["minutes"],
                        "diagnostic": True,
                        "provenanceKind": "retrospective_diagnostic",
                    }
                # Feasible rotation arm.
                if result.get("status") != cr.ISSUED_STATUS:
                    forecasts[ARM_FEASIBLE][case["caseKey"]] = {
                        "status": "abstained",
                        "reason": str(result.get("reason") or "ROTATION_ABSTAINED"),
                        "diagnostic": True,
                        "provenanceKind": "retrospective_diagnostic",
                    }
                elif entry["officialZero"]:
                    forecasts[ARM_FEASIBLE][case["caseKey"]] = {
                        "status": "official_status_zero",
                        "reason": "OFFICIAL_STATUS_ZERO",
                        "fpts": [0.0] * DRAW_COUNT,
                        "minutes": [0.0] * DRAW_COUNT,
                        "diagnostic": True,
                        "provenanceKind": "retrospective_diagnostic",
                    }
                else:
                    player = result_players.get(player_id)
                    if player is None or not player["eligible"]:
                        forecasts[ARM_FEASIBLE][case["caseKey"]] = {
                            "status": "abstained",
                            "reason": "PLAYER_NOT_IN_ROTATION_ROSTER",
                            "diagnostic": True,
                            "provenanceKind": "retrospective_diagnostic",
                        }
                    else:
                        forecasts[ARM_FEASIBLE][case["caseKey"]] = {
                            "status": "issued",
                            "reason": None,
                            "fpts": player["fpts"],
                            "minutes": player["minutes"],
                            "diagnostic": True,
                            "provenanceKind": "retrospective_diagnostic",
                        }
                # Realized-lineup oracle-exposure arm (separate diagnostic).
                forecasts[ARM_REALIZED][case["caseKey"]] = realized["forecast"][player_key]
                case_meta.append({
                    "caseKey": case["caseKey"],
                    "playerGameKey": player_key,
                    "teamGameId": team_block["teamGameId"],
                    "team": team,
                    "gameId": game_id,
                    "targetDate": target_date,
                    "playerId": player_id,
                    "officialZero": bool(entry["officialZero"]),
                    "status": entry["status"],
                    "reportStatus": entry.get("reportStatus", entry["status"]),
                    "inReport": bool(entry["inReport"]),
                    "playProbability": entry["playProbability"],
                    "appearanceCount": entry["recentTeamAppearances"],
                    "priorTeamGames": entry["priorTeamGames"],
                    "historyGames": entry["historyGames"],
                    "outcomeState": outcome["outcomeState"],
                    "teamDrawIds": result.get("teamDrawIds") if result.get("status") == cr.ISSUED_STATUS else None,
                })
    print(f"[ii5] cases {len(cases)}, outcomes {len(outcomes)}, "
          f"modelled player-games {len(cases)}", flush=True)

    # --- shared runner evaluation: main comparison ------------------------
    main_forecasts = {ARM_INDEPENDENT: forecasts[ARM_INDEPENDENT],
                      ARM_FEASIBLE: forecasts[ARM_FEASIBLE]}
    main_scorecard = pe.evaluate_forecasts(
        cases, main_forecasts, outcomes,
        control_arm=ARM_INDEPENDENT, candidate_arms=[ARM_FEASIBLE],
        block_field="block", bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED, include_blocks=True)
    # Separate upper-bound diagnostic: feasible vs realized-lineup oracle.
    realized_forecasts = {ARM_FEASIBLE: forecasts[ARM_FEASIBLE],
                          ARM_REALIZED: forecasts[ARM_REALIZED]}
    realized_scorecard = pe.evaluate_forecasts(
        cases, realized_forecasts, outcomes,
        control_arm=ARM_FEASIBLE, candidate_arms=[ARM_REALIZED],
        block_field="block", bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED, include_blocks=True)

    # --- supplementary nonappearance-inclusive view ------------------------
    # The shared runner scores accuracy on verified_played outcomes only.  To
    # grade individual availability calibration we also report a clearly
    # labelled supplementary view in which verified_dnp outcomes are scored as
    # zero actual minutes/FPTS (unverified outcomes stay excluded).
    outcomes_zero = {}
    for key, outcome in outcomes.items():
        if outcome["outcomeState"] == pc.OUTCOME_VERIFIED_DNP:
            outcomes_zero[key] = {
                "outcomeState": pc.OUTCOME_VERIFIED_PLAYED,
                "actualMinutes": 0.0, "actualFpts": 0.0,
                "playerGameKey": key,
                "supplementaryView": "verified_dnp_scored_as_zero",
            }
        else:
            outcomes_zero[key] = outcome
    nonappearance_scorecard = pe.evaluate_forecasts(
        cases, main_forecasts, outcomes_zero,
        control_arm=ARM_INDEPENDENT, candidate_arms=[ARM_FEASIBLE],
        block_field="block", bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED, include_blocks=True)

    # Subgroup diagnostics: individual calibration by status/availability group
    # and minutes transfers on verified_played and nonappearance-inclusive views.
    def _group_metrics(indices: list[int], actual_minutes: np.ndarray,
                       actual_fpts: np.ndarray) -> dict:
        if not indices:
            return {"cases": 0}
        ind_m = np.stack([np.asarray(forecasts[ARM_INDEPENDENT][cases[i]["caseKey"]]["minutes"],
                                     dtype=float) for i in indices])
        fea_m = np.stack([np.asarray(forecasts[ARM_FEASIBLE][cases[i]["caseKey"]]["minutes"],
                                     dtype=float) for i in indices])
        ind_f = np.stack([np.asarray(forecasts[ARM_INDEPENDENT][cases[i]["caseKey"]]["fpts"],
                                     dtype=float) for i in indices])
        fea_f = np.stack([np.asarray(forecasts[ARM_FEASIBLE][cases[i]["caseKey"]]["fpts"],
                                     dtype=float) for i in indices])

        def _m(arr, farr, y_m, y_f):
            med = np.median(arr, axis=1)
            q25 = np.quantile(arr, 0.25, axis=1)
            q75 = np.quantile(arr, 0.75, axis=1)
            q10 = np.quantile(arr, 0.10, axis=1)
            q90 = np.quantile(arr, 0.90, axis=1)
            crps = float(np.mean(pe.fpts_flat_metrics(farr, y_f)["fptsCrps"]))
            fmed = np.median(farr, axis=1)
            fq25 = np.quantile(farr, 0.25, axis=1)
            fq75 = np.quantile(farr, 0.75, axis=1)
            fq10 = np.quantile(farr, 0.10, axis=1)
            fq90 = np.quantile(farr, 0.90, axis=1)
            return {
                "minutesMedianMae": float(np.mean(np.abs(med - y_m))),
                "minutesCoverage50": float(np.mean((q25 <= y_m) & (y_m <= q75))),
                "minutesCoverage80": float(np.mean((q10 <= y_m) & (y_m <= q90))),
                "fptsCrps": crps,
                "fptsMedianMae": float(np.mean(np.abs(fmed - y_f))),
                "fptsCoverage50": float(np.mean((fq25 <= y_f) & (y_f <= fq75))),
                "fptsCoverage80": float(np.mean((fq10 <= y_f) & (y_f <= fq90))),
            }

        transfer = fea_m - ind_m
        return {
            "cases": len(indices),
            "actualMinutesMean": float(actual_minutes.mean()),
            "actualFptsMean": float(actual_fpts.mean()),
            "independent": _m(ind_m, ind_f, actual_minutes, actual_fpts),
            "feasible": _m(fea_m, fea_f, actual_minutes, actual_fpts),
            "meanSignedTransfer": float(transfer.mean()),
            "meanAbsTransfer": float(np.abs(transfer).mean()),
        }

    played_indices = [i for i, outcome in enumerate(
        [outcomes[case["playerGameKey"]] for case in cases])
        if outcome["outcomeState"] == pc.OUTCOME_VERIFIED_PLAYED]
    verified_zero_indices = [i for i, outcome in enumerate(
        [outcomes[case["playerGameKey"]] for case in cases])
        if outcome["outcomeState"] in (pc.OUTCOME_VERIFIED_PLAYED, pc.OUTCOME_VERIFIED_DNP)]

    def _outcome_arrays(indices: list[int], *, dnp_as_zero: bool) -> tuple[np.ndarray, np.ndarray]:
        y_m = np.zeros(len(indices))
        y_f = np.zeros(len(indices))
        for pos, i in enumerate(indices):
            outcome = outcomes[cases[i]["playerGameKey"]]
            if outcome["outcomeState"] == pc.OUTCOME_VERIFIED_PLAYED:
                y_m[pos] = float(outcome["actualMinutes"])
                y_f[pos] = float(outcome["actualFpts"])
            elif dnp_as_zero and outcome["outcomeState"] == pc.OUTCOME_VERIFIED_DNP:
                y_m[pos] = 0.0
                y_f[pos] = 0.0
        return y_m, y_f

    y_m_played, y_f_played = _outcome_arrays(played_indices, dnp_as_zero=False)
    y_m_all, y_f_all = _outcome_arrays(verified_zero_indices, dnp_as_zero=True)

    def _subgroup(indices: list[int], pos_map: dict[int, int], *, dnp_as_zero: bool) -> dict:
        selected = [i for i in indices]
        if not selected:
            return {"cases": 0}
        positions = [pos_map[i] for i in selected]
        y_m, y_f = _outcome_arrays(selected, dnp_as_zero=dnp_as_zero)
        result = _group_metrics(selected, y_m, y_f)
        result["outcomeStates"] = dict(Counter(
            outcomes[cases[i]["playerGameKey"]]["outcomeState"] for i in selected))
        return result

    pos_played = {i: pos for pos, i in enumerate(played_indices)}
    pos_all = {i: pos for pos, i in enumerate(verified_zero_indices)}
    subgroup_defs = {
        "all_verified_played": (played_indices, True),
        "official_zero_players": ([i for i in verified_zero_indices
                                   if case_meta[i]["officialZero"]], True),
        "reported_not_out": ([i for i in verified_zero_indices
                              if case_meta[i]["inReport"]
                              and not case_meta[i]["officialZero"]], True),
        "unreported": ([i for i in verified_zero_indices
                        if not case_meta[i]["inReport"]
                        and not case_meta[i]["officialZero"]], True),
        "play_probability_ge_0.9": ([i for i in verified_zero_indices
                                     if case_meta[i]["playProbability"] >= 0.9
                                     and not case_meta[i]["officialZero"]], True),
        "play_probability_0.8_0.9": ([i for i in verified_zero_indices
                                      if 0.8 < case_meta[i]["playProbability"] < 0.9
                                      and not case_meta[i]["officialZero"]], True),
        "play_probability_le_0.8": ([i for i in verified_zero_indices
                                     if 0.0 < case_meta[i]["playProbability"] <= 0.8
                                     and not case_meta[i]["officialZero"]], True),
        "verified_dnp_only": ([i for i in verified_zero_indices
                               if outcomes[cases[i]["playerGameKey"]]["outcomeState"]
                               == pc.OUTCOME_VERIFIED_DNP], True),
    }
    subgroup_diagnostics = {}
    for name, (indices, dnp_as_zero) in subgroup_defs.items():
        pos_map = pos_played if name == "all_verified_played" else pos_all
        subgroup_diagnostics[name] = _subgroup(indices, pos_map,
                                               dnp_as_zero=dnp_as_zero)

    # --- aggregate team/transfer/constraint diagnostics -------------------
    team_game_rows: list[dict] = []
    status_counts: Counter[str] = Counter()
    appearance_zero = 0
    appearance_total = 0
    for team_game_id, result in team_results.items():
        if result.get("status") != cr.ISSUED_STATUS:
            team_game_rows.append({"teamGameId": team_game_id,
                                   "status": result.get("status"),
                                   "reason": result.get("reason")})
            continue
        flow = cr.team_game_flow(result)
        flow["seed"] = result["seed"]
        flow["otSource"] = result["otSource"]
        flow["budgetMean"] = result["budgetMean"]
        flow["residualMean"] = result["residual"]["transfers"]["meanFeasible"]
        flow["residualTargetMean"] = result["residual"]["transfers"]["meanTarget"]
        flow["independentModeledTeamMean"] = flow["independentModeledMean"]
        flow["feasibleModeledTeamMean"] = flow["feasibleModeledMean"]
        flow["independentPlusResidualTeamMean"] = (
            flow["independentModeledMean"] + flow["residualTargetMean"])
        flow["residualShareMean"] = float(np.mean(
            np.asarray(result["residual"]["minutes"]) / np.asarray(result["budgetByDraw"])))
        flow["officialZeroPlayers"] = result["audit"]["officialZeroPlayers"]
        flow["meanAbsTransferActive"] = result["transfers"]["meanAbsTransferActive"]
        flow["meanSignedTransfer"] = result["transfers"]["meanSignedTransfer"]
        flow["constraints"] = result["constraints"]
        flow["otPeriodsMean"] = float(np.mean(result["otPeriods"]))
        team_game_rows.append(flow)
        appearance_total += len(result["players"])
        appearance_zero += sum(1 for player in result["players"]
                               if not player["eligible"] or np.mean(player["active"]) < 1.0)
        for player in result["players"]:
            status_counts["official_zero" if player["officialZero"] else
                          ("play_probability_lt_1" if player["playProbability"] < 1.0
                           else "always_active")] += 1

    def _mean_of(key: str) -> float | None:
        values = [row[key] for row in team_game_rows
                  if row.get("status") == cr.ISSUED_STATUS and row.get(key) is not None]
        return float(np.mean(values)) if values else None

    transfer_summary = {
        "playerGames": len(cases),
        "teamGames": len(team_game_rows),
        "drawsPerTeamGame": DRAW_COUNT,
        "meanAbsTransferPlayerGame": _mean_of("meanAbsTransfer"),
        "meanSignedTransferPlayerGame": _mean_of("meanSignedTransfer"),
        "meanAbsTransferActivePlayerGame": _mean_of("meanAbsTransferActive"),
        "meanResidualTeamMinutes": _mean_of("residualMean"),
        "meanResidualShareOfBudget": _mean_of("residualShareMean"),
        "meanIndependentModeledTeamMinutes": _mean_of("independentModeledTeamMean"),
        "meanFeasibleModeledTeamMinutes": _mean_of("feasibleModeledTeamMean"),
        "meanIndependentPlusResidualTeamMinutes": _mean_of("independentPlusResidualTeamMean"),
        "meanBudgetTeamMinutes": _mean_of("budgetMean"),
        "meanOtPeriods": float(np.mean([row["otPeriodsMean"] for row in team_game_rows
                                        if row.get("otPeriodsMean") is not None])),
    }
    constraint_summary = {
        "draws": DRAW_COUNT * len(team_game_rows),
        "teamTotalEqualsBudgetWithinToleranceRate": float(np.mean(
            [row["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"]
             for row in team_game_rows if row.get("constraints")])),
        "boundsRespectedRate": float(np.mean(
            [row["constraints"]["boundsRespectedRate"]
             for row in team_game_rows if row.get("constraints")])),
        "residualBoundsRespectedRate": float(np.mean(
            [row["constraints"]["residualBoundsRespectedRate"]
             for row in team_game_rows if row.get("constraints")])),
        "nonnegativeRate": float(np.mean(
            [row["constraints"]["nonnegativeRate"]
             for row in team_game_rows if row.get("constraints")])),
        "officialZeroPlayersExactlyZero": bool(all(
            row["constraints"]["officialZeroPlayersExactlyZero"]
            for row in team_game_rows if row.get("constraints"))),
        "tolerance": cr.TEAM_TOTAL_TOLERANCE,
        "teamTotalMaxAbsError": float(max(
            row["constraints"]["teamTotalMaxAbsError"]
            for row in team_game_rows if row.get("constraints"))),
    }

    # --- box-line coherence audit -----------------------------------------
    # Fixture games keep every rotated box line; verify exact rescoring and
    # stat identities there.  For the remaining games the generator itself
    # validated every regenerated line (validate=True) and rescored it with
    # model.score; independent arm lines come from model.forecast's export.
    line_audit = {
        "feasibleRotation": {"linesChecked": 0, "scoreMismatches": 0,
                             "identityMismatches": 0, "canonicalErrors": 0},
        "independentExposure": {"linesChecked": 0, "scoreMismatches": 0,
                                "identityMismatches": 0, "canonicalErrors": 0},
    }
    for team_game_id in fixture_team_game_ids:
        result = team_results[team_game_id]
        for player in result["players"]:
            lines = player.get("boxLines") or []
            fpts = player["fpts"]
            for index, line in enumerate(lines):
                line_audit["feasibleRotation"]["linesChecked"] += 1
                if abs(float(fpts[index]) - float(model.score(line, PRIMARY_WEIGHTS))) > 1e-12:
                    line_audit["feasibleRotation"]["scoreMismatches"] += 1
                if line["pts"] != 2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"] + line["ftm"]:
                    line_audit["feasibleRotation"]["identityMismatches"] += 1
                try:
                    scoring_line.validate_scoring_line(
                        {key: line[key] for key in model.COUNTS},
                        require_complete=True, context="fixture line")
                except scoring_line.ScoringLineError:
                    line_audit["feasibleRotation"]["canonicalErrors"] += 1
    for block in blocks:
        for team_block in (block["home"], block["away"]):
            for entry in team_block["players"]:
                indep = entry["independent"]
                if indep["status"] != "issued":
                    continue
                for line, score, minutes in zip(indep["lines"], indep["fpts"], indep["minutes"]):
                    line_audit["independentExposure"]["linesChecked"] += 1
                    if abs(float(score) - float(model.score(line, PRIMARY_WEIGHTS))) > 1e-12:
                        line_audit["independentExposure"]["scoreMismatches"] += 1
                    if line["pts"] != 2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"] + line["ftm"]:
                        line_audit["independentExposure"]["identityMismatches"] += 1
                    try:
                        scoring_line.validate_scoring_line(
                            {key: line[key] for key in model.COUNTS},
                            require_complete=True, context="independent line")
                    except scoring_line.ScoringLineError:
                        line_audit["independentExposure"]["canonicalErrors"] += 1
                    if abs(float(line.get("min", minutes)) - float(minutes)) > 1e-9:
                        line_audit["independentExposure"]["canonicalErrors"] += 1
    # Sample coherent lines for the report.
    fixture_game = next((b for b in blocks if b["gameId"] in FIXTURE_GAMES), None)
    sample_lines = []
    if fixture_game is not None:
        result = team_results[fixture_game["home"]["teamGameId"]]
        for player in result["players"][:2]:
            if player.get("boxLines"):
                sample_lines.append({
                    "teamDrawId": result["teamDrawIds"][0],
                    "playerId": player["playerId"],
                    "boxLine": player["boxLines"][0],
                    "fpts": player["fpts"][0],
                })

    # --- synthetic audit results + fixture --------------------------------
    synthetic_results, audit_cases, audit_probes, synthetic_metadata = (
        _build_audit_fixture_parts())
    fixture_results = [team_results[team_game_id] for team_game_id in fixture_team_game_ids]
    fixture_results.extend(synthetic_results)
    real_team_game_ids = list(fixture_team_game_ids)
    synthetic_team_game_ids = [result["teamGameId"] for result in synthetic_results]
    # Line-audit accounting (F7): fixture real lines, regenerated lines, synthetic lines.
    non_official_zero_cases = sum(1 for meta in case_meta if not meta["officialZero"])
    official_zero_cases = sum(1 for meta in case_meta if meta["officialZero"])
    real_fixture_player_games = sum(len(team_results[g]["players"])
                                    for g in fixture_team_game_ids)
    real_fixture_official_zero = sum(
        1 for g in fixture_team_game_ids for player in team_results[g]["players"]
        if player["officialZero"])
    synthetic_player_games = sum(len(result["players"]) for result in synthetic_results)
    synthetic_official_zero = sum(
        1 for result in synthetic_results for player in result["players"]
        if player["officialZero"])
    line_audit_breakdown = {
        "regeneratedValidatedPlayerGames": non_official_zero_cases,
        "regeneratedValidatedLines": non_official_zero_cases * DRAW_COUNT,
        "officialZeroBlankPlayerGames": official_zero_cases,
        "officialZeroBlankLines": official_zero_cases * DRAW_COUNT,
        "realFixturePlayerGames": real_fixture_player_games,
        "realFixtureLinesChecked": real_fixture_player_games * DRAW_COUNT,
        "realFixtureOfficialZeroBlankLines": real_fixture_official_zero * DRAW_COUNT,
        "independentIssuedPlayerGames": non_official_zero_cases,
        "independentLinesChecked": non_official_zero_cases * DRAW_COUNT,
        "syntheticFixturePlayerGames": synthetic_player_games,
        "syntheticFixtureLines": synthetic_player_games * DRAW_COUNT,
        "syntheticFixtureValidatedAtGeneration": (
            synthetic_player_games - synthetic_official_zero) * DRAW_COUNT,
        "syntheticFixtureOfficialZeroBlankLines": (
            synthetic_official_zero * DRAW_COUNT),
        "allFixturePlayerGames": real_fixture_player_games + synthetic_player_games,
        "allFixtureLines": (
            real_fixture_player_games + synthetic_player_games) * DRAW_COUNT,
    }
    fixture_expected_hash = None
    fixture_manifest_payload: dict | None = None
    if write:
        for result in fixture_results:
            if result.get("status") != cr.ISSUED_STATUS:
                raise RuntimeError("fixture team-game result is not issued")
            missing = [player["playerId"] for player in result["players"]
                       if player.get("boxLines") is None]
            if missing:
                raise RuntimeError(f"fixture result missing box lines: {missing}")
        fixture_info = cr.write_rotation_fixture(
            fixture_root, fixture_results,
            audit_cases=audit_cases, audit_probes=audit_probes,
            metadata={
                "diagnosticEdition": EDITION,
                "evidenceRole": "development",
                "otInferenceVersion": cr.OT_INFERENCE_VERSION,
                "otInferencePolicy": cr.OT_INFERENCE_POLICY,
                "realTeamGameIds": real_team_game_ids,
                "syntheticAuditTeamGameIds": synthetic_team_game_ids,
                "realGames": [
                    {"gameId": block["gameId"], "targetDate": block["targetDate"],
                     "origin": block["origin"],
                     "homeTeam": block["home"]["team"],
                     "awayTeam": block["away"]["team"],
                     "fixtureTeamGameIds": [
                         block["home"]["teamGameId"], block["away"]["teamGameId"]]}
                    for block in blocks if block["gameId"] in FIXTURE_GAMES],
                "auditCaseSemantics": {
                    "competing_open_minutes": "two players draw one 30-minute open slot (weights 0.6/0.4); winner 47, loser 17, shared adjustment +5",
                    "confirmed_teammate_absence": "official Out teammate and a declared-absence teammate are official zeros; remaining players + residual absorb the open minutes to reach 240",
                    "bench_missing_residual": "5 modelled players at 40 minutes plus a 40-minute residual bucket for unmodelled bench players (not in the feed)",
                    "no_ot": "OT probability [1,0,0]; budget 240 on every draw",
                    "shared_ot": "both teams of one game share the same game-level OT draws (0/1/2 periods) and gameDrawId at each draw index",
                },
                "fixtureDeterministic": True,
            })
        fixture_manifest_payload = fixture_info["manifest"]
        fixture_manifest_sha = fixture_info["expected"]["manifestSha256"]
        fixture_data_sha = fixture_info["expected"]["fixtureDataSha256"]
        fixture_expected_hash = fixture_manifest_sha
    else:
        fixture_manifest_sha = None
        fixture_data_sha = None

    # --- oracle-coverage artifact and serialized-fixture tolerance ---------
    played_actual_minutes = [
        float(outcome["actualMinutes"]) for outcome in outcomes.values()
        if outcome["outcomeState"] == pc.OUTCOME_VERIFIED_PLAYED]
    oracle_actuals_at_most_6dp = sum(
        1 for value in played_actual_minutes if abs(value - round(value, 6)) <= 1e-12)
    oracle_rate = (round(oracle_actuals_at_most_6dp / len(played_actual_minutes), 6)
                   if played_actual_minutes else None)
    oracle_coverage_artifact = {
        "cases": len(played_actual_minutes),
        "actualMinutesAtMost6dp": int(oracle_actuals_at_most_6dp),
        "rate": oracle_rate,
        "note": ("realized_lineup_oracle is a point mass at round(actual minutes, 6); "
                 "its reported minutes coverage equals the share of actual minutes "
                 f"representable at 6 dp ({int(oracle_actuals_at_most_6dp)}/"
                 f"{len(played_actual_minutes)}) and is a strict-equality/rounding "
                 "artifact, not interval calibration."),
    }
    serialized_fixture = _serialized_fixture_stats(fixture_root)

    # --- assemble artifacts -------------------------------------------------
    target_dates_list = sorted(target_dates)
    diagnostics = {
        "edition": EDITION,
        "generatedAtUtc": utc_now(),
        "labels": {
            "retrospectiveDiagnostic": True,
            "diagnosticOnly": True,
            "activationAllowed": False,
            "evidenceRole": "development",
            "note": ("Bounded retrospective diagnostic on already-inspected "
                     "development-window games; never confirmation or release evidence."),
        },
        "window": {
            "targetDates": target_dates_list,
            "games": [block["gameId"] for block in blocks],
            "teamGames": [row["teamGameId"] for row in team_game_rows],
            "isoWeeks": sorted({pe.iso_week(day) for day in target_dates_list}),
            "block": "development",
            "evidenceRole": "development",
        },
        "availabilityModel": {
            "version": availability_rates["version"],
            "fitWindow": availability_rates["fitWindow"],
            "rates": {key: availability_rates[key] for key in
                      ("unknown", "status", "available", "counts", "rawObservations")},
            "note": ("Empirical play probability by origin-known report status and "
                     "prior-appearance bucket, fitted on 2025-11-01..2025-11-30 "
                     "(earlier chronological fold); Doubtful/Out stay official zeros."),
        },
        "originPolicy": {
            "slotName": SLOT_NAME,
            "originLocalTime": f"targetDate-1T{ORIGIN_TIME}Z (~1-4.5h before tipoff)",
            "knownDateBound": "targetDate-2 (strict noon-UTC date rule; games dated "
                              "strictly before the origin UTC date are known)",
            "injuryEvidenceBasis": INJURY_EVIDENCE_BASIS,
            "strictNoStatusSensitivity": "not run in the main bounded pass; official "
                                         "statuses are publication-only diagnostic "
                                         "availability evidence here",
        },
        "counts": {
            "games": len(blocks),
            "teamGames": len(team_game_rows),
            "playerGames": len(cases),
            "drawsPerTeamGame": DRAW_COUNT,
            "alignedTeamDraws": DRAW_COUNT * len(team_game_rows),
            "outcomeStates": dict(Counter(outcome["outcomeState"] for outcome in outcomes.values())),
            "officialZeroPlayerGames": sum(1 for meta in case_meta if meta["officialZero"]),
            "playProbabilityInOpenIntervalPlayerGames": sum(
                1 for meta in case_meta if 0.0 < meta["playProbability"] < 1.0),
            "officialZeroPlayProbabilityZeroPlayerGames": sum(
                1 for meta in case_meta if meta["playProbability"] == 0.0),
            "appearanceRateLt1PlayerGames": sum(
                1 for meta in case_meta if 0.0 < meta["playProbability"] < 1.0),
            "inReportPlayerGames": sum(1 for meta in case_meta if meta["inReport"]),
            "unmodeledRosterEntries": sum(len(block[side]["unmodeled"])
                                          for block in blocks for side in ("home", "away")),
            "modelledInjuryStatusCounts": dict(Counter(
                meta["reportStatus"] for meta in case_meta)),
            "reportListedInjuryStatusCounts": dict(Counter(
                entry["status"] for block in blocks for side in ("home", "away")
                for entry in block[side]["reportTeam"].values())),
            "injuryStatusCounts": dict(Counter(
                entry["status"] for block in blocks for side in ("home", "away")
                for entry in block[side]["reportTeam"].values())),
        },
        "arms": {
            ARM_INDEPENDENT: "online_role_eval.simulate_profile per player; independent exposures, no team budget",
            ARM_FEASIBLE: "origin-known team scenario + feasible projection onto 240+25*OT + exposure-conditional coherent lines",
            ARM_REALIZED: "separate upper-bound diagnostic only: actual participants, actual minutes, actual OT periods (oracle exposure), coherent lines",
        },
        "seeds": {
            "drawCount": DRAW_COUNT,
            "bootstrapSeed": BOOTSTRAP_SEED,
            "bootstrapReplicates": BOOTSTRAP_REPLICATES,
            "gameOtSeedPolicy": "stable_seed('part2-task5-game-ot', gameId, targetDate); shared by both teams",
            "teamScenarioSeedPolicy": "stable_seed('part2-task5-rotation', teamGameId, targetDate)",
            "independentCaseSeedPolicy": "stable_seed('part2-task5-independent', season, gameId, playerId)",
            "regenerationSeedPolicy": "derived from team seed + stable_seed('regenerate', teamGameId) + player tag + draw index",
        },
        "otInference": {
            "version": cr.OT_INFERENCE_VERSION,
            "policy": cr.OT_INFERENCE_POLICY,
            "teamMinutesPerPeriod": cr.OT_MINUTES_PER_PERIOD,
            "gameMinutesPerPeriod": cr.OT_GAME_MINUTES_PER_PERIOD,
            "teamSecondsPerPeriod": cr.OT_MINUTES_PER_PERIOD * 60.0,
            "gameSecondsPerPeriod": cr.OT_GAME_MINUTES_PER_PERIOD * 60.0,
            "fixNote": ("Fix 5a / version 2: both teams' OT player-seconds are "
                        "divided by 50 team-minutes per period (or one complete "
                        "team's by 25); version 1 divided both teams' seconds by "
                        "25, so drawn OT was {0, 2} instead of {0, 1, 2}."),
            "historyScope": {
                "leaguePrior": f"verified games {LEAGUE_OT_START}..{LEAGUE_OT_END}",
                "teamPrior": f"last {PRIOR_TEAM_GAMES} verified team games known "
                             "before the origin",
                "support": "0..2 periods; longer games folded into 2 by "
                           "estimate_ot_probabilities(max_periods=2)",
            },
        },
        "constraints": {**constraint_summary, "serializedFixture": serialized_fixture},
        "transfers": transfer_summary,
        "nonappearanceInclusiveView": {
            "note": ("Supplementary calibration view: verified_dnp scored as zero "
                     "actual minutes/FPTS; unverified excluded. Primary shared-runner "
                     "metrics remain the verified_played view above."),
            "authoritativeCases": nonappearance_scorecard["metadata"]["authoritativeCases"],
            "arms": {arm: nonappearance_scorecard["arms"][arm]["standalone"]
                     for arm in nonappearance_scorecard["metadata"]["arms"]},
            "contrasts": nonappearance_scorecard["contrasts"],
        },
        "subgroups": subgroup_diagnostics,
        "teamGames": team_game_rows,
        "gameOt": {
            game_id: {"otProbabilities": payload["otProbabilities"],
                      "otPeriodsMean": float(np.mean(payload["otPeriods"])),
                      "otPeriodsCounts": dict(Counter(payload["otPeriods"])),
                      "otSource": payload["otSource"],
                      "homeOtHistory": list(payload["homeOtHistory"]),
                      "awayOtHistory": list(payload["awayOtHistory"]),
                      "otInferenceVersion": cr.OT_INFERENCE_VERSION}
            for game_id, payload in game_ot.items()
        },
        "predictions": {
            "npz": "predictions.npz",
            "dtype": "float64",
            "drawCount": DRAW_COUNT,
            "note": ("Aligned 320-draw fpts/minutes are saved as float64 (the "
                     "pre-correction run saved float32, which could not reproduce "
                     "strict-threshold Brier exactly). The float64 npz reproduces "
                     "the scorecard's exact Brier (and CRPS/MAE/coverage to "
                     "floating-point tolerance); the scorecard JSON files remain "
                     "the authoritative record."),
        },
        "lineAudit": {
            **line_audit,
            "breakdown": line_audit_breakdown,
            "sampleCoherentLines": sample_lines,
            "note": ("feasibleRotation.linesChecked = real fixture player-games "
                     "(including official-zero blank lines) x DRAW_COUNT; the "
                     "non-official-zero modelled player-games x DRAW_COUNT "
                     "regenerated lines were validated and exact-rescored inside "
                     "regenerate_lines(validate=True); official-zero player-games "
                     "carry blank zero lines; independentExposure.linesChecked = "
                     "issued independent player-games x DRAW_COUNT lines audited "
                     "from the simulator's research export; synthetic fixture "
                     "player-games were generated with validate=True. See "
                     "breakdown for exact version-2 counts."),
        },
        "realizedLineupUpperBound": {
            "role": "separate upper-bound diagnostic; never mixed into main arms",
            "teamGames": realized_summaries,
            "maxExposureDeviation": float(max(
                (item["maxExposureDeviation"] for item in realized_summaries), default=0.0)),
            "maxBudgetResidual": float(max(
                (abs(item["budgetResidual"]) for item in realized_summaries), default=0.0)),
            "fallbackProfilePlayerGames": sum(len(item["fallbackProfilePlayers"])
                                              for item in realized_summaries),
            "capClippedParticipants": [
                {"teamGameId": item["teamGameId"], **clipped}
                for item in realized_summaries
                for clipped in item.get("capClippedParticipants", [])],
            "officialZeroOverridePlayers": [
                {"teamGameId": item["teamGameId"], **override}
                for item in realized_summaries
                for override in item.get("officialZeroOverridePlayers", [])],
            "oracleCoverageArtifact": oracle_coverage_artifact,
            "note": ("Actual participants, actual minutes and actual OT periods define "
                     "the exposure; the projection reproduces the realized team total, "
                     "so remaining error is count/shot randomness plus profile rates. "
                     "The realized oracle is a point mass at round(actual, 6); its "
                     "minutes coverage reflects strict equality and is a rounding "
                     "artifact, not interval calibration; see oracleCoverageArtifact."),
        },
        "fixture": {
            "root": str(fixture_root),
            "fixtureId": (fixture_manifest_payload or {}).get("fixtureId", cr.FIXTURE_ID),
            "fixtureVersion": (fixture_manifest_payload or {}).get(
                "fixtureVersion", cr.FIXTURE_VERSION),
            "otInferenceVersion": cr.OT_INFERENCE_VERSION,
            "manifestSha256": fixture_manifest_sha,
            "fixtureDataSha256": fixture_data_sha,
            "teamGames": len(fixture_results),
            "realTeamGames": len(real_team_game_ids),
            "syntheticAuditTeamGames": len(synthetic_team_game_ids),
            "playerGames": sum(len(result["players"]) for result in fixture_results),
            "auditCases": audit_cases,
            "serialized": serialized_fixture,
        },
        "sources": {
            "db": str(db_file),
            "dbSha256": sha256_file(db_file),
            "code": {
                "model/challenger_rotation.py": sha256_file(
                    ROOT / "model/challenger_rotation.py"),
                "tests/test_challenger_rotation.py": sha256_file(
                    ROOT / "tests/test_challenger_rotation.py"),
                "build_diagnostic.py": sha256_file(Path(__file__)),
            },
            "scoringRevision": SCORING_REVISION,
            "primaryWeights": PRIMARY_WEIGHTS,
            "rotationVersion": cr.ROTATION_VERSION,
            "fixtureVersion": cr.FIXTURE_VERSION,
            "otInferenceVersion": cr.OT_INFERENCE_VERSION,
            "modelVersion": model.VERSION,
            "onlineEvalVersion": oe.EVAL_VERSION,
        },
    }
    if write:
        pe.write_scorecard(main_scorecard, directory=report_dir / "scorecard")
        pe.write_scorecard(realized_scorecard,
                           directory=report_dir / "scorecard-realized-upper-bound")
        pe.write_scorecard(nonappearance_scorecard,
                           directory=report_dir / "scorecard-nonappearance-inclusive")
        write_json(report_dir / "diagnostic-summary.json", diagnostics)
        write_jsonl(report_dir / "cases.jsonl", cases)
        write_jsonl(report_dir / "outcomes.jsonl", [outcomes[key] for key in
                                                    [case["playerGameKey"] for case in cases]])
        # Aligned team draw IDs for every team-game (shared across players of
        # the team; gameDrawIds pair both teams at the same draw index).
        draw_id_payload = {
            "drawCount": DRAW_COUNT,
            "teamDrawIdPolicy": "teamGameId|d{drawIndex:03d}",
            "gameDrawIdPolicy": "season|gameId|d{drawIndex:03d}",
            "teamGames": {
                row["teamGameId"]: {
                    "gameId": row["teamGameId"].split("|")[1],
                    "team": row["teamGameId"].split("|")[2],
                    "teamDrawIds": [f"{row['teamGameId']}|d{draw:03d}"
                                    for draw in range(DRAW_COUNT)],
                    "gameDrawIds": [f"{SEASON}|{row['teamGameId'].split('|')[1]}|d{draw:03d}"
                                    for draw in range(DRAW_COUNT)],
                }
                for row in team_game_rows
            },
        }
        write_json(report_dir / "team-draw-ids.json", draw_id_payload)
        # Saved aligned draws as float64: exact reproduction of the scorecard's
        # strict-threshold Brier and draw-based metrics (scorecard JSON remains
        # authoritative).  Pre-correction runs saved float32, which could not
        # reproduce exact-threshold Brier (see predictions block / report F4).
        case_keys = [case["caseKey"] for case in cases]
        team_game_ids = [meta["teamGameId"] for meta in case_meta]
        player_ids = [meta["playerId"] for meta in case_meta]
        case_seeds = np.asarray([case["seed"] for case in cases], dtype=np.int64)
        npz_payload = {
            "caseKeys": np.asarray(case_keys, dtype="U"),
            "playerGameKeys": np.asarray([case["playerGameKey"] for case in cases], dtype="U"),
            "teamGameIds": np.asarray(team_game_ids, dtype="U"),
            "playerIds": np.asarray(player_ids, dtype="U"),
            "seed": case_seeds,
            "drawIds": np.arange(DRAW_COUNT, dtype=np.int16),
        }
        for arm in (ARM_INDEPENDENT, ARM_FEASIBLE, ARM_REALIZED):
            fpts = np.full((len(cases), DRAW_COUNT), np.nan, dtype=np.float64)
            minutes = np.full((len(cases), DRAW_COUNT), np.nan, dtype=np.float64)
            status = np.empty(len(cases), dtype="U32")
            for index, case in enumerate(cases):
                mapping = forecasts[arm].get(case["caseKey"]) or {}
                status[index] = str(mapping.get("status") or "missing")
                if mapping.get("status") in ("issued", "official_status_zero"):
                    fpts[index] = np.asarray(mapping["fpts"], dtype=np.float64)
                    minutes[index] = np.asarray(mapping["minutes"], dtype=np.float64)
            prefix = {"independent_exposure": "independent",
                      "feasible_rotation": "feasible",
                      "realized_lineup_oracle": "realized"}[arm]
            npz_payload[f"{prefix}_fpts"] = fpts
            npz_payload[f"{prefix}_minutes"] = minutes
            npz_payload[f"{prefix}_status"] = status
        np.savez_compressed(report_dir / "predictions.npz", **npz_payload)
        write_json(report_dir / "case-meta.json", case_meta)
        write_json(report_dir / "run-metadata.json", diagnostics)
        write_json(report_dir / "scorecard-summary.json", {
            "main": {
                "controlArm": main_scorecard["metadata"]["controlArm"],
                "candidateArms": main_scorecard["metadata"]["candidateArms"],
                "caseCount": main_scorecard["metadata"]["caseCount"],
                "authoritativeCases": main_scorecard["metadata"]["authoritativeCases"],
                "isoWeeks": main_scorecard["metadata"]["isoWeeks"],
                "arms": {arm: main_scorecard["arms"][arm]["standalone"]
                         for arm in main_scorecard["metadata"]["arms"]},
                "contrasts": main_scorecard["contrasts"],
                "coverage": main_scorecard["coverage"],
            },
            "realizedLineupUpperBound": {
                "controlArm": realized_scorecard["metadata"]["controlArm"],
                "candidateArms": realized_scorecard["metadata"]["candidateArms"],
                "caseCount": realized_scorecard["metadata"]["caseCount"],
                "authoritativeCases": realized_scorecard["metadata"]["authoritativeCases"],
                "arms": {arm: realized_scorecard["arms"][arm]["standalone"]
                         for arm in realized_scorecard["metadata"]["arms"]},
                "contrasts": realized_scorecard["contrasts"],
                "coverage": realized_scorecard["coverage"],
            },
            "nonappearanceInclusive": {
                "note": ("Supplementary view: verified_dnp outcomes scored as "
                         "zero actual minutes/FPTS so individual availability "
                         "calibration is visible; unverified outcomes remain "
                         "excluded. Not the shared-runner primary comparison."),
                "controlArm": nonappearance_scorecard["metadata"]["controlArm"],
                "candidateArms": nonappearance_scorecard["metadata"]["candidateArms"],
                "caseCount": nonappearance_scorecard["metadata"]["caseCount"],
                "authoritativeCases": nonappearance_scorecard["metadata"]["authoritativeCases"],
                "arms": {arm: nonappearance_scorecard["arms"][arm]["standalone"]
                         for arm in nonappearance_scorecard["metadata"]["arms"]},
                "contrasts": nonappearance_scorecard["contrasts"],
            },
            "subgroups": subgroup_diagnostics,
        })
        manifest_info = _write_artifact_manifests(report_dir, fixture_root)
        print(f"[ii5] manifests: {manifest_info['entries']} entries, "
              f"artifactDigest {manifest_info['artifactDigest'][:16]}...", flush=True)
    elapsed = time.time() - started
    print(f"[ii5] done in {elapsed:.1f}s; player-games {len(cases)}, "
          f"team-games {len(team_game_rows)}, fixture {len(fixture_results)} team-games",
          flush=True)
    return {
        "diagnostics": diagnostics,
        "mainScorecard": main_scorecard,
        "realizedScorecard": realized_scorecard,
        "fixtureInfo": (fixture_info if write else None),
        "elapsedSeconds": elapsed,
    }


# ---------------------------------------------------------------------------
# Synthetic audit cases for the Part II.6 fixture


def _build_audit_fixture_parts() -> tuple[list[dict], dict, dict, dict]:
    """Build deterministic synthetic audit team-games and infeasibility probes."""
    results: list[dict] = []
    audit_cases: dict[str, list[str]] = {}
    probes: dict[str, dict] = {}
    metadata: dict = {}

    # 1) Two players competing for the same 30 open minutes.
    comp_team = "9900000001"
    comp_players = [
        _synthetic_player("core1", 35.0), _synthetic_player("core2", 35.0),
        _synthetic_player("core3", 30.0), _synthetic_player("core4", 30.0),
        _synthetic_player("compA", 12.0),
        _synthetic_player("compB", 12.0),
        _synthetic_player("wingC", 8.0),
    ]
    comp_spec = {
        "teamGameId": cr.team_game_id("2027", "0022700001", comp_team),
        "season": "2027", "gameId": "0022700001", "team": comp_team,
        "opponent": "9900000002", "targetDate": "2027-01-15",
        "originSlot": "E1@2027-01-14T23:45:00Z", "drawCount": DRAW_COUNT,
        "seed": 20270115, "otProbabilities": [1.0, 0.0, 0.0],
        "players": comp_players,
        "residual": {"mean": 8.0, "sd": 0.0, "bounds": [0.0, None]},
        "competitionGroups": [{
            "id": "open-wing-slot", "players": ["compA", "compB"],
            "weights": [0.6, 0.4], "openMinutes": 30.0}],
    }
    comp_profiles = {pid: _synthetic_profile(pid, comp_team) for pid in
                     ["core1", "core2", "core3", "core4", "compA", "compB", "wingC"]}
    comp_result = cr.simulate_team_rotation(comp_spec, profiles=comp_profiles,
                                            keep_box_lines=True)
    results.append(comp_result)
    audit_cases["competing_open_minutes"] = [comp_result["teamGameId"]]

    # 2) Confirmed teammate absence: official Out and declared absence.
    absence_team_a = "9900000003"
    absence_players_a = [
        _synthetic_player("A", 32.0), _synthetic_player("B", 32.0),
        _synthetic_player("C", 24.0), _synthetic_player("D", 18.0),
        _synthetic_player("E", 12.0), _synthetic_player("F", 8.0),
        _synthetic_player("G", 6.0),
        _synthetic_player("T_out", 32.0, status="Out"),
    ]
    absence_spec_a = {
        "teamGameId": cr.team_game_id("2027", "0022700002", absence_team_a),
        "season": "2027", "gameId": "0022700002", "team": absence_team_a,
        "opponent": "9900000004", "targetDate": "2027-01-16",
        "originSlot": "E1@2027-01-15T23:45:00Z", "drawCount": DRAW_COUNT,
        "seed": 20270116, "otProbabilities": [1.0, 0.0, 0.0],
        "players": absence_players_a,
        "residual": {"mean": 20.0, "sd": 0.0, "bounds": [0.0, None]},
    }
    absence_profiles_a = {pid: _synthetic_profile(pid, absence_team_a) for pid in
                          ["A", "B", "C", "D", "E", "F", "G", "T_out"]}
    res_a = cr.simulate_team_rotation(absence_spec_a, profiles=absence_profiles_a,
                                      keep_box_lines=True)
    results.append(res_a)

    absence_team_b = "9900000005"
    absence_players_b = [
        _synthetic_player("A", 32.0), _synthetic_player("B", 32.0),
        _synthetic_player("C", 24.0), _synthetic_player("D", 18.0),
        _synthetic_player("E", 12.0), _synthetic_player("F", 8.0),
        _synthetic_player("G", 6.0),
        _synthetic_player("T_abs", 32.0, status="available", absence=True),
    ]
    absence_spec_b = {
        "teamGameId": cr.team_game_id("2027", "0022700003", absence_team_b),
        "season": "2027", "gameId": "0022700003", "team": absence_team_b,
        "opponent": "9900000006", "targetDate": "2027-01-17",
        "originSlot": "E1@2027-01-16T23:45:00Z", "drawCount": DRAW_COUNT,
        "seed": 20270117, "otProbabilities": [1.0, 0.0, 0.0],
        "players": absence_players_b,
        "residual": {"mean": 20.0, "sd": 0.0, "bounds": [0.0, None]},
    }
    absence_profiles_b = {pid: _synthetic_profile(pid, absence_team_b) for pid in
                          ["A", "B", "C", "D", "E", "F", "G", "T_abs"]}
    res_b = cr.simulate_team_rotation(absence_spec_b, profiles=absence_profiles_b,
                                      keep_box_lines=True)
    results.append(res_b)
    audit_cases["confirmed_teammate_absence"] = [res_a["teamGameId"], res_b["teamGameId"]]

    # 3) Bench player missing from the feed: residual rotation bucket.
    bench_team = "9900000007"
    bench_players = [_synthetic_player(f"p{index}", 40.0) for index in range(5)]
    bench_spec = {
        "teamGameId": cr.team_game_id("2027", "0022700004", bench_team),
        "season": "2027", "gameId": "0022700004", "team": bench_team,
        "opponent": "9900000008", "targetDate": "2027-01-18",
        "originSlot": "E1@2027-01-17T23:45:00Z", "drawCount": DRAW_COUNT,
        "seed": 20270118, "otProbabilities": [1.0, 0.0, 0.0],
        "players": bench_players,
        "residual": {"mean": 40.0, "sd": 0.0, "bounds": [0.0, 60.0]},
    }
    bench_profiles = {player["playerId"]: _synthetic_profile(player["playerId"], bench_team)
                      for player in bench_players}
    bench_result = cr.simulate_team_rotation(bench_spec, profiles=bench_profiles,
                                             keep_box_lines=True)
    results.append(bench_result)
    audit_cases["bench_missing_residual"] = [bench_result["teamGameId"]]

    # 4) No overtime: budget 240 on every draw.
    no_ot_team = "9900000009"
    no_ot_players = [_synthetic_player(f"p{index}", 40.0) for index in range(6)]
    no_ot_spec = {
        "teamGameId": cr.team_game_id("2027", "0022700005", no_ot_team),
        "season": "2027", "gameId": "0022700005", "team": no_ot_team,
        "opponent": "9900000010", "targetDate": "2027-01-19",
        "originSlot": "E1@2027-01-18T23:45:00Z", "drawCount": DRAW_COUNT,
        "seed": 20270119, "otProbabilities": [1.0, 0.0, 0.0],
        "players": no_ot_players,
        "residual": {"mean": 0.0, "sd": 0.0, "bounds": [0.0, None]},
    }
    no_ot_profiles = {player["playerId"]: _synthetic_profile(player["playerId"], no_ot_team)
                      for player in no_ot_players}
    no_ot_result = cr.simulate_team_rotation(no_ot_spec, profiles=no_ot_profiles,
                                             keep_box_lines=True)
    results.append(no_ot_result)
    audit_cases["no_ot"] = [no_ot_result["teamGameId"]]

    # 5) Shared overtime: both teams of one game share the game-level OT draw.
    home_team, away_team = "9900000011", "9900000012"
    shared_players_home = [_synthetic_player(f"h{index}", 40.0) for index in range(6)]
    shared_players_away = [_synthetic_player(f"a{index}", 40.0) for index in range(6)]
    shared_home_spec = {
        "teamGameId": cr.team_game_id("2027", "0022700006", home_team),
        "season": "2027", "gameId": "0022700006", "team": home_team,
        "opponent": away_team, "targetDate": "2027-01-20",
        "originSlot": "E1@2027-01-19T23:45:00Z", "drawCount": DRAW_COUNT,
        "seed": 20270120, "players": shared_players_home,
        "residual": {"mean": 0.0, "sd": 0.0, "bounds": [0.0, None]},
    }
    shared_away_spec = {
        "teamGameId": cr.team_game_id("2027", "0022700006", away_team),
        "season": "2027", "gameId": "0022700006", "team": away_team,
        "opponent": home_team, "targetDate": "2027-01-20",
        "originSlot": "E1@2027-01-19T23:45:00Z", "drawCount": DRAW_COUNT,
        "seed": 20270121, "players": shared_players_away,
        "residual": {"mean": 0.0, "sd": 0.0, "bounds": [0.0, None]},
    }
    shared_profiles = {player["playerId"]: _synthetic_profile(player["playerId"], home_team)
                       for player in shared_players_home}
    shared_profiles.update({player["playerId"]: _synthetic_profile(player["playerId"], away_team)
                            for player in shared_players_away})
    shared_game = cr.simulate_game_rotation(
        shared_home_spec, shared_away_spec, profiles=shared_profiles,
        ot_probabilities=[0.5, 0.4, 0.1], seed=20270120,
        draw_count=DRAW_COUNT, keep_box_lines=True)
    results.append(shared_game["home"])
    results.append(shared_game["away"])
    audit_cases["shared_ot"] = [shared_game["home"]["teamGameId"],
                                shared_game["away"]["teamGameId"]]

    # 6) Structured infeasibility probes (not issued team-games; recorded with
    # their spec so tests/consumers can reproduce the structured failure).
    def _probe(name: str, spec: dict, expected_reason: str) -> None:
        abstained = cr.simulate_team_rotation(spec, on_infeasible="abstain")
        try:
            cr.simulate_team_rotation(spec)
            raised = None
        except cr.RotationError as error:
            raised = error.as_reason()
        probes[name] = {
            "expectedReason": expected_reason,
            "spec": spec,
            "observed": {"abstained": {key: abstained.get(key) for key in
                                       ("status", "reason", "teamGameId")},
                         "raised": raised},
        }

    caps_players = [
        {"playerId": "A", "status": "available", "bounds": [0.0, 30.0],
         "targetMinutes": [20.0] * 8, "playProbability": 1.0},
        {"playerId": "B", "status": "available", "bounds": [0.0, 30.0],
         "targetMinutes": [20.0] * 8, "playProbability": 1.0},
    ]
    _probe("infeasible_caps", {
        "teamGameId": "2027|0022700091|9900000091", "season": "2027",
        "gameId": "0022700091", "team": "9900000091", "opponent": "9900000092",
        "targetDate": "2027-02-01", "originSlot": "E1@2027-01-31T23:45:00Z",
        "drawCount": 8, "seed": 91, "otProbabilities": [1.0, 0.0, 0.0],
        "players": caps_players,
        "residual": {"mean": 0.0, "sd": 0.0, "bounds": [0.0, 10.0]},
    }, cr.REASON_CAPS_BELOW_BUDGET)
    floor_players = [
        {"playerId": f"p{index}", "status": "available", "bounds": [40.0, 48.0],
         "targetMinutes": [30.0] * 8, "playProbability": 1.0}
        for index in range(7)
    ]
    _probe("floors_above_budget", {
        "teamGameId": "2027|0022700092|9900000093", "season": "2027",
        "gameId": "0022700092", "team": "9900000093", "opponent": "9900000094",
        "targetDate": "2027-02-02", "originSlot": "E1@2027-02-01T23:45:00Z",
        "drawCount": 8, "seed": 92, "otProbabilities": [1.0, 0.0, 0.0],
        "players": floor_players,
        "residual": {"mean": 0.0, "sd": 0.0, "bounds": [0.0, None]},
    }, cr.REASON_FLOORS_ABOVE_BUDGET)
    _probe("negative_bounds", {
        "teamGameId": "2027|0022700093|9900000095", "season": "2027",
        "gameId": "0022700093", "team": "9900000095", "opponent": "9900000096",
        "targetDate": "2027-02-03", "originSlot": "E1@2027-02-02T23:45:00Z",
        "drawCount": 8, "seed": 93, "otProbabilities": [1.0, 0.0, 0.0],
        "players": [
            {"playerId": "A", "status": "available", "bounds": [-2.0, 30.0],
             "targetMinutes": [20.0] * 8, "playProbability": 1.0},
            {"playerId": "B", "status": "available", "bounds": [0.0, 48.0],
             "targetMinutes": [20.0] * 8, "playProbability": 1.0},
        ],
        "residual": {"mean": 0.0, "sd": 0.0, "bounds": [0.0, None]},
    }, cr.REASON_NEGATIVE_BOUNDS)
    _probe("missing_team", {
        "teamGameId": "2027|0022700094|", "season": "2027",
        "gameId": "0022700094", "team": "", "opponent": "9900000098",
        "targetDate": "2027-02-04", "originSlot": "E1@2027-02-03T23:45:00Z",
        "drawCount": 8, "seed": 94, "otProbabilities": [1.0, 0.0, 0.0],
        "players": [
            {"playerId": "A", "status": "available", "bounds": [0.0, 48.0],
             "targetMinutes": [20.0] * 8, "playProbability": 1.0},
            {"playerId": "B", "status": "available", "bounds": [0.0, 48.0],
             "targetMinutes": [20.0] * 8, "playProbability": 1.0},
        ],
        "residual": {"mean": 0.0, "sd": 0.0, "bounds": [0.0, None]},
    }, cr.REASON_MISSING_TEAM)
    metadata = {"auditCases": audit_cases, "probes": probes}
    return results, audit_cases, probes, metadata


# ---------------------------------------------------------------------------
# CLI


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="recompute without writing; compare key artifacts")
    parser.add_argument("--manifests-only", action="store_true",
                        help="rewrite only hashes.json / SHA256SUMS from files on disk")
    parser.add_argument("--db", default=str(DB_PATH),
                        help="read-only replay coverage SQLite DB "
                             "(default: %(default)s)")
    parser.add_argument("--out", default=str(EVIDENCE_DIR_V2),
                        help="versioned evidence output dir "
                             "(default: %(default)s)")
    parser.add_argument("--fixture-root", default=str(FIXTURE_ROOT),
                        help="rotation fixture directory "
                             "(default: %(default)s; version 2 replaces the "
                             "archived version 1 in place after --replace-fixture)")
    parser.add_argument("--replace-fixture", action="store_true",
                        help="allow replacing an existing fixture with a "
                             "different fixtureId (required to replace the "
                             "archived rotation-fixture-1 with rotation-fixture-2)")
    args = parser.parse_args(argv)
    if args.manifests_only:
        info = _write_artifact_manifests(Path(args.out), Path(args.fixture_root))
        print(json.dumps(info, indent=2))
        return 0
    if args.check:
        return _check_reproducibility(Path(args.out), Path(args.fixture_root),
                                      db_path=Path(args.db))
    result = run_diagnostic(write=True, out_dir=Path(args.out),
                            fixture_root=Path(args.fixture_root),
                            db_path=Path(args.db),
                            allow_replace_fixture=args.replace_fixture)
    diagnostics = result["diagnostics"]
    print(json.dumps({
        "edition": diagnostics["edition"],
        "counts": diagnostics["counts"],
        "constraints": diagnostics["constraints"],
        "transfers": diagnostics["transfers"],
        "fixture": diagnostics["fixture"],
        "elapsedSeconds": round(result["elapsedSeconds"], 2),
    }, indent=2, default=str))
    return 0


def _check_reproducibility(out_dir: Path, fixture_root: Path,
                           db_path: Path | None = None) -> int:
    """Recompute the diagnostic and compare saved artifacts byte-for-byte.

    Only valid for evidence written by the current (version-2) runner; the
    archived version-1 evidence was produced by the pre-Fix-5a code and is
    pinned by its own archived manifests, not re-checked here.
    """
    imported = run_diagnostic(write=False, out_dir=out_dir,
                              fixture_root=fixture_root, db_path=db_path)
    saved = json.loads((out_dir / "diagnostic-summary.json").read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(imported["diagnostics"], default=str))
    # A --check run does not rewrite the fixture, so carry the recorded
    # fixture hashes into the fresh section; they are verified separately
    # against the on-disk manifest below.
    for key in ("manifestSha256", "fixtureDataSha256"):
        fresh["fixture"][key] = saved.get("fixture", {}).get(key)
    mismatches = []
    for key in ("counts", "constraints", "transfers", "subgroups", "teamGames",
                "gameOt", "lineAudit", "realizedLineupUpperBound", "fixture",
                "seeds", "otInference"):
        if json.dumps(saved.get(key), sort_keys=True) != json.dumps(fresh.get(key), sort_keys=True):
            mismatches.append(key)
    if saved.get("edition") != EDITION:
        mismatches.append("edition")
    if saved.get("fixture", {}).get("fixtureId") not in (
            None, cr.FIXTURE_ID) or saved.get("fixture", {}).get(
                "fixtureVersion") not in (None, cr.FIXTURE_VERSION):
        mismatches.append("fixtureVersion")
    if saved.get("otInference", {}).get("version") not in (
            None, cr.OT_INFERENCE_VERSION):
        mismatches.append("otInferenceVersion")
    fixture_manifest = json.loads((fixture_root / "manifest.json").read_text(encoding="utf-8"))
    fixture_expected = json.loads((fixture_root / "expected.json").read_text(encoding="utf-8"))
    if fixture_manifest.get("fixtureId") != cr.FIXTURE_ID:
        mismatches.append("fixtureManifestId")
    if fixture_manifest.get("fixtureVersion") != cr.FIXTURE_VERSION:
        mismatches.append("fixtureManifestVersion")
    if fixture_manifest.get("otInference", {}).get("version") != cr.OT_INFERENCE_VERSION:
        mismatches.append("fixtureManifestOtInferenceVersion")
    expected_hash = fixture_expected.get("manifestSha256")
    saved_hash = saved.get("fixture", {}).get("manifestSha256")
    manifests = _verify_artifact_manifests(out_dir, fixture_root)
    if not manifests["ok"]:
        mismatches.append("artifactManifests")
    print(json.dumps({
        "reproducible": not mismatches,
        "mismatchedSections": mismatches,
        "edition": saved.get("edition"),
        "fixtureId": fixture_manifest.get("fixtureId"),
        "fixtureVersion": fixture_manifest.get("fixtureVersion"),
        "otInferenceVersion": saved.get("otInference", {}).get("version"),
        "savedFixtureManifestSha256": saved_hash,
        "currentFixtureManifestSha256": expected_hash,
        "freshFixtureManifestSha256": cr._sha256_file(fixture_root / "manifest.json"),
        "countsMatch": json.dumps(saved.get("counts"), sort_keys=True) ==
                       json.dumps(fresh.get("counts"), sort_keys=True),
        "fixtureManifestRecorded": saved.get("fixture", {}).get("fixtureId"),
        "artifactManifests": manifests,
    }, indent=2))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
