#!/usr/bin/env python3
"""Fetch the local raw inputs used to rebuild the project database.

The project's live database and normal refresh inputs are gitignored local
state (`/data/`, `*.sqlite3`).  All fetched data is stored inside the session
workspace under ``<project>/data/`` (``model.sources.DATA_ROOT``); nothing is
written to the parent Documents directory.  This script rebuilds what the
``--offline`` refresh path needs from reachable public sources:

* **Sleeper** (`https://api.sleeper.app/v1`): league settings, rosters, users,
  user identity and the NBA player directory.  Written in the shape expected
  by ``model.sources.saved_inputs`` under
  ``data/sleeper/<league>/`` (`league-<season>.json`, `rosters.json`).
* **basketball-data.billmill.org** (`ARCHIVE` in ``model.sources``): the
  public NBA Parquet archive.  Season partitions are written as
  ``data/archive/fantasy-{table}-{season}.parquet`` (the
  ``--archive-dir`` contract of ``model refresh``).  The archive updates
  daily and currently carries finals through the previous ET day.
* **NBA official schedule** (``cdn.nba.com``): returns HTTP 403 from this
  environment.  The script therefore synthesizes the
  ``scheduleLeagueV2_1.json`` payload shape expected by
  ``model.schedule.parse_nba_schedule`` from the archive ``schedule`` table
  and writes it to ``data/schedule.json``, which the refresh
  fallback reads.  Games are regular-season ``002...`` rows with UTC tipoff,
  ET game date, status (final=3, scheduled=1) and Monday-anchored week
  numbers.  Team tricodes come from ``model.advanced_stats.TEAM_ABBR_TO_ID``.

Usage::

    cd /home/aether/Documents/fantasy-basketball-projections
    PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python \\
        implementation/scripts/fetch_local_data.py

Then rebuild the database with the offline refresh (see
``plan/implementation-agent.md``)::

    PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m model \\
        --db data/player-projections.sqlite3 refresh \\
        --league 1411448359499075584 --username aetherxt --offline \\
        --archive-dir data/archive

The script writes only under the project's gitignored `data/` directory
(default data root ``<project>/data``) and prints a JSON summary of fetched
files, byte counts and SHA-256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SLEEPER = "https://api.sleeper.app/v1"
ARCHIVE = "https://basketball-data.billmill.org/nba/stats"
TABLES = (
    "player_game_logs",
    "player_game_status",
    "game_rotations",
    "game_events",
    "injury_report",
    "team_game_logs",
)
DEFAULT_LEAGUE = "1411448359499075584"
DEFAULT_USERNAME = "aetherxt"
DEFAULT_WORKSPACE = str(ROOT)

# Static team metadata (team id is the canonical NBA id used by the archive
# and by model.advanced_stats.TEAM_ABBR_TO_ID).
TEAM_INFO = {
    "ATL": ("1610612737", "Atlanta", "Hawks"),
    "BKN": ("1610612751", "Brooklyn", "Nets"),
    "BOS": ("1610612738", "Boston", "Celtics"),
    "CHA": ("1610612766", "Charlotte", "Hornets"),
    "CHI": ("1610612741", "Chicago", "Bulls"),
    "CLE": ("1610612739", "Cleveland", "Cavaliers"),
    "DAL": ("1610612742", "Dallas", "Mavericks"),
    "DEN": ("1610612743", "Denver", "Nuggets"),
    "DET": ("1610612765", "Detroit", "Pistons"),
    "GSW": ("1610612744", "Golden State", "Warriors"),
    "HOU": ("1610612745", "Houston", "Rockets"),
    "IND": ("1610612754", "Indiana", "Pacers"),
    "LAC": ("1610612746", "Los Angeles", "Clippers"),
    "LAL": ("1610612747", "Los Angeles", "Lakers"),
    "MEM": ("1610612763", "Memphis", "Grizzlies"),
    "MIA": ("1610612748", "Miami", "Heat"),
    "MIL": ("1610612749", "Milwaukee", "Bucks"),
    "MIN": ("1610612750", "Minnesota", "Timberwolves"),
    "NOP": ("1610612740", "New Orleans", "Pelicans"),
    "NYK": ("1610612752", "New York", "Knicks"),
    "OKC": ("1610612760", "Oklahoma City", "Thunder"),
    "ORL": ("1610612753", "Orlando", "Magic"),
    "PHI": ("1610612755", "Philadelphia", "76ers"),
    "PHX": ("1610612756", "Phoenix", "Suns"),
    "POR": ("1610612757", "Portland", "Trail Blazers"),
    "SAC": ("1610612758", "Sacramento", "Kings"),
    "SAS": ("1610612759", "San Antonio", "Spurs"),
    "TOR": ("1610612761", "Toronto", "Raptors"),
    "UTA": ("1610612762", "Utah", "Jazz"),
    "WAS": ("1610612764", "Washington", "Wizards"),
}
TEAM_ID_TO_ABBR = {team_id: abbr for abbr, (team_id, _, _) in TEAM_INFO.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_json(url: str, *, timeout: int = 90):
    request = urllib.request.Request(
        url, headers={"User-Agent": "fantasy-projections-data-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def download(url: str, target: Path, *, force: bool = False,
             timeout: int = 180) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        return {"path": str(target), "bytes": target.stat().st_size,
                "sha256": sha256_file(target), "fetched": False}
    request = urllib.request.Request(
        url, headers={"User-Agent": "fantasy-projections-data-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    target.write_bytes(data)
    return {"path": str(target), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "fetched": True}


# ---------------------------------------------------------------------------
# Sleeper saved-input shape
# ---------------------------------------------------------------------------


def fetch_sleeper(workspace: Path, league: str, username: str) -> dict:
    directory = workspace / "data" / "sleeper" / league
    directory.mkdir(parents=True, exist_ok=True)
    league_payload = fetch_json(f"{SLEEPER}/league/{league}")
    if not league_payload or league_payload.get("sport") != "nba":
        raise ValueError(f"Sleeper NBA league not found: {league}")
    season = str(league_payload["season"])
    rosters = fetch_json(f"{SLEEPER}/league/{league}/rosters")
    users = fetch_json(f"{SLEEPER}/league/{league}/users")
    user = fetch_json(f"{SLEEPER}/user/{username}")
    if not user or not user.get("user_id"):
        raise ValueError(f"Sleeper username not found: {username}")
    players = fetch_json(f"{SLEEPER}/players/nba", timeout=180)
    owner_names = {
        str(item.get("user_id")): item.get("username") or item.get("display_name")
        for item in users or []
    }
    snapshot_rows = []
    for row in rosters or []:
        owner = str(row.get("owner_id"))
        players_out = []
        starters = {str(item) for item in (row.get("starters") or [])}
        for player_id in row.get("players") or []:
            key = str(player_id)
            entry = players.get(key) or {}
            name = entry.get("full_name") or " ".join(
                filter(None, [entry.get("first_name"),
                              entry.get("last_name")]))
            players_out.append({
                "player_id": key,
                "name": name or key,
                "nba_team": entry.get("team"),
                "roster_slot": "starter" if key in starters else "bench",
            })
        snapshot_rows.append({
            "roster_id": row.get("roster_id"),
            "owner_id": owner,
            "username": owner_names.get(owner) or owner,
            "players": players_out,
        })
    settings_path = directory / f"league-{season}.json"
    settings_path.write_text(
        json.dumps(league_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    snapshot_path = directory / "rosters.json"
    snapshot_path.write_text(
        json.dumps({"season": season, "rosters": snapshot_rows,
                    "fetchedAtUtc": datetime.now(timezone.utc).isoformat()},
                   indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return {
        "league": league,
        "leagueName": league_payload.get("name"),
        "season": season,
        "seasonEndYear": int(season) + 1,
        "username": username,
        "userId": user["user_id"],
        "rosterCount": len(snapshot_rows),
        "playerDirectoryCount": len(players or {}),
        "settingsPath": str(settings_path),
        "settingsSha256": sha256_file(settings_path),
        "rostersPath": str(snapshot_path),
        "rostersSha256": sha256_file(snapshot_path),
        "fetchedAtUtc": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Archive downloads and schedule synthesis
# ---------------------------------------------------------------------------


def fetch_archive(workspace: Path, seasons, *, force: bool = False) -> dict:
    archive = workspace / "data" / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    files = {}
    for season in seasons:
        for table in TABLES:
            url = f"{ARCHIVE}/{table}/season={season}/data.parquet"
            target = archive / f"fantasy-{table}-{season}.parquet"
            info = download(url, target, force=force)
            files[f"{table}:{season}"] = info
        # The schedule table is not one of the refresh archive partitions; it
        # feeds the synthesized NBA schedule payload below.
        url = f"{ARCHIVE}/schedule/season={season}/data.parquet"
        target = archive / f"raw-schedule-{season}.parquet"
        files[f"schedule:{season}"] = download(url, target, force=force)
    return {"archiveDir": str(archive), "files": files}


def build_schedule_payload(workspace: Path, season_end_year: int,
                           season_label: str) -> dict:
    import pyarrow.parquet as pq

    path = workspace / "data" / "archive" / f"raw-schedule-{season_end_year}.parquet"
    rows = pq.read_table(path).to_pylist()
    games = []
    team_ids = set()
    regular_dates = []
    for row in rows:
        game_id = str(row.get("game_id") or "")
        if not game_id.startswith("002"):
            continue
        start = row.get("start_time")
        if start is None:
            continue
        game_date = row.get("game_date")
        day = game_date.isoformat() if isinstance(game_date, date) else str(game_date)[:10]
        regular_dates.append(day)
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        tipoff = start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        status_raw = str(row.get("status") or "").casefold()
        if status_raw == "final":
            status, status_text = 3, "Final"
        elif status_raw in ("scheduled", "pre_game", "not_started"):
            status, status_text = 1, "Scheduled"
        elif status_raw in ("postponed", "cancelled", "canceled"):
            status, status_text = 1, status_raw.capitalize()
        else:
            status, status_text = 1, (status_raw or "Scheduled").capitalize()
        games.append({
            "gameId": game_id,
            "gameStatus": status,
            "gameStatusText": status_text,
            "gameDateEst": f"{day}T00:00:00Z",
            "gameDateTimeUTC": tipoff,
            "postponedStatus": "P" if status_raw == "postponed" else "N",
            "homeTeam": _team_block(row.get("home_team_id"), team_ids),
            "awayTeam": _team_block(row.get("away_team_id"), team_ids),
        })
    if not games:
        raise ValueError(f"no regular-season games in raw schedule {path}")
    # Monday-anchored NBA week windows; week 1 begins the Monday of the first
    # regular-season game week.  Verified against model/fixtures/task5 (week 8
    # starts 2026-12-07 and week 11 covers 2026-12-28..2027-01-04 for 2026-27).
    first_day = date.fromisoformat(min(regular_dates))
    anchor = first_day - timedelta(days=first_day.weekday())
    last_day = date.fromisoformat(max(regular_dates))
    week_count = ((last_day - anchor).days // 7) + 2
    weeks = []
    for index in range(week_count):
        start = anchor + timedelta(days=7 * index)
        end = start + timedelta(days=7)
        weeks.append({
            "weekNumber": index + 1,
            "weekName": f"Week {index + 1}",
            "startDate": f"{start.isoformat()}T00:00:00Z",
            "endDate": f"{end.isoformat()}T00:00:00Z",
        })
    for game in games:
        day = date.fromisoformat(game["gameDateEst"][:10])
        game["weekNumber"] = ((day - anchor).days // 7) + 1
    payload = {
        "leagueSchedule": {
            "seasonYear": f"{season_label}-{str(int(season_label) + 1)[-2:]}",
            "leagueId": "00",
            "weeks": weeks,
            "gameDates": [{"gameDate": f"{day}T00:00:00Z", "games": [
                game for game in games if game["gameDateEst"][:10] == day]}
                for day in sorted({game["gameDateEst"][:10] for game in games})],
        }
    }
    target = workspace / "data" / "schedule.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return {
        "path": str(target),
        "sha256": sha256_file(target),
        "seasonYear": payload["leagueSchedule"]["seasonYear"],
        "games": len(games),
        "finalGames": sum(1 for game in games if game["gameStatus"] == 3),
        "scheduledGames": sum(1 for game in games if game["gameStatus"] == 1),
        "firstGameDate": min(regular_dates),
        "lastGameDate": max(regular_dates),
        "firstWeekStart": weeks[0]["startDate"],
        "weekCount": len(weeks),
        "teams": len(team_ids),
    }


def _team_block(team_id, seen: set) -> dict:
    key = str(team_id)
    abbr = TEAM_ID_TO_ABBR.get(key)
    if abbr is None:
        raise ValueError(f"unknown NBA team id in archive schedule: {team_id}")
    seen.add(key)
    _, city, name = TEAM_INFO[abbr]
    return {"teamId": int(key), "teamTricode": abbr,
            "teamCity": city, "teamName": name}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path,
                        default=Path(DEFAULT_WORKSPACE),
                        help="project root whose data/ tree receives the inputs (default: this checkout)")
    parser.add_argument("--league", default=DEFAULT_LEAGUE)
    parser.add_argument("--username", default=DEFAULT_USERNAME)
    parser.add_argument("--seasons", nargs="*", type=int, default=None,
                        help="Archive seasons (end-year labels); default is "
                             "the current league season end year and the one before")
    parser.add_argument("--force", action="store_true",
                        help="re-download archive files even when present")
    parser.add_argument("--skip-archive", action="store_true")
    parser.add_argument("--skip-sleeper", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    workspace = args.workspace_root.resolve()
    report = {"workspaceRoot": str(workspace),
              "dataRoot": str(workspace / "data"),
              "generatedAtUtc": datetime.now(timezone.utc).isoformat()}
    sleeper = None
    if not args.skip_sleeper:
        sleeper = fetch_sleeper(workspace, args.league, args.username)
        report["sleeper"] = sleeper
    if sleeper is None:
        # Reuse the saved settings to determine the season and end year.
        files = sorted((workspace / "data" / "sleeper" / args.league).glob("league-*.json"))
        if not files:
            raise SystemExit("no saved Sleeper settings; run without --skip-sleeper first")
        payload = json.loads(files[-1].read_text(encoding="utf-8"))
        season = str(payload["season"])
        username = args.username
    else:
        season = sleeper["season"]
        username = args.username
    season_end = int(season) + 1
    seasons = args.seasons or [season_end - 1, season_end]
    report["seasons"] = seasons
    if not args.skip_archive:
        report["archive"] = fetch_archive(workspace, seasons, force=args.force)
    report["schedule"] = build_schedule_payload(workspace, season_end, season)
    report["readyForOfflineRefresh"] = True
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
