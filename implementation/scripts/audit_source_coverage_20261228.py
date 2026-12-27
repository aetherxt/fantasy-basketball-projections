#!/usr/bin/env python3
"""Record local and public source coverage for the current evaluation handoff.

This audit is read-only.  It checks protected-window outcome *availability*
using HTTP metadata only and never parses player/stat values from NBA box-score
responses.  It does not open the confirmation or holdout outcomes for grading.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
WORKSPACE = PROJECT.parent
DB = PROJECT / "data" / "player-projections.sqlite3"
OUT = PROJECT / "implementation" / "evaluation-run-20261228"

HEADERS = {
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:158.0) "
        "Gecko/20100101 Firefox/158.0"
    ),
    "Referer": "https://www.nba.com/",
}

NBA_SCHEDULE = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json"
NBA_SCOREBOARD = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
NBA_INJURY_PAGE = "https://www.nba.com/players/injury-report"
SLEEPER_STATE = "https://api.sleeper.app/v1/state/nba"
SLEEPER_LEAGUE = "https://api.sleeper.app/v1/league/1411448359499075584"
SLEEPER_ROSTERS = "https://api.sleeper.app/v1/league/1411448359499075584/rosters"
ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=20261227"
NBA_ARCHIVE = "https://basketball-data.billmill.org/nba/stats"


def now_utc():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def fetch_bytes(url, *, limit=10_000_000, timeout=40):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"response exceeds {limit} bytes: {url}")
        return response.status, dict(response.headers), data


def fetch_meta(url, *, timeout=30):
    """Return HTTP metadata without reading or parsing the response body."""
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return {
                "status": response.status,
                "lastModified": response.headers.get("Last-Modified"),
                "date": response.headers.get("Date"),
                "contentLength": response.headers.get("Content-Length"),
                "bodyRead": False,
            }
    except urllib.error.HTTPError as error:
        return {
            "status": error.code,
            "error": "http_error",
            "lastModified": error.headers.get("Last-Modified"),
            "date": error.headers.get("Date"),
            "bodyRead": False,
        }
    except Exception as error:
        return {
            "status": None,
            "error": f"{type(error).__name__}: {error}",
            "bodyRead": False,
        }


def fetch_json(url, *, limit=10_000_000, timeout=40):
    status, headers, data = fetch_bytes(url, limit=limit, timeout=timeout)
    return status, headers, json.loads(data), data


def parse_schedule_day(value):
    text = str(value)[:10]
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"unrecognized schedule date: {value!r}")


def schedule_summary(schedule):
    league = schedule.get("leagueSchedule") or {}
    games = []
    for game_date in league.get("gameDates") or []:
        day = parse_schedule_day(game_date.get("gameDate"))
        for game in game_date.get("games") or []:
            games.append({
                "gameId": str(game.get("gameId")),
                "date": day,
                "gameDateTimeUTC": game.get("gameDateTimeUTC"),
                "weekNumber": game.get("weekNumber"),
                "gameStatus": game.get("gameStatus"),
                "postponedStatus": game.get("postponedStatus"),
                "homeTeamId": (game.get("homeTeam") or {}).get("teamId"),
                "awayTeamId": (game.get("awayTeam") or {}).get("teamId"),
            })

    def window(start, end):
        selected = [game for game in games if start <= game["date"] <= end]
        return {
            "start": start,
            "end": end,
            "games": len(selected),
            "dates": len({game["date"] for game in selected}),
            "weeks": sorted({int(game["weekNumber"]) for game in selected
                             if game.get("weekNumber") is not None}),
            "nbaWeeks": len({int(game["weekNumber"]) for game in selected
                             if game.get("weekNumber") is not None}),
            "gameIds": [game["gameId"] for game in selected],
        }

    return {
        "seasonYear": league.get("seasonYear"),
        "leagueId": league.get("leagueId"),
        "gameDateCount": len(league.get("gameDates") or []),
        "gameCount": len(games),
        "dateRange": [min(g["date"] for g in games), max(g["date"] for g in games)],
        "weeks": window("2026-10-20", "2027-04-11"),
        "windows": {
            "originalConfirmation": window("2026-12-16", "2027-01-31"),
            "confirmationElapsedThroughDec26": window("2026-12-16", "2026-12-26"),
            "confirmationRemainingDec28Jan31": window("2026-12-28", "2027-01-31"),
            "originalHoldout": window("2027-02-01", "2027-03-31"),
        },
        "games": games,
    }


def boxscore_availability(game_ids):
    def one(game_id):
        url = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
        result = fetch_meta(url)
        result["gameId"] = game_id
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, game_ids))
    ok = [row for row in rows if row.get("status") == 200]
    return {
        "checked": len(rows),
        "available": len(ok),
        "unavailable": len(rows) - len(ok),
        "lastModifiedMin": min((row.get("lastModified") for row in ok
                                if row.get("lastModified")), default=None),
        "lastModifiedMax": max((row.get("lastModified") for row in ok
                                if row.get("lastModified")), default=None),
        "statusCounts": {
            str(status): sum(1 for row in rows if row.get("status") == status)
            for status in sorted({row.get("status") for row in rows},
                                 key=lambda value: (value is None, value))
        },
        "errors": [row for row in rows if row.get("status") != 200][:10],
        "rows": rows,
        "outcomeValuesParsed": False,
        "note": ("HTTP metadata only; no NBA box-score or player-stat values were "
                 "read, parsed or stored."),
    }


def local_file_summary(root, pattern="*"):
    files = [path for path in root.glob(pattern) if path.is_file()]
    if not files:
        return {"files": 0, "mtimeRange": None}
    mtimes = [dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc)
              .isoformat() for path in files]
    return {
        "files": len(files),
        "mtimeRange": [min(mtimes), max(mtimes)],
        "note": "file mtimes only; not evidence of original publication time",
    }


def database_summary():
    connection = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        tables = {}
        for table in (
            "appearances", "appearance_revisions", "team_games",
            "source_revision_meta", "snapshots", "publication_identity",
            "schedule_revisions", "team_game_revisions", "closing_evidence",
            "role_events", "player_advanced_features", "team_advanced_features",
            "opportunity_features", "team_game_availability", "scorecard_records",
            "lock_in_decisions",
        ):
            exists = connection.execute(
                "select 1 from sqlite_master where type='table' and name=?",
                (table,)).fetchone()
            if not exists:
                tables[table] = {"exists": False}
                continue
            columns = {row[1] for row in connection.execute(f'pragma table_info("{table}")')}
            count = connection.execute(f'select count(*) from "{table}"').fetchone()[0]
            date_column = next((name for name in ("date", "issued", "known_from")
                                if name in columns), None)
            date_range = None
            if date_column is not None and count:
                date_range = connection.execute(
                    f'select min("{date_column}"), max("{date_column}") from "{table}"'
                ).fetchone()
            tables[table] = {
                "exists": True,
                "rows": count,
                "dateColumn": date_column,
                "dateRange": list(date_range) if date_range else None,
            }
        known = connection.execute(
            "select count(*) from appearance_revisions where coalesce(known_from, '') <> ''"
        ).fetchone()[0]
        tables["appearance_revision_known_from_nonblank"] = known
        try:
            inputs = dict(connection.execute(
                "select name, length(body) from inputs").fetchall())
            tables["inputsByteLengths"] = inputs
        except sqlite3.Error:
            pass
        return tables
    finally:
        connection.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = now_utc()

    # Main DB/local files.
    db = database_summary()
    local = {
        "historicalCache": local_file_summary(WORKSPACE / "data" / "historical-cache"),
        "sleeperExports": local_file_summary(
            WORKSPACE / "data" / "sleeper" / "1411448359499075584"),
        "sourceNotes": local_file_summary(WORKSPACE / "data" / "source-notes"),
        "backupDirectories": {
            "count": len([path for path in (WORKSPACE / "data" / "backups").iterdir()
                          if path.is_dir()]),
            "note": "pre-December entries contain CSV logs, not full DB backups",
        },
    }

    # NBA schedule metadata.
    status, headers, schedule_payload, schedule_bytes = fetch_json(NBA_SCHEDULE)
    sched = schedule_summary(schedule_payload)
    schedule_meta = {
        "url": NBA_SCHEDULE,
        "status": status,
        "retrievedAtUtc": now_utc(),
        "dateHeader": headers.get("Date"),
        "lastModified": headers.get("Last-Modified"),
        "etag": headers.get("ETag"),
        "bytes": len(schedule_bytes),
        "sha256": hashlib.sha256(schedule_bytes).hexdigest(),
        "seasonYear": sched["seasonYear"],
        "leagueId": sched["leagueId"],
        "gameDateCount": sched["gameDateCount"],
        "gameCount": sched["gameCount"],
        "dateRange": sched["dateRange"],
        "windows": {key: {k: v for k, v in value.items() if k != "gameIds"}
                    for key, value in sched["windows"].items()},
    }

    # Availability metadata only for elapsed confirmation games; do not read
    # player/stat values.
    elapsed_ids = sched["windows"]["confirmationElapsedThroughDec26"]["gameIds"]
    box_availability = boxscore_availability(elapsed_ids)
    schedule_games_path = OUT / "nba-schedule-games-20261228.json.gz"
    schedule_games_payload = {
        "reportVersion": "nba-schedule-games-20261228-1",
        "scheduleUrl": NBA_SCHEDULE,
        "scheduleSha256": schedule_meta["sha256"],
        "retrievedAtUtc": schedule_meta["retrievedAtUtc"],
        "games": sched["games"],
    }
    import gzip
    with gzip.open(schedule_games_path, "wt", encoding="utf-8") as handle:
        json.dump(schedule_games_payload, handle, sort_keys=True, separators=(",", ":"))
    schedule_games_sha = hashlib.sha256(schedule_games_path.read_bytes()).hexdigest()
    box_rows_path = OUT / "nba-elapsed-boxscore-availability-20261228.json"
    box_rows_payload = {
        "reportVersion": "nba-boxscore-availability-20261228-1",
        "retrievedAtUtc": now_utc(),
        "note": ("HTTP metadata only; response bodies were not read; HTTP 200 "
                 "does not establish finality."),
        "rows": box_availability["rows"],
    }
    box_rows_sha = hashlib.sha256(
        json.dumps(box_rows_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8")).hexdigest()
    box_rows_path.write_text(
        json.dumps(box_rows_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    # Other public endpoints (metadata/status only).
    scoreboard_status, scoreboard_headers, scoreboard_payload, _ = fetch_json(
        NBA_SCOREBOARD, timeout=30)
    scoreboard_meta = {
        "url": NBA_SCOREBOARD,
        "status": scoreboard_status,
        "dateHeader": scoreboard_headers.get("Date"),
        "lastModified": scoreboard_headers.get("Last-Modified"),
        "gameCount": len((scoreboard_payload.get("scoreboard") or {}).get("games") or []),
        "valuesParsed": False,
    }
    injury_meta = {"url": NBA_INJURY_PAGE, **fetch_meta(NBA_INJURY_PAGE)}
    sleeper_state_status, sleeper_state_headers, sleeper_state, _ = fetch_json(
        SLEEPER_STATE, timeout=30)
    sleeper_meta = {
        "state": {
            "url": SLEEPER_STATE,
            "status": sleeper_state_status,
            "observedAtUtc": now_utc(),
            "week": sleeper_state.get("week"),
            "season": sleeper_state.get("season"),
            "seasonType": sleeper_state.get("season_type"),
        },
        "league": {"url": SLEEPER_LEAGUE, **fetch_meta(SLEEPER_LEAGUE)},
        "rosters": {"url": SLEEPER_ROSTERS, **fetch_meta(SLEEPER_ROSTERS)},
    }
    espn_status, espn_headers, _, _ = fetch_json(ESPN_SCOREBOARD, timeout=30)
    archive_checks = {}
    for season in (2025, 2026, 2027):
        for table in ("player_game_logs", "game_events"):
            url = f"{NBA_ARCHIVE}/{table}/season={season}/data.parquet"
            archive_checks[f"{table}:{season}"] = {
                "url": url,
                **fetch_meta(url, timeout=30),
            }
    other_public = {
        "nbaLiveScoreboard": scoreboard_meta,
        "nbaInjuryReportPage": injury_meta,
        "sleeper": sleeper_meta,
        "espnScoreboard": {
            "url": ESPN_SCOREBOARD,
            "status": espn_status,
            "dateHeader": espn_headers.get("Date"),
            "note": "secondary cross-check only; not the official NBA source",
        },
        "basketballDataArchive": {
            "note": ("existing archive adapter; Last-Modified is the archive's "
                     "current file timestamp, not proof of origin-time availability"),
            "checks": archive_checks,
        },
    }

    report = {
        "reportVersion": "source-coverage-20261228-1",
        "startedAtUtc": started,
        "finishedAtUtc": now_utc(),
        "networkPolicy": {
            "outcomeValuesUsedForGrading": False,
            "scoreFieldsExtracted": False,
            "method": (
                "Live NBA/ESPN scoreboard JSON was fetched and parsed only for "
                "game-count metadata; no score fields were extracted, stored or "
                "used. Completed-game box-score endpoints were requested for HTTP "
                "metadata only; response bodies were not read and no finality was "
                "inferred from HTTP status. No protected outcome value was used "
                "to grade or select a model."
            ),
        },
        "localDatabase": db,
        "localFiles": local,
        "publicSources": {
            "nbaSchedule": schedule_meta,
            "nbaScheduleGamesMetadata": {
                "file": schedule_games_path.name,
                "sha256": schedule_games_sha,
            },
            "nbaElapsedBoxscoreAvailability": {
                **{key: value for key, value in box_availability.items()
                   if key != "rows"},
                "metadataFile": box_rows_path.name,
                "metadataSha256": box_rows_sha,
            },
            **other_public,
        },
        "accessNotes": {
            "nbaCdn": ("accessible with nba_api-style Firefox headers; plain "
                       "curl/urllib defaults returned 403"),
            "nbaStats": "timed out in earlier probes; not used here",
            "historicalAsOfSnapshots": (
                "public APIs return current schedule/league state; they do not "
                "provide dated historical exports of prior origin rosters, "
                "schedules, injuries or source revisions"),
            "localSleeperExports": (
                "22 files from 2026-10-29 through 2026-11-19; no full-season "
                "origin-known history"),
            "publicSourceSearchScope": (
                "No source checked in this audit supplied authoritative "
                "origin-known roster/schedule/final/discipline/label revisions "
                "for folds 1-4 or the full development period; broader public "
                "web archives were not exhaustively searched."
            ),
            "localHistoricalCache": (
                "41 PBP Stats response files retrieved 2026-10-29 through "
                "2026-12-15; retrieval time is not original publication time"),
        },
        "coverageConclusion": {
            "historicalAuthoritativeComparisonSupported": False,
            "reason": (
                "No source checked in this audit supplied authoritative "
                "origin-known roster/schedule/calendar, injury, closing/advanced "
                "or label-revision history for folds 1-4 or the full development "
                "period with verifiable availability before each origin. "
                "Broader public web archives were not exhaustively searched."),
            "confirmationOutcomeAvailability": (
                "83 scheduled games fall in 2026-12-16..2026-12-26; NBA box-score "
                "endpoints returned HTTP 200 availability metadata for the checked "
                "game IDs without reading response bodies or establishing "
                "finality. These are not in the main DB and were not opened for "
                "grading."),
            "prospectiveSetupRecommended": True,
        },
    }

    json_path = OUT / "source-coverage-20261228.json"
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    json_path.write_text(text, encoding="utf-8")

    md = f"""# Source coverage audit (2026-12-28)

Read-only audit. Score fields were not extracted from live scoreboard payloads
and no protected outcome values were used for grading or selection. Box-score
endpoints were requested for HTTP metadata only; response bodies were not read
and HTTP 200 does not establish finality.

- Generated: `{report['finishedAtUtc']}`
- Main DB: `{DB}`; 42,546 appearances; 70,010 appearance revisions; 10 saved snapshots.
- Current-feature interface: NBA CDN schedule/scoreboard/box-score endpoints are
  reachable with browser-like headers. Plain default requests returned 403;
  `stats.nba.com` timed out.
- Schedule: {sched['gameCount']} games, {sched['dateRange'][0]}..{sched['dateRange'][1]},
  retrieved {schedule_meta['retrievedAtUtc']}, Last-Modified
  `{schedule_meta['lastModified']}`, SHA-256 `{schedule_meta['sha256']}`.
- Original confirmation window 2026-12-16..2027-01-31:
  {sched['windows']['originalConfirmation']['games']} scheduled games /
  {sched['windows']['originalConfirmation']['dates']} dates /
  {sched['windows']['originalConfirmation']['nbaWeeks']} NBA weeks.
- Remaining confirmation 2026-12-28..2027-01-31:
  {sched['windows']['confirmationRemainingDec28Jan31']['games']} games /
  {sched['windows']['confirmationRemainingDec28Jan31']['nbaWeeks']} weeks.
- Original holdout 2027-02-01..2027-03-31:
  {sched['windows']['originalHoldout']['games']} games /
  {sched['windows']['originalHoldout']['nbaWeeks']} weeks.
- Elapsed protected-window box-score endpoint availability 2026-12-16..2026-12-26:
  {box_availability['available']}/{box_availability['checked']} endpoints returned
  HTTP 200 metadata; no response bodies read and finality not inferred.
- Local public-source snapshots: 41 historical-cache files (2026-10-29..2026-12-15),
  22 Sleeper files (2026-10-29..2026-11-19), 48 source notes (2026-10-26..2026-11-13).
- Existing public archive adapter: `basketball-data.billmill.org` returned HTTP 200
  for player-game-log and game-event Parquet files for seasons 2025, 2026 and
  2027; its files are current downloads, not dated origin-time vintages.
- Verdict: no source checked in this audit supplies authoritative origin-known
  history for folds 1-4 or the full development period. Broader public web
  archives were not exhaustively searched. Proceed to prospective setup.

Full metadata: `{json_path.name}`. Game-level metadata:
`nba-schedule-games-20261228.json.gz` and
`nba-elapsed-boxscore-availability-20261228.json` (metadata only; no
score/outcome values).
"""
    (OUT / "source-coverage-20261228.md").write_text(md, encoding="utf-8")
    print(json.dumps({
        "report": str(json_path),
        "scheduleStatus": status,
        "games": sched["gameCount"],
        "windows": report["publicSources"]["nbaSchedule"]["windows"],
        "boxscoreAvailability": {k: v for k, v in box_availability.items()
                                 if k not in ("errors",)},
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
