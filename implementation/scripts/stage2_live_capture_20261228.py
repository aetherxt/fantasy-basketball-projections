#!/usr/bin/env python3
"""Stage 2 prospective live capture runner.

The runner refreshes an isolated SQLite lineage copy from live official NBA
and Sleeper metadata, freezes an origin, enumerates the origin-known
player/game universe, serves the frozen Stage 2 three-arm lineup, and publishes
one immutable capture manifest plus content-addressed blobs to the appropriate
append-only store.

Safety properties:
- the main database is never opened for writing;
- lineage writes happen only in a private isolated database copy;
- the capture store contains no target-game outcomes and no raw outcome-bearing
  source bodies (schedule scores and Sleeper roster fantasy totals are hashed
  and logged, while only metadata projections are retained);
- publication is refused outside the predeclared H24 window or after tipoff;
- no activation, grading, or main-database mutation occurs.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, time as clock_time, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()
for _path in (ROOT, SCRIPT_PATH.parent, ROOT / "implementation/scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import eval_capture_dryrun_20261228 as capture_dryrun  # noqa: E402
import stage2_serving_adapters_20261228 as adapters  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402
from fantasy_projections import service  # noqa: E402
from fantasy_projections import sources  # noqa: E402

MAIN_DB = ROOT / "data/player-projections.sqlite3"
LEAGUE = "1411448359499075584"
USERNAME = "aetherxt"
SEASON = "2026"
DRAW_COUNT = adapters.DRAW_COUNT
SCORING_VERSION = adapters.SCORING_VERSION
DEFAULT_ROOT = ROOT / "data/eval/prospective-2027"
DEFAULT_WORKING_DB = DEFAULT_ROOT / "working" / "coverage.sqlite3"
CANDIDATE_FREEZE_MANIFEST = (
    ROOT / "implementation/stage2-pre-capture-20261228/candidate-freeze-manifest.json"
)
STAGE2_PACKAGE_MANIFEST = (
    ROOT / "implementation/stage2-pre-capture-20261228/stage2-pre-capture-manifest.json"
)

WINDOWS = {
    "confirmation": ("2027-01-04", "2027-01-31"),
    "holdout": ("2027-02-01", "2027-03-31"),
}
LINEUP = ("released_comparator", "direct", "forest")
LEAD = "forest"
MISSING_REASONS = {
    "composed": (
        "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_NO_COMPATIBLE_FROZEN_SERVING_BUNDLE"
    ),
    "recent": "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_DIAGNOSTIC_REFERENCE",
    "base_3arm_score_mixture": (
        "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_SCORE_MIXTURE_RETROSPECTIVE_ONLY"
    ),
    "extended_4arm_score_mixture": (
        "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_SCORE_MIXTURE_RETROSPECTIVE_ONLY"
    ),
    "box_line_mixture_forest_composed": (
        "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_COHERENT_BOX_MIXTURE_RESEARCH_ONLY"
    ),
}

METADATA_SOURCE_DIR: Path | None = None
FETCH_LOG: list[dict] = []
_ORIGINAL_HTTP_BYTES = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_timestamp(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relpath(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _gzip_bytes(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=6, mtime=0)


def _canonical_json(payload) -> str:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        default=str,
    )


def _safe_error(error: BaseException) -> str:
    return f"{type(error).__name__}: {str(error)[:500]}"


# ---------------------------------------------------------------------------
# Isolated source-fetch wrapper and outcome-safe snapshots
# ---------------------------------------------------------------------------


def _host(url: str) -> str:
    try:
        return urlsplit(url).hostname or ""
    except Exception:
        return ""


def _is_metadata_url(url: str) -> bool:
    host = _host(url)
    path = urlsplit(url).path
    if host == "api.sleeper.app":
        return True
    if host == "cdn.nba.com" and path.endswith("/scheduleLeagueV2_1.json"):
        return True
    if host.endswith("nba.com") and (
            path == "/players/injury-report"
            or "/referee/injury/Injury-Report_" in path
            and path.lower().endswith(".pdf")):
        return True
    return False


def _category(url: str) -> str:
    host = _host(url)
    path = urlsplit(url).path
    if host == "api.sleeper.app":
        if path.endswith("/players/nba"):
            return "sleeper_player_directory"
        if path.endswith("/rosters"):
            return "sleeper_rosters"
        if "/user/" in path:
            return "sleeper_user"
        if path.startswith("/v1/league/"):
            return "sleeper_league"
        return "sleeper_metadata"
    if host == "cdn.nba.com" and path.endswith("/scheduleLeagueV2_1.json"):
        return "nba_schedule_raw_outcome_bearing"
    if host.endswith("nba.com") and "/referee/injury/" in path:
        return "nba_injury_report_pdf"
    if host.endswith("nba.com") and path == "/players/injury-report":
        return "nba_injury_report_index"
    if "basketball-data.billmill.org" in host:
        return "history_archive_parquet"
    if "liveData/boxscore" in path:
        return "nba_boxscore_result_auto_ingest"
    return "other_source"


def _safe_filename(url: str, raw_digest: str) -> str:
    path = urlsplit(url).path.strip("/").replace("/", "_")
    if not path:
        path = _host(url) or "metadata"
    path = re.sub(r"[^0-9A-Za-z_.-]", "_", path)[:120]
    return f"{path}-{raw_digest[:12]}.gz"


def _sanitize_league(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return payload
    keys = (
        "league_id", "name", "season", "season_type", "sport", "status",
        "total_rosters", "roster_positions", "scoring_settings", "settings",
        "previous_league_id", "draft_id",
    )
    result = {key: payload.get(key) for key in keys if key in payload}
    result["_captureSanitization"] = {
        "contract": "stage2-sleeper-metadata-projection-1",
        "redactedBranches": [
            key for key in sorted(payload) if key not in result
            and key not in {"_captureSanitization"}
        ],
    }
    return result


def _sanitize_user(payload) -> object:
    if not isinstance(payload, dict):
        return payload
    keep = ("user_id", "display_name", "username", "is_bot")
    result = {key: payload.get(key) for key in keep if key in payload}
    result["_captureSanitization"] = {
        "contract": "stage2-sleeper-user-identity-projection-1",
        "redactedBranches": sorted(
            key for key in payload
            if key not in set(keep) and key != "_captureSanitization"),
    }
    return result


def _sanitize_rosters(payload) -> object:
    if not isinstance(payload, list):
        return payload
    result = []
    for roster in payload:
        if not isinstance(roster, dict):
            result.append(roster)
            continue
        keep = (
            "roster_id", "owner_id", "co_owners", "league_id", "players",
            "starters", "reserve", "taxi", "keepers",
        )
        result.append({key: roster.get(key) for key in keep if key in roster})
    return result


def _sanitize_schedule(payload: dict, observed_at: str) -> dict:
    league_schedule = payload.get("leagueSchedule") if isinstance(payload, dict) else None
    league_schedule = league_schedule if isinstance(league_schedule, dict) else {}
    game_dates = []
    for date_item in league_schedule.get("gameDates") or []:
        if not isinstance(date_item, dict):
            continue
        games = []
        for game in date_item.get("games") or []:
            if not isinstance(game, dict):
                continue
            def _team(team):
                if not isinstance(team, dict):
                    return team
                return {
                    key: team.get(key) for key in (
                        "teamId", "teamName", "teamCity", "teamTricode",
                        "teamSlug",
                    ) if key in team
                }
            games.append({
                key: game.get(key) for key in (
                    "gameId", "gameDateEst", "gameDateTimeEst",
                    "gameDateTimeUTC", "gameStatus", "gameStatusText",
                    "weekNumber", "seriesGameNumber", "postponedStatus",
                    "homeTeam", "awayTeam",
                ) if key in game
            } | {
                "homeTeam": _team(game.get("homeTeam")),
                "awayTeam": _team(game.get("awayTeam")),
            })
        game_dates.append({"gameDate": date_item.get("gameDate"), "games": games})
    return {
        "schemaVersion": "stage2-schedule-metadata-snapshot-1",
        "source": "nba_official_schedule",
        "leagueId": league_schedule.get("leagueId"),
        "seasonYear": league_schedule.get("seasonYear"),
        "observedAt": observed_at,
        "gameDates": game_dates,
        "_captureSanitization": {
            "contract": "stage2-schedule-metadata-projection-1",
            "rawOutcomeBearingFieldsRemoved": [
                "homeTeam.score", "awayTeam.score", "homeTeam.wins",
                "awayTeam.wins", "homeTeam.losses", "awayTeam.losses",
                "leagueSchedule.weeks", "leagueSchedule.broadcasterList",
            ],
            "note": (
                "The full raw schedule payload is hashed and logged for "
                "availability only; score/standings fields are not stored in "
                "the prospective capture store."
            ),
        },
    }


def _sanitized_projection(url: str, raw: bytes, observed_at: str) -> tuple[bytes, str, dict]:
    """Return (storedBytes, projectionKind, redactionMetadata) for metadata URLs."""
    category = _category(url)
    if category == "nba_schedule_raw_outcome_bearing":
        payload = json.loads(raw.decode("utf-8"))
        sanitized = _sanitize_schedule(payload, observed_at)
        return _canonical_json(sanitized).encode("utf-8"), "scheduleMetadataProjection", {
            "rawPayloadRetained": False,
            "rawOutcomeBearingPayloadRetained": False,
            "rawOutcomeBearingFields": [
                "team scores", "team wins/losses", "weekly standings metadata",
            ],
        }
    if category == "sleeper_league":
        payload = json.loads(raw.decode("utf-8"))
        sanitized = _sanitize_league(payload)
        return _canonical_json(sanitized).encode("utf-8"), "sleeperLeagueMetadataProjection", {
            "rawPayloadRetained": False,
            "rawOutcomeBearingPayloadRetained": False,
            "redactedFields": sorted(
                set(payload.keys()) - set(_sanitize_league(payload).keys())
            ),
        }
    if category == "sleeper_user":
        payload = json.loads(raw.decode("utf-8"))
        sanitized = _sanitize_user(payload)
        return _canonical_json(sanitized).encode("utf-8"), "sleeperUserIdentityProjection", {
            "rawPayloadRetained": False,
            "rawOutcomeBearingPayloadRetained": False,
            "redactedFields": sorted(
                set(payload.keys()) - set(_sanitize_user(payload).keys())
            ),
        }
    if category == "sleeper_rosters":
        payload = json.loads(raw.decode("utf-8"))
        sanitized = _sanitize_rosters(payload)
        return _canonical_json(sanitized).encode("utf-8"), "sleeperRosterMembershipProjection", {
            "rawPayloadRetained": False,
            "rawOutcomeBearingPayloadRetained": False,
            "redactedFields": ["settings", "metadata", "player_map"],
        }
    return raw, "rawSourcePayload", {
        "rawPayloadRetained": True,
        "rawOutcomeBearingPayloadRetained": False,
    }


def browser_http_bytes(url: str, limit: int = 24 * 1024 * 1024) -> bytes:
    """Fetch with audit logging and outcome-safe retention.

    Raw responses are always returned to the production refresh.  Only
    metadata payloads are retained; schedule and roster payloads are retained
    as metadata projections so sealed scores/wins/losses never enter a
    prospective store.  Outcome-bearing box-score/archive bodies are never
    written by this wrapper.
    """
    started = utc_now()
    header_mode = "original_non_nba"
    try:
        if _host(url).endswith("nba.com"):
            try:
                data = _ORIGINAL_HTTP_BYTES(url, limit=limit)
                header_mode = "original_default"
            except HTTPError as error:
                if error.code != 403:
                    raise
                request = Request(url, headers={
                    "Accept": "application/json, text/plain, */*",
                    "Accept-Language": "en-US,en;q=0.9",
                    "User-Agent": (
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    ),
                    "Referer": "https://www.nba.com/",
                    "Origin": "https://www.nba.com",
                })
                with urlopen(request, timeout=20) as response:
                    data = response.read(limit + 1)
                    if len(data) > limit:
                        raise ValueError("Source exceeded allowed response size")
                header_mode = "browser_fallback_after_default_403"
        else:
            data = _ORIGINAL_HTTP_BYTES(url, limit=limit)
        raw_digest = sha256_bytes(data)
        entry = {
            "url": url,
            "host": _host(url),
            "path": urlsplit(url).path,
            "category": _category(url),
            "headerMode": header_mode,
            "retrievedAtStart": started,
            "retrievedAt": utc_now(),
            "status": "ok",
            "bytes": len(data),
            "sha256": raw_digest,
            "rawPayloadRetained": False,
        }
        if _is_metadata_url(url) and METADATA_SOURCE_DIR is not None:
            stored, projection, redaction = _sanitized_projection(
                url, data, entry["retrievedAt"])
            stored_digest = sha256_bytes(stored)
            entry.update({
                "storedContentSha256": stored_digest,
                "storedContentBytes": len(stored),
                "projection": projection,
                "redaction": redaction,
            })
            target = METADATA_SOURCE_DIR / _safe_filename(url, raw_digest)
            if not target.exists():
                target.write_bytes(_gzip_bytes(stored))
            entry["savedPath"] = _relpath(target)
            entry["savedSha256"] = sha256_file(target)
            entry["savedBytes"] = target.stat().st_size
            entry["rawPayloadRetained"] = bool(
                redaction.get("rawPayloadRetained", False))
        FETCH_LOG.append(entry)
        return data
    except Exception as error:
        FETCH_LOG.append({
            "url": url,
            "host": _host(url),
            "path": urlsplit(url).path,
            "category": _category(url),
            "retrievedAtStart": started,
            "retrievedAt": utc_now(),
            "status": "error",
            "errorType": type(error).__name__,
            "error": str(error)[:300],
        })
        raise


def install_http_wrapper(metadata_dir: Path) -> None:
    global METADATA_SOURCE_DIR, _ORIGINAL_HTTP_BYTES, FETCH_LOG
    METADATA_SOURCE_DIR = metadata_dir
    METADATA_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    FETCH_LOG = []
    _ORIGINAL_HTTP_BYTES = sources.http_bytes
    sources.http_bytes = browser_http_bytes


def restore_http_wrapper() -> None:
    global _ORIGINAL_HTTP_BYTES
    if _ORIGINAL_HTTP_BYTES is not None:
        sources.http_bytes = _ORIGINAL_HTTP_BYTES
        _ORIGINAL_HTTP_BYTES = None


# ---------------------------------------------------------------------------
# Database isolation, lock, and refresh
# ---------------------------------------------------------------------------


@contextmanager
def working_lock(working_db: Path):
    working_db.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(str(working_db) + ".capture.lock")
    handle = lock_path.open("a+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"another capture process holds {lock_path}") from error
        yield lock_path
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def copy_database(source: Path, destination: Path) -> None:
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == MAIN_DB.resolve():
        source_connection = sqlite3.connect(
            f"file:{source}?mode=ro", uri=True)
        source_connection.execute("PRAGMA query_only=ON")
    else:
        source_connection = sqlite3.connect(str(source), timeout=60)
        source_connection.execute("PRAGMA query_only=ON")
    target = sqlite3.connect(str(destination), timeout=60)
    try:
        source_connection.backup(target)
    finally:
        target.close()
        source_connection.close()


def safe_source_summary(source_status: dict) -> dict:
    whitelist = (
        "status", "fetchedAt", "observedAt", "source", "mode",
        "availability", "season", "rows", "rowCount", "scheduleVersion",
        "boundaryRevisionId", "boundariesVerified", "primaryStatus",
        "primaryObservedAt", "primaryAvailable", "selectedRows",
        "historyDisposition", "historicalEvidenceVerified", "fallback",
        "error", "gameCount", "appearances", "teamRows", "periodCountRows",
        "archiveRows", "playedRows", "missingPartitions",
        "availablePartitions", "sourceFetched", "liveReportApplied",
    )
    result = {}
    for key, value in source_status.items():
        if isinstance(value, dict):
            result[key] = {
                field: value.get(field) for field in whitelist if field in value
            }
        elif isinstance(value, list):
            result[key] = [
                {field: item.get(field) for field in whitelist if field in item}
                for item in value if isinstance(item, dict)
            ]
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
        else:
            result[key] = type(value).__name__
    return result


def _table_count(db, table: str) -> int | None:
    try:
        return int(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    except sqlite3.Error:
        return None


def aggregate_history_counts(db) -> dict:
    tables = (
        "appearances", "appearance_revisions", "team_games",
        "team_game_revisions", "role_events", "snapshots",
        "schedule_revisions", "form_states", "opportunity_features",
        "injury_report_editions", "injury_report_player_statuses",
        "sleeper_injury_snapshots", "final_game_coverage",
    )
    counts = {table: _table_count(db, table) for table in tables}
    range_query = {
        "appearances": "SELECT MIN(date), MAX(date) FROM appearances",
        "injury_report_editions": (
            "SELECT MIN(substr(published_at,1,10)), "
            "MAX(substr(published_at,1,10)) FROM injury_report_editions"
        ),
    }
    coverage = {}
    for table, query in range_query.items():
        try:
            row = db.execute(query).fetchone()
            coverage[table] = {
                "minDate": row[0] if row else None,
                "maxDate": row[1] if row else None,
            }
        except sqlite3.Error:
            coverage[table] = {"minDate": None, "maxDate": None}
    return {"counts": counts, "dateCoverage": coverage}


def refresh_isolated_database(
    source_db: Path,
    run_dir: Path,
) -> dict:
    """Run the production refresh on a private copy and return the copy path.

    The returned temporary directory must stay alive until the caller finishes
    building and serving cases.  The source/working database is never modified.
    """
    source_db = Path(source_db)
    source_sha_before = sha256_file(source_db)
    temp_dir = tempfile.TemporaryDirectory(prefix="stage2-live-capture-db-")
    isolated_db = Path(temp_dir.name) / "refreshed.sqlite3"
    copy_database(source_db, isolated_db)
    source_dir = run_dir / "sources"
    install_http_wrapper(source_dir)
    db = service.connect(isolated_db)
    started_at = utc_now()
    started_monotonic = time.monotonic()
    response = None
    failure = None
    try:
        response = service.refresh(
            db, LEAGUE, USERNAME, offline=False, archive_dir=None)
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.commit()
        except sqlite3.Error:
            pass
    except BaseException as error:
        failure = error
    finally:
        restore_http_wrapper()
        try:
            db.close()
        except Exception:
            pass
    finished_at = utc_now()
    elapsed = round(time.monotonic() - started_monotonic, 3)
    fetch_log_path = run_dir / "source-fetch-log.json"
    write_json(fetch_log_path, {
        "schemaVersion": "stage2-live-source-fetch-log-1",
        "startedAt": started_at,
        "finishedAt": finished_at,
        "entries": FETCH_LOG,
        "note": (
            "Raw outcome-bearing source bodies are hashed and recorded but not "
            "retained.  Metadata payloads are stored as metadata projections in "
            "sources/."
        ),
    })
    if failure is not None:
        try:
            temp_dir.cleanup()
        except Exception:
            pass
        raise failure
    return {
        "temp_dir": temp_dir,
        "db_path": isolated_db,
        "source_db": source_db,
        "source_sha256_before": source_sha_before,
        "refresh_started_at": started_at,
        "refresh_finished_at": finished_at,
        "refresh_elapsed_seconds": elapsed,
        "response": response,
        "failure": failure,
        "fetch_log": list(FETCH_LOG),
        "fetch_log_path": fetch_log_path,
    }


def promote_working_database(refreshed_db: Path, working_db: Path) -> str:
    working_db = Path(working_db)
    working_db.parent.mkdir(parents=True, exist_ok=True)
    temporary = working_db.with_name(working_db.name + ".promote.tmp")
    if temporary.exists():
        temporary.unlink()
    copy_database(refreshed_db, temporary)
    check = sqlite3.connect(str(temporary))
    try:
        integrity = check.execute("PRAGMA quick_check").fetchone()
    finally:
        check.close()
    if not integrity or str(integrity[0]).lower() != "ok":
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"promoted working database failed quick_check: {integrity}")
    os.replace(temporary, working_db)
    for suffix in ("-wal", "-shm"):
        Path(str(working_db) + suffix).unlink(missing_ok=True)
    return sha256_file(working_db)


# ---------------------------------------------------------------------------
# Code/candidate freeze checks
# ---------------------------------------------------------------------------


def _critical_code_paths() -> list[Path]:
    paths = []
    for path in sorted((ROOT / "fantasy_projections").glob("*.py")):
        if path.name.startswith("test_"):
            continue
        paths.append(path)
    for name in (
        "stage2_live_capture_20261228.py",
        "stage2_serving_adapters_20261228.py",
        "stage2_origin_source_adapter_20261228.py",
        "eval_capture_dryrun_20261228.py",
    ):
        paths.append(ROOT / "implementation/scripts" / name)
    paths.extend([
        CANDIDATE_FREEZE_MANIFEST,
        STAGE2_PACKAGE_MANIFEST,
    ])
    return [path for path in paths if path.exists()]


def build_code_hashes() -> dict:
    files = {}
    for path in _critical_code_paths():
        files[_relpath(path)] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    commit = None
    branch = None
    dirty = []
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--"] + [_relpath(p) for p in files],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
        dirty = [line for line in status.splitlines() if line.strip()]
    except Exception:
        pass
    body = {
        "schemaVersion": "stage2-live-code-hashes-1",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "gitCommit": commit,
        "gitBranch": branch,
        "dirtyCriticalFiles": dirty,
        "files": files,
    }
    return {**body, "sha256": adapters.canonical_json_sha256(body)}


def verify_candidate_freeze() -> dict:
    if not CANDIDATE_FREEZE_MANIFEST.exists():
        raise RuntimeError("candidate freeze manifest is missing")
    freeze = json.loads(CANDIDATE_FREEZE_MANIFEST.read_text(encoding="utf-8"))
    if list(freeze.get("lineup") or []) != list(LINEUP):
        raise RuntimeError("candidate freeze lineup differs from the live lineup")
    if str(freeze.get("lead")) != LEAD:
        raise RuntimeError("candidate freeze lead differs from the live lead")
    if str(freeze.get("scoringVersion")) != SCORING_VERSION:
        raise RuntimeError("candidate freeze scoring version differs")
    candidates = freeze.get("candidates") or {}
    checked = []
    for arm, rel in (
        ("direct", adapters.DIRECT_FOLD6_DIR),
        ("forest", adapters.FOREST_FOLD6_DIR),
    ):
        entry = candidates.get(arm) or {}
        for name, info in (entry.get("artifactFiles") or {}).items():
            path = Path(rel) / name
            expected = info.get("sha256")
            if not path.exists() or sha256_file(path) != expected:
                raise RuntimeError(
                    f"frozen {arm} artifact changed: {path}")
            checked.append({
                "arm": arm, "file": _relpath(path), "sha256": expected,
            })
        if arm == "direct":
            calibration = entry.get("calibration") or {}
            calibration_path = Path(calibration.get("artifactPath") or "")
            expected = calibration.get("artifactSha256")
            if expected and (
                    not calibration_path.exists()
                    or sha256_file(calibration_path) != expected):
                raise RuntimeError("frozen direct calibration changed")
            checked.append({
                "arm": arm, "file": _relpath(calibration_path),
                "sha256": expected,
            })
    released = candidates.get("released_comparator") or {}
    if str(released.get("modelVersion")) != "quarter-role-closing-6":
        raise RuntimeError("frozen released comparator version differs")
    direct = candidates.get("direct") or {}
    forest = candidates.get("forest") or {}
    return {
        "manifestPath": _relpath(CANDIDATE_FREEZE_MANIFEST),
        "manifestSha256": sha256_file(CANDIDATE_FREEZE_MANIFEST),
        "lineup": list(LINEUP),
        "lead": LEAD,
        "scoringVersion": SCORING_VERSION,
        "releasedModelVersion": str(released.get("modelVersion")),
        "directModelVersion": str(direct.get("candidateVersion")),
        "forestModelVersion": str(forest.get("candidateVersion")),
        "checkedArtifactFiles": checked,
    }


# ---------------------------------------------------------------------------
# H24 batch selection and timing
# ---------------------------------------------------------------------------


def _batch_date_for_start(start: datetime) -> tuple[str, datetime]:
    start = start.astimezone(timezone.utc)
    current_time = start.timetz().replace(tzinfo=None)
    if current_time <= clock_time(0, 30, 0):
        batch_date = start.date()
        freeze_floor = datetime.combine(
            batch_date, clock_time(0, 0), tzinfo=timezone.utc)
    elif current_time >= clock_time(22, 30, 0):
        batch_date = (start + timedelta(days=1)).date()
        freeze_floor = datetime.combine(
            batch_date, clock_time(0, 0), tzinfo=timezone.utc)
    else:
        raise RuntimeError(
            "live capture must start at 00:00-00:30 UTC or after 22:30 UTC "
            "for the next batch")
    return batch_date.isoformat(), freeze_floor


def _schedule_case_groups(cases: list[dict]) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for case in cases:
        game_id = str(case.get("gameId"))
        tipoff = case.get("targetScheduledTipoff")
        if not tipoff:
            continue
        parsed = parse_timestamp(tipoff)
        group = groups.setdefault(game_id, {
            "gameId": game_id,
            "scheduledTipoff": parsed.isoformat(),
            "caseCount": 0,
        })
        group["caseCount"] += 1
    return groups


def _h24_window(tipoff: datetime) -> tuple[datetime, datetime, datetime]:
    target = tipoff - timedelta(hours=24)
    return target, target - timedelta(minutes=30), target + timedelta(minutes=30)


def select_batch_cases(
    cases: list[dict],
    *,
    origin: str,
    target_date: str,
    publication_time: str | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Select target-date games for the next day's 00:00-00:30 UTC slate.

    Returns (selected_cases, h24_game_checks, excluded_game_checks).  If
    publication_time is supplied, publication eligibility is checked too.
    """
    origin_dt = parse_timestamp(origin)
    target_dt = date.fromisoformat(str(target_date)[:10])
    window_start = datetime.combine(
        target_dt + timedelta(days=1), clock_time(0, 0), tzinfo=timezone.utc)
    window_end = window_start + timedelta(minutes=30)
    publication_dt = parse_timestamp(publication_time) if publication_time else None
    groups = _schedule_case_groups(cases)
    selected_games = {}
    checks = []
    excluded = []
    for game_id, group in sorted(groups.items()):
        tipoff = parse_timestamp(group["scheduledTipoff"])
        h24_target, early, late = _h24_window(tipoff)
        reasons = []
        if not (window_start <= tipoff <= window_end):
            reasons.append("TIPOFF_OUTSIDE_NEXT_DAY_0000_0030_UTC")
        if origin_dt < early:
            reasons.append("ORIGIN_TOO_EARLY_FOR_H24_WINDOW")
        elif origin_dt > late:
            reasons.append("ORIGIN_TOO_LATE_FOR_H24_WINDOW")
        if origin_dt >= tipoff:
            reasons.append("ORIGIN_AT_OR_AFTER_TIPOFF")
        if publication_dt is not None:
            if publication_dt < early:
                reasons.append("PUBLICATION_TOO_EARLY_FOR_H24_WINDOW")
            elif publication_dt > late:
                reasons.append("PUBLICATION_TOO_LATE_FOR_H24_WINDOW")
            if publication_dt >= tipoff:
                reasons.append("PUBLICATION_AT_OR_AFTER_TIPOFF")
        record = {
            "gameId": game_id,
            "scheduledTipoff": tipoff.isoformat(),
            "h24Target": h24_target.isoformat(),
            "origin": origin_dt.isoformat(),
            "originDeltaMinutes": round((origin_dt - h24_target).total_seconds() / 60.0, 3),
            "publicationTime": publication_dt.isoformat() if publication_dt else None,
            "publicationDeltaMinutes": (
                round((publication_dt - h24_target).total_seconds() / 60.0, 3)
                if publication_dt else None
            ),
            "publicationWindowStart": early.isoformat(),
            "publicationWindowEnd": late.isoformat(),
            "caseCount": group["caseCount"],
            "eligible": not reasons,
            "reasons": reasons,
        }
        if reasons:
            excluded.append(record)
        else:
            selected_games[game_id] = record
            checks.append(record)
    selected_cases = sorted(
        [case for case in cases
         if str(case.get("gameId")) in selected_games],
        key=lambda case: str(case["caseId"]),
    )
    return selected_cases, checks, excluded


# ---------------------------------------------------------------------------
# Case building, serving, and capture manifest
# ---------------------------------------------------------------------------


def _case_identity(cases: list[dict]) -> dict:
    identity = {}
    for case in cases:
        case_id = str(case["caseId"])
        identity[case_id] = {
            "caseId": case_id,
            "outcomeId": str(case.get("outcomeId") or mf.outcome_id(
                str(case["targetDate"])[:10],
                str(case["gameId"]),
                str(case["playerId"]),
            )),
            "origin": str(case["origin"]),
            "targetDate": str(case["targetDate"])[:10],
            "gameId": str(case["gameId"]),
            "playerId": str(case["playerId"]),
            "season": str(case.get("season") or ""),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "scoringVersion": str(case.get("scoringVersion") or ""),
        }
    return identity


def build_origin_cases(
    db,
    *,
    origin: str,
    target_date: str,
    rehearsal: bool,
) -> dict:
    index = replay.EvidenceIndex(db)
    schedule_info = index.schedule_at(origin, league=LEAGUE, season=SEASON)
    snapshot_selection = index.select_snapshot_at(
        origin, league=LEAGUE, season=SEASON, roster=None,
        purpose="origin_universe", require_scoring=True,
    )
    snapshot = (snapshot_selection.get("snapshot")
                if snapshot_selection.get("available") else {}) or {}
    snapshot_body = snapshot.get("body") or {}
    weights = snapshot_body.get("scoringWeights") or {}
    scoring_version = (
        snapshot_body.get("scoringVersion")
        or (model_module.scoring_version(weights) if weights else None)
    )
    if not weights:
        raise RuntimeError("origin snapshot has no scoring weights")
    if str(scoring_version) != SCORING_VERSION:
        raise RuntimeError(
            f"origin scoring version {scoring_version} != {SCORING_VERSION}")
    builder = mf.FeatureDatasetBuilder(
        db=db,
        index=index,
        league=LEAGUE,
        season=SEASON,
        roster=None,
        scoring_weights="origin_snapshot",
        include_optional=False,
    )
    evidence = builder.evidence_for_origin(origin, target_date=target_date)
    enumeration = mf.enumerate_origin_universe(
        evidence, target_date=target_date)
    if not enumeration.get("authoritative"):
        raise RuntimeError(
            "origin universe is not authoritative at this origin: "
            f"{enumeration.get('status')} {enumeration.get('reasons')}")
    cases = builder.build_origin_universe_cases(
        origin=origin, target_date=target_date, evidence=evidence)
    certified = []
    excluded = []
    for case in cases:
        if case.get("caseUniverse", {}).get("forecastOpportunity"):
            certified.append(case)
        else:
            excluded.append({
                "caseId": str(case.get("caseId")),
                "reasons": list(
                    (case.get("caseUniverse") or {}).get("reasons") or []),
            })
    if not certified:
        raise RuntimeError("origin universe produced zero certified cases")
    for case in certified:
        case["originSource"] = {
            "mode": "live_rehearsal" if rehearsal else "live_capture",
            "fixtureOnly": False,
            "rehearsalOnly": bool(rehearsal),
            "liveInputMetadata": True,
            "outcomesUsedForSelection": False,
            "targetScheduledTipoff": case.get("targetScheduledTipoff"),
            "scheduleRevision": (enumeration.get("schedule") or {}).get(
                "revisionId"),
            "scheduleKnownFrom": (enumeration.get("schedule") or {}).get(
                "knownFrom"),
            "snapshotRevision": (enumeration.get("identity") or {}).get(
                "snapshotRevision"),
            "snapshotIssuedAt": (enumeration.get("identity") or {}).get(
                "rosterSnapshotIssuedAt"),
            "originEnumerationStatus": enumeration.get("status"),
            "opportunityCount": len(enumeration.get("opportunities") or []),
        }
        mf.validate_feature_case(case, context="stage2 live capture case")
    certified.sort(key=lambda case: (
        str(case.get("targetDate")), str(case.get("gameId")),
        str(case.get("playerId")),
    ))
    return {
        "index": index,
        "schedule_info": schedule_info,
        "snapshot": snapshot,
        "snapshot_body": snapshot_body,
        "weights": weights,
        "scoring_version": str(scoring_version),
        "evidence": evidence,
        "enumeration": enumeration,
        "certified": certified,
        "excluded": excluded,
        "builder": builder,
    }


def _safe_snapshot_identity(snapshot_body: dict) -> dict:
    """Only committee/identity/scoring fields; never results or forecasts."""
    people = snapshot_body.get("people") or {}
    return {
        "schemaVersion": "stage2-origin-identity-snapshot-1",
        "issuedAt": snapshot_body.get("issuedAt"),
        "leagueId": snapshot_body.get("leagueId"),
        "rosterId": snapshot_body.get("rosterId"),
        "username": snapshot_body.get("username"),
        "modelVersion": snapshot_body.get("modelVersion"),
        "scoringVersion": snapshot_body.get("scoringVersion"),
        "scoringWeights": snapshot_body.get("scoringWeights"),
        "dataThrough": snapshot_body.get("dataThrough"),
        "people": people,
        "roster": snapshot_body.get("roster") or [],
        "excludedBranches": ["results", "forecasts", "forms", "validation"],
    }


def _arm_invocation(
    *,
    arm: str,
    arm_role: str,
    cases: list[dict],
    outputs: dict[str, dict],
    errors: dict[str, dict],
    expected_model_version: str | None = None,
) -> dict:
    present_ids: list[str] = []
    draws = []
    coverage = []
    seeds = []
    missing: dict[str, dict] = {}
    for case in cases:
        case_id = str(case["caseId"])
        if case_id in errors:
            error = errors[case_id]
            reason = f"SERVING_ERROR:{error.get('errorType') or 'Error'}"
            missing[case_id] = {
                "reason": reason,
                "status": "error",
                "coverage": {"status": "error", "reason": reason},
                "errorType": error.get("errorType"),
                "error": error.get("error"),
            }
            continue
        output = outputs.get(case_id)
        if output is None:
            missing[case_id] = {
                "reason": "NO_SERVING_OUTPUT",
                "status": "missing",
                "coverage": {"status": "missing", "reason": "NO_SERVING_OUTPUT"},
            }
            continue
        coverage_info = dict(output.get("coverage") or {})
        array = output.get("scoreDraws")
        if array is None:
            reason = (
                coverage_info.get("reason")
                or coverage_info.get("status")
                or "NO_SCORE_DRAWS")
            missing[case_id] = {
                "reason": f"NO_SCORE_DRAWS:{reason}",
                "status": output.get("status"),
                "coverage": coverage_info,
                "modelVersion": output.get("modelVersion"),
                "modelHash": output.get("modelHash"),
                "forecastBasis": output.get("forecastBasis"),
            }
            continue
        array = np.asarray(array, dtype=np.float64)
        if array.shape != (DRAW_COUNT,):
            missing[case_id] = {
                "reason": "INVALID_SCORE_DRAWS",
                "status": output.get("status"),
                "coverage": coverage_info,
                "modelVersion": output.get("modelVersion"),
                "modelHash": output.get("modelHash"),
                "forecastBasis": output.get("forecastBasis"),
            }
            continue
        if not np.isfinite(array).all():
            missing[case_id] = {
                "reason": "NON_FINITE_SCORE_DRAWS",
                "status": output.get("status"),
                "coverage": coverage_info,
                "modelVersion": output.get("modelVersion"),
                "modelHash": output.get("modelHash"),
                "forecastBasis": output.get("forecastBasis"),
            }
            continue
        present_ids.append(case_id)
        draws.append(array)
        coverage.append(coverage_info)
        seeds.append(int(output.get("seed", case.get("seed", 0))))
    first = None
    for case in cases:
        output = outputs.get(str(case["caseId"]))
        if output is not None:
            first = output
            break
    first = first or {}
    metadata = first.get("metadata") or {}
    extra = {
        "servingMode": metadata.get("servingMode"),
        "calibrationMode": metadata.get("calibrationMode"),
        "calibrationVersion": metadata.get("calibrationVersion"),
        "calibrationArtifact": metadata.get("calibrationArtifact"),
        "calibrationArtifactSha256": metadata.get("calibrationArtifactSha256"),
        "artifactManifestSha256": metadata.get("artifactManifestSha256"),
        "artifactFiles": metadata.get("artifactFiles"),
        "providerId": metadata.get("providerId"),
        "providerVersion": metadata.get("providerVersion"),
        "providerKind": metadata.get("providerKind"),
        "providerDescriptorSha256": metadata.get("providerDescriptorSha256"),
        "providerSourceFitManifestSha256": (
            metadata.get("providerSourceFitManifestSha256")),
        "databaseSha256": metadata.get("databaseSha256"),
        "servingModeDetail": metadata.get("servingMode"),
        "configurationClassification": metadata.get(
            "configurationClassification"),
        "directProductionPathVerification": metadata.get(
            "directProductionPathVerification"),
    }
    return {
        "presentCaseIds": present_ids,
        "draws": (
            np.stack(draws) if draws
            else np.empty((0, DRAW_COUNT), dtype=np.float64)),
        "coverage": coverage,
        "seeds": seeds,
        "missing": missing,
        "armRole": arm_role,
        "modelVersion": str(
            first.get("modelVersion") or expected_model_version or ""),
        "modelHash": str(first.get("modelHash") or ""),
        "sourceArtifact": first.get("sourceArtifact"),
        "sourceManifest": first.get("sourceManifest"),
        "extra": extra,
    }


def serve_cases(
    cases: list[dict],
    db_path: Path,
    *,
    verify_all: bool = False,
    model_versions: dict | None = None,
) -> dict:
    cases = sorted(cases, key=lambda case: str(case["caseId"]))
    direct = adapters.DirectFold6Adapter()
    forest = adapters.ForestFold6Adapter()
    model_versions = dict(model_versions or {})
    arm_roles = {
        "released_comparator": "released_model_comparator",
        "direct": "challenger_direct",
        "forest": "challenger_lead_forest",
    }
    outputs = {arm: {} for arm in LINEUP}
    errors = {arm: {} for arm in LINEUP}
    verification_records = []
    started = utc_now()
    with adapters.open_isolated_released_adapter(
            db_path, database_copy=db_path) as released:
        predictors = (
            ("released_comparator", released),
            ("direct", direct),
            ("forest", forest),
        )
        for case in cases:
            case_id = str(case["caseId"])
            for arm, predictor in predictors:
                try:
                    if arm == "released_comparator":
                        output = predictor.predict_case(
                            case, draw_count=DRAW_COUNT,
                            seed=case.get("seed"),
                            verify_direct_production_path=False,
                        )
                    else:
                        output = predictor.predict_case(
                            case, draw_count=DRAW_COUNT,
                            seed=case.get("seed"))
                except Exception as error:
                    errors[arm][case_id] = {
                        "errorType": type(error).__name__,
                        "error": str(error)[:300],
                    }
                else:
                    outputs[arm][case_id] = output
        invoked = {
            arm: _arm_invocation(
                arm=arm,
                arm_role=arm_roles[arm],
                cases=cases,
                outputs=outputs[arm],
                errors=errors[arm],
                expected_model_version=model_versions.get(arm),
            )
            for arm in LINEUP
        }
        present_released_ids = invoked["released_comparator"]["presentCaseIds"]
        case_by_id = {str(case["caseId"]): case for case in cases}
        if verify_all:
            verification_ids = list(present_released_ids)
        elif present_released_ids:
            verification_ids = [present_released_ids[0]]
            if len(present_released_ids) > 1:
                verification_ids.append(present_released_ids[-1])
        else:
            verification_ids = []
        for case_id in verification_ids:
            case = case_by_id[case_id]
            try:
                verified_output = released.predict_case(
                    case, draw_count=DRAW_COUNT, seed=case.get("seed"),
                    verify_direct_production_path=True,
                )
            except Exception as error:
                verification_records.append({
                    "caseId": case_id,
                    "verified": False,
                    "capturedScoreDrawsPresent": False,
                    "capturedDrawsMatch": False,
                    "errorType": type(error).__name__,
                    "error": str(error)[:300],
                })
                continue
            verification = (verified_output.get("metadata") or {}).get(
                "directProductionPathVerification") or {}
            original = outputs["released_comparator"].get(case_id) or {}
            original_draws = original.get("scoreDraws")
            verified_draws = verified_output.get("scoreDraws")
            captured_present = (
                original_draws is not None and verified_draws is not None)
            captured_match = False
            if captured_present:
                original_array = np.asarray(original_draws, dtype=np.float64)
                verified_array = np.asarray(verified_draws, dtype=np.float64)
                captured_match = (
                    original_array.shape == verified_array.shape
                    and np.array_equal(original_array, verified_array))
            verification_records.append({
                "caseId": case_id,
                "verified": bool(verification.get("verified")),
                "checks": verification.get("checks"),
                "scoreDrawsMaxAbsDiff": verification.get(
                    "scoreDrawsMaxAbsDiff"),
                "boxLinesMaxAbsDiff": verification.get("boxLinesMaxAbsDiff"),
                "providerModelVersion": verification.get(
                    "providerModelVersion"),
                "directModelVersion": verification.get("directModelVersion"),
                "providerClassification": verification.get(
                    "providerClassification"),
                "directClassification": verification.get(
                    "directClassification"),
                "providerForecastBasis": verification.get(
                    "providerForecastBasis"),
                "directForecastBasis": verification.get(
                    "directForecastBasis"),
                "capturedScoreDrawsPresent": bool(captured_present),
                "capturedDrawsMatch": bool(captured_match),
            })
    finished = utc_now()
    return {
        "invoked": invoked,
        "verification": verification_records,
        "startedAt": started,
        "finishedAt": finished,
    }


def build_capture_manifest(
    *,
    identity: dict,
    cases: list[dict],
    invoked: dict,
    origin: str,
    target_date: str,
    window: str,
    published_at: str,
    published_at_source: str,
    invocation_metadata: dict,
    source_bundle: dict,
    prepared_bundle: dict,
    code: dict,
    labels: dict,
    h24_game_checks: list[dict],
    excluded_games: list[dict],
    origin_evidence: dict | None = None,
) -> tuple[dict, dict[str, bytes]]:
    case_ids = sorted(str(case["caseId"]) for case in cases)
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("capture manifest contains duplicate case ids")
    published_dt = parse_timestamp(published_at)
    for case in cases:
        case_id = str(case["caseId"])
        ident = identity[case_id]
        if str(case.get("origin")) != origin or ident["origin"] != origin:
            raise ValueError(f"case origin disagrees with manifest: {case_id}")
        if (str(case.get("targetDate"))[:10] != target_date
                or ident["targetDate"] != target_date):
            raise ValueError(f"case targetDate disagrees with manifest: {case_id}")
        tipoff = parse_timestamp(case["targetScheduledTipoff"])
        if published_dt >= tipoff:
            raise ValueError(f"publication is not before tipoff: {case_id}")
    blobs: dict[str, bytes] = {}
    blob_meta: dict[str, dict] = {}
    row_by_arm: dict[str, dict[str, int]] = {}
    row_hashes: dict[str, dict[str, str]] = {}
    arm_present_ids: dict[str, list[str]] = {}
    arm_missing: dict[str, dict[str, dict]] = {}
    arm_arrays: dict[str, dict] = {}
    for arm, data in invoked.items():
        current_ids = [
            str(item) for item in data.get("presentCaseIds", case_ids)]
        draws = np.asarray(data["draws"], dtype=np.float64)
        if (draws.ndim != 2 or draws.shape != (len(current_ids), DRAW_COUNT)
                or len(set(current_ids)) != len(current_ids)
                or not np.isfinite(draws).all()):
            raise ValueError(f"invalid live capture draws for {arm}: {draws.shape}")
        coverage = list(data.get("coverage") or [])
        seeds = list(data.get("seeds") or [])
        if len(coverage) != len(current_ids) or len(seeds) != len(current_ids):
            raise ValueError(
                f"coverage/seed rows do not align with present cases for {arm}")
        order = sorted(
            range(len(current_ids)), key=lambda index: current_ids[index])
        present_ids = [current_ids[index] for index in order]
        draws = draws[order]
        coverage = [coverage[index] for index in order]
        seeds = [seeds[index] for index in order]
        arm_present_ids[arm] = present_ids
        arm_missing[arm] = {
            str(key): value
            for key, value in (data.get("missing") or {}).items()
        }
        arm_arrays[arm] = {
            "draws": draws,
            "coverage": coverage,
            "seeds": seeds,
        }
        blob = capture_dryrun.npy_bytes(draws)
        digest = sha256_bytes(blob)
        blobs[digest] = blob
        blob_meta[arm] = {
            "sha256": digest,
            "shape": list(draws.shape),
            "dtype": "float64",
            "presentCases": len(present_ids),
            "caseIdsSha256": sha256_bytes(
                "\n".join(present_ids).encode("utf-8")),
        }
        row_by_arm[arm] = {
            case_id: index for index, case_id in enumerate(present_ids)
        }
        row_hashes[arm] = {
            case_id: sha256_bytes(
                np.asarray(draws[index], dtype="<f8").tobytes()
            )
            for case_id, index in row_by_arm[arm].items()
        }

    records = []
    tipoff_by_case = {
        str(case["caseId"]): parse_timestamp(
            case["targetScheduledTipoff"]).isoformat()
        for case in cases
    }
    for case_id in case_ids:
        ident = identity[case_id]
        arms_record = {}
        for arm in capture_dryrun.ALL_ARMS:
            if arm not in invoked:
                arms_record[arm] = {
                    "status": "missing",
                    "reason": MISSING_REASONS.get(
                        arm, "NOT_IN_STAGE2_LIVE_LINEUP"),
                    "expectedRepresentation": "score_draws",
                }
                continue
            missing_info = arm_missing.get(arm, {}).get(case_id)
            if missing_info is not None:
                missing_record = {
                    "status": "missing",
                    "reason": missing_info.get(
                        "reason", "NO_SCORE_DRAWS:UNKNOWN"),
                    "expectedRepresentation": "score_draws",
                }
                if missing_info.get("status") is not None:
                    missing_record["servingStatus"] = missing_info.get("status")
                for key in (
                        "coverage", "modelVersion", "modelHash",
                        "forecastBasis", "errorType", "error"):
                    if missing_info.get(key) is not None:
                        missing_record[key] = missing_info[key]
                arms_record[arm] = missing_record
                continue
            data = invoked[arm]
            index = row_by_arm[arm].get(case_id)
            if index is None:
                raise ValueError(
                    f"{arm} has neither a draw row nor a missing record for "
                    f"{case_id}")
            coverage = arm_arrays[arm]["coverage"][index]
            arms_record[arm] = {
                "status": "present",
                "representation": "score_draws",
                "armRole": data["armRole"],
                "modelVersion": data["modelVersion"],
                "modelHash": data["modelHash"],
                "sourceArtifact": data["sourceArtifact"],
                "sourceManifest": data.get("sourceManifest"),
                "seed": str(arm_arrays[arm]["seeds"][index]),
                "drawCount": DRAW_COUNT,
                "scoringVersion": SCORING_VERSION,
                "blobSha256": blob_meta[arm]["sha256"],
                "row": index,
                "drawsSha256": row_hashes[arm][case_id],
                "coverage": coverage,
                "fallback": {
                    "flagged": str(coverage.get("status", "")) == "fallback",
                    "status": coverage.get("status"),
                },
                "invocationMetadata": data["extra"],
            }
        tipoff = tipoff_by_case[case_id]
        records.append({
            "caseId": case_id,
            "outcomeId": ident["outcomeId"],
            "origin": ident["origin"],
            "targetDate": ident["targetDate"],
            "gameId": ident["gameId"],
            "playerId": ident["playerId"],
            "season": ident["season"],
            "caseWeight": ident["caseWeight"],
            "scoringVersion": ident["scoringVersion"],
            "scheduledTipoff": tipoff,
            "scheduledTipoffSource": "origin_known_schedule",
            "arms": arms_record,
        })

    arm_counts = {}
    missing_reason_counts: Counter = Counter()
    for arm in capture_dryrun.ALL_ARMS:
        present = sum(1 for record in records
                      if record["arms"][arm]["status"] == "present")
        arm_counts[arm] = {
            "requested": len(records),
            "present": present,
            "missing": len(records) - present,
        }
        for record in records:
            if record["arms"][arm]["status"] == "missing":
                missing_reason_counts[
                    f"{arm}:{record['arms'][arm].get('reason', 'UNKNOWN')}"
                ] += 1
    arms_meta = {}
    for arm in capture_dryrun.ALL_ARMS:
        if arm in invoked:
            data = invoked[arm]
            present_count = len(arm_present_ids.get(arm, []))
            arm_meta = {
                "status": "present" if present_count else "missing",
                "presentCases": present_count,
                "missingCases": len(case_ids) - present_count,
                "armRole": data["armRole"],
                "representation": "score_draws",
                "modelVersion": data["modelVersion"],
                "modelHash": data["modelHash"],
                "sourceArtifact": data["sourceArtifact"],
                "sourceManifest": data.get("sourceManifest"),
                "drawCount": DRAW_COUNT,
                "scoringVersion": SCORING_VERSION,
                "invocationMetadata": data["extra"],
            }
            if present_count == 0:
                arm_meta["reason"] = "NO_PRESENT_DRAWS"
            arms_meta[arm] = arm_meta
        else:
            arms_meta[arm] = {
                "status": "missing",
                "reason": MISSING_REASONS.get(
                    arm, "NOT_IN_STAGE2_LIVE_LINEUP"),
                "representation": "not_invoked",
            }
    earliest_tipoff = min(
        parse_timestamp(case["targetScheduledTipoff"]) for case in cases)
    payload = {
        "schemaVersion": "stage2-prospective-capture-1",
        "labels": labels,
        "window": window,
        "targetDate": target_date,
        "batchKey": f"{window}|{target_date}",
        "origin": origin,
        "publishedAt": published_at,
        "publishedAtSource": published_at_source,
        "scheduledTipoff": earliest_tipoff.isoformat(),
        "scheduledTipoffSource": "origin_known_schedule",
        "h24Target": (earliest_tipoff - timedelta(hours=24)).isoformat(),
        "publicationWindowMinutes": 30,
        "preTipRule": "publishedAt < scheduledTipoff",
        "h24Rule": (
            "abs(origin - (scheduledTipoff - 24h)) <= 30m and "
            "abs(publishedAt - (scheduledTipoff - 24h)) <= 30m and "
            "publishedAt < scheduledTipoff"
        ),
        "invocationMetadata": invocation_metadata,
        "scoringVersion": SCORING_VERSION,
        "drawCount": DRAW_COUNT,
        "caseSetSha256": sha256_bytes("\n".join(case_ids).encode("utf-8")),
        "sourceBundle": source_bundle,
        "preparedBundle": prepared_bundle,
        "code": code,
        "originEvidence": origin_evidence or {},
        "arms": arms_meta,
        "armBlobs": blob_meta,
        "batchSelection": {
            "targetDate": target_date,
            "origin": origin,
            "publishedAt": published_at,
            "h24GameChecks": h24_game_checks,
            "excludedGames": excluded_games,
            "rule": (
                "games whose origin-known scheduled tipoff is 00:00-00:30 UTC "
                "on the UTC day after targetDate; origin and publication must "
                "both be within 24h +/-30m of tipoff and before tipoff"
            ),
        },
        "counts": {
            "requestedCases": len(records),
            "arms": arm_counts,
            "missingReasonCounts": dict(sorted(missing_reason_counts.items())),
            "tipoffGames": len({record["gameId"] for record in records}),
            "players": len({record["playerId"] for record in records}),
        },
        "cases": records,
    }
    capture_dryrun.assert_no_outcome_values(payload)
    content_id = capture_dryrun.capture_content_id(payload)
    manifest = {**payload, "captureId": content_id, "contentSha256": content_id}
    return manifest, blobs


# ---------------------------------------------------------------------------
# Store helpers
# ---------------------------------------------------------------------------


def _store_batch_capture(store_root: Path, window: str, target_date: str) -> str | None:
    index_path = Path(store_root) / "index.jsonl"
    if not index_path.exists():
        return None
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") != "published":
            continue
        manifest_path = Path(store_root) / "captures" / (
            str(event.get("captureId")) + ".json")
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("window") == window
                and str(manifest.get("targetDate"))[:10] == str(target_date)[:10]):
            return str(event.get("captureId"))
    return None


def _free_bytes(path: Path) -> int:
    path = Path(path)
    try:
        probe = path
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        stats = shutil.disk_usage(probe)
        return int(stats.free)
    except OSError:
        return 0


def _write_content_addressed(directory: Path, data: bytes) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(data)
    path = directory / digest
    if path.exists():
        if sha256_file(path) != digest:
            raise RuntimeError(f"content-addressed store collision: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    return {
        "sha256": digest,
        "bytes": len(data),
        "path": _relpath(path),
    }


def _write_source_file(directory: Path, source_path: Path, suffix: str = ".gz") -> dict:
    data = Path(source_path).read_bytes()
    digest = sha256_bytes(data)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}{suffix}"
    if path.exists():
        if sha256_file(path) != digest:
            raise RuntimeError(f"source store collision: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    return {
        "storedSha256": digest,
        "storedBytes": len(data),
        "storePath": f"sources/{digest}{suffix}",
    }


def _gzip_and_store_json(directory: Path, payload) -> dict:
    data = _gzip_bytes(_canonical_json(payload).encode("utf-8"))
    digest = sha256_bytes(data)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.json.gz"
    if path.exists():
        if sha256_file(path) != digest:
            raise RuntimeError(f"generated source store collision: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    return {
        "storedSha256": digest,
        "storedBytes": len(data),
        "storePath": f"sources/{digest}.json.gz",
    }


def _write_artifact_file(directory: Path, source_path: Path) -> dict:
    data = Path(source_path).read_bytes()
    digest = sha256_bytes(data)
    suffix = Path(source_path).suffix
    # .jsonl.gz has suffix .gz; keep it, and for plain files keep extension.
    name = f"{digest}{suffix}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.exists():
        if sha256_file(path) != digest:
            raise RuntimeError(f"artifact store collision: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    return {
        "sha256": digest,
        "bytes": len(data),
        "storePath": f"artifacts/{name}",
        "name": Path(source_path).name,
    }


# ---------------------------------------------------------------------------
# Run orchestration
# ---------------------------------------------------------------------------


def _selected_sources_from_fetch_log(fetch_log: list[dict]) -> list[dict]:
    selected = []
    for entry in fetch_log:
        if entry.get("status") != "ok" or not entry.get("savedPath"):
            continue
        selected.append(entry)
    return selected


def _source_bundle(
    run_dir: Path,
    store_sources_dir: Path,
    fetch_log: list[dict],
    *,
    generated_sources: list[dict],
    extra_source_metadata: dict,
) -> dict:
    files = []
    for entry in _selected_sources_from_fetch_log(fetch_log):
        source_path = ROOT / entry["savedPath"] if not Path(
            entry["savedPath"]).is_absolute() else Path(entry["savedPath"])
        store = _write_source_file(store_sources_dir, source_path)
        files.append({
            "sourceId": f"{entry.get('category')}:{entry.get('url')}",
            "category": entry.get("category"),
            "url": entry.get("url"),
            "host": entry.get("host"),
            "retrievedAtStart": entry.get("retrievedAtStart"),
            "retrievedAt": entry.get("retrievedAt"),
            "rawSha256": entry.get("sha256"),
            "rawBytes": entry.get("bytes"),
            "rawPayloadRetained": bool(entry.get("rawPayloadRetained")),
            "projection": entry.get("projection"),
            "redaction": entry.get("redaction"),
            "storedContentSha256": entry.get("storedContentSha256"),
            "storedContentBytes": entry.get("storedContentBytes"),
            **store,
        })
    for source in generated_sources:
        store = _gzip_and_store_json(store_sources_dir, source["payload"])
        files.append({
            "sourceId": source["sourceId"],
            "category": source["category"],
            "url": None,
            "host": None,
            "retrievedAt": source.get("generatedAt"),
            "rawSha256": None,
            "rawBytes": None,
            "rawPayloadRetained": False,
            "projection": source.get("projection"),
            "redaction": source.get("redaction"),
            "storedContentSha256": store["storedSha256"],
            "storedContentBytes": store["storedBytes"],
            **store,
        })
    files.sort(key=lambda item: (str(item.get("category")), str(item.get("sourceId"))))
    payload = {
        "schemaVersion": "stage2-live-source-bundle-1",
        "files": files,
        "fetchLog": fetch_log,
        "outcomeBodiesRetained": False,
        "outcomeBearingRawScheduleOrRosterBodiesRetained": False,
        "sourceMetadata": extra_source_metadata,
    }
    return {
        **payload,
        "sha256": adapters.canonical_json_sha256(payload),
    }


def _write_prepared_bundle(
    bundle_dir: Path,
    cases: list[dict],
    manifest_payload: dict,
) -> dict:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    mf.write_feature_dataset(
        bundle_dir, cases, {}, manifest=manifest_payload)
    outcomes_path = bundle_dir / "outcomes.jsonl.gz"
    # A gzip stream with no JSONL records decompresses to zero bytes.
    if outcomes_path.exists():
        with gzip.open(outcomes_path, "rb") as handle:
            if handle.read():
                raise RuntimeError("live prepared bundle unexpectedly has outcomes")
    files = {}
    for path in sorted(bundle_dir.iterdir()):
        if path.is_file():
            files[path.name] = {
                "path": _relpath(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    return {
        "schemaVersion": "stage2-live-prepared-bundle-1",
        "directory": _relpath(bundle_dir),
        "files": files,
        "outcomesRows": 0,
        "treeSha256": adapters.canonical_json_sha256(files),
    }


def _verify_store_inputs(store_root: Path, manifest: dict, blobs: dict[str, bytes]) -> None:
    errors = []
    for item in (manifest.get("sourceBundle") or {}).get("files") or []:
        path = Path(store_root) / str(item.get("storePath"))
        if not path.is_file():
            errors.append(f"missing source file: {item.get('storePath')}")
        elif sha256_file(path) != item.get("storedSha256"):
            errors.append(f"source hash mismatch: {item.get('storePath')}")
    for name, item in ((manifest.get("preparedBundle") or {}).get("files") or {}).items():
        path = Path(store_root) / str(item.get("storePath"))
        if not path.is_file():
            errors.append(f"missing prepared artifact {name}: {item.get('storePath')}")
        elif sha256_file(path) != item.get("sha256"):
            errors.append(f"prepared artifact hash mismatch: {name}")
    for arm, meta in (manifest.get("armBlobs") or {}).items():
        digest = str(meta.get("sha256"))
        data = blobs.get(digest)
        if data is None:
            errors.append(f"missing in-memory blob for {arm}")
        elif sha256_bytes(data) != digest:
            errors.append(f"in-memory blob hash mismatch for {arm}")
    if errors:
        raise RuntimeError("capture input verification failed: " + "; ".join(errors[:10]))


def _store_prepared_bundle(
    bundle_dir: Path,
    store_artifacts_dir: Path,
    prepared_bundle: dict,
) -> dict:
    stored = {}
    for name in sorted((bundle_dir).iterdir()):
        if not name.is_file():
            continue
        stored[name.name] = _write_artifact_file(store_artifacts_dir, name)
    return {
        "schemaVersion": "stage2-live-prepared-bundle-store-1",
        "sourceTreeSha256": prepared_bundle["treeSha256"],
        "files": stored,
    }


def _safe_invocation_metadata(
    *,
    refresh_info: dict,
    evidence: dict,
    rehearsal: bool,
    actual_serving: dict,
) -> dict:
    return {
        "refreshStartedAt": refresh_info["refresh_started_at"],
        "refreshFinishedAt": refresh_info["refresh_finished_at"],
        "refreshElapsedSeconds": refresh_info["refresh_elapsed_seconds"],
        "scheduledTipoffByCase": {
            str(case["caseId"]): parse_timestamp(
                case["targetScheduledTipoff"]).isoformat()
            for case in evidence["certified"]
        },
        "actualServingStartedAt": actual_serving["startedAt"],
        "actualServingFinishedAt": actual_serving["finishedAt"],
        "rehearsal": bool(rehearsal),
        "scoringVersion": evidence["scoring_version"],
        "scheduleRevision": (evidence["schedule_info"] or {}).get("revisionId"),
        "scheduleKnownFrom": (evidence["schedule_info"] or {}).get("knownFrom"),
        "snapshotIssued": (evidence["snapshot"] or {}).get("issued"),
        "sourceRefreshSummary": safe_source_summary(
            (refresh_info.get("response") or {}).get("sources") or {}),
    }


def run_prepare(args) -> dict:
    working_db = Path(args.working_db or DEFAULT_WORKING_DB)
    run_root = Path(args.run_root or (
        DEFAULT_ROOT / "working" / "refresh-runs"))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    source_db = working_db if working_db.exists() else MAIN_DB
    main_sha_before = sha256_file(MAIN_DB)
    summary = {
        "schemaVersion": "stage2-live-prepare-1",
        "status": "starting",
        "mode": "prepare",
        "startedAt": utc_now(),
        "workingDatabase": _relpath(working_db),
        "sourceDatabase": _relpath(source_db),
        "mainDatabaseSha256Before": main_sha_before,
    }
    try:
        with working_lock(working_db):
            refresh_info = refresh_isolated_database(source_db, run_dir)
            try:
                promoted_sha = promote_working_database(
                    refresh_info["db_path"], working_db)
                history_db = service.connect_readonly(
                    refresh_info["db_path"])
                try:
                    history_counts = aggregate_history_counts(history_db)
                finally:
                    history_db.close()
            finally:
                refresh_info["temp_dir"].cleanup()
        main_sha_after = sha256_file(MAIN_DB)
        if main_sha_after != main_sha_before:
            raise RuntimeError("main database changed during prepare")
        summary.update({
            "status": "completed",
            "finishedAt": utc_now(),
            "refresh": {
                "issuedAt": (refresh_info["response"] or {}).get("issuedAt"),
                "startedAt": refresh_info["refresh_started_at"],
                "finishedAt": refresh_info["refresh_finished_at"],
                "elapsedSeconds": refresh_info["refresh_elapsed_seconds"],
                "sourceSummary": safe_source_summary(
                    (refresh_info["response"] or {}).get("sources") or {}),
            },
            "sourceFetchLog": {
                "path": _relpath(refresh_info["fetch_log_path"]),
                "sha256": sha256_file(refresh_info["fetch_log_path"]),
                "entryCount": len(refresh_info["fetch_log"]),
                "failures": sum(
                    1 for entry in refresh_info["fetch_log"]
                    if entry.get("status") == "error"),
            },
            "workingDatabaseSha256After": promoted_sha,
            "mainDatabaseSha256After": main_sha_after,
            "historyCounts": history_counts,
        })
        write_json(run_dir / "prepare-summary.json", summary)
        return summary
    except Exception as error:
        summary.update({
            "status": "failed",
            "finishedAt": utc_now(),
            "error": _safe_error(error),
        })
        write_json(run_dir / "prepare-summary.json", summary)
        return summary


def _injury_evidence_at(db, origin: str) -> dict:
    editions = []
    try:
        rows = db.execute(
            "SELECT edition_id, source, published_at, observed_at, "
            "content_sha256, payload_sha256, report_date, game_count, "
            "matched_status_count, unmatched_status_count "
            "FROM injury_report_editions "
            "WHERE published_at <= ? AND observed_at <= ? "
            "ORDER BY observed_at, edition_id",
            (origin, origin),
        ).fetchall()
        for row in rows:
            editions.append({
                "editionId": row[0],
                "source": row[1],
                "publishedAt": row[2],
                "observedAt": row[3],
                "contentSha256": row[4],
                "payloadSha256": row[5],
                "reportDate": row[6],
                "gameCount": row[7],
                "matchedStatusCount": row[8],
                "unmatchedStatusCount": row[9],
            })
    except sqlite3.Error:
        editions = []
    try:
        sleeper_count = int(db.execute(
            "SELECT COUNT(*) FROM sleeper_injury_snapshots "
            "WHERE observed_at <= ?", (origin,)).fetchone()[0])
    except sqlite3.Error:
        sleeper_count = 0
    return {
        "knownAtOrigin": origin,
        "injuryReportEditions": editions,
        "sleeperInjurySnapshotCount": sleeper_count,
        "playerStatusValuesIncluded": False,
    }


def _subset_invoked(
    invoked: dict,
    final_cases: list[dict],
) -> dict:
    final_ids = {str(case["caseId"]) for case in final_cases}
    result = {}
    for arm, data in invoked.items():
        present_ids = [
            str(case_id) for case_id in data.get("presentCaseIds", [])
            if str(case_id) in final_ids
        ]
        source_present = [
            str(case_id) for case_id in data.get("presentCaseIds", [])]
        index = {
            case_id: position
            for position, case_id in enumerate(source_present)
        }
        rows = [index[case_id] for case_id in present_ids]
        missing = {
            str(case_id): detail
            for case_id, detail in (data.get("missing") or {}).items()
            if str(case_id) in final_ids
        }
        result[arm] = {
            **data,
            "presentCaseIds": present_ids,
            "draws": np.asarray(data["draws"], dtype=np.float64)[rows],
            "coverage": [data["coverage"][position] for position in rows],
            "seeds": [data["seeds"][position] for position in rows],
            "missing": missing,
        }
    return result


def _capture_labels(window: str, rehearsal: bool) -> dict:
    excluded = sorted(
        set(capture_dryrun.ALL_ARMS) - set(LINEUP))
    return {
        "artifactKind": (
            "stage2_prospective_capture_rehearsal"
            if rehearsal else "stage2_prospective_live_capture"),
        "dryRun": bool(rehearsal),
        "fixtureOnly": False,
        "rehearsalOnly": bool(rehearsal),
        "liveCapture": not rehearsal,
        "liveInputMetadata": True,
        "scoredEvidence": False,
        "authoritative": False,
        "releaseGateEvidence": False,
        "activationAllowed": False,
        "protectedOutcomesOpened": False,
        "outcomeValuesReported": False,
        "stage2PreCapture": False,
        "stage2Lineup": list(LINEUP),
        "stage2Lead": LEAD,
        "excludedLiveArms": excluded,
        "invokedArms": list(LINEUP),
        "notInvokedArms": excluded,
        "window": window,
        "label": (
            "Stage 2 prospective H24 capture. Frozen three-arm lineup "
            "(released comparator, direct fold-6, forest fold-6); forest leads. "
            "No activation and no outcome grading. Publication window is "
            "24h +/-30m from the origin-known scheduled tipoff and always "
            "before tipoff."
            if not rehearsal else
            "Stage 2 live-capture rehearsal with actual source metadata and "
            "the frozen three-arm lineup. Not official scored evidence and "
            "not activation. Publication timing may be rehearsal-simulated."
        ),
    }


def run_capture(args) -> dict:
    rehearsal = bool(args.rehearsal or args.window == "rehearsal")
    window = "rehearsal" if rehearsal else args.window
    if window not in ("confirmation", "holdout", "rehearsal"):
        raise ValueError(f"unsupported capture window: {window}")
    if not rehearsal and window not in WINDOWS:
        raise ValueError("live capture requires confirmation or holdout window")
    if not rehearsal and (
            args.origin or args.target_date or args.rehearsal_published_at):
        raise ValueError(
            "--origin, --target-date and --rehearsal-published-at are "
            "rehearsal-only options")

    working_db = Path(args.working_db or DEFAULT_WORKING_DB)
    if rehearsal:
        store_root = Path(args.store_root or (
            ROOT / "data/eval/20261228/stage2-live-capture-smoke/store"))
        run_root = Path(args.run_root or (
            ROOT / "data/eval/20261228/stage2-live-capture-smoke/runs"))
    else:
        store_root = Path(args.store_root or (DEFAULT_ROOT / window))
        run_root = Path(args.run_root or (DEFAULT_ROOT / "runs" / window))

    start_dt = datetime.now(timezone.utc)
    batch_date = None
    if not rehearsal:
        batch_date, freeze_floor = _batch_date_for_start(start_dt)
        window_start, window_end = WINDOWS[window]
        if not (window_start <= batch_date <= window_end):
            raise RuntimeError(
                f"batch date {batch_date} is outside the {window} window "
                f"{window_start}..{window_end}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    main_sha_before = sha256_file(MAIN_DB)
    summary = {
        "schemaVersion": "stage2-live-capture-run-1",
        "status": "starting",
        "mode": "capture",
        "window": window,
        "rehearsal": rehearsal,
        "batchDate": batch_date,
        "runDirectory": _relpath(run_dir),
        "storeRoot": _relpath(store_root),
        "workingDatabase": _relpath(working_db),
        "startedAt": start_dt.isoformat(),
        "mainDatabaseSha256Before": main_sha_before,
    }

    if not rehearsal:
        existing = _store_batch_capture(store_root, window, batch_date)
        if existing:
            summary.update({
                "status": "already_captured",
                "captureId": existing,
                "finishedAt": utc_now(),
            })
            write_json(run_dir / "run-summary.json", summary)
            return summary

    try:
        freeze = verify_candidate_freeze()
        code = build_code_hashes()
        if not rehearsal and code.get("dirtyCriticalFiles"):
            raise RuntimeError(
                "critical code has uncommitted changes: "
                + ", ".join(code["dirtyCriticalFiles"][:10]))
        summary["candidateFreeze"] = freeze
        summary["code"] = {
            "gitCommit": code.get("gitCommit"),
            "gitBranch": code.get("gitBranch"),
            "sha256": code.get("sha256"),
        }

        with working_lock(working_db):
            source_db = working_db if working_db.exists() else MAIN_DB
            summary["sourceDatabase"] = _relpath(source_db)
            refresh_info = refresh_isolated_database(source_db, run_dir)
            try:
                refreshed_sha = sha256_file(refresh_info["db_path"])
                promoted_sha = promote_working_database(
                    refresh_info["db_path"], working_db)
                finished_dt = parse_timestamp(
                    refresh_info["refresh_finished_at"])
                source_observation_times = [finished_dt] + [
                    parse_timestamp(entry["retrievedAt"])
                    for entry in refresh_info["fetch_log"]
                    if entry.get("retrievedAt")
                ]
                earliest_allowed_origin = max(source_observation_times)
                if rehearsal and args.origin:
                    origin_dt = parse_timestamp(args.origin)
                    if origin_dt < earliest_allowed_origin:
                        raise RuntimeError(
                            "rehearsal origin predates captured source "
                            "observations; this would leak later information")
                    freeze_basis = "rehearsal_explicit_origin"
                else:
                    origin_dt = max(
                        datetime.now(timezone.utc),
                        earliest_allowed_origin)
                    if not rehearsal and batch_date:
                        if origin_dt < freeze_floor:
                            origin_dt = freeze_floor
                        freeze_basis = (
                            "batch_midnight_after_precomputation"
                            if origin_dt == freeze_floor
                            else "refresh_completion")
                    elif rehearsal:
                        freeze_basis = "rehearsal_actual_clock"
                    else:
                        freeze_basis = "refresh_completion"
                    if (not rehearsal
                            and origin_dt > datetime.now(timezone.utc)):
                        time.sleep(max(0.0, (
                            origin_dt
                            - datetime.now(timezone.utc)).total_seconds()))
                        origin_dt = datetime.now(timezone.utc)
                origin = origin_dt.isoformat()
                source_age_seconds = max(
                    0.0,
                    (origin_dt - earliest_allowed_origin).total_seconds())
                if (not rehearsal and batch_date
                        and origin_dt.astimezone(timezone.utc).date().isoformat()
                        != batch_date):
                    raise RuntimeError(
                        "refresh completed outside the batch date")
                target_date = (
                    args.target_date if rehearsal and args.target_date
                    else origin_dt.astimezone(timezone.utc).date().isoformat())
                if not rehearsal:
                    window_start, window_end = WINDOWS[window]
                    if not (window_start <= target_date <= window_end):
                        raise RuntimeError(
                            f"target date {target_date} is outside the "
                            f"{window} window")

                build_db = service.connect(refresh_info["db_path"])
                try:
                    evidence = build_origin_cases(
                        build_db, origin=origin, target_date=target_date,
                        rehearsal=rehearsal)
                    history_counts = aggregate_history_counts(build_db)
                    injury_evidence = _injury_evidence_at(build_db, origin)
                finally:
                    try:
                        build_db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        build_db.commit()
                    except sqlite3.Error:
                        pass
                    build_db.close()

                pre_cases, _, _ = select_batch_cases(
                    evidence["certified"], origin=origin,
                    target_date=target_date)
                if not pre_cases:
                    raise RuntimeError(
                        "no origin-known H24 games in the next-day "
                        "00:00-00:30 UTC slate")
                pre_ids = [str(case["caseId"]) for case in pre_cases]
                expected_versions = {
                    "released_comparator": freeze["releasedModelVersion"],
                    "direct": freeze["directModelVersion"],
                    "forest": freeze["forestModelVersion"],
                }
                served = serve_cases(
                    pre_cases, refresh_info["db_path"],
                    verify_all=bool(args.verify_all),
                    model_versions=expected_versions)
                verification = served.get("verification") or []
                for arm in LINEUP:
                    if not served["invoked"][arm]["presentCaseIds"]:
                        raise RuntimeError(
                            f"{arm} produced no usable forecasts for the batch")
                present_released_count = len(
                    served["invoked"]["released_comparator"]["presentCaseIds"])
                expected_verify_count = (
                    present_released_count if args.verify_all
                    else min(2, present_released_count))
                if len(verification) != expected_verify_count:
                    raise RuntimeError(
                        "released direct production-path verification count "
                        f"{len(verification)} != expected "
                        f"{expected_verify_count}")
                if any(
                        not item.get("verified")
                        or not item.get("capturedScoreDrawsPresent")
                        or not item.get("capturedDrawsMatch")
                        for item in verification):
                    raise RuntimeError(
                        "released direct production-path verification failed")
                for arm, expected in expected_versions.items():
                    actual = served["invoked"][arm]["modelVersion"]
                    if actual != expected:
                        raise RuntimeError(
                            f"{arm} served model version {actual!r} does not "
                            f"match frozen version {expected!r}")

                if rehearsal and args.rehearsal_published_at:
                    publication_dt = parse_timestamp(
                        args.rehearsal_published_at)
                    publication_source = "rehearsal_simulated"
                else:
                    publication_dt = datetime.now(timezone.utc)
                    publication_source = (
                        "actual_rehearsal_clock" if rehearsal
                        else "actual_publication_clock")
                if publication_dt < origin_dt:
                    raise RuntimeError(
                        "publication time predates the frozen origin")
                published_at = publication_dt.isoformat()

                final_cases, final_checks, final_excluded = select_batch_cases(
                    evidence["certified"], origin=origin,
                    target_date=target_date,
                    publication_time=published_at)
                pre_id_set = set(pre_ids)
                final_cases = [
                    case for case in final_cases
                    if str(case["caseId"]) in pre_id_set
                ]
                if not final_cases:
                    raise RuntimeError(
                        "publication missed the H24 +/-30 minute window or "
                        "tipoff for every preselected game")
                final_game_ids = {
                    str(case["gameId"]) for case in final_cases}
                final_checks = [
                    item for item in final_checks
                    if str(item.get("gameId")) in final_game_ids
                ]
                invoked = _subset_invoked(
                    served["invoked"], final_cases)
                final_case_ids = {
                    str(case["caseId"]) for case in final_cases}
                verification_final = [
                    item for item in verification
                    if str(item.get("caseId")) in final_case_ids
                ]
                arm_present_counts = {
                    arm: len(invoked[arm]["presentCaseIds"])
                    for arm in invoked
                }
                arm_missing_counts = {
                    arm: len(final_cases) - arm_present_counts[arm]
                    for arm in invoked
                }

                schedule = evidence["schedule_info"] or {}
                enumeration = evidence["enumeration"] or {}
                identity_enum = enumeration.get("identity") or {}
                snapshot = evidence["snapshot"] or {}
                origin_evidence = {
                    "schedule": {
                        key: schedule.get(key) for key in (
                            "available", "authoritative", "source",
                            "revisionId", "knownFrom", "gameCount",
                            "approximations")
                    },
                    "identity": {
                        key: identity_enum.get(key) for key in (
                            "status", "source", "peopleCount",
                            "rosterAvailable", "rosterSnapshotIssuedAt",
                            "snapshotRevision", "snapshotDigest",
                            "strictPointInTime")
                    },
                    "originEnumerationStatus": enumeration.get("status"),
                    "originEnumerationAuthoritative": bool(
                        enumeration.get("authoritative")),
                    "certifiedCaseCount": len(evidence["certified"]),
                    "excludedNonForecastOpportunityCases": len(
                        evidence["excluded"]),
                    "scoringVersion": evidence["scoring_version"],
                    "scoringWeightsSha256": adapters.canonical_json_sha256(
                        evidence["weights"]),
                    "freeze": {
                        "origin": origin,
                        "rawSourceRetrievalLatest": (
                            earliest_allowed_origin.isoformat()),
                        "sourceAgeAtOriginSeconds": round(
                            source_age_seconds, 3),
                        "freezeBasis": freeze_basis,
                        "refreshStartedAt": (
                            refresh_info["refresh_started_at"]),
                        "refreshFinishedAt": (
                            refresh_info["refresh_finished_at"]),
                    },
                    "historyCounts": history_counts,
                    "injuryEvidence": injury_evidence,
                }

                generated_at = utc_now()
                scoring_payload = {
                    "schemaVersion": "stage2-scoring-snapshot-1",
                    "origin": origin,
                    "window": window,
                    "targetDate": target_date,
                    "leagueId": LEAGUE,
                    "season": SEASON,
                    "snapshotIssuedAt": snapshot.get("issued"),
                    "rosterId": evidence["snapshot_body"].get("rosterId"),
                    "scoringVersion": evidence["scoring_version"],
                    "scoringWeights": evidence["weights"],
                    "scoringWeightsSha256": adapters.canonical_json_sha256(
                        evidence["weights"]),
                    "source": "origin_known_snapshot",
                }
                identity_payload = _safe_snapshot_identity(
                    evidence["snapshot_body"])
                identity_payload["origin"] = origin
                identity_payload["window"] = window
                generated_sources = [
                    {
                        "sourceId": "generated:scoring_snapshot",
                        "category": "generated_scoring_snapshot",
                        "payload": scoring_payload,
                        "generatedAt": generated_at,
                        "projection": "scoringSnapshot",
                        "redaction": {
                            "outcomeBearing": False,
                            "excludedBranches": ["results", "forecasts"],
                        },
                    },
                    {
                        "sourceId": "generated:origin_identity_snapshot",
                        "category": "generated_origin_identity_snapshot",
                        "payload": identity_payload,
                        "generatedAt": generated_at,
                        "projection": "originIdentitySnapshot",
                        "redaction": {
                            "outcomeBearing": False,
                            "excludedBranches": [
                                "results", "forecasts", "forms", "validation"],
                        },
                    },
                    {
                        "sourceId": "generated:injury_evidence",
                        "category": "generated_injury_evidence",
                        "payload": injury_evidence,
                        "generatedAt": generated_at,
                        "projection": "injuryEvidenceMetadata",
                        "redaction": {
                            "outcomeBearing": False,
                            "playerStatusValuesIncluded": False,
                        },
                    },
                    {
                        "sourceId": "generated:source_fetch_log",
                        "category": "generated_source_fetch_log",
                        "payload": {
                            "schemaVersion": "stage2-live-source-fetch-log-1",
                            "startedAt": refresh_info["refresh_started_at"],
                            "finishedAt": refresh_info["refresh_finished_at"],
                            "entries": refresh_info["fetch_log"],
                        },
                        "generatedAt": generated_at,
                        "projection": "sourceFetchLog",
                        "redaction": {
                            "outcomeBearingBodiesRetained": False,
                        },
                    },
                ]

                free_before = _free_bytes(store_root)
                if free_before < int(args.min_free_bytes):
                    raise RuntimeError(
                        f"insufficient store capacity: available "
                        f"{free_before} bytes < required reserve "
                        f"{int(args.min_free_bytes)} bytes")
                source_bundle = _source_bundle(
                    run_dir,
                    store_root / "sources",
                    refresh_info["fetch_log"],
                    generated_sources=generated_sources,
                    extra_source_metadata={
                        "origin": origin,
                        "targetDate": target_date,
                        "window": window,
                        "scheduleRevision": schedule.get("revisionId"),
                        "scheduleKnownFrom": schedule.get("knownFrom"),
                        "snapshotIssued": snapshot.get("issued"),
                        "snapshotRevision": identity_enum.get(
                            "snapshotRevision"),
                        "scoringVersion": evidence["scoring_version"],
                        "scoringWeightsSha256": (
                            adapters.canonical_json_sha256(
                                evidence["weights"])),
                        "injuryEvidence": injury_evidence,
                    },
                )

                labels = _capture_labels(window, rehearsal)
                bundle_dir = run_dir / "bundle"
                prepared_manifest_payload = {
                    "schemaVersion": "stage2-live-prepared-feature-bundle-1",
                    "artifactKind": labels["artifactKind"] + "_prepared_bundle",
                    "labels": labels,
                    "window": window,
                    "targetDate": target_date,
                    "origin": origin,
                    "originMode": (
                        "rehearsal_explicit_origin"
                        if rehearsal and args.origin
                        else "actual_source_snapshot_freeze"),
                    "originEvidence": origin_evidence,
                    "sourceBundleSha256": source_bundle["sha256"],
                    "featureVersion": mf.FEATURE_VERSION,
                    "featureColumns": list(mf.FEATURE_COLUMNS),
                    "featureColumnsSha256": mf.feature_columns_sha256(),
                    "caseIdRule": "origin|targetDate|playerId|gameId",
                    "outcomeIdRule": "targetDate|gameId|playerId",
                    "outcomeSelection": {
                        "used": False,
                        "selectionInputs": [
                            "origin-known schedule revision",
                            "origin roster/team snapshot",
                            "origin-known scoring snapshot",
                            "origin-known injury evidence",
                            "point-in-time DB history available at origin",
                        ],
                    },
                    "summary": {
                        "caseCount": len(final_cases),
                        "caseCountsByTarget": dict(sorted(Counter(
                            str(case.get("targetDate"))
                            for case in final_cases).items())),
                        "playerCount": len({
                            str(case.get("playerId"))
                            for case in final_cases}),
                        "gameCount": len({
                            str(case.get("gameId"))
                            for case in final_cases}),
                    },
                    "code": {
                        "gitCommit": code.get("gitCommit"),
                        "sha256": code.get("sha256"),
                    },
                }
                capture_dryrun.assert_no_outcome_values(
                    prepared_manifest_payload)
                prepared_bundle = _write_prepared_bundle(
                    bundle_dir, final_cases, prepared_manifest_payload)
                prepared_store = _store_prepared_bundle(
                    bundle_dir, store_root / "artifacts", prepared_bundle)
                identity = _case_identity(final_cases)
                invocation_metadata = {
                    "actualServingStartedAt": served["startedAt"],
                    "actualServingFinishedAt": served["finishedAt"],
                    "refreshStartedAt": refresh_info["refresh_started_at"],
                    "refreshFinishedAt": refresh_info["refresh_finished_at"],
                    "refreshElapsedSeconds": (
                        refresh_info["refresh_elapsed_seconds"]),
                    "originFrozenAt": origin,
                    "publishedAt": published_at,
                    "publishedAtSource": publication_source,
                    "originMode": (
                        "rehearsal_explicit_origin"
                        if rehearsal and args.origin
                        else "actual_source_snapshot_freeze"),
                    "sourceObservationLatest": (
                        earliest_allowed_origin.isoformat()),
                    "sourceAgeAtOriginSeconds": round(
                        source_age_seconds, 3),
                    "sourceSnapshotFreezeBasis": freeze_basis,
                    "rehearsal": rehearsal,
                    "directProductionPathVerification": verification,
                    "verificationScope": "pre_selected_served_cases",
                    "directProductionPathVerificationFinalCaseCount": len(
                        verification_final),
                    "armPresentCaseCounts": arm_present_counts,
                    "armMissingCaseCounts": arm_missing_counts,
                    "modelVersions": {
                        arm: served["invoked"][arm]["modelVersion"]
                        for arm in invoked
                    },
                }
                manifest, blobs = build_capture_manifest(
                    identity=identity,
                    cases=final_cases,
                    invoked=invoked,
                    origin=origin,
                    target_date=target_date,
                    window=window,
                    published_at=published_at,
                    published_at_source=publication_source,
                    invocation_metadata=invocation_metadata,
                    source_bundle=source_bundle,
                    prepared_bundle=prepared_store,
                    code=code,
                    labels=labels,
                    h24_game_checks=final_checks,
                    excluded_games=final_excluded,
                    origin_evidence=origin_evidence,
                )

                if not rehearsal:
                    existing = _store_batch_capture(
                        store_root, window, batch_date)
                    if existing:
                        raise RuntimeError(
                            f"batch already captured as {existing}")
                _verify_store_inputs(store_root, manifest, blobs)
                main_sha_before_publication = sha256_file(MAIN_DB)
                if main_sha_before_publication != main_sha_before:
                    raise RuntimeError(
                        "main database changed during live capture")
                store = capture_dryrun.CaptureStore(store_root)
                publication = store.publish(
                    capture_dryrun.CaptureBatch(manifest, blobs))
                if publication.get("status") not in {
                        "published", "idempotent"}:
                    raise RuntimeError(
                        f"capture publication rejected: {publication}")
                published_event = next(
                    (event for event in reversed(store.events())
                     if event.get("captureId") == manifest["captureId"]
                     and event.get("event") in {
                         "published", "idempotent_recapture"}),
                    None,
                )
                manifest_path = (
                    store_root / "captures"
                    / f"{manifest['captureId']}.json")
                manifest_sha = sha256_file(manifest_path)
                free_after = _free_bytes(store_root)

                serving_summary = {
                    "schemaVersion": "stage2-live-serving-summary-1",
                    "labels": labels,
                    "origin": origin,
                    "targetDate": target_date,
                    "publishedAt": published_at,
                    "publishedAtSource": publication_source,
                    "caseCount": len(final_cases),
                    "armCoverage": {
                        arm: dict(sorted(Counter(
                            str(coverage.get("status"))
                            for coverage in invoked[arm]["coverage"]).items()))
                        for arm in invoked
                    },
                    "armModelVersions": {
                        arm: invoked[arm]["modelVersion"]
                        for arm in invoked
                    },
                    "armPresentCaseCounts": arm_present_counts,
                    "armMissingCaseCounts": arm_missing_counts,
                    "verificationFinalCaseCount": len(verification_final),
                    "verification": verification,
                    "missingReasonCounts": (
                        manifest["counts"].get("missingReasonCounts") or {}),
                    "preServedGames": sorted({
                        str(case["gameId"]) for case in pre_cases}),
                    "finalGames": sorted(final_game_ids),
                    "excludedGameCount": len(final_excluded),
                    "publishedToCaptureStore": True,
                    "officialStorePublication": not rehearsal,
                }
                write_json(
                    run_dir / "serving-summary.json", serving_summary)
                main_sha_after = sha256_file(MAIN_DB)
                main_unchanged = main_sha_after == main_sha_before
                summary.update({
                    "status": "completed",
                    "finishedAt": utc_now(),
                    "origin": origin,
                    "targetDate": target_date,
                    "publishedAt": published_at,
                    "publishedAtSource": publication_source,
                    "captureId": manifest["captureId"],
                    "caseCount": len(final_cases),
                    "gameCount": len(final_game_ids),
                    "playerCount": len({
                        str(case["playerId"]) for case in final_cases}),
                    "storePublication": publication,
                    "publishedEvent": published_event,
                    "manifestPath": _relpath(manifest_path),
                    "manifestSha256": manifest_sha,
                    "sourceBundleSha256": source_bundle["sha256"],
                    "preparedBundle": prepared_store,
                    "refresh": {
                        "issuedAt": (
                            refresh_info["response"] or {}).get("issuedAt"),
                        "startedAt": refresh_info["refresh_started_at"],
                        "finishedAt": refresh_info["refresh_finished_at"],
                        "elapsedSeconds": (
                            refresh_info["refresh_elapsed_seconds"]),
                        "sourceSummary": safe_source_summary(
                            (refresh_info["response"] or {}).get(
                                "sources") or {}),
                    },
                    "sourceFetchLog": {
                        "path": _relpath(refresh_info["fetch_log_path"]),
                        "sha256": sha256_file(
                            refresh_info["fetch_log_path"]),
                        "entryCount": len(refresh_info["fetch_log"]),
                        "failures": sum(
                            1 for entry in refresh_info["fetch_log"]
                            if entry.get("status") == "error"),
                        "rawOutcomeBearingBodiesRetained": False,
                    },
                    "mainDatabaseSha256After": main_sha_after,
                    "mainDatabaseUnchanged": main_unchanged,
                    "workingDatabaseSha256": promoted_sha,
                    "refreshedIsolatedDatabaseSha256": refreshed_sha,
                    "refreshedIsolatedDatabaseRetained": False,
                    "storeCapacity": {
                        "freeBytesBefore": free_before,
                        "freeBytesAfter": free_after,
                        "minimumReserveBytes": int(args.min_free_bytes),
                    },
                    "originEvidence": origin_evidence,
                    "sourceFreeze": origin_evidence.get("freeze"),
                    "h24ExcludedGameCount": len(final_excluded),
                    "armPresentCaseCounts": arm_present_counts,
                    "armMissingCaseCounts": arm_missing_counts,
                    "verificationFinalCaseCount": len(verification_final),
                    "verification": verification,
                    "labels": labels,
                })
                write_json(run_dir / "run-summary.json", summary)
                return summary
            finally:
                refresh_info["temp_dir"].cleanup()
    except Exception as error:
        summary.update({
            "status": "failed",
            "finishedAt": utc_now(),
            "error": _safe_error(error),
        })
        write_json(run_dir / "run-summary.json", summary)
        return summary


def run_prepare_main(args) -> int:
    summary = run_prepare(args)
    print(json.dumps({
        "mode": "prepare",
        "status": summary.get("status"),
        "workingDatabase": summary.get("workingDatabase"),
        "refreshElapsedSeconds": (
            (summary.get("refresh") or {}).get("elapsedSeconds")),
        "workingDatabaseSha256After": summary.get(
            "workingDatabaseSha256After"),
        "mainDatabaseSha256After": summary.get("mainDatabaseSha256After"),
        "error": summary.get("error"),
    }, indent=2, sort_keys=True))
    return 0 if summary.get("status") == "completed" else 1


def run_capture_main(args) -> int:
    summary = run_capture(args)
    print(json.dumps({
        "mode": "capture",
        "status": summary.get("status"),
        "window": summary.get("window"),
        "origin": summary.get("origin"),
        "targetDate": summary.get("targetDate"),
        "publishedAt": summary.get("publishedAt"),
        "publishedAtSource": summary.get("publishedAtSource"),
        "captureId": summary.get("captureId"),
        "caseCount": summary.get("caseCount"),
        "gameCount": summary.get("gameCount"),
        "storeRoot": summary.get("storeRoot"),
        "manifestPath": summary.get("manifestPath"),
        "error": summary.get("error"),
    }, indent=2, sort_keys=True))
    return 0 if summary.get("status") in {
        "completed", "already_captured"} else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("prepare", "capture"), default="capture",
        help="prepare only refreshes the private lineage DB; capture also "
             "builds, serves and publishes a batch",
    )
    parser.add_argument(
        "--window", choices=("confirmation", "holdout", "rehearsal"),
        default="confirmation",
    )
    parser.add_argument(
        "--rehearsal", action="store_true",
        help="run a labelled rehearsal; never publishes to an official store",
    )
    parser.add_argument("--working-db", type=Path, default=None)
    parser.add_argument("--store-root", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument(
        "--origin", default=None,
        help="rehearsal-only explicit origin timestamp",
    )
    parser.add_argument(
        "--target-date", default=None,
        help="rehearsal-only explicit target date",
    )
    parser.add_argument(
        "--rehearsal-published-at", default=None,
        help="rehearsal-only simulated publication timestamp",
    )
    parser.add_argument(
        "--verify-all", action="store_true",
        help="run direct production-path verification for every served case",
    )
    parser.add_argument(
        "--min-free-bytes", type=int, default=1024 ** 3,
        help="refuse publication when the store filesystem has less free space",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.mode == "prepare":
            return run_prepare_main(args)
        return run_capture_main(args)
    except Exception as error:
        print(json.dumps({
            "mode": args.mode,
            "status": "failed",
            "error": _safe_error(error),
        }, indent=2, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
