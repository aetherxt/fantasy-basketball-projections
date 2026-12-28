#!/usr/bin/env python3
"""Stage 2 live-input rehearsal (metadata-only, history through 2026-12-15).

Fetches *current* official NBA schedule metadata and Sleeper league/roster/
player metadata, inserts them into an isolated temporary copy of the main DB
(history truncated to 2026-12-15), enumerates the origin-known universe for a
future target window, builds 283-column feature cases, and serves a tiny
bounded subset through the existing Stage 2 adapters.

It does NOT fetch NBA box scores, finals, results or any confirmation/holdout
outcome.  It does NOT write the main DB and does NOT publish to the official
capture store.  Everything is labelled rehearsal/fixture-only.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()
for _path in (ROOT, SCRIPT_PATH.parent, ROOT / "implementation/scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import stage2_origin_source_adapter_20261228 as source_adapter  # noqa: E402
import stage2_serving_adapters_20261228 as adapters  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402
from fantasy_projections import schedule as schedule_model  # noqa: E402
from fantasy_projections import sources  # noqa: E402

MAIN_DB = ROOT / "data/player-projections.sqlite3"
LEAGUE = "1411448359499075584"
USERNAME = "aetherxt"
HISTORY_CUTOFF = "2026-12-15"
TARGET_START = "2027-01-04"
TARGET_END = "2027-01-05"
OUTPUT_ROOT = ROOT / "data/eval/20261228/stage2-live-input-rehearsal"
SERVE_CASES_PER_TARGET = 3

NBA_SCHEDULE_URL = sources.NBA + "/staticData/scheduleLeagueV2_1.json"
SLEEPER_USER_URL = f"{sources.SLEEPER}/user/{quote(USERNAME, safe='')}"
SLEEPER_LEAGUE_URL = f"{sources.SLEEPER}/league/{LEAGUE}"
SLEEPER_ROSTERS_URL = f"{sources.SLEEPER}/league/{LEAGUE}/rosters"
SLEEPER_PLAYERS_URL = f"{sources.SLEEPER}/players/nba"

LABELS = {
    "artifactKind": "stage2_live_input_rehearsal",
    "dryRun": True,
    "fixtureOnly": True,
    "rehearsalOnly": True,
    "liveInputMetadata": True,
    "liveCapture": False,
    "scoredEvidence": False,
    "authoritative": False,
    "releaseGateEvidence": False,
    "activationAllowed": False,
    "developmentOnly": True,
    "protectedWindowsTouched": False,
    "historyCutoff": HISTORY_CUTOFF,
    "label": (
        "Stage 2 live-input rehearsal. Current official NBA schedule metadata "
        "and Sleeper metadata were fetched for rehearsal only; main DB history "
        "is limited to 2026-12-15 and no box scores/finals/outcomes were "
        "fetched. Not live capture, not scored evidence and not activation."
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_metadata(url: str) -> tuple[bytes, dict]:
    started = utc_now()
    raw = sources.http_bytes(url)
    finished = utc_now()
    return raw, {
        "url": url,
        "retrievedAtStart": started,
        "retrievedAt": finished,
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "status": "ok",
    }


def save_raw_gz(path: Path, raw: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    return {
        "savedPath": adapters._relpath(path),
        "savedBytes": path.stat().st_size,
        "savedSha256": source_adapter.sha256_file(path),
    }


def _table_exists(db: sqlite3.Connection, table: str) -> bool:
    return bool(db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone())


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {str(row[1]) for row in db.execute(f"PRAGMA table_info({table})")}
    except sqlite3.Error:
        return set()


def _delete(db: sqlite3.Connection, table: str, where: str, params: tuple) -> int:
    if not _table_exists(db, table):
        return 0
    cursor = db.execute(f"DELETE FROM {table} WHERE {where}", params)
    return int(cursor.rowcount or 0)


def copy_main_db_and_truncate(destination: Path, cutoff: str) -> dict:
    """Copy main DB read-only, then truncate all history after ``cutoff``."""
    if destination.exists():
        destination.unlink()
    source = sqlite3.connect(f"file:{MAIN_DB}?mode=ro", uri=True)
    try:
        source.execute("PRAGMA query_only = ON")
        target = sqlite3.connect(str(destination))
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    db = sqlite3.connect(str(destination))
    deleted: dict[str, int] = {}
    try:
        # Outcome/history rows.  Date-keyed tables use the date prefix; revision
        # tables also reject rows first known after the cutoff.
        # The cutoff is a *game-date* history boundary: historical rows dated
        # through 2026-12-15 are kept even when they were imported/finalized
        # later (their known_from is still before the future rehearsal origin).
        deleted["appearances"] = _delete(
            db, "appearances", "date > ?", (cutoff,))
        deleted["appearance_revisions"] = _delete(
            db, "appearance_revisions", "date > ?", (cutoff,))
        deleted["appearance_coverage"] = _delete(
            db, "appearance_coverage",
            "substr(first_known_from,1,10) > ?", (cutoff,))
        deleted["team_game_revisions"] = _delete(
            db, "team_game_revisions", "date > ?", (cutoff,))
        if _table_exists(db, "team_game_availability") and "known_from" in _columns(db, "team_game_availability"):
            deleted["team_game_availability"] = _delete(
                db, "team_game_availability",
                "substr(known_from,1,10) > ?", (cutoff,))
        if _table_exists(db, "team_games"):
            remove = []
            for game, team, body in db.execute("SELECT game, team, body FROM team_games"):
                payload = replay.unpack(body)
                if str(payload.get("date", ""))[:10] > cutoff:
                    remove.append((str(game), str(team)))
            for game, team in remove:
                db.execute("DELETE FROM team_games WHERE game=? AND team=?", (game, team))
            deleted["team_games"] = len(remove)
        if _table_exists(db, "role_events"):
            deleted["role_events"] = _delete(
                db, "role_events", "effective_date > ?", (cutoff,))
        if _table_exists(db, "opportunity_features"):
            deleted["opportunity_features"] = _delete(
                db, "opportunity_features", "date > ?", (cutoff,))
        deleted["snapshots"] = _delete(
            db, "snapshots", "substr(issued,1,10) > ?", (cutoff,))
        deleted["schedule_revisions"] = _delete(
            db, "schedule_revisions", "substr(known_from,1,10) > ?", (cutoff,))
        if _table_exists(db, "injury_report_editions"):
            deleted["injury_report_editions"] = _delete(
                db, "injury_report_editions",
                "substr(published_at,1,10) > ?", (cutoff,))
            for table in (
                "injury_report_edition_games", "injury_report_player_statuses",
                "injury_report_team_submissions", "injury_report_unmatched_statuses",
                "injury_report_edition_conflicts", "injury_report_edition_observations",
                "injury_report_edition_rejections", "injury_report_clears",
            ):
                if _table_exists(db, table) and "edition_id" in _columns(db, table):
                    db.execute(
                        f"DELETE FROM {table} WHERE edition_id NOT IN "
                        "(SELECT edition_id FROM injury_report_editions)"
                    )
        if _table_exists(db, "sleeper_injury_snapshots"):
            deleted["sleeper_injury_snapshots"] = _delete(
                db, "sleeper_injury_snapshots",
                "substr(observed_at,1,10) > ?", (cutoff,))
        if _table_exists(db, "form_states"):
            deleted["form_states"] = _delete(
                db, "form_states", "substr(as_of,1,10) > ?", (cutoff,))
        db.commit()
        remaining = {
            "appearances": db.execute("SELECT COUNT(*) FROM appearances").fetchone()[0],
            "appearancesMaxDate": db.execute("SELECT MAX(date) FROM appearances").fetchone()[0],
            "team_games": db.execute("SELECT COUNT(*) FROM team_games").fetchone()[0],
            "snapshots": db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0],
            "schedule_revisions": db.execute(
                "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0],
        }
    finally:
        db.close()
    return {
        "historyCutoff": cutoff,
        "deletedRows": deleted,
        "remaining": remaining,
        "source": "read-only backup of main DB",
    }


def build_people(db: sqlite3.Connection, parsed_schedule: dict,
                 directory: dict, cutoff: str) -> tuple[dict, dict]:
    names = sources.player_directory()
    teams = parsed_schedule.get("teams") or {}
    games = parsed_schedule.get("games") or []
    season_start = min(
        (str(game.get("date"))[:10] for game in games if game.get("date")),
        default=cutoff,
    )
    latest: dict[str, str] = {}
    for (body,) in db.execute(
        "SELECT body FROM appearances WHERE date <= ? ORDER BY date, game",
        (cutoff,),
    ):
        row = replay.unpack(body)
        if float(row.get("min") or 0) > 0 and str(row.get("date", ""))[:10] >= season_start:
            latest[str(row["player"])] = row.get("team")
    people, by_sleeper = sources.build_identity(directory, names, latest, teams)
    team_ids = {abbr: tid for tid, abbr in teams.items()}
    for person in people.values():
        tid = team_ids.get(person.get("team"))
        if tid is not None:
            person["nbaTeamId"] = str(tid)
    return people, by_sleeper


def choose_roster(rosters: list[dict], user_id: str) -> str:
    chosen = [
        row for row in rosters
        if str(row.get("owner_id")) == str(user_id)
        or str(user_id) in (row.get("co_owners") or [])
    ]
    if not chosen:
        raise ValueError("no Sleeper roster belongs to the configured username")
    return str(chosen[0]["roster_id"])


def insert_live_metadata(db: sqlite3.Connection, *, schedule_raw_bytes: bytes,
                         settings: dict, people: dict, roster_id: str,
                         retrieved_at: str) -> dict:
    parsed = schedule_model.parse_nba_schedule(json.loads(schedule_raw_bytes))
    revision = schedule_model.store_schedule_revision(
        db,
        parsed,
        source="nba_official_schedule",
        known_from=retrieved_at,
        season="2026",
    )
    weights = {key: float(value) for key, value in settings["scoring_settings"].items()}
    unsupported = sorted(
        key for key, value in weights.items()
        if value and key not in model_module.SUPPORTED
    )
    if unsupported:
        raise ValueError("unsupported nonzero Sleeper scoring rules: " + ", ".join(unsupported))
    scoring_version = model_module.scoring_version(weights)
    snapshot_body = {
        "schemaVersion": 1,
        "modelVersion": model_module.VERSION,
        "scoringVersion": scoring_version,
        "scoringWeights": weights,
        "season": "2026",
        "leagueId": LEAGUE,
        "issuedAt": retrieved_at,
        "people": people,
    }
    db.execute(
        "INSERT INTO snapshots(league, roster, issued, body) VALUES (?,?,?,?)",
        (LEAGUE, roster_id, retrieved_at, replay.pack(snapshot_body)),
    )
    db.commit()
    return {
        "scheduleRevision": revision,
        "parsedSchedule": parsed,
        "weights": weights,
        "scoringVersion": scoring_version,
        "snapshotIssued": retrieved_at,
        "snapshotRoster": roster_id,
        "peopleCount": len(people),
    }


def earliest_tipoff_for_target(parsed_schedule: dict, target_day: str) -> str | None:
    games = [
        game for game in parsed_schedule.get("games") or []
        if str(game.get("date"))[:10] == target_day
        and int(game.get("status") or 0) == 1
        and game.get("tipoff")
        and not game.get("postponed")
    ]
    if not games:
        return None
    earliest = min(replay.parse_timestamp(game["tipoff"]) for game in games)
    return (earliest - timedelta(hours=24)).astimezone(timezone.utc).isoformat()


def _target_days(start: str, end: str) -> list[str]:
    start_day = date.fromisoformat(str(start)[:10])
    end_day = date.fromisoformat(str(end)[:10])
    if end_day < start_day:
        raise ValueError("target end is before target start")
    days = []
    current = start_day
    while current <= end_day:
        days.append(current.isoformat())
        current += timedelta(days=1)
    return days


def build_live_rehearsal(output_root: Path) -> dict:
    if output_root.exists():
        raise FileExistsError(f"output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    sources_dir = output_root / "sources"
    bundle_dir = output_root / "bundle"
    serving_dir = output_root / "serving"
    sources_dir.mkdir()
    bundle_dir.mkdir()
    serving_dir.mkdir()

    # --- Live metadata fetch (metadata only) ----------------------------
    fetched = {}
    raw_payloads = {}
    for name, url in (
        ("nbaSchedule", NBA_SCHEDULE_URL),
        ("sleeperUser", SLEEPER_USER_URL),
        ("sleeperLeague", SLEEPER_LEAGUE_URL),
        ("sleeperRosters", SLEEPER_ROSTERS_URL),
        ("sleeperPlayers", SLEEPER_PLAYERS_URL),
    ):
        raw, record = fetch_metadata(url)
        raw_payloads[name] = raw
        saved = save_raw_gz(sources_dir / f"{name}.json.gz", raw)
        fetched[name] = {**record, **saved}
    parsed_schedule = schedule_model.parse_nba_schedule(json.loads(raw_payloads["nbaSchedule"]))
    settings = json.loads(raw_payloads["sleeperLeague"])
    rosters = json.loads(raw_payloads["sleeperRosters"])
    players_directory = json.loads(raw_payloads["sleeperPlayers"])
    user = json.loads(raw_payloads["sleeperUser"])
    user_id = str(user.get("user_id") or "")
    if not user_id:
        raise ValueError("Sleeper username lookup returned no user_id")
    roster_id = choose_roster(rosters, user_id)
    metadata_retrieved_at = max(record["retrievedAt"] for record in fetched.values())
    metadata_retrieved_at = replay.iso_timestamp(metadata_retrieved_at)

    # --- Isolated DB copy: history only through 2026-12-15 --------------
    temp_dir = tempfile.TemporaryDirectory(prefix="stage2-live-input-db-")
    isolated_db = Path(temp_dir.name) / "isolated.sqlite3"
    truncation = copy_main_db_and_truncate(isolated_db, HISTORY_CUTOFF)
    db = sqlite3.connect(str(isolated_db))
    try:
        people, by_sleeper = build_people(
            db, parsed_schedule, players_directory, HISTORY_CUTOFF)
        live_metadata = insert_live_metadata(
            db,
            schedule_raw_bytes=raw_payloads["nbaSchedule"],
            settings=settings,
            people=people,
            roster_id=roster_id,
            retrieved_at=metadata_retrieved_at,
        )
        builder = mf.FeatureDatasetBuilder(
            db=db,
            league=LEAGUE,
            season="2026",
            roster=None,
            scoring_weights="origin_snapshot",
            include_optional=False,
        )
        target_days = _target_days(TARGET_START, TARGET_END)
        all_cases: list[dict] = []
        origin_records: list[dict] = []
        for target_day in target_days:
            origin = earliest_tipoff_for_target(parsed_schedule, target_day)
            if not origin:
                origin_records.append({
                    "targetDate": target_day,
                    "origin": None,
                    "status": "no_scheduled_target_games",
                    "cases": 0,
                })
                continue
            evidence = builder.evidence_for_origin(origin, target_date=target_day)
            enumeration = mf.enumerate_origin_universe(evidence, target_date=target_day)
            cases = builder.build_origin_universe_cases(
                origin=origin,
                target_date=target_day,
                evidence=evidence,
            )
            certified_cases = []
            excluded_cases = []
            for case in cases:
                if case.get("caseUniverse", {}).get("forecastOpportunity"):
                    certified_cases.append(case)
                else:
                    excluded_cases.append({
                        "caseId": str(case.get("caseId")),
                        "playerId": str(case.get("playerId")),
                        "gameId": str(case.get("gameId")),
                        "coverageReasons": list(
                            (case.get("coverage") or {}).get("reasons") or []),
                        "universeReasons": list(
                            (case.get("caseUniverse") or {}).get("reasons") or []),
                    })
            cases = certified_cases
            origin_source = {
                "mode": "live_input_rehearsal",
                "fixtureOnly": True,
                "rehearsalOnly": True,
                "liveInputMetadata": True,
                "outcomesUsedForSelection": False,
                "historyCutoff": HISTORY_CUTOFF,
                "metadataRetrievedAt": metadata_retrieved_at,
                "sourceUrls": {name: record["url"] for name, record in fetched.items()},
                "sourceSha256": {name: record["sha256"] for name, record in fetched.items()},
                "scheduleRevision": (enumeration.get("schedule") or {}).get("revisionId"),
                "scheduleKnownFrom": (enumeration.get("schedule") or {}).get("knownFrom"),
                "snapshotRevision": (enumeration.get("identity") or {}).get("snapshotRevision"),
                "snapshotIssuedAt": (enumeration.get("identity") or {}).get("rosterSnapshotIssuedAt"),
                "originEnumerationStatus": enumeration.get("status"),
                "opportunityCount": len(enumeration.get("opportunities") or []),
            }
            for case in cases:
                case["originSource"] = copy.deepcopy(origin_source)
            all_cases.extend(cases)
            origin_records.append({
                "targetDate": target_day,
                "origin": origin,
                "status": enumeration.get("status"),
                "authoritative": bool(enumeration.get("authoritative")),
                "reasons": list(enumeration.get("reasons") or []),
                "opportunities": len(enumeration.get("opportunities") or []),
                "certifiedCases": len(cases),
                "excludedNonForecastOpportunityCases": len(excluded_cases),
                "excludedCaseReasons": dict(sorted(Counter(
                    reason for item in excluded_cases
                    for reason in (item.get("universeReasons") or item.get("coverageReasons") or ["unknown"])
                ).items())),
                "schedule": copy.deepcopy(enumeration.get("schedule") or {}),
                "identity": copy.deepcopy(enumeration.get("identity") or {}),
            })
        all_cases.sort(key=lambda case: (
            str(case.get("targetDate")), str(case.get("origin")),
            str(case.get("gameId")), str(case.get("playerId")),
        ))
        if not all_cases:
            raise RuntimeError("live rehearsal produced zero origin-known cases")
        for case in all_cases:
            mf.validate_feature_case(case, context="live rehearsal case")
            if case.get("caseUniverse", {}).get("targetIdentificationSource") != \
                    "origin_known_player_game_universe":
                raise RuntimeError(
                    f"case {case.get('caseId')} not from origin-known universe")
            if not case.get("caseUniverse", {}).get("forecastOpportunity"):
                raise RuntimeError(f"case {case.get('caseId')} not a forecast opportunity")
            if len(case.get("features") or ()) != len(mf.FEATURE_COLUMNS):
                raise RuntimeError(f"case {case.get('caseId')} feature length mismatch")
        isolated_db_sha = source_adapter.sha256_file(isolated_db)
        isolated_db_record = {
            "sha256": isolated_db_sha,
            "historyCutoff": HISTORY_CUTOFF,
            "truncation": truncation,
            "mainDatabaseSourceSha256": source_adapter.sha256_file(MAIN_DB),
            "temporary": True,
            "retained": False,
        }
        bundle_manifest = {
            "schemaVersion": "stage2-live-input-rehearsal-bundle-1",
            "artifactKind": LABELS["artifactKind"],
            "labels": LABELS,
            "mode": "live_input_rehearsal",
            "originMode": "h24_earliest_tipoff_minus_24h",
            "originInput": None,
            "targetWindow": {"start": target_days[0], "end": target_days[-1]},
            "targetDates": target_days,
            "origins": sorted({
                record.get("origin") for record in origin_records if record.get("origin")
            }),
            "originUniverses": origin_records,
            "liveSources": {
                "fetched": fetched,
                "metadataRetrievedAt": metadata_retrieved_at,
                "sourceUrls": {name: record["url"] for name, record in fetched.items()},
                "sourceSha256": {name: record["sha256"] for name, record in fetched.items()},
                "note": (
                    "Only schedule and Sleeper metadata endpoints were fetched. "
                    "No NBA box score, final, result, play-by-play or injury PDF "
                    "endpoint was fetched."
                ),
            },
            "history": {
                "cutoff": HISTORY_CUTOFF,
                "source": "isolated main DB copy",
                "truncation": truncation,
                "isolatedDatabase": isolated_db_record,
                "outcomesAfterCutoffFetched": False,
            },
            "sourceAdapter": {
                "path": adapters._relpath(SCRIPT_PATH),
                "sha256": source_adapter.sha256_file(SCRIPT_PATH),
                "familyScript": adapters._relpath(
                    ROOT / "implementation/scripts/stage2_origin_source_adapter_20261228.py"),
            },
            "featureVersion": mf.FEATURE_VERSION,
            "featureColumnsVersion": mf.FEATURE_VERSION,
            "featureColumns": list(mf.FEATURE_COLUMNS),
            "featureColumnsSha256": mf.feature_columns_sha256(),
            "caseIdRule": "origin|targetDate|playerId|gameId",
            "outcomeIdRule": "targetDate|gameId|playerId",
            "outcomeSelection": {
                "used": False,
                "selectionInputs": [
                    "live official NBA schedule metadata",
                    "live Sleeper league/roster/player metadata",
                    "main DB history through 2026-12-15",
                    "origin-known scoring snapshot",
                ],
            },
            "summary": {
                "caseCount": len(all_cases),
                "caseCountsByTarget": dict(sorted(Counter(
                    str(case.get("targetDate")) for case in all_cases).items())),
                "excludedNonForecastOpportunityCases": sum(
                    int(record.get("excludedNonForecastOpportunityCases") or 0)
                    for record in origin_records),
                "playerCount": len({str(case.get("playerId")) for case in all_cases}),
                "gameCount": len({str(case.get("gameId")) for case in all_cases}),
                "originCount": len({str(case.get("origin")) for case in all_cases}),
                "nonAuthoritativeOrigins": sum(
                    1 for record in origin_records if not record.get("authoritative")),
                "livePeopleCount": live_metadata["peopleCount"],
                "sleeperActivePlayers": sum(
                    1 for player in players_directory.values()
                    if player.get("active") and player.get("team")),
            },
            "sourceCode": source_adapter._source_version_info(),
        }
        mf.write_feature_dataset(bundle_dir, all_cases, {}, manifest=bundle_manifest)
        bundle_files = {
            path.name: source_adapter.file_info(path)
            for path in sorted(bundle_dir.iterdir()) if path.is_file()
        }
        bundle_record = {
            "schemaVersion": "stage2-live-input-rehearsal-bundle-record-1",
            "bundleDirectory": adapters._relpath(bundle_dir),
            "manifest": adapters._relpath(bundle_dir / "manifest.json"),
            "caseCount": len(all_cases),
            "files": bundle_files,
            "bundleTreeSha256": adapters.canonical_json_sha256(bundle_files),
            "labels": LABELS,
        }
        source_adapter.write_json(bundle_dir / "source-adapter-bundle.json", bundle_record)

        # --- Serve a tiny bounded subset through Stage 2 adapters -------
        selected_by_target: dict[str, list[dict]] = {}
        for target_day in target_days:
            cases_for_day = sorted(
                (case for case in all_cases if str(case.get("targetDate")) == target_day),
                key=lambda case: str(case.get("caseId")),
            )
            usable = [
                case for case in cases_for_day
                if str((case.get("coverage") or {}).get("status")) == "usable"
            ]
            fallback = [
                case for case in cases_for_day
                if str((case.get("coverage") or {}).get("status")) != "usable"
            ]
            chosen = usable[:SERVE_CASES_PER_TARGET]
            if len(chosen) < SERVE_CASES_PER_TARGET:
                chosen.extend(fallback[:SERVE_CASES_PER_TARGET - len(chosen)])
            selected_by_target[target_day] = chosen
        selected = [case for cases in selected_by_target.values() for case in cases]
        serving_outputs: dict[str, list[dict]] = {
            "released_comparator": [], "direct": [], "forest": []
        }
        serving_verification = []
        serving_errors = []
        with adapters.open_isolated_released_adapter(
            isolated_db, database_copy=isolated_db
        ) as released:
            direct = adapters.DirectFold6Adapter()
            forest = adapters.ForestFold6Adapter()
            for case in selected:
                try:
                    released_output = released.predict_case(
                        case, draw_count=adapters.DRAW_COUNT, seed=case.get("seed"))
                    serving_outputs["released_comparator"].append(released_output)
                    serving_verification.append({
                        "caseId": str(case["caseId"]),
                        "directProductionPathVerification": released_output.get(
                            "metadata", {}).get("directProductionPathVerification"),
                    })
                    serving_outputs["direct"].append(
                        direct.predict_case(case, draw_count=adapters.DRAW_COUNT,
                                            seed=case.get("seed")))
                    serving_outputs["forest"].append(
                        forest.predict_case(case, draw_count=adapters.DRAW_COUNT,
                                            seed=case.get("seed")))
                except Exception as error:  # keep a bounded rehearsal diagnostic
                    serving_errors.append({
                        "caseId": str(case["caseId"]),
                        "arm": "all",
                        "errorType": type(error).__name__,
                        "error": str(error),
                    })
        predictions_path = serving_dir / "score-draws.npz"
        arrays = {}
        for arm, outputs in serving_outputs.items():
            if not outputs:
                continue
            draws = np.stack([
                np.asarray(output["scoreDraws"], dtype=np.float64)
                for output in outputs
            ])
            arrays[arm] = draws
        if arrays:
            np.savez_compressed(predictions_path, **arrays)
        serving_summary = {
            "schemaVersion": "stage2-live-input-rehearsal-serving-1",
            "labels": LABELS,
            "selectionRule": (
                f"per target date, first {SERVE_CASES_PER_TARGET} certified "
                "cases with origin-known feature coverage status usable sorted "
                "lexicographically; fill any shortfall from remaining certified "
                "cases. No outcomes used."
            ),
            "selectedCaseIds": [str(case["caseId"]) for case in selected],
            "drawCount": adapters.DRAW_COUNT,
            "arms": {
                arm: [
                    {
                        "caseId": str(case["caseId"]),
                        "modelVersion": output.get("modelVersion"),
                        "status": output.get("status"),
                        "coverage": output.get("coverage"),
                        "forecastBasis": output.get("forecastBasis"),
                    }
                    for case, output in zip(selected, outputs)
                ]
                for arm, outputs in serving_outputs.items()
            },
            "verification": serving_verification,
            "errors": serving_errors,
            "publishedToCaptureStore": False,
            "note": (
                "Bounded serving rehearsal only; no official/capture-store "
                "publication occurred."
            ),
        }
        source_adapter.write_json(serving_dir / "serving-summary.json", serving_summary)
    finally:
        db.close()
        temp_dir.cleanup()

    summary = {
        "schemaVersion": "stage2-live-input-rehearsal-1",
        "artifactKind": LABELS["artifactKind"],
        "labels": LABELS,
        "outputRoot": adapters._relpath(output_root),
        "bundleDirectory": adapters._relpath(bundle_dir),
        "caseCount": len(all_cases),
        "originUniverses": origin_records,
        "liveSources": {
            "fetched": fetched,
            "metadataRetrievedAt": metadata_retrieved_at,
            "sourceUrls": {name: record["url"] for name, record in fetched.items()},
            "sourceSha256": {name: record["sha256"] for name, record in fetched.items()},
        },
        "history": {
            "cutoff": HISTORY_CUTOFF,
            "truncation": truncation,
            "isolatedDatabase": {
                "sha256": isolated_db_sha,
                "temporary": True,
                "retained": False,
            },
            "mainDatabaseSourceSha256": source_adapter.sha256_file(MAIN_DB),
            "outcomesAfterCutoffFetched": False,
        },
        "serving": {
            "selectedCaseIds": [str(case["caseId"]) for case in selected],
            "errors": serving_errors,
            "publishedToCaptureStore": False,
            "summaryPath": adapters._relpath(serving_dir / "serving-summary.json"),
            "predictionsPath": adapters._relpath(predictions_path) if arrays else None,
        },
        "bundleManifest": source_adapter.file_info(bundle_dir / "manifest.json"),
        "bundleRecord": bundle_record,
        "script": {
            "path": adapters._relpath(SCRIPT_PATH),
            "sha256": source_adapter.sha256_file(SCRIPT_PATH),
        },
        "generatedAt": utc_now(),
    }
    source_adapter.write_json(output_root / "run-summary.json", summary)
    # Hash every retained file, excluding SHA256SUMS itself.
    lines = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{source_adapter.sha256_file(path)}  {path.relative_to(output_root)}")
    (output_root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)
    summary = build_live_rehearsal(args.output_root)
    print(json.dumps({
        "outputRoot": summary["outputRoot"],
        "caseCount": summary["caseCount"],
        "origins": [record.get("origin") for record in summary["originUniverses"]],
        "caseCountsByTarget": {
            record.get("targetDate"): record.get("certifiedCases")
            for record in summary["originUniverses"]
        },
        "excludedNonForecastOpportunityCases": sum(
            int(record.get("excludedNonForecastOpportunityCases") or 0)
            for record in summary["originUniverses"]),
        "historyCutoff": summary["history"]["cutoff"],
        "servingErrors": summary["serving"]["errors"],
        "servingSelected": len(summary["serving"]["selectedCaseIds"]),
        "publishedToCaptureStore": summary["serving"]["publishedToCaptureStore"],
        "bundleManifest": summary["bundleManifest"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
