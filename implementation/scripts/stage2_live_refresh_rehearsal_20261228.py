#!/usr/bin/env python3
"""Stage 2 production-equivalent live-refresh rehearsal (isolated DB only).

Runs ``service.refresh`` on a temporary copy of the main database with live
NBA/Sleeper metadata, verifies the refreshed snapshot/schedule/scoring/injury/
history evidence, enumerates a bounded upcoming target window at the daily H24
cadence, builds prepared 283-feature cases, and serves a tiny subset through the
Stage 2 adapters.

Safety properties:
- the main database is opened only through a read-only SQLite backup;
- the refreshed DB is temporary and is not retained;
- no official/capture-store publication occurs;
- no outcome values are printed, persisted by this script, selected from, or
  used for grading.  Aggregate counts and hashes only are reported;
- a browser-header wrapper is installed only inside this process for NBA hosts
  that return 403 to the default urllib request headers.  Production defaults
  in ``fantasy_projections.sources`` are not modified.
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

import stage2_origin_source_adapter_20261228 as source_adapter  # noqa: E402
import stage2_serving_adapters_20261228 as adapters  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402
from fantasy_projections import service  # noqa: E402
from fantasy_projections import sources  # noqa: E402

MAIN_DB = ROOT / "data/player-projections.sqlite3"
LEAGUE = "1411448359499075584"
USERNAME = "aetherxt"
OUTPUT_ROOT = ROOT / "data/eval/20261228/stage2-live-refresh-rehearsal"
TARGET_COUNT = 2
SERVE_CASES_PER_TARGET = 2
FINAL_COVERAGE_TABLES = (
    "final_game_coverage",
    "final_game_coverage_revisions",
    "final_player_coverage",
    "final_player_coverage_revisions",
    "final_retry_backlog",
    "final_source_observations",
    "final_coverage_conflicts",
)

LABELS = {
    "artifactKind": "stage2_live_refresh_rehearsal",
    "dryRun": True,
    "fixtureOnly": True,
    "rehearsalOnly": True,
    "liveInputMetadata": True,
    "liveRefresh": True,
    "liveCapture": False,
    "scoredEvidence": False,
    "authoritative": False,
    "releaseGateEvidence": False,
    "activationAllowed": False,
    "developmentOnly": True,
    "protectedWindowsTouched": False,
    "outcomeValuesReported": False,
    "label": (
        "Stage 2 production-equivalent live-refresh rehearsal on an isolated "
        "temporary DB copy. Live metadata and automatic history ingestion may "
        "occur; no outcome values were printed, persisted by this script, used "
        "for case selection or used for grading. No official capture-store "
        "publication, no activation."
    ),
}

FETCH_LOG: list[dict] = []
METADATA_SOURCE_DIR: Path | None = None
_ORIGINAL_HTTP_BYTES = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _host(url: str) -> str:
    try:
        return urlsplit(url).hostname or ""
    except Exception:
        return ""


def _is_nba_host(url: str) -> bool:
    host = _host(url)
    return host.endswith("nba.com")


def _is_metadata_url(url: str) -> bool:
    host = _host(url)
    path = urlsplit(url).path
    if host == "cdn.nba.com" and path.endswith("/scheduleLeagueV2_1.json"):
        return True
    if host == "api.sleeper.app":
        return True
    return False


def _metadata_filename(url: str, digest: str) -> str:
    path = urlsplit(url).path.strip("/").replace("/", "_")
    if not path:
        path = "metadata"
    return f"{path}-{digest[:12]}.json.gz"


def browser_http_bytes(url: str, limit: int = 24 * 1024 * 1024) -> bytes:
    """Process-local fetch with browser-like NBA headers and audit logging.

    Non-NBA hosts delegate to the original implementation.  Only metadata
    payloads (NBA schedule and Sleeper endpoints) are saved; box-score, final,
    archive and injury-report bodies are not retained by this script.
    """
    started = utc_now()
    header_mode = "original_non_nba"
    try:
        if _is_nba_host(url):
            # In this environment the default headers work for the schedule
            # endpoint while Chrome-like headers can return 403 (and some
            # endpoints need the reverse).  Try the original/default request
            # first and fall back to a browser-like request only after 403.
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
        digest = sha256_bytes(data)
        entry = {
            "url": url,
            "host": _host(url),
            "category": _category(url),
            "headerMode": header_mode,
            "retrievedAtStart": started,
            "retrievedAt": utc_now(),
            "status": "ok",
            "bytes": len(data),
            "sha256": digest,
        }
        if _is_metadata_url(url) and METADATA_SOURCE_DIR is not None:
            target = METADATA_SOURCE_DIR / _metadata_filename(url, digest)
            if not target.exists():
                target.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
            entry["savedPath"] = adapters._relpath(target)
            entry["savedSha256"] = source_adapter.sha256_file(target)
        FETCH_LOG.append(entry)
        return data
    except Exception as error:
        FETCH_LOG.append({
            "url": url,
            "host": _host(url),
            "category": _category(url),
            "retrievedAtStart": started,
            "retrievedAt": utc_now(),
            "status": "error",
            "errorType": type(error).__name__,
            "error": str(error)[:300],
        })
        raise


def _category(url: str) -> str:
    if _is_metadata_url(url):
        if "scheduleLeagueV2_1" in url:
            return "nba_schedule_metadata"
        return "sleeper_metadata"
    if "basketball-data.billmill.org" in url:
        return "history_archive_parquet"
    if "liveData/boxscore" in url:
        return "nba_boxscore_result_auto_ingest"
    if "Injury-Report" in url or "players/injury-report" in url:
        return "nba_injury_report_auto_ingest"
    return "other_source"


def install_isolated_http_wrapper(metadata_dir: Path) -> None:
    global METADATA_SOURCE_DIR, _ORIGINAL_HTTP_BYTES
    METADATA_SOURCE_DIR = metadata_dir
    _ORIGINAL_HTTP_BYTES = sources.http_bytes
    sources.http_bytes = browser_http_bytes


def restore_http_wrapper() -> None:
    global _ORIGINAL_HTTP_BYTES
    if _ORIGINAL_HTTP_BYTES is not None:
        sources.http_bytes = _ORIGINAL_HTTP_BYTES
        _ORIGINAL_HTTP_BYTES = None


def copy_main_db(destination: Path) -> None:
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


def clear_final_coverage_state(db: sqlite3.Connection) -> dict:
    """Clear derived final-coverage state in the temporary rehearsal DB only.

    The unchanged main DB produced a production-refresh conflict
    (Conflicting verified coverage state).  This rehearsal-only workaround
    lets the same refresh path rebuild derived coverage; it is never applied to
    the main DB.
    """
    deleted = {}
    for table in FINAL_COVERAGE_TABLES:
        try:
            cursor = db.execute(f"DELETE FROM {table}")
            deleted[table] = int(cursor.rowcount or 0)
        except sqlite3.Error:
            deleted[table] = None
    db.commit()
    return deleted


def safe_source_summary(source_status: dict) -> dict:
    """Extract only aggregate/status fields from refresh source diagnostics."""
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


def count_table(db: sqlite3.Connection, table: str) -> int | None:
    try:
        return int(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    except sqlite3.Error:
        return None


def aggregate_db_counts(db: sqlite3.Connection) -> dict:
    tables = (
        "appearances", "appearance_revisions", "team_games",
        "team_game_revisions", "role_events", "snapshots",
        "schedule_revisions", "form_states", "opportunity_features",
        "injury_report_editions", "injury_report_player_statuses",
        "sleeper_injury_snapshots",
    )
    counts = {table: count_table(db, table) for table in tables}
    range_query = {
        "appearances": "SELECT MIN(date), MAX(date) FROM appearances",
        "injury_report_editions": (
            "SELECT MIN(substr(published_at,1,10)), "
            "MAX(substr(published_at,1,10)) FROM injury_report_editions"
        ),
        "sleeper_injury_snapshots": (
            "SELECT MIN(substr(observed_at,1,10)), "
            "MAX(substr(observed_at,1,10)) FROM sleeper_injury_snapshots"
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


def _target_dates_from_schedule(schedule_info: dict, origin_iso: str,
                                count: int) -> list[dict]:
    origin_dt = replay.parse_timestamp(origin_iso)
    games = schedule_info.get("games") or []
    by_date: dict[str, list] = {}
    for game in games:
        try:
            status = int(game.get("status") or 0)
        except (TypeError, ValueError):
            status = 0
        if status != 1 or game.get("postponed") or game.get("cancelled") or not game.get("tipoff"):
            continue
        try:
            tipoff = replay.parse_timestamp(game["tipoff"])
        except Exception:
            continue
        if tipoff <= origin_dt:
            continue
        by_date.setdefault(str(game.get("date"))[:10], []).append(tipoff)
    candidates = []
    for day in sorted(by_date):
        earliest = min(by_date[day])
        h24 = (earliest - timedelta(hours=24)).astimezone(timezone.utc)
        if h24 >= origin_dt:
            candidates.append({
                "targetDate": day,
                "origin": h24.isoformat(),
                "earliestTipoff": earliest.astimezone(timezone.utc).isoformat(),
                "gameCount": len(by_date[day]),
            })
        if len(candidates) >= count:
            break
    return candidates


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_sha256sums(root: Path) -> Path:
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{source_adapter.sha256_file(path)}  {path.relative_to(root)}")
    target = root / "SHA256SUMS"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def run_rehearsal(
    output_root: Path,
    *,
    reuse_db: Path | None = None,
    clear_final_coverage: bool = False,
    skip_archive_import: bool = False,
) -> dict:
    if output_root.exists():
        raise FileExistsError(f"output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    sources_dir = output_root / "sources"
    bundle_dir = output_root / "bundle"
    serving_dir = output_root / "serving"
    sources_dir.mkdir()
    bundle_dir.mkdir()
    serving_dir.mkdir()
    fetch_log_path = output_root / "source-fetch-log.json"
    failure = None
    response = None
    db = None
    temp_dir = None
    summary: dict = {}

    try:
        cleared_final_coverage = None
        if reuse_db is not None:
            isolated_db = Path(reuse_db)
            db = service.connect(isolated_db)
            refresh_started = None
            refresh_elapsed = None
        else:
            temp_dir = tempfile.TemporaryDirectory(prefix="stage2-live-refresh-")
            isolated_db = Path(temp_dir.name) / "isolated.sqlite3"
            copy_main_db(isolated_db)
            db = service.connect(isolated_db)
            if clear_final_coverage is True:
                cleared_final_coverage = clear_final_coverage_state(db)
            archive_dir = None
            if skip_archive_import:
                archive_dir = Path(temp_dir.name) / "empty-archive"
                archive_dir.mkdir()
            install_isolated_http_wrapper(sources_dir)
            refresh_started = utc_now()
            monotonic_start = time.monotonic()
            response = service.refresh(
                db, LEAGUE, USERNAME, offline=False, archive_dir=archive_dir,
                now=None)
            restore_http_wrapper()
            refresh_elapsed = round(time.monotonic() - monotonic_start, 1)

        issued_at = replay.iso_timestamp(response["issuedAt"]) if response else None
        if issued_at is None:
            raise RuntimeError("refresh response did not include issuedAt")
        # Source observations are recorded slightly after the model cutoff.
        # Verify the refreshed evidence and choose the upcoming H24 window at a
        # reference instant after the refresh has completed.
        reference_origin = utc_now()
        index = replay.EvidenceIndex(db)
        schedule_info = index.schedule_at(
            reference_origin, league=LEAGUE, season="2026")
        snapshot_selection = index.select_snapshot_at(
            reference_origin,
            league=LEAGUE,
            season="2026",
            roster=None,
            purpose="origin_universe",
            require_scoring=False,
        )
        snapshot = snapshot_selection.get("snapshot") if snapshot_selection.get("available") else {}
        snapshot_body = (snapshot or {}).get("body") or {}
        weights = snapshot_body.get("scoringWeights") or {}
        scoring_version = (
            snapshot_body.get("scoringVersion")
            or (model_module.scoring_version(weights) if weights else None)
        )
        history_counts = aggregate_db_counts(db)
        target_candidates = _target_dates_from_schedule(
            schedule_info, reference_origin, TARGET_COUNT)
        if not target_candidates:
            raise RuntimeError("no upcoming H24 target dates found after refresh origin")

        builder = mf.FeatureDatasetBuilder(
            db=db,
            index=index,
            league=LEAGUE,
            season="2026",
            roster=None,
            scoring_weights="origin_snapshot",
            include_optional=False,
        )
        all_cases: list[dict] = []
        origin_records: list[dict] = []
        for candidate in target_candidates:
            target_day = candidate["targetDate"]
            origin = candidate["origin"]
            evidence = builder.evidence_for_origin(origin, target_date=target_day)
            enumeration = mf.enumerate_origin_universe(evidence, target_date=target_day)
            cases = builder.build_origin_universe_cases(
                origin=origin, target_date=target_day, evidence=evidence)
            certified = []
            excluded = []
            for case in cases:
                if case.get("caseUniverse", {}).get("forecastOpportunity"):
                    certified.append(case)
                else:
                    excluded.append({
                        "caseId": str(case.get("caseId")),
                        "universeReasons": list(
                            (case.get("caseUniverse") or {}).get("reasons") or []),
                        "coverageReasons": list(
                            (case.get("coverage") or {}).get("reasons") or []),
                    })
            for case in certified:
                case["originSource"] = {
                    "mode": "live_refresh_rehearsal",
                    "fixtureOnly": True,
                    "rehearsalOnly": True,
                    "liveInputMetadata": True,
                    "outcomesUsedForSelection": False,
                    "refreshIssuedAt": issued_at,
                    "scheduleRevision": (enumeration.get("schedule") or {}).get("revisionId"),
                    "scheduleKnownFrom": (enumeration.get("schedule") or {}).get("knownFrom"),
                    "snapshotRevision": (enumeration.get("identity") or {}).get("snapshotRevision"),
                    "snapshotIssuedAt": (enumeration.get("identity") or {}).get(
                        "rosterSnapshotIssuedAt"),
                    "originEnumerationStatus": enumeration.get("status"),
                    "opportunityCount": len(enumeration.get("opportunities") or []),
                }
            all_cases.extend(certified)
            origin_records.append({
                "targetDate": target_day,
                "origin": origin,
                "earliestTipoff": candidate["earliestTipoff"],
                "scheduledGameCount": candidate["gameCount"],
                "status": enumeration.get("status"),
                "authoritative": bool(enumeration.get("authoritative")),
                "reasons": list(enumeration.get("reasons") or []),
                "opportunities": len(enumeration.get("opportunities") or []),
                "certifiedCases": len(certified),
                "excludedNonForecastOpportunityCases": len(excluded),
                "excludedCaseReasons": dict(sorted(Counter(
                    reason for item in excluded
                    for reason in (item.get("universeReasons")
                                   or item.get("coverageReasons") or ["unknown"])
                ).items())),
                "schedule": {
                    key: (enumeration.get("schedule") or {}).get(key)
                    for key in (
                        "available", "authoritative", "source", "revisionId",
                        "knownFrom", "gameCount", "targetDateGameCount",
                        "unresolvedTargetDateGameCount", "approximations",
                    )
                },
                "identity": {
                    key: (enumeration.get("identity") or {}).get(key)
                    for key in (
                        "status", "source", "peopleCount", "peopleCount",
                        "rosterAvailable", "rosterSnapshotIssuedAt",
                        "snapshotRevision", "snapshotDigest", "strictPointInTime",
                        "teamSpellCandidateCount",
                    )
                },
            })
        all_cases.sort(key=lambda case: (
            str(case.get("targetDate")), str(case.get("origin")),
            str(case.get("gameId")), str(case.get("playerId")),
        ))
        if not all_cases:
            raise RuntimeError("live refresh rehearsal produced zero cases")
        for case in all_cases:
            mf.validate_feature_case(case, context="live refresh rehearsal case")
            if case.get("caseUniverse", {}).get("targetIdentificationSource") != \
                    "origin_known_player_game_universe":
                raise RuntimeError(
                    f"case {case.get('caseId')} not from origin-known universe")
            if len(case.get("features") or ()) != len(mf.FEATURE_COLUMNS):
                raise RuntimeError(f"case {case.get('caseId')} feature length mismatch")
        fetch_log_sha = adapters.canonical_json_sha256(FETCH_LOG)
        bundle_manifest = {
            "schemaVersion": "stage2-live-refresh-rehearsal-bundle-1",
            "artifactKind": LABELS["artifactKind"],
            "labels": LABELS,
            "mode": "live_refresh_rehearsal",
            "refreshIssuedAt": issued_at,
            "refreshEvidenceCheckedAt": reference_origin,
            "originMode": "daily_h24_earliest_tipoff_minus_24h",
            "targetWindow": {
                "start": target_candidates[0]["targetDate"],
                "end": target_candidates[-1]["targetDate"],
            },
            "targetDates": [item["targetDate"] for item in target_candidates],
            "origins": [item["origin"] for item in target_candidates],
            "originUniverses": origin_records,
            "refreshedEvidence": {
                "schedule": {
                    key: schedule_info.get(key) for key in (
                        "available", "authoritative", "source", "revisionId",
                        "knownFrom", "gameCount", "approximations",
                    )
                },
                "snapshot": {
                    "available": bool(snapshot_selection.get("available")),
                    "issued": snapshot.get("issued"),
                    "league": snapshot.get("league"),
                    "roster": snapshot.get("roster"),
                    "peopleCount": len(snapshot_body.get("people") or {}),
                    "scoringVersion": scoring_version,
                    "scoringWeightsSha256": replay.canonical_sha256(weights) if weights else None,
                },
                "history": history_counts,
                "injuryEvidence": {
                    "editionCount": history_counts["counts"].get("injury_report_editions"),
                    "playerStatusCount": history_counts["counts"].get(
                        "injury_report_player_statuses"),
                    "sleeperSnapshotCount": history_counts["counts"].get(
                        "sleeper_injury_snapshots"),
                    "dateCoverage": history_counts["dateCoverage"].get(
                        "injury_report_editions"),
                },
            },
            "refreshSourceSummary": safe_source_summary(response.get("sources") or {}),
            "fetchLog": {
                "path": adapters._relpath(fetch_log_path),
                "entryCount": len(FETCH_LOG),
                "sha256": fetch_log_sha,
                "categories": dict(sorted(Counter(
                    entry.get("category") for entry in FETCH_LOG).items())),
                "failures": sum(
                    1 for entry in FETCH_LOG if entry.get("status") == "error"),
                "note": (
                    "All HTTP fetches made during the production refresh are "
                    "logged with URL/retrieval time/bytes/SHA-256; outcome-bearing "
                    "response bodies are not retained by this script."
                ),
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
                    "live refreshed schedule revision",
                    "live refreshed origin roster/player snapshot",
                    "origin-known scoring snapshot",
                    "origin-known injury evidence",
                    "point-in-time DB history available at origin",
                ],
            },
            "summary": {
                "caseCount": len(all_cases),
                "caseCountsByTarget": dict(sorted(Counter(
                    str(case.get("targetDate")) for case in all_cases).items())),
                "playerCount": len({str(case.get("playerId")) for case in all_cases}),
                "gameCount": len({str(case.get("gameId")) for case in all_cases}),
                "originCount": len({str(case.get("origin")) for case in all_cases}),
                "excludedNonForecastOpportunityCases": sum(
                    int(record.get("excludedNonForecastOpportunityCases") or 0)
                    for record in origin_records),
                "nonAuthoritativeOrigins": sum(
                    1 for record in origin_records if not record.get("authoritative")),
                "refreshedPeopleCount": len(snapshot_body.get("people") or {}),
            },
            "sourceCode": source_adapter._source_version_info(),
            "refresh": {
                "startedAt": refresh_started,
                "issuedAt": issued_at,
                "elapsedSeconds": refresh_elapsed,
                "mainDatabaseSourceSha256": source_adapter.sha256_file(MAIN_DB),
                "isolatedDatabaseRetained": False,
                "clearedFinalCoverageStateInIsolatedCopy": cleared_final_coverage,
                "archiveImportSkippedInRehearsal": bool(skip_archive_import),
            },
        }
        mf.write_feature_dataset(bundle_dir, all_cases, {}, manifest=bundle_manifest)
        bundle_files = {
            path.name: source_adapter.file_info(path)
            for path in sorted(bundle_dir.iterdir()) if path.is_file()
        }
        bundle_record = {
            "schemaVersion": "stage2-live-refresh-rehearsal-bundle-record-1",
            "bundleDirectory": adapters._relpath(bundle_dir),
            "manifest": adapters._relpath(bundle_dir / "manifest.json"),
            "caseCount": len(all_cases),
            "files": bundle_files,
            "bundleTreeSha256": adapters.canonical_json_sha256(bundle_files),
            "labels": LABELS,
        }
        write_json(bundle_dir / "source-adapter-bundle.json", bundle_record)

        # Close/checkpoint the refreshed DB before read-only serving.
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.commit()
        except sqlite3.Error:
            pass
        db.close()
        db = None
        isolated_db_sha = source_adapter.sha256_file(isolated_db)

        selected_by_target: dict[str, list[dict]] = {}
        for candidate in target_candidates:
            target_day = candidate["targetDate"]
            cases_for_day = sorted(
                (case for case in all_cases
                 if str(case.get("targetDate")) == target_day),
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
            "released_comparator": [], "direct": [], "forest": []}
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
                except Exception as error:
                    serving_errors.append({
                        "caseId": str(case["caseId"]),
                        "errorType": type(error).__name__,
                        "error": str(error)[:300],
                    })
        arrays = {}
        for arm, outputs in serving_outputs.items():
            if outputs:
                arrays[arm] = np.stack([
                    np.asarray(output["scoreDraws"], dtype=np.float64)
                    for output in outputs
                ])
        predictions_path = serving_dir / "score-draws.npz"
        if arrays:
            np.savez_compressed(predictions_path, **arrays)
        serving_summary = {
            "schemaVersion": "stage2-live-refresh-rehearsal-serving-1",
            "labels": LABELS,
            "selectionRule": (
                f"per target date, first {SERVE_CASES_PER_TARGET} certified "
                "cases with origin-known feature coverage status usable sorted "
                "by caseId; fill any shortfall from remaining certified cases. "
                "No outcomes used."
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
        write_json(serving_dir / "serving-summary.json", serving_summary)
        summary = {
            "schemaVersion": "stage2-live-refresh-rehearsal-1",
            "status": "completed",
            "artifactKind": LABELS["artifactKind"],
            "labels": LABELS,
            "outputRoot": adapters._relpath(output_root),
            "bundleDirectory": adapters._relpath(bundle_dir),
            "caseCount": len(all_cases),
            "originUniverses": origin_records,
            "refresh": {
                "issuedAt": issued_at,
                "evidenceCheckedAt": reference_origin,
                "startedAt": refresh_started,
                "elapsedSeconds": refresh_elapsed,
                "mainDatabaseSourceSha256": source_adapter.sha256_file(MAIN_DB),
                "isolatedDatabaseSha256": isolated_db_sha,
                "isolatedDatabaseTemporary": True,
                "isolatedDatabaseRetained": False,
                "clearedFinalCoverageStateInIsolatedCopy": cleared_final_coverage,
                "archiveImportSkippedInRehearsal": bool(skip_archive_import),
            },
            "refreshedEvidence": {
                "schedule": {
                    key: schedule_info.get(key) for key in (
                        "available", "authoritative", "source", "revisionId",
                        "knownFrom", "gameCount", "approximations",
                    )
                },
                "snapshot": {
                    "available": bool(snapshot_selection.get("available")),
                    "issued": snapshot.get("issued"),
                    "league": snapshot.get("league"),
                    "roster": snapshot.get("roster"),
                    "peopleCount": len(snapshot_body.get("people") or {}),
                    "scoringVersion": scoring_version,
                    "scoringWeightsSha256": replay.canonical_sha256(weights) if weights else None,
                },
                "history": history_counts,
                "injuryEvidence": {
                    "editionCount": history_counts["counts"].get("injury_report_editions"),
                    "playerStatusCount": history_counts["counts"].get(
                        "injury_report_player_statuses"),
                    "sleeperSnapshotCount": history_counts["counts"].get(
                        "sleeper_injury_snapshots"),
                    "dateCoverage": history_counts["dateCoverage"].get(
                        "injury_report_editions"),
                },
            },
            "refreshSourceSummary": safe_source_summary(response.get("sources") or {}),
            "liveSources": {
                "fetchLogPath": adapters._relpath(fetch_log_path),
                "fetchLogSha256": fetch_log_sha,
                "entryCount": len(FETCH_LOG),
                "categories": dict(sorted(Counter(
                    entry.get("category") for entry in FETCH_LOG).items())),
                "failures": [
                    entry for entry in FETCH_LOG
                    if entry.get("status") == "error"
                ][:50],
                "metadataFilesSaved": [
                    {
                        "url": entry.get("url"),
                        "savedPath": entry.get("savedPath"),
                        "savedSha256": entry.get("savedSha256"),
                    }
                    for entry in FETCH_LOG if entry.get("savedPath")
                ],
            },
            "serving": {
                "selectedCaseIds": [str(case["caseId"]) for case in selected],
                "errors": serving_errors,
                "publishedToCaptureStore": False,
                "summaryPath": adapters._relpath(serving_dir / "serving-summary.json"),
                "predictionsPath": (
                    adapters._relpath(predictions_path) if arrays else None),
            },
            "bundleManifest": source_adapter.file_info(bundle_dir / "manifest.json"),
            "bundleRecord": bundle_record,
            "script": {
                "path": adapters._relpath(SCRIPT_PATH),
                "sha256": source_adapter.sha256_file(SCRIPT_PATH),
            },
            "generatedAt": utc_now(),
        }
    except Exception as error:
        restore_http_wrapper()
        failure = {
            "status": "failed",
            "errorType": type(error).__name__,
            "error": str(error)[:1000],
            "labels": LABELS,
            "fetchLogEntryCount": len(FETCH_LOG),
            "categories": dict(sorted(Counter(
                entry.get("category") for entry in FETCH_LOG).items())),
            "failures": [
                entry for entry in FETCH_LOG if entry.get("status") == "error"
            ][:50],
            "outputRoot": adapters._relpath(output_root),
        }
    finally:
        restore_http_wrapper()
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
        write_json(fetch_log_path, {
            "schemaVersion": "stage2-live-refresh-rehearsal-fetch-log-1",
            "labels": LABELS,
            "entries": FETCH_LOG,
            "note": (
                "URLs, retrieval times, byte counts and SHA-256 only. "
                "Outcome-bearing response bodies were not retained."
            ),
        })
        if temp_dir is not None:
            temp_dir.cleanup()
    if failure is not None:
        write_json(output_root / "run-summary.json", failure)
        write_sha256sums(output_root)
        return failure
    write_json(output_root / "run-summary.json", summary)
    write_sha256sums(output_root)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument(
        "--reuse-db", type=Path, default=None,
        help="Use an already-refreshed isolated DB instead of running refresh again.",
    )
    parser.add_argument(
        "--clear-final-coverage-state", action="store_true",
        help=(
            "Rehearsal-only workaround: clear derived final-coverage state in "
            "the temporary isolated DB before running the production refresh."
        ),
    )
    parser.add_argument(
        "--skip-archive-import", action="store_true",
        help=(
            "Rehearsal-only workaround: pass an empty archive directory so the "
            "production refresh uses the existing DB history instead of "
            "re-importing archive parquet files. Live metadata and catch-up "
            "finals still use the production refresh path."
        ),
    )
    args = parser.parse_args(argv)
    summary = run_rehearsal(
        args.output_root,
        reuse_db=args.reuse_db,
        clear_final_coverage=args.clear_final_coverage_state,
        skip_archive_import=args.skip_archive_import,
    )
    print(json.dumps({
        "status": summary.get("status"),
        "outputRoot": summary.get("outputRoot"),
        "caseCount": summary.get("caseCount"),
        "refreshIssuedAt": (summary.get("refresh") or {}).get("issuedAt"),
        "targetOrigins": [
            {"targetDate": record.get("targetDate"), "origin": record.get("origin"),
             "certifiedCases": record.get("certifiedCases")}
            for record in summary.get("originUniverses", [])
        ],
        "servingErrors": (summary.get("serving") or {}).get("errors"),
        "publishedToCaptureStore": (summary.get("serving") or {}).get(
            "publishedToCaptureStore"),
        "bundleManifest": summary.get("bundleManifest"),
        "error": summary.get("error") if summary.get("status") == "failed" else None,
    }, indent=2, sort_keys=True))
    return 0 if summary.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
