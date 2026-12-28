#!/usr/bin/env python3
"""Stage 2 origin-known source adapter (fixture/rehearsal mode).

The adapter accepts an origin timestamp and a target-date window, enumerates
the player/game universe strictly from origin-known schedule + roster/team
evidence, and writes a prepared case bundle (canonical case IDs, 283-column
feature vectors, player/team/opponent/game identity) for the Stage 2 serving
adapters.  Eventual outcomes are never read to select cases.

This implementation supports ``--mode fixture`` only.  It builds a bounded
isolated SQLite database from the shared synthetic origin-universe fixture
(``origin_universe_fixture.json``, shifted to a fresh development origin so it
does not overlap the already-inspected Dec 1/Dec 2 origin).  It is also the
reference implementation for the live source adapter: the same calls to
``FeatureDatasetBuilder.build_origin_universe_cases`` (backed by a real
origin snapshot and dated schedule revision) are the production path.

No main database is read or written.  No protected outcome is opened.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()
for _path in (ROOT, SCRIPT_PATH.parent, ROOT / "implementation/scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import eval_capture_dryrun_20261228 as capture_dryrun  # noqa: E402
import stage2_serving_adapters_20261228 as adapters  # noqa: E402
from fantasy_projections import injury_report_history  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402
from fantasy_projections import schedule as schedule_model  # noqa: E402
from fantasy_projections import service  # noqa: E402

FIXTURE_PATH = (
    ROOT / "fantasy_projections/fixtures/goal_corrective_b03b"
    / "origin_universe_fixture.json"
)
# Shift the synthetic fixture from Feb 2027 into the development period.  The
# Feb 11 target becomes Dec 4 2026; its H24 origin is Dec 3 2026 00:30 UTC.
FIXTURE_DATE_SHIFT_DAYS = -69
DEFAULT_ORIGIN = "2026-12-03T00:30:00+00:00"
DEFAULT_TARGET_START = "2026-12-04"
DEFAULT_TARGET_END = "2026-12-04"
DEFAULT_OUTPUT_ROOT = ROOT / "data/eval/20261228/stage2-source-fixture"
FIXTURE_LEAGUE_KEY = "primary"
FIXTURE_DESCRIPTION = (
    "Synthetic origin-universe fixture (contract fixture, not NBA data) shifted "
    "to fresh development dates. All source values are fixture-only."
)

LABELS = {
    "artifactKind": "stage2_origin_source_adapter_fixture_bundle",
    "dryRun": True,
    "fixtureOnly": True,
    "liveCapture": False,
    "scoredEvidence": False,
    "authoritative": False,
    "releaseGateEvidence": False,
    "activationAllowed": False,
    "developmentOnly": True,
    "protectedWindowsTouched": False,
    "label": (
        "Stage 2 origin-known source adapter fixture/rehearsal. Synthetic "
        "origin-universe fixture shifted to a fresh development origin. Not "
        "live capture, not scored evidence and not activation."
    ),
}

LINEUP = list(adapters.LINEUP)
LEAD = "forest"
EXCLUDED_ARMS = list(adapters.EXCLUDED_LIVE_ARMS)
MISSING_REASONS = {
    "composed": "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_NO_COMPATIBLE_FROZEN_SERVING_BUNDLE",
    "recent": "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_DIAGNOSTIC_REFERENCE",
    "base_3arm_score_mixture": "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_SCORE_MIXTURE_RETROSPECTIVE_ONLY",
    "extended_4arm_score_mixture": "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_SCORE_MIXTURE_RETROSPECTIVE_ONLY",
    "box_line_mixture_forest_composed": "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_COHERENT_BOX_MIXTURE_RESEARCH_ONLY",
}

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return adapters.sha256_file(path)


def file_info(path: Path) -> dict:
    return adapters.file_info(path)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _shift_string(value: str, days: int) -> str:
    def replace(match: re.Match) -> str:
        day = date.fromisoformat(match.group(0)) + timedelta(days=days)
        return day.isoformat()

    return _DATE_RE.sub(replace, value)


def shift_fixture_dates(payload, days: int):
    """Recursively shift ISO dates in a fixture JSON payload."""
    if isinstance(payload, dict):
        return {key: shift_fixture_dates(value, days) for key, value in payload.items()}
    if isinstance(payload, list):
        return [shift_fixture_dates(value, days) for value in payload]
    if isinstance(payload, str):
        return _shift_string(payload, days)
    return copy.deepcopy(payload)


def load_fixture_for_mode() -> tuple[dict, dict]:
    raw = FIXTURE_PATH.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    original = json.loads(raw.decode("utf-8"))
    fixture = shift_fixture_dates(original, FIXTURE_DATE_SHIFT_DAYS)
    # Keep the fixture's declared season aligned with shifted target dates.
    fixture["season"] = "2026"
    for revision in fixture.get("scheduleRevisions") or []:
        revision["season"] = "2026"
    snapshot = fixture.get("snapshot") or {}
    if isinstance(snapshot.get("body"), dict):
        snapshot["body"]["season"] = "2026"
    meta = {
        "fixturePath": adapters._relpath(FIXTURE_PATH),
        "fixtureRawSha256": raw_sha,
        "fixtureShiftDays": FIXTURE_DATE_SHIFT_DAYS,
        "fixtureEffectiveSha256": replay.canonical_sha256(fixture),
        "fixtureFixtureVersion": fixture.get("fixtureVersion"),
        "fixtureContractVersion": fixture.get("contractVersion"),
        "fixtureDescription": FIXTURE_DESCRIPTION,
        "fixtureOriginalDescription": original.get("description"),
    }
    return fixture, meta


def build_fixture_db(path: Path, fixture: dict) -> Path:
    """Create a bounded isolated SQLite DB from the synthetic fixture.

    This writes only inside the caller-provided temporary path.  The fixture
    supplies the origin snapshot (roster/people + scoring), dated schedule
    revisions and prior appearance history.  Target outcomes are not consulted
    by the source adapter; rows are present only as prior history for known
    origins.
    """
    path = Path(path)
    if path.exists():
        path.unlink()
    db = service.connect(path)
    try:
        schedule_model.migrate(db)
        snapshot = copy.deepcopy(fixture["snapshot"])
        snapshot["body"]["scoringWeights"] = copy.deepcopy(fixture["scoring"]["weights"])
        db.execute(
            "INSERT INTO snapshots(league, roster, issued, body) VALUES (?,?,?,?)",
            (
                snapshot["league"],
                snapshot["roster"],
                snapshot["issued"],
                replay.pack(snapshot["body"]),
            ),
        )
        for revision in fixture["scheduleRevisions"]:
            schedule_model.store_schedule_revision(
                db,
                {
                    "games": copy.deepcopy(revision["games"]),
                    "teams": copy.deepcopy(revision["teams"]),
                    "season": revision["season"],
                    "source": revision["source"],
                },
                source=revision["source"],
                known_from=revision["knownFrom"],
                season=revision["season"],
                recorded_at=revision["knownFrom"],
            )
        for item in fixture.get("injuries") or []:
            entry = copy.deepcopy(item["entry"])
            published = entry.get("statusPublishedAt") or entry.get("publishedAt")
            game_id = str(item["game"])
            player_id = str(item["player"])
            team = entry.get("team")
            if not team:
                person = (fixture["snapshot"]["body"].get("people") or {}).get(player_id) or {}
                team = person.get("team") or "LAL"
            game_info = {}
            for revision in fixture["scheduleRevisions"]:
                for game in revision["games"]:
                    if str(game.get("gameId")) == game_id:
                        game_info = game
            if not game_info:
                continue
            home = game_info.get("home")
            away = game_info.get("away")
            tipoff = game_info.get("tipoff")
            report_day = published[:10]
            payload = {
                "schemaVersion": "report-edition-a14b-1",
                "parserVersion": "fixture-origin-source-adapter-1",
                "issued": published,
                "observedAt": published,
                "reportDate": report_day,
                "reportDates": [report_day, game_info.get("date")],
                "games": [{
                    "gameId": game_id,
                    "date": game_info.get("date"),
                    "home": home,
                    "away": away,
                    "matchup": f"{away}@{home}",
                    "tipoff": tipoff,
                    "slots": [
                        {"team": home, "opponent": away, "status": "unknown",
                         "explicitNotYetSubmitted": False, "statusRowSeen": False,
                         "teamNamedInReport": False},
                        {"team": away, "opponent": home, "status": "unknown",
                         "explicitNotYetSubmitted": False, "statusRowSeen": False,
                         "teamNamedInReport": False},
                    ],
                }],
                "matchedReports": [{
                    "gameId": game_id,
                    "playerId": player_id,
                    "team": team,
                    "status": entry.get("status"),
                    "detail": entry.get("detail"),
                    "statusSource": entry.get("source") or "NBA_INJURY_REPORT",
                }],
            }
            injury_report_history.ingest_edition(
                db,
                payload,
                source=entry.get("source") or "NBA_INJURY_REPORT",
                observed_at=published,
                recorded_at=published,
            )
        for item in fixture["appearances"]["current"]:
            body = copy.deepcopy(item["body"])
            db.execute(
                "INSERT OR REPLACE INTO appearances"
                "(game, player, date, body, known_from) VALUES (?,?,?,?,?)",
                (
                    str(body["game"]),
                    str(body["player"]),
                    str(body["date"]),
                    replay.pack(body),
                    item["known_from"],
                ),
            )
        for item in fixture["appearances"]["revisions"]:
            db.execute(
                "INSERT INTO appearance_revisions"
                "(game, player, date, known_from, known_until, body) "
                "VALUES (?,?,?,?,?,?)",
                (
                    item["game"],
                    item["player"],
                    item["date"],
                    item["known_from"],
                    item["known_until"],
                    replay.pack(copy.deepcopy(item["body"])),
                ),
            )
        db.commit()
    finally:
        db.close()
    return path


def _origin_for_target_from_fixture(fixture: dict, target_day: str) -> str | None:
    """Derive a shared H24 origin (earliest tipoff - 24h) for one target date."""
    target = date.fromisoformat(target_day)
    revisions = sorted(
        fixture.get("scheduleRevisions") or [],
        key=lambda item: str(item.get("knownFrom") or ""),
    )
    chosen = None
    for revision in revisions:
        known = replay.parse_timestamp(revision["knownFrom"])
        if known <= replay.parse_timestamp(target.isoformat() + "T00:00:00+00:00"):
            chosen = revision
    if chosen is None:
        return None
    games = [
        game for game in chosen["games"]
        if str(game.get("date"))[:10] == target_day
        and str(game.get("status", 1)) == "1"
        and game.get("tipoff")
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


def _source_version_info() -> dict:
    paths = [
        SCRIPT_PATH,
        ROOT / "implementation/scripts/stage2_serving_adapters_20261228.py",
        ROOT / "implementation/scripts/eval_capture_dryrun_20261228.py",
        ROOT / "fantasy_projections/ml_features.py",
        ROOT / "fantasy_projections/replay_origin.py",
        ROOT / "fantasy_projections/schedule.py",
        ROOT / "fantasy_projections/service.py",
        FIXTURE_PATH,
    ]
    files = {adapters._relpath(path): file_info(path) for path in paths if path.exists()}
    body = {"python": sys.version.split()[0], "numpy": np.__version__, "files": files}
    return {**body, "sha256": adapters.canonical_json_sha256(body)}


def build_case_bundle(
    *,
    origin: str | None,
    target_start: str,
    target_end: str,
    output_dir: Path,
    mode: str = "fixture",
) -> dict:
    if mode != "fixture":
        raise ValueError("only --mode fixture is implemented; live source capture is blocked")
    started = utc_now()
    fixture, fixture_meta = load_fixture_for_mode()
    target_days = _target_days(target_start, target_end)
    temp_dir = tempfile.TemporaryDirectory(prefix="stage2-source-fixture-db-")
    db_path = build_fixture_db(Path(temp_dir.name) / "fixture.sqlite3", fixture)
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    builder = mf.FeatureDatasetBuilder(
        db=connection,
        league=str(fixture["league"]),
        season=str(fixture["season"]),
        roster=None,
        scoring_weights="origin_snapshot",
        include_optional=False,
    )
    all_cases: list[dict] = []
    origin_records: list[dict] = []
    for target_day in target_days:
        resolved_origin = origin or _origin_for_target_from_fixture(fixture, target_day)
        if not resolved_origin:
            origin_records.append({
                "targetDate": target_day,
                "origin": None,
                "status": "no_fixture_schedule_origin",
                "opportunities": 0,
                "cases": 0,
            })
            continue
        origin_iso = replay.iso_timestamp(resolved_origin)
        evidence = builder.evidence_for_origin(origin_iso, target_date=target_day)
        enumeration = mf.enumerate_origin_universe(evidence, target_date=target_day)
        cases = builder.build_origin_universe_cases(
            origin=origin_iso,
            target_date=target_day,
            evidence=evidence,
        )
        source_provenance = {
            "mode": "fixture",
            "fixtureOnly": True,
            "liveCapture": False,
            "outcomesUsedForSelection": False,
            "fixtureEffectiveSha256": fixture_meta["fixtureEffectiveSha256"],
            "fixtureRawSha256": fixture_meta["fixtureRawSha256"],
            "schedule": copy.deepcopy(enumeration.get("schedule") or {}),
            "identity": copy.deepcopy(enumeration.get("identity") or {}),
            "originEnumerationStatus": enumeration.get("status"),
            "originEnumerationAuthoritative": bool(enumeration.get("authoritative")),
            "opportunityCount": len(enumeration.get("opportunities") or []),
        }
        for case in cases:
            case["originSource"] = copy.deepcopy(source_provenance)
        all_cases.extend(cases)
        origin_records.append({
            "targetDate": target_day,
            "origin": origin_iso,
            "status": enumeration.get("status"),
            "authoritative": bool(enumeration.get("authoritative")),
            "reasons": list(enumeration.get("reasons") or []),
            "opportunities": len(enumeration.get("opportunities") or []),
            "cases": len(cases),
            "schedule": copy.deepcopy(enumeration.get("schedule") or {}),
            "identity": copy.deepcopy(enumeration.get("identity") or {}),
        })
    all_cases.sort(key=lambda case: (
        str(case.get("targetDate")),
        str(case.get("origin")),
        str(case.get("gameId")),
        str(case.get("playerId")),
    ))
    if not all_cases:
        raise RuntimeError("source adapter produced zero origin-known cases")
    for case in all_cases:
        mf.validate_feature_case(case, context="source adapter fixture case")
        if case.get("caseUniverse", {}).get("targetIdentificationSource") != \
                "origin_known_player_game_universe":
            raise RuntimeError(
                f"case {case.get('caseId')} was not selected from the origin-known universe"
            )
        if not case.get("caseUniverse", {}).get("forecastOpportunity"):
            raise RuntimeError(f"case {case.get('caseId')} is not a forecast opportunity")
    finished = utc_now()
    source_info = _source_version_info()
    manifest = {
        "schemaVersion": "stage2-origin-source-adapter-bundle-1",
        "artifactKind": LABELS["artifactKind"],
        "labels": LABELS,
        "mode": "fixture_rehearsal",
        "originInput": origin,
        "originMode": "explicit" if origin else "h24_from_fixture_schedule",
        "targetWindow": {"start": target_days[0], "end": target_days[-1]},
        "targetDates": target_days,
        "origins": sorted({
            record.get("origin") for record in origin_records if record.get("origin")
        }),
        "originUniverses": origin_records,
        "fixture": fixture_meta,
        "sources": {
            "fixturePath": fixture_meta["fixturePath"],
            "fixtureRawSha256": fixture_meta["fixtureRawSha256"],
            "fixtureEffectiveSha256": fixture_meta["fixtureEffectiveSha256"],
            "fixtureDatabaseSha256": sha256_file(db_path),
            "fixtureDatabaseIsolation": "temporary isolated SQLite DB under a temp directory",
            "fixtureDatabaseIncluded": False,
            "sourceAvailability": {
                "snapshotIssued": (fixture.get("snapshot") or {}).get("issued"),
                "scheduleRevisions": [
                    {
                        "knownFrom": revision.get("knownFrom"),
                        "source": revision.get("source"),
                        "season": revision.get("season"),
                        "gameCount": len(revision.get("games") or []),
                    }
                    for revision in fixture.get("scheduleRevisions") or []
                ],
                "injuryReportPublication": [
                    (item.get("entry") or {}).get("statusPublishedAt")
                    for item in fixture.get("injuries") or []
                ],
                "scoringVersion": fixture.get("scoring", {}).get("scoringVersion"),
            },
            "retrievalTimes": {
                "fixtureObservedByAdapterAt": started,
                "note": (
                    "Fixture sources have declared availability times in the "
                    "fixture; retrieval from external sources does not occur in "
                    "fixture mode."
                ),
            },
        },
        "retrievalTimes": {
            "buildStartedAt": started,
            "buildFinishedAt": finished,
            "note": "Adapter invocation time; fixture data is not fetched from a network.",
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
                "origin-known schedule revision",
                "origin-known roster/people snapshot",
                "origin-known team membership",
                "origin-known scoring weights",
            ],
        },
        "summary": {
            "caseCount": len(all_cases),
            "caseCountsByTarget": dict(sorted(Counter(
                str(case.get("targetDate")) for case in all_cases
            ).items())),
            "playerCount": len({str(case.get("playerId")) for case in all_cases}),
            "gameCount": len({str(case.get("gameId")) for case in all_cases}),
            "originCount": len({str(case.get("origin")) for case in all_cases}),
            "nonAuthoritativeOrigins": sum(
                1 for record in origin_records if not record.get("authoritative")
            ),
        },
        "sourceCode": source_info,
    }
    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mf.write_feature_dataset(output_dir, all_cases, {}, manifest=manifest)
    # Add a summary manifest outside the prepared dataset directory as well.
    bundle_files = {}
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            bundle_files[path.name] = file_info(path)
    bundle_record = {
        "schemaVersion": "stage2-origin-source-adapter-bundle-record-1",
        "bundleDirectory": adapters._relpath(output_dir),
        "manifest": adapters._relpath(output_dir / "manifest.json"),
        "caseCount": len(all_cases),
        "files": bundle_files,
        "bundleTreeSha256": adapters.canonical_json_sha256(bundle_files),
        "labels": LABELS,
    }
    write_json(output_dir / "source-adapter-bundle.json", bundle_record)
    connection.close()
    temp_dir.cleanup()
    return {
        "bundleDirectory": str(output_dir),
        "caseCount": len(all_cases),
        "cases": [str(case["caseId"]) for case in all_cases],
        "manifest": manifest,
        "bundleRecord": bundle_record,
    }


def _build_fixture_capture_batch(
    identity: dict,
    case_ids: list[str],
    invoked: dict,
    *,
    origin: str,
    published_at: str,
    published_at_source: str,
    scheduled_tipoff: str,
    scheduled_tipoff_source: str,
    invocation_metadata: dict,
    missing_reasons: dict[str, str],
    source_bundle: dict,
    code: dict,
) -> tuple[dict, dict[str, bytes]]:
    case_ids = sorted(str(case_id) for case_id in case_ids)
    blobs: dict[str, bytes] = {}
    blob_meta: dict[str, dict] = {}
    row_by_arm: dict[str, dict[str, int]] = {}
    row_hashes: dict[str, dict[str, str]] = {}
    for arm, data in invoked.items():
        draws = np.asarray(data["draws"], dtype=np.float64)
        if draws.shape != (len(case_ids), adapters.DRAW_COUNT) or not np.isfinite(draws).all():
            raise ValueError(f"invalid invoked draws for {arm}: {draws.shape}")
        blob = capture_dryrun.npy_bytes(draws)
        digest = capture_dryrun.sha256_bytes(blob)
        blobs[digest] = blob
        blob_meta[arm] = {
            "sha256": digest,
            "shape": list(draws.shape),
            "dtype": "float64",
            "presentCases": len(case_ids),
            "caseIdsSha256": capture_dryrun.sha256_bytes("\n".join(case_ids).encode("utf-8")),
        }
        row_by_arm[arm] = {case_id: index for index, case_id in enumerate(case_ids)}
        row_hashes[arm] = {
            case_id: capture_dryrun.sha256_bytes(
                np.asarray(draws[index], dtype="<f8").tobytes()
            )
            for case_id, index in row_by_arm[arm].items()
        }
    records = []
    for case_id in case_ids:
        ident = identity[case_id]
        arms_record = {}
        for arm in capture_dryrun.ALL_ARMS:
            if arm not in invoked:
                arms_record[arm] = {
                    "status": "missing",
                    "reason": missing_reasons.get(arm, "NOT_IN_STAGE2_LIVE_LINEUP"),
                    "expectedRepresentation": "score_draws",
                }
                continue
            data = invoked[arm]
            index = row_by_arm[arm][case_id]
            coverage = data["coverage"][index]
            arms_record[arm] = {
                "status": "present",
                "representation": "score_draws",
                "armRole": data["armRole"],
                "modelVersion": data["modelVersion"],
                "modelHash": data["modelHash"],
                "sourceArtifact": data["sourceArtifact"],
                "sourceManifest": data.get("sourceManifest"),
                "seed": str(data["seeds"][index]),
                "drawCount": adapters.DRAW_COUNT,
                "scoringVersion": adapters.SCORING_VERSION,
                "blobSha256": blob_meta[arm]["sha256"],
                "row": index,
                "drawsSha256": row_hashes[arm][case_id],
                "coverage": coverage,
                "fallback": {
                    "flagged": str(coverage.get("status", "")) == "fallback",
                    "status": coverage.get("status"),
                },
                "invocationMetadata": data.get("extra") or {},
            }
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
            "scheduledTipoff": scheduled_tipoff,
            "scheduledTipoffSource": scheduled_tipoff_source,
            "arms": arms_record,
        })
    arm_counts = {}
    missing_reason_counts: Counter = Counter()
    for arm in capture_dryrun.ALL_ARMS:
        present = sum(1 for record in records if record["arms"][arm]["status"] == "present")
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
            arms_meta[arm] = {
                "status": "present",
                "armRole": data["armRole"],
                "representation": "score_draws",
                "modelVersion": data["modelVersion"],
                "modelHash": data["modelHash"],
                "sourceArtifact": data["sourceArtifact"],
                "sourceManifest": data.get("sourceManifest"),
                "drawCount": adapters.DRAW_COUNT,
                "scoringVersion": adapters.SCORING_VERSION,
                "invocationMetadata": data.get("extra") or {},
            }
        else:
            arms_meta[arm] = {
                "status": "missing",
                "reason": missing_reasons.get(arm, "NOT_IN_STAGE2_LIVE_LINEUP"),
                "representation": "not_invoked",
            }
    labels = {
        **LABELS,
        "stage2Lineup": LINEUP,
        "stage2Lead": LEAD,
        "excludedLiveArms": EXCLUDED_ARMS,
        "invokedArms": sorted(invoked),
        "notInvokedArms": sorted(set(capture_dryrun.ALL_ARMS) - set(invoked)),
    }
    publication_metadata = {
        "publishedAt": published_at,
        "publishedAtSource": published_at_source,
        "scheduledTipoff": scheduled_tipoff,
        "scheduledTipoffSource": scheduled_tipoff_source,
        "h24Target": origin,
        "publicationWindowMinutes": 30,
        "preTipRule": "publishedAt < scheduledTipoff",
        "actualInvocation": invocation_metadata,
    }
    payload = {
        "schemaVersion": "stage2-origin-source-adapter-fixture-capture-1",
        "labels": labels,
        "origin": origin,
        "publishedAt": published_at,
        "publishedAtSource": published_at_source,
        "scheduledTipoff": scheduled_tipoff,
        "scheduledTipoffSource": scheduled_tipoff_source,
        "h24Target": origin,
        "publicationWindowMinutes": 30,
        "invocationMetadata": invocation_metadata,
        "publicationMetadata": publication_metadata,
        "scoringVersion": adapters.SCORING_VERSION,
        "drawCount": adapters.DRAW_COUNT,
        "caseSetSha256": capture_dryrun.sha256_bytes("\n".join(case_ids).encode("utf-8")),
        "sourceBundle": source_bundle,
        "code": code,
        "arms": arms_meta,
        "armBlobs": blob_meta,
        "counts": {
            "requestedCases": len(records),
            "arms": arm_counts,
            "missingReasonCounts": dict(sorted(missing_reason_counts.items())),
        },
        "cases": records,
    }
    content_id = adapters.canonical_json_sha256(payload)
    manifest = {**payload, "captureId": content_id, "contentSha256": content_id}
    capture_dryrun.assert_no_outcome_values(manifest)
    return manifest, blobs


def _identity_for_cases(cases: list[dict]) -> dict:
    identity = {}
    for case in cases:
        case_id = str(case["caseId"])
        identity[case_id] = {
            "origin": str(case["origin"]),
            "targetDate": str(case["targetDate"])[:10],
            "gameId": str(case["gameId"]),
            "playerId": str(case["playerId"]),
            "season": str(case.get("season") or ""),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "scoringVersion": str(case.get("scoringVersion") or ""),
            "outcomeId": str(case.get("outcomeId") or replay.outcome_id(
                str(case["targetDate"])[:10],
                str(case["gameId"]),
                str(case["playerId"]),
            )),
        }
    return identity


def run_fixture_chain(
    *,
    origin: str,
    target_start: str,
    target_end: str,
    output_root: Path,
    bundle_dir: Path | None = None,
    draw_count: int | None = None,
) -> dict:
    started = utc_now()
    if bundle_dir is None:
        bundle_dir = output_root / "bundle"
        build_case_bundle(
            origin=origin,
            target_start=target_start,
            target_end=target_end,
            output_dir=bundle_dir,
            mode="fixture",
        )
    bundle_dir = Path(bundle_dir)
    cases = adapters.load_prepared_case_bundle(
        bundle_dir, origin=origin, target_date=target_start, require_features=True
    )
    if target_end != target_start:
        # Bounded fixture run currently expects one origin/target slate.
        raise ValueError("fixture chain run supports one target date per origin")
    identity = _identity_for_cases(cases)
    case_ids = [str(case["caseId"]) for case in cases]
    fixture, fixture_meta = load_fixture_for_mode()
    temp_dir = tempfile.TemporaryDirectory(prefix="stage2-source-chain-")
    fixture_db = build_fixture_db(Path(temp_dir.name) / "fixture.sqlite3", fixture)
    n = int(draw_count if draw_count is not None else adapters.DRAW_COUNT)
    if n != adapters.DRAW_COUNT:
        raise ValueError(
            f"capture chain requires {adapters.DRAW_COUNT} draws to match Stage 2 store contract"
        )
    outputs_by_arm: dict[str, list[dict]] = {
        "released_comparator": [],
        "direct": [],
        "forest": [],
    }
    verification = []
    arm_timings = {}
    fixture_db_sha256 = sha256_file(fixture_db)
    try:
        with adapters.open_isolated_released_adapter(
            fixture_db, database_copy=fixture_db
        ) as released:
            direct = adapters.DirectFold6Adapter()
            forest = adapters.ForestFold6Adapter()
            for case in cases:
                arm_started = utc_now()
                released_output = released.predict_case(
                    case, draw_count=n, seed=case.get("seed")
                )
                outputs_by_arm["released_comparator"].append(released_output)
                direct_verification = released_output.get("metadata", {}).get(
                    "directProductionPathVerification"
                ) or {}
                released_draws = released_output.get("scoreDraws")
                effective_verified = bool(direct_verification.get("verified"))
                official_status_zero = (
                    str(released_output.get("forecastBasis")) == "official_status_zero"
                )
                if not effective_verified and official_status_zero:
                    # The released status-zero policy emits explicit zeros from
                    # the provider while the direct research export carries an
                    # empty draw array.  Verify the zero policy separately.
                    checks = direct_verification.get("checks") or {}
                    effective_verified = bool(
                        released_draws is not None
                        and np.all(np.asarray(released_draws) == 0.0)
                        and checks.get("modelVersionMatch")
                        and checks.get("scoringVersionMatch")
                        and checks.get("configurationClassificationMatch")
                        and checks.get("forecastBasisMatch")
                    )
                verification.append({
                    "caseId": str(case["caseId"]),
                    "forecastBasis": released_output.get("forecastBasis"),
                    "officialStatusZeroPolicy": official_status_zero,
                    "providerAllZeroDraws": bool(
                        released_draws is not None
                        and np.all(np.asarray(released_draws) == 0.0)
                    ),
                    "directProductionPathVerification": direct_verification,
                    "effectiveVerified": effective_verified,
                })
                outputs_by_arm["direct"].append(
                    direct.predict_case(case, draw_count=n, seed=case.get("seed"))
                )
                outputs_by_arm["forest"].append(
                    forest.predict_case(case, draw_count=n, seed=case.get("seed"))
                )
                arm_timings[str(case["caseId"])] = {
                    "startedAt": arm_started,
                    "finishedAt": utc_now(),
                }
            provider_descriptor = released.descriptor
            provider_source_fit = released.source_fit_manifest
            direct_adapter = direct
            forest_adapter = forest
    finally:
        temp_dir.cleanup()
    if any(
        output.get("scoreDraws") is None
        for outputs in outputs_by_arm.values()
        for output in outputs
    ):
        raise RuntimeError("one or more fixture serving invocations returned no score draws")

    def arm_entry(arm: str) -> dict:
        outputs = outputs_by_arm[arm]
        draws = np.stack([
            np.asarray(output["scoreDraws"], dtype=np.float64)
            for output in outputs
        ])
        if arm == "released_comparator":
            return {
                "draws": draws,
                "seeds": [int(output["seed"]) for output in outputs],
                "coverage": [output["coverage"] for output in outputs],
                "modelVersion": str(outputs[0]["modelVersion"]),
                "modelHash": released.source_fit_manifest_sha256,
                "sourceArtifact": adapters._relpath(fixture_db) + " (isolated fixture DB)",
                "sourceManifest": (
                    "fixture provider sourceFitManifest canonical sha256 "
                    + released.source_fit_manifest_sha256
                ),
                "armRole": "released_model_lead_comparator_fixture",
                "extra": {
                    "providerId": provider_descriptor.get("providerId"),
                    "providerVersion": provider_descriptor.get("providerVersion"),
                    "providerKind": provider_descriptor.get("providerKind"),
                    "providerSourceFitManifestSha256": released.source_fit_manifest_sha256,
                    "databaseIsolation": "temporary isolated synthetic fixture DB",
                    "fixtureOnly": True,
                    "directProductionPathVerification": verification,
                },
            }
        if arm == "direct":
            return {
                "draws": draws,
                "seeds": [int(output["seed"]) for output in outputs],
                "coverage": [output["coverage"] for output in outputs],
                "modelVersion": str(direct_adapter.artifact_manifest.get("candidateVersion")),
                "modelHash": direct_adapter.model_hash,
                "sourceArtifact": direct_adapter.source_artifact,
                "sourceManifest": direct_adapter.source_manifest,
                "armRole": "challenger_frozen_fold6_artifact_plus_calibration",
                "extra": {
                    "candidateId": direct_adapter.artifact_manifest.get("candidateId"),
                    "candidateVersion": direct_adapter.artifact_manifest.get("candidateVersion"),
                    "trainingCutoff": direct_adapter.artifact_manifest.get("trainingCutoff"),
                    "featureVersion": direct_adapter.artifact_manifest.get("featureVersion"),
                    "calibrationMode": direct_adapter.calibration_block.get("mode"),
                    "calibrationVersion": direct_adapter.calibration_block.get("calibrationVersion"),
                    "calibrationInformationCutoff": direct_adapter.calibration_block.get(
                        "calibrationInformationCutoff"
                    ),
                    "fixtureOnly": True,
                    "ignoredFoldMembershipMetadata": [
                        output["metadata"].get("ignoredFoldMembershipMetadata")
                        for output in outputs
                    ],
                },
            }
        return {
            "draws": draws,
            "seeds": [int(output["seed"]) for output in outputs],
            "coverage": [output["coverage"] for output in outputs],
            "modelVersion": str(forest_adapter.artifact_manifest.get("candidateVersion")),
            "modelHash": forest_adapter.model_hash,
            "sourceArtifact": forest_adapter.source_artifact,
            "sourceManifest": forest_adapter.source_manifest,
            "armRole": "challenger_frozen_fold6_artifact_lead",
            "extra": {
                "candidateId": forest_adapter.artifact_manifest.get("candidateId"),
                "candidateVersion": forest_adapter.artifact_manifest.get("candidateVersion"),
                "trainingCutoff": forest_adapter.artifact_manifest.get("trainingCutoff"),
                "featureVersion": forest_adapter.artifact_manifest.get("featureVersion"),
                "fixtureOnly": True,
                "ignoredFoldMembershipMetadata": [
                    output["metadata"].get("ignoredFoldMembershipMetadata")
                    for output in outputs
                ],
            },
        }

    invoked = {arm: arm_entry(arm) for arm in LINEUP}
    source_files = {}
    for path, role in (
        (FIXTURE_PATH, "synthetic_origin_universe_fixture_json"),
        (bundle_dir / "manifest.json", "source_adapter_bundle_manifest"),
        (bundle_dir / "source-adapter-bundle.json", "source_adapter_bundle_record"),
        (bundle_dir / "cases.jsonl.gz", "source_adapter_cases"),
        (bundle_dir / "features.npz", "source_adapter_features"),
        (adapters.DIRECT_FOLD6_DIR / "artifact_manifest.json", "direct_fold6_artifact_manifest"),
        (adapters.DIRECT_FOLD6_DIR / "payload.json", "direct_fold6_artifact_payload"),
        (adapters.DIRECT_FOLD6_DIR / "arrays.npz", "direct_fold6_artifact_arrays"),
        (adapters.FOREST_FOLD6_DIR / "artifact_manifest.json", "forest_fold6_artifact_manifest"),
        (adapters.FOREST_FOLD6_DIR / "payload.json", "forest_fold6_artifact_payload"),
        (adapters.FOREST_FOLD6_DIR / "arrays.npz", "forest_fold6_artifact_arrays"),
    ):
        if path.exists():
            if adapters._relpath(path) not in source_files:
                source_files[adapters._relpath(path)] = {
                    **file_info(path), "roles": []
                }
            if role not in source_files[adapters._relpath(path)]["roles"]:
                source_files[adapters._relpath(path)]["roles"].append(role)
    source_bundle = {
        "schemaVersion": "stage2-origin-source-fixture-source-bundle-1",
        "files": {
            rel: {
                "bytes": int(info["bytes"]),
                "sha256": info["sha256"],
                "roles": sorted(info.get("roles") or []),
            }
            for rel, info in sorted(source_files.items())
        },
        "fixture": fixture_meta,
        "syntheticFixtureDatabase": {
            "sha256": fixture_db_sha256,
            "temporary": True,
            "retained": False,
            "isolation": "temporary isolated synthetic SQLite DB",
        },
        "labels": LABELS,
    }
    source_bundle["sha256"] = adapters.canonical_json_sha256({
        "schemaVersion": source_bundle["schemaVersion"],
        "files": source_bundle["files"],
        "fixture": source_bundle["fixture"],
        "syntheticFixtureDatabase": source_bundle["syntheticFixtureDatabase"],
    })
    code = _source_version_info()
    cases_by_id = {str(case["caseId"]): case for case in cases}
    scheduled_tipoff = str(next(
        (case.get("targetScheduledTipoff") for case in cases
         if case.get("targetScheduledTipoff")),
        "",
    ))
    if not scheduled_tipoff:
        raise RuntimeError("fixture cases lack a scheduled tipoff")
    invocation_metadata = {
        "actualInvocationStartedAt": started,
        "actualInvocationFinishedAt": utc_now(),
        "fixtureTipoff": scheduled_tipoff,
        "fixtureTipoffSource": "fixture_schedule_revision_not_official_tipoff",
        "note": (
            "Fixture-only serving invocation at a fresh development origin. "
            "Publication time is fixture-simulated as the H24 origin; no live "
            "capture or scored outcome was used."
        ),
    }
    batch_manifest, batch_blobs = _build_fixture_capture_batch(
        identity,
        case_ids,
        invoked,
        origin=origin,
        published_at=origin,
        published_at_source="fixture_simulated_H24_target_not_actual_issuance_clock",
        scheduled_tipoff=scheduled_tipoff,
        scheduled_tipoff_source="fixture_schedule_revision_not_official_tipoff",
        invocation_metadata=invocation_metadata,
        missing_reasons=MISSING_REASONS,
        source_bundle=source_bundle,
        code=code,
    )
    store = capture_dryrun.CaptureStore(output_root / "store")
    first = store.publish(capture_dryrun.CaptureBatch(batch_manifest, batch_blobs))
    second = store.publish(capture_dryrun.CaptureBatch(batch_manifest, batch_blobs))
    late_timestamp = (
        datetime.fromisoformat(scheduled_tipoff.replace("Z", "+00:00"))
        + timedelta(hours=1)
    ).isoformat()
    late_manifest, late_blobs = _build_fixture_capture_batch(
        identity,
        case_ids,
        invoked,
        origin=origin,
        published_at=late_timestamp,
        published_at_source="fixture_simulated_post_tip_publication",
        scheduled_tipoff=scheduled_tipoff,
        scheduled_tipoff_source="fixture_schedule_revision_not_official_tipoff",
        invocation_metadata=invocation_metadata,
        missing_reasons=MISSING_REASONS,
        source_bundle=source_bundle,
        code=code,
    )
    with tempfile.TemporaryDirectory(prefix="stage2-source-late-") as tmp:
        late_store = capture_dryrun.CaptureStore(Path(tmp) / "store")
        late_result = late_store.publish(
            capture_dryrun.CaptureBatch(late_manifest, late_blobs)
        )
    conflict_invoked = copy.deepcopy(invoked)
    changed = np.asarray(conflict_invoked["forest"]["draws"], dtype=np.float64)
    changed[0] = changed[0] + 0.01
    conflict_invoked["forest"]["draws"] = changed
    conflict_manifest, conflict_blobs = _build_fixture_capture_batch(
        identity,
        case_ids,
        conflict_invoked,
        origin=origin,
        published_at=origin,
        published_at_source="fixture_simulated_H24_target_not_actual_issuance_clock",
        scheduled_tipoff=scheduled_tipoff,
        scheduled_tipoff_source="fixture_schedule_revision_not_official_tipoff",
        invocation_metadata=invocation_metadata,
        missing_reasons=MISSING_REASONS,
        source_bundle=source_bundle,
        code=code,
    )
    with tempfile.TemporaryDirectory(prefix="stage2-source-conflict-") as tmp:
        conflict_store = capture_dryrun.CaptureStore(Path(tmp) / "store")
        conflict_store.publish(capture_dryrun.CaptureBatch(batch_manifest, batch_blobs))
        before = capture_dryrun.immutable_store_hashes(conflict_store)
        conflict_result = conflict_store.publish(
            capture_dryrun.CaptureBatch(conflict_manifest, conflict_blobs)
        )
        after = capture_dryrun.immutable_store_hashes(conflict_store)
    checks = {
        "threeArmsInvoked": all(
            len(outputs) == len(case_ids) for outputs in outputs_by_arm.values()
        ),
        "releasedDirectProductionPathVerified": all(
            entry.get("effectiveVerified") for entry in verification
        ),
        "allHaveScoreDraws": all(
            output.get("scoreDraws") is not None
            for outputs in outputs_by_arm.values()
            for output in outputs
        ),
        "storePublished": first.get("status") == "published",
        "identicalRecaptureIdempotent": second.get("status") == "idempotent",
        "latePublicationRejected": late_result.get("reason") == "LATE_PUBLICATION",
        "conflictingDuplicateRejected": conflict_result.get("reason")
        == "CONFLICTING_DUPLICATE_PUBLICATION",
        "priorCapturesUnchangedOnConflict": before == after,
        "excludedArmsExplicitMissing": all(
            batch_manifest["counts"]["arms"][arm]["missing"] == len(case_ids)
            for arm in EXCLUDED_ARMS
        ),
    }
    checks["allPassed"] = all(checks.values())
    summary = {
        "schemaVersion": "stage2-origin-source-fixture-chain-1",
        "artifactKind": "stage2_origin_source_adapter_fixture_chain",
        "labels": LABELS,
        "origin": origin,
        "targetWindow": {"start": target_start, "end": target_end},
        "caseIds": case_ids,
        "caseCount": len(case_ids),
        "lineup": LINEUP,
        "lead": LEAD,
        "drawCount": int(n),
        "scheduledTipoff": scheduled_tipoff,
        "scheduledTipoffSource": "fixture_schedule_revision_not_official_tipoff",
        "publishedAt": origin,
        "publishedAtSource": "fixture_simulated_H24_target_not_actual_issuance_clock",
        "captureId": batch_manifest["captureId"],
        "captureContentSha256": batch_manifest["contentSha256"],
        "sourceBundle": source_bundle,
        "code": code,
        "checks": checks,
        "armCoverage": {arm: [
            output.get("coverage") for output in outputs
        ] for arm, outputs in outputs_by_arm.items()},
        "verification": verification,
        "storeEvents": store.events(),
        "fixtureOnly": True,
        "liveCapture": False,
        "protectedWindowsTouched": False,
        "note": (
            "Fixture-only rehearsal through the three-arm Stage 2 adapters and "
            "the append-only capture store at a fresh development origin. Not "
            "scored evidence, not live capture."
        ),
    }
    write_json(output_root / "run-summary.json", summary)
    write_sha256sums(output_root)
    return summary


def write_sha256sums(root: Path) -> Path:
    root = Path(root)
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{sha256_file(path)}  {path.relative_to(root)}")
    target = root / "SHA256SUMS"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-bundle", help="build the prepared case bundle")
    build.add_argument("--mode", choices=["fixture"], default="fixture")
    build.add_argument("--origin")
    build.add_argument("--target-start", default=DEFAULT_TARGET_START)
    build.add_argument("--target-end", default=DEFAULT_TARGET_END)
    build.add_argument("--output-dir", type=Path, required=True)
    chain = sub.add_parser("run-fixture-chain", help="run the fixture-only chain")
    chain.add_argument("--origin", default=DEFAULT_ORIGIN)
    chain.add_argument("--target-start", default=DEFAULT_TARGET_START)
    chain.add_argument("--target-end", default=DEFAULT_TARGET_END)
    chain.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    chain.add_argument("--bundle-dir", type=Path)
    chain.add_argument("--draw-count", type=int, default=adapters.DRAW_COUNT)
    args = parser.parse_args(argv)
    if args.command == "build-bundle":
        result = build_case_bundle(
            origin=args.origin,
            target_start=args.target_start,
            target_end=args.target_end,
            output_dir=args.output_dir,
            mode=args.mode,
        )
        print(json.dumps({
            "bundleDirectory": result["bundleDirectory"],
            "caseCount": result["caseCount"],
            "caseIds": result["cases"],
            "fixture": result["manifest"]["fixture"],
            "summary": result["manifest"]["summary"],
            "bundleTreeSha256": result["bundleRecord"]["bundleTreeSha256"],
        }, indent=2, sort_keys=True))
        return 0
    summary = run_fixture_chain(
        origin=args.origin,
        target_start=args.target_start,
        target_end=args.target_end,
        output_root=args.output_root,
        bundle_dir=args.bundle_dir,
        draw_count=args.draw_count,
    )
    print(json.dumps({
        "origin": summary["origin"],
        "caseCount": summary["caseCount"],
        "captureId": summary["captureId"],
        "checks": summary["checks"],
        "runSummary": str(args.output_root / "run-summary.json"),
    }, indent=2, sort_keys=True))
    return 0 if summary["checks"].get("allPassed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
