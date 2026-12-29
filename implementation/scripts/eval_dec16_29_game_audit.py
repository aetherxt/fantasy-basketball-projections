#!/usr/bin/env python3
"""Emit a per-game official schedule/final audit for December 16-29, 2026.

This is a supplemental source audit for the fixed evaluation run. It does not
change the frozen model artifacts, predictions, or scorecard. For every scheduled
game in the window it records the official game id, tipoff, matchup, final
coverage state, and a compact summary/hash of the player box-score rows used by
grading. Pending games are emitted explicitly rather than omitted.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
DEFAULT_OUTPUT = (
    ROOT
    / "implementation/evaluation-run-20261229/dec16-29/official-game-audit.json"
)
WINDOW_START = "2026-12-16"
WINDOW_END = "2026-12-29"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(value, default):
    if value in (None, "", b""):
        return default
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, (list, dict)):
        return value
    return json.loads(value)


def _box_rows(rows):
    boxes = []
    for _player, body in sorted(rows, key=lambda item: str(item[0])):
        payload = dict(body)
        payload["player"] = str(payload.get("player", _player))
        boxes.append(payload)
    canonical = json.dumps(
        boxes, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return boxes, hashlib.sha256(canonical).hexdigest()


def build_audit(db_path: Path) -> dict:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        schedule_row = connection.execute(
            "SELECT payload, known_from FROM schedule_revisions "
            "ORDER BY known_from DESC LIMIT 1"
        ).fetchone()
        if schedule_row is None:
            raise ValueError("no schedule revision in the private database")
        schedule = json.loads(gzip.decompress(schedule_row["payload"]))
        games = [
            dict(game)
            for game in schedule.get("games") or []
            if WINDOW_START <= str(game.get("date")) <= WINDOW_END
        ]
        coverage = {
            str(row["game"]): dict(row)
            for row in connection.execute(
                "SELECT * FROM final_game_coverage WHERE date BETWEEN ? AND ?",
                (WINDOW_START, WINDOW_END),
            )
        }
        revisions = {
            str(game): int(count)
            for game, count in connection.execute(
                "SELECT game, COUNT(*) FROM final_game_coverage_revisions "
                "WHERE date BETWEEN ? AND ? GROUP BY game",
                (WINDOW_START, WINDOW_END),
            )
        }
        box_rows = defaultdict(list)
        for game, player, body in connection.execute(
            "SELECT game, player, body FROM appearances "
            "WHERE game IN (SELECT game FROM final_game_coverage "
            "WHERE date BETWEEN ? AND ?)",
            (WINDOW_START, WINDOW_END),
        ):
            box_rows[str(game)].append(
                (str(player), json.loads(gzip.decompress(body)))
            )
        conflict_count = int(
            connection.execute(
                "SELECT COUNT(*) FROM final_coverage_conflicts"
            ).fetchone()[0]
        )
    finally:
        connection.close()

    entries = []
    optional_counts = Counter()
    final_sources = Counter()
    by_date = {}
    pending_game_ids = []
    for game in sorted(games, key=lambda item: (str(item.get("date")), str(item.get("gameId")))):
        game_id = str(game.get("gameId"))
        date = str(game.get("date"))
        row = coverage.get(game_id)
        if row is None:
            raise ValueError(f"no final-coverage row for scheduled game {game_id}")
        evidence = _load_json(row.get("evidence_summary"), {})
        missing_players = _load_json(row.get("missing_players"), [])
        unresolved_reasons = _load_json(row.get("unresolved_reasons"), [])
        rows = sorted(box_rows.get(game_id, []), key=lambda item: str(item[0]))
        boxes, box_sha = _box_rows(rows)
        team_points = Counter()
        team_boxes = Counter()
        for box in boxes:
            team = str(box.get("team") or "")
            if not team:
                continue
            team_boxes[team] += 1
            points = box.get("pts")
            if isinstance(points, (int, float)):
                team_points[team] += float(points)
        verified_final = bool(row.get("verified_final"))
        pending = not verified_final
        final_status = row.get("final_status")
        if pending:
            pending_game_ids.append(game_id)
        optional = evidence.get("optional") if isinstance(evidence, dict) else None
        if isinstance(optional, dict):
            for key, value in optional.items():
                optional_counts[f"{key}:{value}"] += 1
        final_sources[str(row.get("final_source"))] += 1
        date_bucket = by_date.setdefault(
            date,
            {
                "scheduledGames": 0,
                "verifiedFinalGames": 0,
                "pendingGames": 0,
                "staleGames": 0,
                "statusCounts": Counter(),
            },
        )
        date_bucket["scheduledGames"] += 1
        date_bucket["verifiedFinalGames"] += int(verified_final)
        date_bucket["pendingGames"] += int(pending)
        date_bucket["staleGames"] += int(bool(row.get("stale")))
        date_bucket["statusCounts"][str(final_status)] += 1
        entries.append({
            "gameId": game_id,
            "date": date,
            "tipoffUtc": game.get("tipoff") or game.get("scheduledTipoff"),
            "verifiedTipoffUtc": game.get("verifiedTipoff"),
            "week": game.get("week"),
            "weekNumber": game.get("weekNumber"),
            "homeTeamId": game.get("homeTeamId"),
            "awayTeamId": game.get("awayTeamId"),
            "home": game.get("home"),
            "away": game.get("away"),
            "homeName": game.get("homeName"),
            "awayName": game.get("awayName"),
            "schedule": {
                "status": game.get("status"),
                "statusText": game.get("statusText"),
                "source": game.get("source"),
                "season": game.get("season"),
                "weekAssignmentSource": game.get("weekAssignmentSource"),
                "weekAssignmentVerified": bool(
                    game.get("weekAssignmentVerified")
                ),
            },
            "final": {
                "verifiedFinal": verified_final,
                "pending": pending,
                "finalStatus": final_status,
                "coverageStatus": row.get("coverage_status"),
                "finalized": bool(row.get("finalized")),
                "stale": bool(row.get("stale")),
                "staleReason": row.get("stale_reason"),
                "finalSource": row.get("final_source"),
                "finalRevision": row.get("final_revision"),
                "finalKnownFrom": row.get("final_known_from"),
                "finalObservedAt": row.get("final_observed_at"),
                "finalPayloadHash": row.get("final_payload_hash"),
                "boxComplete": bool(row.get("box_complete")),
                "dnpStatusComplete": bool(row.get("dnp_status_complete")),
                "playerCoverageComplete": bool(
                    row.get("player_coverage_complete")
                ),
                "periodStatus": row.get("period_status"),
                "closingStatus": row.get("closing_status"),
                "disciplineStatus": row.get("discipline_status"),
                "teamEvidenceStatus": row.get("team_evidence_status"),
                "missingPlayers": missing_players,
                "unresolvedReasons": unresolved_reasons,
                "revisionCount": int(revisions.get(game_id, 0)),
            },
            "boxScore": {
                "playerRowCount": len(boxes),
                "rowCountByTeam": dict(sorted(team_boxes.items())),
                "teamPointsFromBoxScore": dict(sorted(team_points.items())),
                "rowsSha256": None if not boxes else box_sha,
                "verifiedPlayedRows": evidence.get("verifiedPlayed"),
                "verifiedDnpRows": evidence.get("verifiedDnp"),
            },
        })

    summary_by_date = []
    for date in sorted(by_date):
        bucket = by_date[date]
        summary_by_date.append({
            "date": date,
            "scheduledGames": bucket["scheduledGames"],
            "verifiedFinalGames": bucket["verifiedFinalGames"],
            "pendingGames": bucket["pendingGames"],
            "staleGames": bucket["staleGames"],
            "statusCounts": dict(sorted(bucket["statusCounts"].items())),
        })

    audited_games = set(coverage)
    games_by_id = {entry["gameId"]: entry for entry in entries}
    if len(games_by_id) != len(entries):
        raise ValueError("duplicate scheduled game id in audit")
    missing_coverage = sorted(set(games_by_id) - audited_games)
    if missing_coverage:
        raise ValueError(f"games missing coverage: {missing_coverage[:5]}")
    extra_coverage = sorted(audited_games - set(games_by_id))
    if extra_coverage:
        raise ValueError(f"coverage rows outside schedule: {extra_coverage[:5]}")
    total_games = len(entries)
    verified_games = sum(1 for entry in entries if entry["final"]["verifiedFinal"])
    pending_games = sum(1 for entry in entries if entry["final"]["pending"])
    stale_games = sum(1 for entry in entries if entry["final"]["stale"])
    files_with_missing_players = sum(
        1 for entry in entries if entry["final"]["missingPlayers"]
    )
    unresolved = sum(
        1 for entry in entries if entry["final"]["unresolvedReasons"]
    )
    multiple_revisions = sum(
        1 for entry in entries if entry["final"]["revisionCount"] > 1
    )
    summary = {
        "scheduledGames": total_games,
        "verifiedFinalGames": verified_games,
        "pendingGames": pending_games,
        "staleGames": stale_games,
        "gamesWithMissingPlayers": files_with_missing_players,
        "gamesWithUnresolvedReasons": unresolved,
        "gamesWithMultipleCoverageRevisions": multiple_revisions,
        "finalCoverageConflictCount": conflict_count,
        "pendingGameIds": pending_game_ids,
        "finalSourceCounts": dict(sorted(final_sources.items())),
        "optionalStatusCounts": dict(sorted(optional_counts.items())),
        "byDate": summary_by_date,
    }
    return {
        "schemaVersion": "dec16-29-official-game-audit-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "window": {"targetDateStart": WINDOW_START, "targetDateEnd": WINDOW_END},
        "sourceDatabase": {
            "path": str(db_path.relative_to(ROOT)),
            "sha256": sha256_file(db_path),
        },
        "schedule": {
            "revisionId": (
                next(iter(coverage.values())).get("schedule_revision_id")
                if coverage else None
            ),
            "knownFrom": (
                next(iter(coverage.values())).get("schedule_known_from")
                if coverage else None
            ),
            "source": (
                next(iter(coverage.values())).get("schedule_source")
                if coverage else None
            ),
        },
        "summary": summary,
        "games": entries,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    audit = build_audit(args.db)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit["summary"], indent=2, sort_keys=True))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
