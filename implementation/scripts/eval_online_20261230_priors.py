#!/usr/bin/env python3
"""Build the frozen block-start prior pools for the Task 2 backtest."""
from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import online_role_eval as oe  # noqa: E402
from model import replay_origin as ro  # noqa: E402

DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
DEFAULT_BIOS = (
    ROOT / "data/eval/20261230/online-role-updates/player-bios/bios.jsonl.gz"
)
DEFAULT_OUTPUT = ROOT / "data/eval/20261230/online-role-updates/priors"
DEFAULT_SUMMARY = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/prior-pools.json"
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--bios", type=Path, default=DEFAULT_BIOS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--blocks", default=",".join(oe.BLOCK_NAMES))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    bios = oe.load_bios(args.bios) if args.bios.exists() else {}
    args.output.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        "file:" + str(args.db.resolve()) + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    index = ro.EvidenceIndex(connection)
    summary_blocks = {}
    try:
        for block in oe.BLOCKS:
            if block["name"] not in blocks:
                continue
            origin = block["priorFitOrigin"]
            cutoff_day = date.fromisoformat(origin[:10])
            through = (cutoff_day - timedelta(days=1)).isoformat()
            evidence = index.evidence(
                origin, target_date=block["start"], policy="strict",
                calibration_mode="none", include_team=True,
                include_role_events=False, include_injuries=False,
                include_opportunity=False, include_schedule=False,
                fallback_weights=dict(oe.PRIMARY_WEIGHTS),
                fallback_scoring_provenance="online_role_eval_primary_fallback",
            )
            histories = evidence.get("histories") or {}
            pace = evidence.get("paceByGame") or {}
            final_rows = oe.final_rows_by_player(connection, through=through)
            prior_pool = oe.fit_prior_pool(
                histories, cutoff_day, pace, bios=bios, final_rows=final_rows)
            path = args.output / f"{block['name']}.pkl"
            with open(path, "wb") as handle:
                pickle.dump(prior_pool, handle, protocol=4)
            rookie_pool = prior_pool.get("rookiePool")
            summary_blocks[block["name"]] = {
                "priorFitOrigin": origin,
                "cutoffDay": cutoff_day.isoformat(),
                "targetStart": block["start"],
                "targetEnd": block["end"],
                "historyPlayers": len(histories),
                "paceEntries": len(pace),
                "priorThrough": (prior_pool.get("priors") or {}).get("through"),
                "cohortCount": len((prior_pool.get("priors") or {}).get("cohorts") or []),
                "pools": {
                    str(key): {
                        "rows": len(value.get("rows") or []),
                        "trainingPlayers": value.get("trainingPlayers"),
                        "minutesMean": round(float(value.get("minutesMean", 0.0)), 3),
                        "minutesStd": round(float(value.get("minutesStd", 0.0)), 3),
                    }
                    for key, value in (prior_pool.get("pools") or {}).items()
                },
                "rookiePoolStatus": prior_pool.get("rookiePoolStatus"),
                "rookiePool": None if rookie_pool is None else {
                    "rows": rookie_pool.get("rowCount"),
                    "trainingPlayers": rookie_pool.get("trainingPlayers"),
                    "minutesMean": round(float(rookie_pool.get("minutesMean", 0.0)), 3),
                    "minutesStd": round(float(rookie_pool.get("minutesStd", 0.0)), 3),
                },
                "path": str(path),
                "sha256": oe.sha256_file(path),
                "bytes": path.stat().st_size,
            }
            print(f"[priors] {block['name']}: histories={len(histories)} "
                  f"rookie={prior_pool.get('rookiePoolStatus')} "
                  f"sha={summary_blocks[block['name']]['sha256'][:12]}", flush=True)
    finally:
        connection.close()
    summary = {
        "schemaVersion": "online-role-prior-pools-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "database": {"path": str(args.db), "sha256": oe.sha256_file(args.db)},
        "bios": {"path": str(args.bios), "sha256": oe.sha256_file(args.bios),
                 "players": len(bios)} if args.bios.exists() else None,
        "blocks": summary_blocks,
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.summary, summary)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
