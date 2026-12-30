#!/usr/bin/env python3
"""Select the HMM dispersion-only factor on the development block only."""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import online_role_eval as oe  # noqa: E402
from model import replay_origin as ro  # noqa: E402
from model import ml_features as mf  # noqa: E402

DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
DEFAULT_CASES = ROOT / "data/eval/20261230/online-role-updates/cases/cases.jsonl.gz"
DEFAULT_OUTCOMES = ROOT / "data/eval/20261230/online-role-updates/cases/outcomes.jsonl.gz"
DEFAULT_OUTPUT = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/tuning-dispersion.json"
)

_WORKER = {}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def load_outcomes(path: Path) -> dict[str, dict]:
    outcomes = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                outcomes[str(record.get("outcomeId"))] = record
    return outcomes


def crps_row(draws: np.ndarray, actual: float) -> float:
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    if n == 0:
        return float("nan")
    index = np.arange(n, dtype=float)
    return float(np.abs(x - actual).mean()
                 - float(np.dot(2.0 * index - n + 1.0, x) / (n * n)))


def brier_mean(draws: np.ndarray, actual: float) -> float:
    draws = np.asarray(draws, dtype=float)
    total = 0.0
    for threshold in oe.THRESHOLDS:
        probability = float((draws > threshold).mean())
        total += (probability - (1.0 if actual > threshold else 0.0)) ** 2
    return total / len(oe.THRESHOLDS)


def _worker_init(db_path: str):
    connection = sqlite3.connect(
        "file:" + str(Path(db_path).resolve()) + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    index = ro.EvidenceIndex(connection)
    _WORKER.update({"connection": connection, "index": index})


def _run_origin(spec: dict):
    origin = spec["origin"]
    cases = spec["cases"]
    index = _WORKER["index"]
    evidence = index.evidence(
        origin, target_date=str(origin)[:10], policy="strict",
        calibration_mode="none", include_team=False,
        include_role_events=False, include_injuries=False,
        include_opportunity=False, include_schedule=False,
        fallback_weights=dict(oe.PRIMARY_WEIGHTS),
        fallback_scoring_provenance="online_role_eval_primary_fallback",
    )
    ro.attach_production_models(
        index, evidence, fit_models=True, artifacts_only=False,
        include_hmm=True, include_priors=True, include_closing=False,
        allow_legacy=True, fit_mode="retrospective_prefix_fit")
    grid = list(oe.DISPERSION_GRID)
    accum = {
        "weight": 0.0,
        "fptsCrps": np.zeros(len(grid)),
        "minsCrps": np.zeros(len(grid)),
        "fptsBrier": np.zeros(len(grid)),
        "fptsCov50": np.zeros(len(grid)),
        "fptsCov80": np.zeros(len(grid)),
        "minsCov50": np.zeros(len(grid)),
        "minsCov80": np.zeros(len(grid)),
        "fptsWidth80": np.zeros(len(grid)),
        "minsWidth80": np.zeros(len(grid)),
        "cases": 0,
    }
    for case in cases:
        weight = float(case.get("caseWeight", 1.0 / 3.0))
        result, internal = oe.run_hmm_common(evidence, case, include_role=True)
        if result.get("forecastBasis") != "assumes_playing":
            continue
        base_lines = (result.get("_research") or {}).get("lines") or []
        base_min = np.asarray(result.get("_minutesDraws") or [], dtype=float)
        base_scores = np.asarray(result.get("_draws") or [], dtype=float)
        profile = internal.get("profile")
        if len(base_lines) != oe.DRAW_COUNT or len(base_min) != oe.DRAW_COUNT \
                or profile is None:
            continue
        actual_fpts = case["actual"]["fpts"]
        actual_minutes = case["actual"]["minutes"]
        for i, factor in enumerate(grid):
            if abs(factor - 1.0) < 1e-12:
                minutes = base_min
                scores = base_scores
            else:
                lines, minutes, scores = oe.dispersion_lines(
                    base_lines, base_min, profile, factor,
                    seed=int(case.get("seed")))
            accum["weight"] += 0.0  # added once after loop
            accum["fptsCrps"][i] += weight * crps_row(scores, actual_fpts)
            accum["minsCrps"][i] += weight * crps_row(minutes, actual_minutes)
            accum["fptsBrier"][i] += weight * brier_mean(scores, actual_fpts)
            q = np.quantile(scores, [0.10, 0.25, 0.50, 0.75, 0.90])
            accum["fptsCov50"][i] += weight * float(q[1] <= actual_fpts <= q[3])
            accum["fptsCov80"][i] += weight * float(q[0] <= actual_fpts <= q[4])
            accum["fptsWidth80"][i] += weight * float(q[4] - q[0])
            qm = np.quantile(minutes, [0.10, 0.25, 0.50, 0.75, 0.90])
            accum["minsCov50"][i] += weight * float(qm[1] <= actual_minutes <= qm[3])
            accum["minsCov80"][i] += weight * float(qm[0] <= actual_minutes <= qm[4])
            accum["minsWidth80"][i] += weight * float(qm[4] - qm[0])
        accum["weight"] += weight
        accum["cases"] += 1
    return accum


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    outcomes = load_outcomes(args.outcomes)
    cases = []
    with gzip.open(args.cases, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            if case.get("block") != "development":
                continue
            outcome = outcomes.get(str(case.get("outcomeId")))
            if not isinstance(outcome, dict) or not outcome.get("playedVerified"):
                continue
            if not mf.outcome_authoritative(outcome, oe.PRIMARY_WEIGHTS):
                continue
            fpts = mf.score_outcome(outcome, oe.PRIMARY_WEIGHTS)
            minutes = outcome.get("minutes")
            if fpts is None or minutes is None:
                continue
            case = dict(case)
            case["actual"] = {"fpts": float(fpts), "minutes": float(minutes)}
            cases.append(case)
    if not cases:
        raise SystemExit("no authoritative development cases")
    groups: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        groups[str(case.get("origin"))].append(case)
    specs = [{"origin": origin, "cases": rows}
             for origin, rows in sorted(groups.items())]
    print(f"[dispersion] {len(cases)} authoritative dev cases in {len(specs)} origins; "
          f"workers={args.workers}", flush=True)
    totals = {
        "weight": 0.0,
        "fptsCrps": np.zeros(len(oe.DISPERSION_GRID)),
        "minsCrps": np.zeros(len(oe.DISPERSION_GRID)),
        "fptsBrier": np.zeros(len(oe.DISPERSION_GRID)),
        "fptsCov50": np.zeros(len(oe.DISPERSION_GRID)),
        "fptsCov80": np.zeros(len(oe.DISPERSION_GRID)),
        "minsCov50": np.zeros(len(oe.DISPERSION_GRID)),
        "minsCov80": np.zeros(len(oe.DISPERSION_GRID)),
        "fptsWidth80": np.zeros(len(oe.DISPERSION_GRID)),
        "minsWidth80": np.zeros(len(oe.DISPERSION_GRID)),
        "cases": 0,
    }
    safe_workers = oe.memory_aware_worker_limit(args.workers, hard_cap=6)
    if safe_workers < int(args.workers):
        print(f"[{("tune" if "dispersion" not in name else "dispersion")}] capping workers {args.workers} -> {safe_workers}", flush=True)
    workers = max(1, min(safe_workers, len(specs)))
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_worker_init,
            initargs=(str(args.db),)) as pool:
        futures = [pool.submit(_run_origin, spec) for spec in specs]
        done = 0
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            totals["weight"] += result["weight"]
            totals["cases"] += result["cases"]
            for key in ("fptsCrps", "minsCrps", "fptsBrier", "fptsCov50",
                        "fptsCov80", "minsCov50", "minsCov80",
                        "fptsWidth80", "minsWidth80"):
                totals[key] += result[key]
            done += 1
            if done % 10 == 0 or done == len(specs):
                print(f"[dispersion] {done}/{len(specs)} origins", flush=True)
    weight = max(totals["weight"], 1e-9)
    rows = []
    for i, factor in enumerate(oe.DISPERSION_GRID):
        rows.append({
            "factor": float(factor),
            "fptsCrps": float(totals["fptsCrps"][i] / weight),
            "minutesCrps": float(totals["minsCrps"][i] / weight),
            "objective": float((totals["fptsCrps"][i] + totals["minsCrps"][i]) / weight),
            "fptsMeanBrier": float(totals["fptsBrier"][i] / weight),
            "fptsCoverage50": float(totals["fptsCov50"][i] / weight),
            "fptsCoverage80": float(totals["fptsCov80"][i] / weight),
            "minutesCoverage50": float(totals["minsCov50"][i] / weight),
            "minutesCoverage80": float(totals["minsCov80"][i] / weight),
            "fptsWidth80": float(totals["fptsWidth80"][i] / weight),
            "minutesWidth80": float(totals["minsWidth80"][i] / weight),
        })
    best = min(rows, key=lambda row: (row["objective"], row["fptsMeanBrier"]))
    payload = {
        "schemaVersion": "online-role-tuning-dispersion-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "tunedOn": "development", "confirmationOutcomesOpened": False,
            "finalValidationOutcomesOpened": False,
        },
        "cases": totals["cases"],
        "weightSum": float(totals["weight"]),
        "grid": rows,
        "selected": best,
        "selectionRule": (
            "lowest weighted (FPTS CRPS + minutes CRPS); tie-break lower "
            "weighted FPTS mean Brier"),
        "inputs": {
            "database": {"path": str(args.db), "sha256": oe.sha256_file(args.db)},
            "cases": {"path": str(args.cases), "sha256": oe.sha256_file(args.cases)},
            "outcomes": {"path": str(args.outcomes),
                         "sha256": oe.sha256_file(args.outcomes)},
            "script": {"path": str(Path(__file__).resolve()),
                       "sha256": oe.sha256_file(Path(__file__).resolve())},
        },
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.output, payload)
    print(json.dumps({"selected": best, "cases": totals["cases"],
                      "elapsedSeconds": payload["elapsedSeconds"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
