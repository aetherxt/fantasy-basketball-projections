#!/usr/bin/env python3
"""Verify deterministic replay and benchmark update runtime for Task 2.

Archived Task 2 (v1) verification script: ``--prior-update-rule`` defaults to
``v1_double_empty`` so the archived ``online-role-eval-1`` replay/state
digests remain reproducible (see Fix 5); pass ``--prior-update-rule
v2_single_empty`` for the corrected prior-once rule.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import online_role_eval as oe  # noqa: E402
from model import replay_origin as ro  # noqa: E402

DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
DEFAULT_CASES = ROOT / "data/eval/20261230/online-role-updates/cases/cases.jsonl.gz"
DEFAULT_PRIORS = ROOT / "data/eval/20261230/online-role-updates/priors"
DEFAULT_TUNING = ROOT / "implementation/evaluation-run-20261230/online-role-updates/tuning.json"
DEFAULT_PREDICTIONS_SUMMARY = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-summary.json"
)
DEFAULT_OUTPUT = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/replay-verification.json"
)
PREDICT_SCRIPT = ROOT / "implementation/scripts/eval_online_20261230_predict.py"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def _select_sample_cases(path: Path, limit: int = 8, block: str = "confirmation"):
    selected = []
    seen_origins = set()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            if case.get("block") != block:
                continue
            origin = str(case.get("origin"))
            if origin in seen_origins and len(selected) >= limit:
                continue
            selected.append(case)
            seen_origins.add(origin)
            if len(selected) >= limit:
                break
    return selected


def _run_prediction_subprocess(cases_path: Path, output_path: Path,
                               summary_path: Path, tuning: Path,
                               workers: int = 2,
                               prior_update_rule: str = oe.LEGACY_PRIOR_UPDATE_RULE):
    command = [
        sys.executable, str(PREDICT_SCRIPT),
        "--cases", str(cases_path), "--blocks", "confirmation",
        "--output", str(output_path), "--summary", str(summary_path),
        "--tuning", str(tuning), "--workers", str(workers),
        "--prior-update-rule", str(prior_update_rule),
    ]
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(
            f"prediction subprocess failed: {completed.stderr[-2000:]}")
    return command, elapsed


def _npz_equal(left, right) -> dict:
    keys = sorted(set(left.files) | set(right.files))
    differences = []
    checked = 0
    for key in keys:
        if key not in left.files or key not in right.files:
            differences.append({"key": key, "reason": "missing_in_one_file"})
            continue
        a = left[key]
        b = right[key]
        if a.shape != b.shape:
            differences.append({"key": key, "reason": "shape",
                                "left": list(a.shape), "right": list(b.shape)})
            continue
        if a.dtype.kind in ("f", "c"):
            same = bool(np.array_equal(a, b, equal_nan=True))
        else:
            same = bool(np.array_equal(a, b))
        checked += 1
        if not same:
            differences.append({"key": key, "reason": "values"})
    return {"keys": len(keys), "comparedArrays": checked,
            "differences": differences, "identical": not differences}


def _profile_digest(profile: dict) -> str:
    payload = {
        "rows": int(profile["onlineRoleMetadata"]["rowsUsed"]),
        "mHat": profile["onlineRoleMetadata"]["mHat"],
        "sigma": profile["onlineRoleMetadata"]["sigma"],
        "asOf": profile["onlineRoleMetadata"]["asOf"],
        "quarterRows": len(profile["quarterRows"]),
        "rateSum": round(float(np.asarray(profile["rates"]).sum()), 6),
        "convSum": round(float(np.asarray(profile["conversion"]).sum()), 6),
        "countParams": {
            key: [round(float(v[0]), 6), round(float(v[1]), 6)]
            for key, v in sorted(profile["countParameters"].items())
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _draw_digest(result: dict) -> str:
    payload = {
        "scores": [round(float(v), 6) for v in result["_draws"]],
        "minutes": [round(float(v), 6) for v in result["_minutesDraws"]],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    parser.add_argument("--tuning", type=Path, default=DEFAULT_TUNING)
    parser.add_argument("--predictions-summary", type=Path,
                        default=DEFAULT_PREDICTIONS_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-cases", type=int, default=8)
    parser.add_argument(
        "--prior-update-rule", choices=oe.PRIOR_UPDATE_RULES,
        default=oe.LEGACY_PRIOR_UPDATE_RULE,
        help=("prior update rule for the predictor subprocess and profile "
              "builds; default v1_double_empty reproduces archived "
              "online-role-eval-1 replay digests, pass v2_single_empty for "
              "the corrected Fix 5 rule"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    tuning = json.loads(args.tuning.read_text(encoding="utf-8"))
    report: dict = {
        "schemaVersion": "online-role-replay-verification-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "priorUpdateRule": args.prior_update_rule,
        "evalVersion": (oe.LEGACY_EVAL_VERSION
                        if args.prior_update_rule == oe.LEGACY_PRIOR_UPDATE_RULE
                        else oe.EVAL_VERSION),
        "inputs": {
            "database": {"path": str(args.db), "sha256": oe.sha256_file(args.db)},
            "cases": {"path": str(args.cases), "sha256": oe.sha256_file(args.cases)},
            "tuning": {"path": str(args.tuning), "sha256": oe.sha256_file(args.tuning)},
            "script": {"path": str(Path(__file__).resolve()),
                       "sha256": oe.sha256_file(Path(__file__).resolve())},
        },
    }

    # 1) Fresh-process determinism on a small prepared-case sample.
    sample_cases = _select_sample_cases(args.cases, args.sample_cases)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sample_path = tmp_path / "sample-cases.jsonl.gz"
        with gzip.open(sample_path, "wt", encoding="utf-8") as handle:
            for case in sample_cases:
                handle.write(json.dumps(case) + "\n")
        outputs = []
        commands = []
        for index in (1, 2):
            pred = tmp_path / f"pred-{index}.npz"
            summary = tmp_path / f"pred-{index}.json"
            command, elapsed = _run_prediction_subprocess(
                sample_path, pred, summary, args.tuning, workers=2,
                prior_update_rule=args.prior_update_rule)
            commands.append({
                "command": " ".join(command), "elapsedSeconds": round(elapsed, 3),
            })
            outputs.append(np.load(pred))
        left, right = outputs
        determinism = _npz_equal(left, right)
        determinism["sampleCases"] = len(sample_cases)
        determinism["runs"] = commands
        determinism["caseIds"] = [str(x) for x in left["caseIds"].tolist()]
        report["determinism"] = determinism

    # 2) State replay after retry / duplicate / corrected final.
    connection = sqlite3.connect(
        "file:" + str(args.db.resolve()) + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    index = ro.EvidenceIndex(connection)
    try:
        origin = str(sample_cases[0].get("origin"))
        evidence = index.evidence(
            origin, target_date=origin[:10], policy="strict",
            calibration_mode="none", include_team=False,
            include_role_events=False, include_injuries=False,
            include_opportunity=False, include_schedule=False,
            fallback_weights=dict(oe.PRIMARY_WEIGHTS),
            fallback_scoring_provenance="online_role_eval_primary_fallback")
        known_dates = []
        for rows in (evidence.get("histories") or {}).values():
            for row in rows:
                day = str(row.get("date", ""))[:10]
                if day:
                    known_dates.append(day)
        max_known = max(known_dates) if known_dates else None
        # Pick a player with enough played history.
        histories = evidence.get("histories") or {}
        player_id = None
        rows_all = []
        for pid, rows in sorted(histories.items()):
            played = oe._played_rows(
                rows, str(sample_cases[0].get("targetDate"))[:10])
            if len(played) >= 12:
                player_id = pid
                rows_all = played
                break
        if player_id is None:
            raise RuntimeError("no player with sufficient played history")
        block = str(sample_cases[0].get("block"))
        with open(Path(args.priors) / f"{block}.pkl", "rb") as handle:
            prior_pool = pickle.load(handle)
        team = rows_all[-1].get("team")
        params = tuning["pooled"]
        target_day = str(sample_cases[0].get("targetDate"))[:10]
        game = {"gameId": "verify", "targetDate": target_day}
        profile = oe.build_pooled_profile(
            rows_all, target_day, team, prior_pool, params,
            as_of_date=target_day, arm_label="online_update",
            prior_update_rule=args.prior_update_rule)
        result = oe.simulate_profile(
            profile, player_id=player_id, team=team, game=game,
            weights=oe.PRIMARY_WEIGHTS, seed=20261230)
        digest = _draw_digest(result)
        profile_digest = _profile_digest(profile)
        # Retry: repeat the same build twice.
        retry_profile = oe.build_pooled_profile(
            rows_all, target_day, team, prior_pool, params,
            as_of_date=target_day, arm_label="online_update",
            prior_update_rule=args.prior_update_rule)
        retry_result = oe.simulate_profile(
            retry_profile, player_id=player_id, team=team, game=game,
            weights=oe.PRIMARY_WEIGHTS, seed=20261230)
        retry_digest = _draw_digest(retry_result)
        # Duplicate delivery: append a copy of the latest row; dedupe must
        # leave the state identical.
        duplicate_rows = list(rows_all) + [dict(rows_all[-1])]
        duplicate_profile = oe.build_pooled_profile(
            duplicate_rows, target_day, team, prior_pool, params,
            as_of_date=target_day, arm_label="online_update",
            prior_update_rule=args.prior_update_rule)
        duplicate_result = oe.simulate_profile(
            duplicate_profile, player_id=player_id, team=team, game=game,
            weights=oe.PRIMARY_WEIGHTS, seed=20261230)
        duplicate_digest = _draw_digest(duplicate_result)
        # Corrected final: edit the latest pre-target row's minutes/counts,
        # then rebuild from the corrected prefix twice.
        corrected = [dict(row) for row in rows_all]
        changed = dict(corrected[-1])
        changed["min"] = float(changed.get("min", 0) or 0) + 6.0
        changed["fga"] = int(changed.get("fga", 0) or 0) + 4
        changed["fgm"] = int(changed.get("fgm", 0) or 0) + 2
        changed["pts"] = 2 * (changed["fgm"] - int(changed.get("fg3m", 0) or 0)) \
            + 3 * int(changed.get("fg3m", 0) or 0) + int(changed.get("ftm", 0) or 0)
        corrected[-1] = changed
        corrected_profile = oe.build_pooled_profile(
            corrected, target_day, team, prior_pool, params,
            as_of_date=target_day, arm_label="online_update",
            prior_update_rule=args.prior_update_rule)
        corrected_result = oe.simulate_profile(
            corrected_profile, player_id=player_id, team=team, game=game,
            weights=oe.PRIMARY_WEIGHTS, seed=20261230)
        corrected_digest = _draw_digest(corrected_result)
        corrected_profile2 = oe.build_pooled_profile(
            corrected, target_day, team, prior_pool, params,
            as_of_date=target_day, arm_label="online_update",
            prior_update_rule=args.prior_update_rule)
        corrected_result2 = oe.simulate_profile(
            corrected_profile2, player_id=player_id, team=team, game=game,
            weights=oe.PRIMARY_WEIGHTS, seed=20261230)
        corrected_digest2 = _draw_digest(corrected_result2)
        report["stateReplay"] = {
            "origin": origin,
            "block": block,
            "playerId": player_id,
            "rows": len(rows_all),
            "maxOriginKnownDate": max_known,
            "originDate": origin[:10],
            "originBoundaryOk": (max_known is not None
                                 and max_known < origin[:10]),
            "retryIdentical": bool(digest == retry_digest),
            "duplicateDeliveryIdentical": bool(digest == duplicate_digest),
            "correctedFinalChangedState": bool(digest != corrected_digest),
            "correctedFinalReplayIdentical": bool(
                corrected_digest == corrected_digest2),
            "profileDigest": profile_digest,
            "retryDrawDigest": retry_digest,
            "duplicateDrawDigest": duplicate_digest,
            "correctedProfileDigest": _profile_digest(corrected_profile),
            "correctedDrawDigest": corrected_digest,
            "correctedReplayDrawDigest": corrected_digest2,
            "mHatBefore": profile["onlineRoleMetadata"]["mHat"],
            "mHatAfterCorrection": corrected_profile["onlineRoleMetadata"]["mHat"],
        }

        # 3) Runtime microbenchmark on the sampled history.
        iterations = 20
        timings = {"buildPooledMs": [], "buildRecentMs": [],
                   "simulateMs": [], "dispersionMs": []}
        recent_params = tuning["recent"]
        for index_iter in range(iterations):
            t0 = time.perf_counter()
            current_profile = oe.build_pooled_profile(
                rows_all, target_day, team, prior_pool, params,
                as_of_date=target_day, arm_label="online_update",
                prior_update_rule=args.prior_update_rule)
            timings["buildPooledMs"].append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            recent_profile = oe.build_recent_profile(
                rows_all, target_day, team, prior_pool, recent_params,
                prior_update_rule=args.prior_update_rule)
            timings["buildRecentMs"].append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            simulated = oe.simulate_profile(
                current_profile, player_id=player_id, team=team, game=game,
                weights=oe.PRIMARY_WEIGHTS, seed=20261230 + index_iter)
            timings["simulateMs"].append((time.perf_counter() - t0) * 1000.0)
            if index_iter == 0:
                dispersion_base_lines = simulated["_research"]["lines"]
                dispersion_base_minutes = np.asarray(
                    simulated["_minutesDraws"], dtype=float)
            t0 = time.perf_counter()
            oe.dispersion_lines(
                dispersion_base_lines, dispersion_base_minutes, current_profile,
                float(tuning["dispersion"]["factor"]), seed=20261230)
            timings["dispersionMs"].append((time.perf_counter() - t0) * 1000.0)
        report["microbenchmark"] = {
            "iterations": iterations,
            "meanMs": {key: round(float(np.mean(values)), 4)
                       for key, values in timings.items()},
            "medianMs": {key: round(float(np.median(values)), 4)
                         for key, values in timings.items()},
            "note": ("single-process microbenchmark after evidence load on one "
                     "sampled player; full-run timings are in the predictions "
                     "summary"),
        }
    finally:
        connection.close()

    # 4) Full-run timing evidence, when available.
    if args.predictions_summary.exists():
        summary = json.loads(args.predictions_summary.read_text(encoding="utf-8"))
        report["fullRunRuntime"] = {
            "path": str(args.predictions_summary),
            "sha256": oe.sha256_file(args.predictions_summary),
            "caseCount": summary.get("caseCount"),
            "groupCount": summary.get("groupCount"),
            "elapsedSeconds": summary.get("elapsedSeconds"),
            "runtimeBenchmark": summary.get("runtimeBenchmark"),
        }
    report["elapsedSeconds"] = round(time.perf_counter() - started, 3)
    write_json(args.output, report)
    print(json.dumps({
        "determinism": report.get("determinism", {}).get("identical"),
        "stateReplay": report.get("stateReplay", {}),
        "microbenchmark": report.get("microbenchmark", {}).get("meanMs"),
        "fullRunElapsedSeconds": (report.get("fullRunRuntime") or {}).get(
            "elapsedSeconds"),
        "output": str(args.output),
    }, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
