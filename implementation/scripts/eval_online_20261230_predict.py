#!/usr/bin/env python3
"""Generate frozen Task 2 online-role forecasts for prepared cases.

Reads prepared cases/cohort labels and block-start prior pools, builds origin
evidence once per origin, and runs all six arms with the common simulation
configuration.  Writes one compact npz with score/minutes draws, presence and
forecast opportunity summaries per arm.  Prediction only uses origin-known
histories; outcomes are never read here.

Archived Task 2 (v1) script: ``--prior-update-rule`` defaults to
``v1_double_empty`` so archived ``online-role-eval-1`` predictions remain
byte-reproducible (see Fix 5); pass ``--prior-update-rule v2_single_empty`` for
the corrected prior-once rule.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import pickle
import sqlite3
import sys
import time
from collections import Counter
from datetime import date, datetime, timezone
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
DEFAULT_OUTPUT = ROOT / "data/eval/20261230/online-role-updates/predictions/predictions.npz"
DEFAULT_TUNING = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/tuning.json"
)
DEFAULT_SUMMARY = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-summary.json"
)

_WORKER = {}


def sha256_file(path: Path) -> str:
    return oe.sha256_file(path)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def _worker_init(db_path: str, priors_dir: str, tuning: dict, arms: list[str],
                 prior_update_rule: str = oe.LEGACY_PRIOR_UPDATE_RULE):
    connection = sqlite3.connect(
        "file:" + str(Path(db_path).resolve()) + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    index = ro.EvidenceIndex(connection)
    _WORKER.update({
        "connection": connection,
        "index": index,
        "priors_dir": priors_dir,
        "tuning": tuning,
        "arms": arms,
        "prior_update_rule": prior_update_rule,
        "prior_pools": {},
    })


def _load_prior_pool(block: str):
    pools = _WORKER["prior_pools"]
    if block not in pools:
        path = Path(_WORKER["priors_dir"]) / f"{block}.pkl"
        with open(path, "rb") as handle:
            pools[block] = pickle.load(handle)
    return pools[block]


def _evidence_for_origin(origin: str, cases: list[dict], need_hmm: bool):
    index = _WORKER["index"]
    first = cases[0]
    evidence = index.evidence(
        origin, target_date=str(origin)[:10], policy="strict",
        calibration_mode="none", include_team=False,
        include_role_events=False, include_injuries=False,
        include_opportunity=False, include_schedule=False,
        league=first.get("league"), season=first.get("season"),
        fallback_weights=dict(oe.PRIMARY_WEIGHTS),
        fallback_scoring_provenance="online_role_eval_primary_fallback",
    )
    if need_hmm:
        ro.attach_production_models(
            index, evidence, fit_models=True, artifacts_only=False,
            include_hmm=True, include_priors=True, include_closing=False,
            allow_legacy=True, fit_mode="retrospective_prefix_fit")
    return evidence


def _empty_arm(n: int):
    return {
        "scoreDraws": np.full((n, oe.DRAW_COUNT), np.nan, dtype=np.float32),
        "minutesDraws": np.full((n, oe.DRAW_COUNT), np.nan, dtype=np.float32),
        "present": np.zeros(n, dtype=bool),
        "status": np.asarray([""] * n, dtype="U32"),
        "forecastBasis": np.asarray([""] * n, dtype="U40"),
        "reason": np.asarray([""] * n, dtype="U80"),
    }


def _arm_result(n: int, index: int, result: dict, lines, *, status: str | None = None):
    present = False
    score = minutes = None
    reason = ""
    basis = str(result.get("forecastBasis") or "unknown")
    if basis == "assumes_playing":
        score = np.asarray(result.get("_draws") or [], dtype=float)
        minutes = np.asarray(result.get("_minutesDraws") or [], dtype=float)
        if score.shape == (oe.DRAW_COUNT,) and minutes.shape == (oe.DRAW_COUNT,):
            present = bool(np.all(np.isfinite(score)) and np.all(np.isfinite(minutes)))
        if not present:
            reason = "NONFINITE_OR_SHORT_DRAWS"
    else:
        codes = result.get("reasonCodes") or []
        reason = ",".join(str(c) for c in codes)[:80]
    if status is None:
        status = "usable" if present else "unavailable"
    return present, status, basis, reason, score, minutes, lines


def _process_case(case: dict, evidence: dict, prior_pool: dict, tuning: dict,
                  arms: list[str]):
    # Archived Task 2 script: pin the v1 empty-history prior rule by default
    # (``v1_double_empty``) so the archived predictions are reproducible
    # byte-for-byte; pass ``--prior-update-rule v2_single_empty`` for the
    # corrected Fix 5 rule.  The rule travels to worker processes via
    # ``_WORKER`` so ``_run_origin``/``_process_case`` signatures stay stable.
    prior_update_rule = (_WORKER.get("prior_update_rule")
                         or oe.LEGACY_PRIOR_UPDATE_RULE)
    pid = str(case.get("playerId"))
    target_day = str(case.get("targetDate"))[:10]
    team = case.get("team")
    histories = evidence.get("histories") or {}
    rows_all = oe._played_rows(histories.get(pid, []), target_day)
    fixed_through = case.get("fixedThroughDate")
    rows_fixed = (
        [row for row in rows_all if str(row.get("date", ""))[:10] <= str(fixed_through)[:10]]
        if fixed_through else []
    )
    cohort = oe.assign_case_cohort(rows_fixed, prior_pool, target_day)
    use_rookie = bool(case.get("trueRookie")) and int(
        case.get("priorVerifiedAppearances") or 0) <= 5
    return_case = bool(case.get("injuryReturn")) and case.get("returnHorizon") is not None
    post_online = 0
    if return_case:
        for row in rows_all:
            day = str(row.get("date", ""))[:10]
            if fixed_through is None or day > str(fixed_through)[:10]:
                post_online += 1
    game = {
        "gameId": str(case.get("gameId")), "targetDate": target_day,
    }
    seed = int(case.get("seed"))
    output = {}
    timings: dict[str, float] = {}
    base_lines = None
    base_minutes = None
    base_meta = None
    profile_for_dispersion = None

    if "hmm_current" in arms:
        t0 = time.perf_counter()
        result, internal = oe.run_hmm_common(evidence, case, include_role=True)
        lines = (result.get("_research") or {}).get("lines") or []
        present, status, basis, reason, score, minutes, lines = _arm_result(
            1, 0, result, lines)
        output["hmm_current"] = (present, status, basis, reason, score, minutes,
                                 lines)
        if present:
            base_lines = lines
            base_minutes = minutes
            profile_for_dispersion = internal.get("profile")
            base_meta = result
        timings["hmm_current"] = time.perf_counter() - t0

    if "hmm_role_off" in arms:
        t0 = time.perf_counter()
        result, internal = oe.run_hmm_common(evidence, case, include_role=False)
        lines = (result.get("_research") or {}).get("lines") or []
        present, status, basis, reason, score, minutes, lines = _arm_result(
            1, 0, result, lines)
        output["hmm_role_off"] = (present, status, basis, reason, score, minutes,
                                  lines)
        timings["hmm_role_off"] = time.perf_counter() - t0

    if "hmm_dispersion" in arms:
        t0 = time.perf_counter()
        if base_lines is None or base_minutes is None or profile_for_dispersion is None:
            output["hmm_dispersion"] = (
                False, "unavailable", "unavailable",
                "BASE_HMM_UNAVAILABLE", None, None, [])
        else:
            factor = float(
                (tuning.get("dispersion") or {}).get("factor", 1.0))
            lines, minutes, score = oe.dispersion_lines(
                base_lines, base_minutes, profile_for_dispersion, factor,
                seed=seed)
            present = bool(
                len(lines) == oe.DRAW_COUNT and len(minutes) == oe.DRAW_COUNT
                and np.all(np.isfinite(score)) and np.all(np.isfinite(minutes)))
            output["hmm_dispersion"] = (
                present, "usable" if present else "unavailable",
                "assumes_playing" if present else "unavailable",
                "" if present else "DISPERSION_FAILED",
                score if present else None,
                minutes if present else None,
                lines if present else [],
            )
        timings["hmm_dispersion"] = time.perf_counter() - t0

    def candidate(arm, profile, budget_ok=True):
        if profile is None:
            return (False, "unavailable", "unavailable", "NO_PROFILE", None,
                    None, [])
        result = oe.simulate_profile(
            profile, player_id=pid, team=team, game=game,
            weights=oe.PRIMARY_WEIGHTS, seed=seed)
        lines = (result.get("_research") or {}).get("lines") or []
        present, status, basis, reason, score, minutes, lines = _arm_result(
            1, 0, result, lines)
        return (present, status, basis, reason, score, minutes, lines)

    if "recent_workload" in arms:
        t0 = time.perf_counter()
        recent_params = tuning.get("recent") or {}
        profile = oe.build_recent_profile(
            rows_all, target_day, team, prior_pool, recent_params,
            arm_label="recent_workload",
            prior_update_rule=prior_update_rule)
        output["recent_workload"] = candidate("recent_workload", profile)
        timings["recent_workload"] = time.perf_counter() - t0

    if "pooled_fixed" in arms:
        t0 = time.perf_counter()
        pooled_params = tuning.get("pooled") or {}
        profile = oe.build_pooled_profile(
            rows_fixed, target_day, team, prior_pool, pooled_params,
            cohort=cohort, use_rookie_pool=use_rookie,
            return_case=return_case, post_return_appearances=0,
            as_of_date=fixed_through if fixed_through else target_day,
            arm_label="pooled_fixed", prior_update_rule=prior_update_rule)
        output["pooled_fixed"] = candidate("pooled_fixed", profile)
        timings["pooled_fixed"] = time.perf_counter() - t0

    if "online_update" in arms:
        t0 = time.perf_counter()
        pooled_params = tuning.get("pooled") or {}
        profile = oe.build_pooled_profile(
            rows_all, target_day, team, prior_pool, pooled_params,
            cohort=cohort, use_rookie_pool=use_rookie,
            return_case=return_case, post_return_appearances=post_online,
            as_of_date=target_day, arm_label="online_update",
            prior_update_rule=prior_update_rule)
        output["online_update"] = candidate("online_update", profile)
        timings["online_update"] = time.perf_counter() - t0

    return output, timings


def _run_origin(spec: dict):
    origin = spec["origin"]
    cases = spec["cases"]
    block = spec["block"]
    arms = spec["arms"]
    # Monotonic clocks only: wall-clock time can step backwards (NTP/manual
    # changes) and must never be mixed with a monotonic start.
    started = time.perf_counter()
    prior_pool = _load_prior_pool(block)
    need_hmm = any(arm in oe.HMM_ARMS for arm in arms)
    t_evidence = time.perf_counter()
    evidence = _evidence_for_origin(origin, cases, need_hmm)
    evidence_seconds = time.perf_counter() - t_evidence
    n = len(cases)
    arrays = {arm: _empty_arm(n) for arm in arms}
    opp_summaries = {
        arm: {f"{stat}{suffix}": np.full(n, np.nan, dtype=np.float64)
              for stat in ("fga", "fg3a", "fta", "ast", "reb", "stl", "blk", "tov")
              for suffix in ("Mean", "Median")}
        for arm in arms
    }
    failures = []
    arm_case_seconds = {arm: 0.0 for arm in arms}
    case_loop_started = time.perf_counter()
    for idx, case in enumerate(cases):
        try:
            results, timings = _process_case(case, evidence, prior_pool,
                                             _WORKER["tuning"], arms)
        except Exception as error:  # noqa: BLE001 - explicit per-case failure
            failures.append({
                "caseId": case.get("caseId"),
                "error": f"{type(error).__name__}: {error}",
            })
            for arm in arms:
                arrays[arm]["status"][idx] = "error"
                arrays[arm]["reason"][idx] = f"{type(error).__name__}"[:80]
            continue
        for arm in arms:
            arm_case_seconds[arm] += float(timings.get(arm, 0.0))
        for arm in arms:
            present, status, basis, reason, score, minutes, lines = results[arm]
            arrays[arm]["status"][idx] = status
            arrays[arm]["forecastBasis"][idx] = basis
            arrays[arm]["reason"][idx] = reason
            if present:
                arrays[arm]["present"][idx] = True
                arrays[arm]["scoreDraws"][idx] = score.astype(np.float32)
                arrays[arm]["minutesDraws"][idx] = minutes.astype(np.float32)
                summary = oe.opportunity_summary(lines)
                for key, value in summary.items():
                    opp_summaries[arm][key][idx] = value
    return {
        "origin": origin,
        "block": block,
        "caseIds": [str(case.get("caseId")) for case in cases],
        "arrays": arrays,
        "oppSummaries": opp_summaries,
        "failures": failures,
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "evidenceSeconds": round(evidence_seconds, 3),
        "caseLoopSeconds": round(time.perf_counter() - case_loop_started, 3),
        "armCaseSeconds": {
            arm: round(value, 6) for arm, value in arm_case_seconds.items()
        },
        "armCaseCounts": {arm: n for arm in arms},
        "statusCounts": {
            arm: dict(Counter(str(x) for x in arrays[arm]["status"].tolist()))
            for arm in arms
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    parser.add_argument("--tuning", type=Path, default=DEFAULT_TUNING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--blocks", default="development,confirmation,final_validation,diagnostic")
    parser.add_argument("--arms", default=",".join(oe.ARMS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--prior-update-rule", choices=oe.PRIOR_UPDATE_RULES,
        default=oe.LEGACY_PRIOR_UPDATE_RULE,
        help=("prior update rule passed to build_pooled_profile; default "
              "v1_double_empty reproduces the archived online-role-eval-1 "
              "Task 2 predictions, pass v2_single_empty for the corrected "
              "Fix 5 rule"))
    args = parser.parse_args(argv)

    started = time.perf_counter()
    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tuning = json.loads(args.tuning.read_text(encoding="utf-8"))
    keep_fields = (
        "caseId", "block", "origin", "targetDate", "gameId", "playerId",
        "team", "seed", "fixedThroughDate", "trueRookie",
        "priorVerifiedAppearances", "injuryReturn", "returnHorizon",
        "league", "season",
    )
    cases = []
    opener = gzip.open if args.cases.suffix == ".gz" else open
    with opener(args.cases, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            full_case = json.loads(line)
            if full_case.get("block") in blocks:
                cases.append({key: full_case.get(key) for key in keep_fields})
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit("no cases selected")
    group_map: dict[tuple[str, str], list[dict]] = {}
    for case in cases:
        key = (str(case.get("block")), str(case.get("origin")))
        group_map.setdefault(key, []).append(case)
    specs = [
        {"block": key[0], "origin": key[1], "cases": rows, "arms": arms}
        for key, rows in sorted(group_map.items())
    ]
    print(f"[predict] {len(cases)} cases in {len(specs)} block/origin groups; "
          f"arms={arms}; workers={args.workers}", flush=True)
    safe_workers = oe.memory_aware_worker_limit(args.workers, hard_cap=6)
    if safe_workers < int(args.workers):
        print(f"[predict] capping workers {args.workers} -> {safe_workers} "
              "from available memory", flush=True)
    workers = max(1, min(safe_workers, len(specs)))
    n = len(cases)
    order = [str(case.get("caseId")) for case in cases]
    case_index = {case_id: index for index, case_id in enumerate(order)}
    output = {"caseIds": np.asarray(order), "block": np.asarray(
        [str(case.get("block")) for case in cases])}
    for arm in arms:
        output[f"{arm}_scoreDraws"] = np.full((n, oe.DRAW_COUNT), np.nan, dtype=np.float32)
        output[f"{arm}_minutesDraws"] = np.full((n, oe.DRAW_COUNT), np.nan, dtype=np.float32)
        output[f"{arm}_present"] = np.zeros(n, dtype=bool)
        output[f"{arm}_status"] = np.full(n, "", dtype="U32")
        output[f"{arm}_forecastBasis"] = np.full(n, "", dtype="U40")
        output[f"{arm}_reason"] = np.full(n, "", dtype="U80")
        for stat in ("fga", "fg3a", "fta", "ast", "reb", "stl", "blk", "tov"):
            for suffix in ("Mean", "Median"):
                output[f"{arm}_{stat}{suffix}"] = np.full(n, np.nan, dtype=np.float64)
    failures = []
    group_count = 0
    evidence_seconds_total = 0.0
    case_loop_seconds_total = 0.0
    arm_case_seconds_total = {arm: 0.0 for arm in arms}
    arm_case_counts_total = {arm: 0 for arm in arms}
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_worker_init,
            initargs=(str(args.db), str(args.priors), tuning, arms,
                      args.prior_update_rule)) as pool:
        futures = [pool.submit(_run_origin, spec) for spec in specs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            group_count += 1
            indices = np.asarray(
                [case_index[str(case_id)] for case_id in result["caseIds"]],
                dtype=np.int64)
            for arm in arms:
                arrays = result["arrays"][arm]
                output[f"{arm}_status"][indices] = arrays["status"]
                output[f"{arm}_forecastBasis"][indices] = arrays["forecastBasis"]
                output[f"{arm}_reason"][indices] = arrays["reason"]
                output[f"{arm}_present"][indices] = arrays["present"]
                present_mask = arrays["present"]
                if present_mask.any():
                    output[f"{arm}_scoreDraws"][indices[present_mask]] = \
                        arrays["scoreDraws"][present_mask]
                    output[f"{arm}_minutesDraws"][indices[present_mask]] = \
                        arrays["minutesDraws"][present_mask]
                for key, values in result["oppSummaries"][arm].items():
                    output[f"{arm}_{key}"][indices] = values
            failures.extend(result["failures"])
            evidence_seconds_total += float(result.get("evidenceSeconds", 0.0))
            case_loop_seconds_total += float(result.get("caseLoopSeconds", 0.0))
            for arm in arms:
                arm_case_seconds_total[arm] += float(
                    result["armCaseSeconds"].get(arm, 0.0))
                arm_case_counts_total[arm] += int(
                    result["armCaseCounts"].get(arm, 0))
            print(f"[predict] {result['block']} {result['origin']} "
                  f"cases={len(result['caseIds'])} "
                  f"status={result['statusCounts']} "
                  f"t={result['elapsedSeconds']}s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **output)
    runtime_benchmark = {
        "groupCount": group_count,
        "evidenceAndModelAttachSeconds": round(evidence_seconds_total, 3),
        "caseLoopSeconds": round(case_loop_seconds_total, 3),
        "arms": {
            arm: {
                "caseCount": arm_case_counts_total[arm],
                "totalSeconds": round(arm_case_seconds_total[arm], 3),
                "millisecondsPerCase": round(
                    1000.0 * arm_case_seconds_total[arm]
                    / max(1, arm_case_counts_total[arm]), 4),
            }
            for arm in arms
        },
        "note": (
            "Per-case arm timings exclude origin evidence/model attach; "
            "parallel wall time is in elapsedSeconds."),
    }
    summary = {
        "schemaVersion": "online-role-predictions-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "retrospective": True, "authoritative": False,
            "activationAllowed": False, "testOutcomesUsedForPrediction": False,
        },
        "database": {"path": str(args.db), "sha256": sha256_file(args.db)},
        "cases": str(args.cases), "casesSha256": sha256_file(args.cases),
        "tuning": str(args.tuning), "tuningSha256": sha256_file(args.tuning),
        "priorPools": {
            block: sha256_file(Path(args.priors) / f"{block}.pkl")
            for block in blocks
            if (Path(args.priors) / f"{block}.pkl").exists()
        },
        "blocks": blocks, "arms": arms, "caseCount": n,
        "groupCount": group_count,
        "armPresentCounts": {
            arm: int(output[f"{arm}_present"].sum()) for arm in arms
        },
        "armStatusCounts": {
            arm: dict(Counter(str(x) for x in output[f"{arm}_status"].tolist()))
            for arm in arms
        },
        "failures": failures[:200],
        "failureCount": len(failures),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "runtimeBenchmark": runtime_benchmark,
        "caseSeedRule": "prepared case seed (ml_features.case_seed) shared by every arm",
        "priorUpdateRule": args.prior_update_rule,
        "evalVersion": (oe.LEGACY_EVAL_VERSION
                        if args.prior_update_rule == oe.LEGACY_PRIOR_UPDATE_RULE
                        else oe.EVAL_VERSION),
        "drawCount": oe.DRAW_COUNT,
        "output": {"path": str(args.output), "sha256": sha256_file(args.output)},
    }
    write_json(args.summary, summary)
    print(json.dumps({k: summary[k] for k in (
        "caseCount", "groupCount", "armPresentCounts", "armStatusCounts",
        "failureCount", "elapsedSeconds", "output")}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
