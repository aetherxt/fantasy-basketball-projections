#!/usr/bin/env python3
"""Bounded retrospective diagnostic for Part II.3 (duration-aware transitions).

Protocol
--------
* Hazards: frozen ``hazard-params.json`` (fit on development-block role
  episodes: earlier fit fold ``triggerDate <= 2025-12-15``, later development
  validation fold, refit on all development episodes; right-censored episodes
  included).
* Case slice: Task 2 ``diagnostic_repeat`` block (2026-12-16..2026-12-28,
  evidenceRole ``diagnostic``), primary R1 lead (noon-UTC day before target;
  target is the player's next appearance), bounded to <= 1,500 cases: all
  origin-known role-change cases plus a deterministic seed sample of stable
  cases.  No outcome state is used for selection.
* Arms on the same cases/seed/320 draws: ``fixed_workload`` (frozen recent
  workload adapter), ``constant_hazard``, ``duration_hazard``, and the optional
  ``ii2_robust_duration`` composition when the frozen II.2 adapter is present.
  Both role arms share identical emission profiles and mixture rule; only the
  hazard (constant vs duration) differs.
* All records are ``retrospective_diagnostic``; store under
  ``implementation/prospective-2027/part-2-task-3/store``.

Run:
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp \
        model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-3/run_diagnostic.py
"""
from __future__ import annotations

import gc
import hashlib
import json
import resource
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_duration as cd  # noqa: E402
from model import online_cohorts as oc  # noqa: E402
from model import online_role_eval as oe  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402
from model import replay_origin as ro  # noqa: E402

EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-3"
STORE_DIR = EVIDENCE_DIR / "store"
DB_PATH = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
MAX_CASES = 1400
SAMPLE_SEED = "part-2-task-3"
BLOCK = "diagnostic_repeat"
LEAD_OFFSET = 1
TASK2_LABELS = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/"
    "scorecard/case-labels.jsonl.gz")


def log(message: str) -> None:
    print(f"[part-2-task-3] {message}", flush=True)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def select_cases(env) -> tuple[list[dict], dict]:
    """Bounded deterministic case slice: all role-change + stable sample."""
    lead_cases = [
        case for case in env.cases
        if int(round(float(case.get("leadOffsetDays", 0)))) == LEAD_OFFSET
    ]
    role_cases = [case for case in lead_cases if bool(case.get("roleChange"))]
    stable_cases = [
        case for case in lead_cases if not bool(case.get("roleChange"))]
    stable_cases.sort(key=lambda case: (
        hashlib.sha256(
            f"{SAMPLE_SEED}|{pe.eval_key(case)}".encode()).hexdigest(),
        pe.eval_key(case)))
    budget = max(0, MAX_CASES - len(role_cases))
    selected = role_cases + stable_cases[:budget]
    selected.sort(key=lambda case: (
        str(case.get("targetDate")), pe.eval_key(case)))
    selection = {
        "block": BLOCK,
        "leadOffsetDays": LEAD_OFFSET,
        "selectionRule": (
            "all origin-known roleChange (roleForecastIndex 1..5) cases at the "
            "primary R1 lead in the diagnostic block plus a deterministic "
            "sha256(seed|caseKey) sample of stable cases up to "
            f"{MAX_CASES} cases; no outcome state used for selection"),
        "sampleSeed": SAMPLE_SEED,
        "leadCaseCount": len(lead_cases),
        "roleCaseCountAvailable": len(role_cases),
        "stableCaseCountAvailable": len(stable_cases),
        "selectedCases": len(selected),
        "selectedRoleCases": sum(1 for case in selected if case.get("roleChange")),
        "selectedStableCases": sum(
            1 for case in selected if not case.get("roleChange")),
    }
    return selected, selection


def build_evidence_rows(env, cases, outcome_index, origin_day_of) -> dict[str, dict]:
    """Extract origin-known player rows and verified teammate evidence."""
    connection = sqlite3.connect(
        "file:" + str(DB_PATH) + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    started = time.perf_counter()
    index = ro.EvidenceIndex(connection)
    log(f"evidence index built {time.perf_counter() - started:.1f}s "
        f"rss={rss_mb()}MB")
    extracted: dict[str, dict] = {}
    mismatch = 0
    intervening_counts: Counter = Counter()
    # Process one origin at a time and drop the full-player history snapshot
    # immediately so peak memory stays bounded (only the selected players'
    # rows are retained for the forecast phase).
    by_origin: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        by_origin[case["origin"]].append(case)
    number = 0
    for origin in sorted(by_origin):
        origin_cases = by_origin[origin]
        history = oc.origin_histories(
            index, origin, fallback_weights=oe.PRIMARY_WEIGHTS,
            target_date=str(origin)[:10])
        if hasattr(index, "cache"):
            index.cache.clear()
        for case in origin_cases:
            number += 1
            origin_day = origin_day_of(case)
            rows = history.get(case["playerId"], [])
            role = cd.resolve_role_state(rows, origin_day=origin_day, case=case)
            if role["roleChange"] != bool(case.get("roleChange")) or \
                    role["age"] != case.get("roleForecastIndex"):
                mismatch += 1
            teammate = None
            if role["roleChange"] and role.get("triggerDate"):
                evidence = cd.teammate_evidence(
                    outcome_index,
                    trigger_game_id=role["triggerGameId"],
                    trigger_date=role["triggerDate"],
                    player_id=case["playerId"],
                    team=case.get("team"))
                last_known = (date.fromisoformat(origin_day)
                              - timedelta(days=1)).isoformat()
                evidence["returnedBeforeOrigin"] = cd.teammate_returned_by(
                    outcome_index, evidence, last_known)
                teammate = evidence
            # Target must be the player's next appearance for the R1 lead;
            # check for an intervening played appearance strictly between the
            # origin information date and the target date.
            target_day = str(case.get("targetDate"))[:10]
            intervening = [
                row for row in outcome_index["byPlayer"].get(
                    case["playerId"], [])
                if row["played"] and origin_day <= row["date"] < target_day]
            intervening_counts[len(intervening)] += 1
            extracted[pe.eval_key(case)] = {
                "rows": rows,
                "role": role,
                "teammateEvidence": teammate,
                "interveningAppearances": len(intervening),
            }
        del history
        if number % 200 == 0 or number == len(cases):
            log(f"extracted {number}/{len(cases)} "
                f"origins={len(by_origin)} rss={rss_mb()}MB")
    del index
    connection.close()
    gc.collect()
    summary = {
        "origins": len(by_origin),
        "roleLabelMismatchCases": mismatch,
        "interveningAppearanceCounts": {
            str(key): value for key, value in sorted(intervening_counts.items())},
        "casesWithInterveningAppearance": int(sum(
            value for key, value in intervening_counts.items() if key > 0)),
    }
    return extracted, summary


def r1_next_appearance_check(cases, extracted, outcome_index) -> dict:
    """Verify the R1 target is the next appearance for selected cases."""
    not_next = 0
    for case in cases:
        item = extracted[pe.eval_key(case)]
        if item["interveningAppearances"] > 0:
            not_next += 1
    return {
        "rule": "no verified played appearance with origin_day <= date < target_date",
        "selectedCases": len(cases),
        "casesTargetNotNextAppearance": not_next,
    }


def arm_cohort_groups(cases, extracted) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        item = extracted[pe.eval_key(case)]
        role = item["role"]
        evidence = item["teammateEvidence"] or {}
        groups["all"].append(case)
        if case.get("roleChange"):
            groups["role_cohort"].append(case)
            if role["episodeActiveAtOrigin"]:
                groups["role_active_at_origin"].append(case)
            else:
                groups["role_reverted_before_origin"].append(case)
            index = case.get("roleForecastIndex")
            if index in (1, 2):
                groups["role_early_horizon"].append(case)
            if index in (3, 4, 5):
                groups["role_late_horizon"].append(case)
            if case.get("roleDirection") == "expansion":
                groups["role_expansion"].append(case)
            if case.get("roleDirection") == "contraction":
                groups["role_contraction"].append(case)
            if evidence.get("absentAtTrigger"):
                groups["role_teammate_absent"].append(case)
                if evidence.get("returnedBeforeOrigin"):
                    groups["role_teammate_returned"].append(case)
            else:
                groups["role_no_teammate_evidence"].append(case)
        else:
            groups["stable_cohort"].append(case)
    return dict(groups)


def main() -> int:
    started = time.perf_counter()
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    hazard_path = EVIDENCE_DIR / "hazard-params.json"
    if not hazard_path.exists():
        raise SystemExit(
            "hazard-params.json missing; run build_fixtures.py first")
    hazard_params = json.loads(hazard_path.read_text(encoding="utf-8"))
    hazard_sha = cd.sha256_file(hazard_path)
    recent_params = cd.load_recent_params()
    tuning_sha = cd.sha256_file(cd.DEFAULT_TUNING)

    # II.2 composition availability (lazy, optional).
    ii2_status = cd.ii2_adapter_status()
    composed_available = bool(ii2_status.get("available"))
    ii2_builder = cd.build_ii2_profile_builder(ii2_status) \
        if composed_available else None
    log(f"ii2 composition available={composed_available} "
        f"reason={ii2_status.get('reason')}")

    env = pe.load_retrospective_envelope(
        blocks=[BLOCK], lead_offsets=[LEAD_OFFSET])
    cases, selection = select_cases(env)
    log(f"selected {len(cases)} cases ({selection['selectedRoleCases']} role, "
        f"{selection['selectedStableCases']} stable)")
    outcome_index = cd.load_outcome_index()
    prior_pool = cd.load_prior_pool(BLOCK)

    def origin_day_of(case):
        return cd._origin_day(case)

    extracted, evidence_summary = build_evidence_rows(
        env, cases, outcome_index, origin_day_of)
    next_check = r1_next_appearance_check(cases, extracted, outcome_index)
    groups = arm_cohort_groups(cases, extracted)
    log(f"evidence extracted: {json.dumps(evidence_summary)}")

    outcomes = {pe.player_game_key(case): env.outcome_for(case)
                for case in cases}
    arms = [cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION]
    if composed_available:
        arms.append(cd.ARM_II2_COMPOSED)
    component_hashes = {
        "model/challenger_duration.py": cd.sha256_file(
            ROOT / "model/challenger_duration.py"),
        "hazard-params.json": hazard_sha,
        "tuning.json": tuning_sha,
        "source:dataset_cases": (env.manifest.get("sourceHashes") or {}).get(
            "dataset_cases"),
        "source:dataset_outcomes": (
            env.manifest.get("sourceHashes") or {}).get("dataset_outcomes"),
    }
    if composed_available:
        component_hashes["model/challenger_robust_workload.py"] = (
            ii2_status.get("moduleSha256"))
        component_hashes["robust-params.json"] = ii2_status.get("paramsSha256")
    artifact_versions = {
        arm: f"{cd.VERSION}+{hazard_sha[:12]}"
        + ("+ii2:" + str((ii2_status.get("paramsSha256") or "")[:12])
           if arm == cd.ARM_II2_COMPOSED else "")
        for arm in arms}
    manifest = pe.retrospective_manifest(
        arms, artifact_versions=artifact_versions,
        source_hashes=env.manifest.get("sourceHashes") or None,
        fit_hashes={
            "hazardParams": hazard_sha,
            "tuning": tuning_sha,
            "model/challenger_duration.py": component_hashes[
                "model/challenger_duration.py"],
        },
        name="Part II.3 duration-aware role transitions diagnostic",
        protocol_id="prospective-challenger-diagnostic")
    manifest_sha = pc.manifest_sha256(manifest)

    # ---- Forecasts + contract records (chunked appends, bounded memory) ---
    transition_audit: list[dict] = []
    parity = Counter()
    issued_counts: Counter = Counter()
    abstain_counts: Counter = Counter()
    started_forecast = time.perf_counter()
    all_case_keys = [pe.eval_key(case) for case in cases]
    chunk: list[dict] = []
    for index, case in enumerate(cases, start=1):
        key = pe.eval_key(case)
        item = extracted[key]
        rows = item["rows"]
        origin_day = origin_day_of(case)
        teammate = item["teammateEvidence"]
        primary = cd.forecast_case(
            case, rows, prior_pool=prior_pool, recent_params=recent_params,
            hazard_params=hazard_params,
            arms=(cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION),
            origin_day=origin_day, teammate_evidence=teammate)
        issued = dict(primary)
        if composed_available:
            issued.update(cd.forecast_case(
                case, rows, prior_pool=prior_pool,
                recent_params=recent_params, hazard_params=hazard_params,
                arms=(cd.ARM_II2_COMPOSED,), origin_day=origin_day,
                teammate_evidence=teammate,
                profile_builder=ii2_builder))
        # Duration-effect isolation checks from the issued draws.
        role_change = bool(case.get("roleChange"))
        if not role_change:
            identical = (
                np.array_equal(issued[cd.ARM_CONSTANT]["fpts"],
                               issued[cd.ARM_FIXED]["fpts"])
                and np.array_equal(issued[cd.ARM_DURATION]["fpts"],
                                   issued[cd.ARM_FIXED]["fpts"]))
            parity["stableCasesChecked"] += 1
            parity["stableCasesIdenticalAcrossArms"] += int(identical)
        else:
            parity["roleCasesChecked"] += 1
            identical = np.array_equal(
                issued[cd.ARM_CONSTANT]["fpts"],
                issued[cd.ARM_DURATION]["fpts"])
            parity["roleCasesConstantEqualsDuration"] += int(identical)
            parity["roleCasesWeightDiffersConstantVsDuration"] += int(
                not identical)
        audit_entry = {
            "caseKey": key,
            "playerId": case["playerId"],
            "targetDate": case["targetDate"],
            "roleChange": role_change,
            "roleDirection": case.get("roleDirection"),
            "roleForecastIndex": case.get("roleForecastIndex"),
            "resolvedAge": item["role"]["age"],
            "episodeActiveAtOrigin": item["role"]["episodeActiveAtOrigin"],
            "teammateAbsent": bool(
                (teammate or {}).get("absentAtTrigger")),
            "teammateReturnedBeforeOrigin": bool(
                (teammate or {}).get("returnedBeforeOrigin")),
            "interveningAppearances": item["interveningAppearances"],
            "arms": {
                arm: {
                    "status": issued[arm]["status"],
                    "mode": issued[arm]["meta"]["transition"]["mode"],
                    "hazard": issued[arm]["meta"]["transition"]["hazard"],
                    "weight": issued[arm]["meta"]["transition"]["weight"],
                    "mHat": issued[arm]["meta"]["emission"]["mHat"],
                    "preMHat": issued[arm]["meta"]["emission"]["preMHat"],
                    "allMHat": issued[arm]["meta"]["emission"]["allMHat"],
                    "fptsMean": issued[arm]["meta"]["forecast"]["fptsMean"],
                    "minutesMean": issued[arm]["meta"]["forecast"][
                        "minutesMean"],
                } for arm in arms
            },
        }
        transition_audit.append(audit_entry)
        for arm in arms:
            result = issued[arm]
            if result["present"]:
                issued_counts[arm] += 1
                chunk.append(pe.build_retrospective_record(
                    manifest, case, arm, result["fpts"], result["minutes"],
                    model_version=artifact_versions[arm],
                    source="part-2-task-3-duration",
                    fit_cutoff=case.get("blockPriorFitOrigin")
                    or str(case.get("origin"))[:10] + "T12:00:00+00:00",
                    extra_provenance={
                        "challenger": {
                            "module": "model/challenger_duration.py",
                            "arm": arm,
                            "roleAge": issued[arm]["meta"]["role"]["age"],
                            "mode": issued[arm]["meta"]["transition"]["mode"],
                            "hazard": issued[arm]["meta"]["transition"][
                                "hazard"],
                            "weight": issued[arm]["meta"]["transition"][
                                "weight"],
                            "roleMixtureWeight": issued[arm]["meta"][
                                "emission"]["weight"],
                            "emissionSource": issued[arm]["meta"].get(
                                "emissionSource"),
                        },
                    }))
            else:
                abstain_counts[arm] += 1
                chunk.append(pe.build_retrospective_record(
                    manifest, case, arm, None, None,
                    model_version=artifact_versions[arm],
                    source="part-2-task-3-duration",
                    fit_cutoff=case.get("blockPriorFitOrigin")
                    or str(case.get("origin"))[:10] + "T12:00:00+00:00",
                    status="abstained",
                    reason=str(result["reason"] or "NO_PROFILE"),
                    extra_provenance={"challenger": {
                        "module": "model/challenger_duration.py",
                        "arm": arm}}))
        if len(chunk) >= 360 or index == len(cases):
            pc.append_forecast_records(STORE_DIR, chunk, manifest=manifest)
            chunk = []
        if index % 200 == 0 or index == len(cases):
            log(f"forecasted {index}/{len(cases)} "
                f"{time.perf_counter() - started_forecast:.1f}s "
                f"rss={rss_mb()}MB")
    log(f"forecast loop done {time.perf_counter() - started_forecast:.1f}s")

    # Audit outputs (bounded, compact).
    with (EVIDENCE_DIR / "transition-audit.jsonl").open(
            "w", encoding="utf-8") as handle:
        for entry in transition_audit:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    # ---- Evaluation (delegated to evaluate_slices.py) --------------------
    # The store and transition audit are complete; evaluate_slices.py scores
    # the primary next-appearance slice and all role/horizon subsets.
    import os
    import subprocess
    subprocess.run(
        [sys.executable, str(EVIDENCE_DIR / "evaluate_slices.py")],
        cwd=str(ROOT), env=dict(os.environ), check=True)
    evaluation = json.loads(
        (EVIDENCE_DIR / "evaluation-summary.json").read_text(encoding="utf-8"))
    store_meta = {
        "directory": str(STORE_DIR.relative_to(ROOT)),
        "records": sum(
            1 for line in (STORE_DIR / "forecast-records.jsonl").open(
                "r", encoding="utf-8") if line.strip()),
        "bytes": sum(path.stat().st_size for path in STORE_DIR.iterdir()
                     if path.is_file()),
    }
    log(f"evaluation complete: {len(evaluation.get('groups') or {})} slices")

    # ---- Artifact manifests and run summary (bounded) --------------------
    subprocess.run(
        [sys.executable, str(EVIDENCE_DIR / "finalize_artifacts.py")],
        cwd=str(ROOT), env=dict(os.environ), check=True)
    log(f"done elapsed={time.perf_counter() - started:.1f}s rss={rss_mb()}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
