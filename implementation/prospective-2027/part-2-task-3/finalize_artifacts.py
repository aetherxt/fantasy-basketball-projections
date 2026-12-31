#!/usr/bin/env python3
"""Write the Part II.3 case manifest and run summary from frozen artifacts.

Reads the shared envelope diagnostic slice, the frozen hazard parameters,
the transition audit, the forecast store and the evaluation summary; writes
``case-manifest.json`` and ``run-summary.json`` and copies the run log.  It
does not touch the read-only DB and performs no new forecasts, so it can be
rerun cheaply after evaluation.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_duration as cd  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402

EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-3"
STORE_DIR = EVIDENCE_DIR / "store"
BLOCK = "diagnostic_repeat"
LEAD_OFFSET = 1
MAX_CASES = 1400
SAMPLE_SEED = "part-2-task-3"
RUN_LOG = EVIDENCE_DIR / "run.log"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")


def select_cases(env):
    lead_cases = [
        case for case in env.cases
        if int(round(float(case.get("leadOffsetDays", 0)))) == LEAD_OFFSET]
    role_cases = [case for case in lead_cases if bool(case.get("roleChange"))]
    stable_cases = [
        case for case in lead_cases if not bool(case.get("roleChange"))]
    stable_cases.sort(key=lambda case: (
        hashlib.sha256(
            f"{SAMPLE_SEED}|{pe.eval_key(case)}".encode()).hexdigest(),
        pe.eval_key(case)))
    selected = role_cases + stable_cases[:max(0, MAX_CASES - len(role_cases))]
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


def parse_run_log() -> dict:
    if not RUN_LOG.exists():
        return {}
    text = RUN_LOG.read_text(encoding="utf-8", errors="replace")
    rss = [float(value) for value in re.findall(r"rss=([0-9.]+)MB", text)]
    elapsed = [float(value) for value in re.findall(
        r"elapsed=([0-9.]+)s", text)]
    forecast = re.findall(r"forecast loop done ([0-9.]+)s", text)
    index = re.findall(r"evidence index built ([0-9.]+)s", text)
    return {
        "peakRssMbObserved": max(rss) if rss else None,
        "elapsedSecondsObserved": max(elapsed) if elapsed else None,
        "evidenceIndexSeconds": float(index[0]) if index else None,
        "forecastLoopSeconds": float(forecast[0]) if forecast else None,
        "note": (
            "Historical stdout/stderr from the 04:07-04:16Z forecast run that "
            "wrote store/ + transition-audit.jsonl. It ends with a KeyError "
            "from the old inline evaluation block AFTER the store/audit were "
            "complete; evaluation ran afterwards via evaluate_slices.py and "
            "manifests via finalize_artifacts.py. History is preserved "
            "unchanged; see run-log-note.md for the timeline and validation."),
    }


def main() -> int:
    hazard_path = EVIDENCE_DIR / "hazard-params.json"
    hazard_params = json.loads(hazard_path.read_text(encoding="utf-8"))
    audit = [json.loads(line) for line in
             (EVIDENCE_DIR / "transition-audit.jsonl").read_text(
                 encoding="utf-8").splitlines() if line.strip()]
    audit_by_key = {entry["caseKey"]: entry for entry in audit}
    store = pc.load_forecast_package(STORE_DIR)
    artifacts = store["manifest"].get("candidateArtifacts") or {}
    arms = [arm for arm in (
        cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION, cd.ARM_II2_COMPOSED)
        if arm in artifacts]
    composed_available = cd.ARM_II2_COMPOSED in arms
    evaluation = json.loads(
        (EVIDENCE_DIR / "evaluation-summary.json").read_text(encoding="utf-8"))
    isolation = json.loads(
        (EVIDENCE_DIR / "duration-effect-isolation.json").read_text(
            encoding="utf-8"))

    env = pe.load_retrospective_envelope(
        blocks=[BLOCK], lead_offsets=[LEAD_OFFSET])
    selected, selection = select_cases(env)
    outcomes = {pe.player_game_key(case): env.outcome_for(case)
                for case in selected}
    assert set(audit_by_key) == {pe.eval_key(case) for case in selected}

    role_mismatch = 0
    intervening = Counter()
    cohort_groups: dict[str, list[str]] = {}
    for case in selected:
        key = pe.eval_key(case)
        entry = audit_by_key[key]
        role_change = bool(case.get("roleChange"))
        if (entry["roleChange"] != role_change
                or entry["resolvedAge"] != case.get("roleForecastIndex")
                or entry["roleDirection"] != case.get("roleDirection")):
            role_mismatch += 1
        count = int(entry["interveningAppearances"])
        intervening[count] += 1
        if count > 0:
            continue
        groups = cohort_groups
        groups.setdefault("next_appearance_all", []).append(key)
        if role_change:
            groups.setdefault("next_appearance_role_cohort", []).append(key)
            if entry["episodeActiveAtOrigin"]:
                groups.setdefault(
                    "next_appearance_role_active_at_origin", []).append(key)
            else:
                groups.setdefault(
                    "next_appearance_role_reverted_before_origin", []).append(key)
            if case.get("roleForecastIndex") in (1, 2):
                groups.setdefault(
                    "next_appearance_role_early_horizon", []).append(key)
            if case.get("roleForecastIndex") in (3, 4, 5):
                groups.setdefault(
                    "next_appearance_role_late_horizon", []).append(key)
            if entry["teammateAbsent"]:
                groups.setdefault(
                    "next_appearance_role_teammate_absent", []).append(key)
                if entry["teammateReturnedBeforeOrigin"]:
                    groups.setdefault(
                        "next_appearance_role_teammate_returned", []).append(key)
            else:
                groups.setdefault(
                    "next_appearance_role_no_teammate_evidence", []).append(key)
        else:
            groups.setdefault("next_appearance_stable", []).append(key)

    outcome_counts = Counter(
        str((outcome or {}).get("outcomeState")) for outcome in outcomes.values())
    case_manifest = {
        "schemaVersion": "part-2-task-3-case-manifest-1",
        "generatedAtUtc": pc.utc_now(),
        "envName": env.name,
        "sourceHashes": env.manifest.get("sourceHashes"),
        "selection": selection,
        "caseCount": len(selected),
        "distinctOutcomes": len({
            pe.player_game_key(case) for case in selected}),
        "roleLabelMismatchCases": role_mismatch,
        "outcomeStates": dict(sorted(outcome_counts.items())),
        "cohortCounts": {
            "allSelected": {
                "roleChange": selection["selectedRoleCases"],
                "stable": selection["selectedStableCases"],
                "roleActiveAtOrigin": int(sum(
                    entry["episodeActiveAtOrigin"] for entry in audit
                    if entry["roleChange"])),
                "roleRevertedBeforeOrigin": int(sum(
                    not entry["episodeActiveAtOrigin"] for entry in audit
                    if entry["roleChange"])),
                "teammateAbsentAtTrigger": int(sum(
                    entry["teammateAbsent"] for entry in audit
                    if entry["roleChange"])),
                "teammateReturnedBeforeOrigin": int(sum(
                    entry["teammateReturnedBeforeOrigin"] for entry in audit
                    if entry["roleChange"])),
                "noTeammateEvidence": int(sum(
                    not entry["teammateAbsent"] for entry in audit
                    if entry["roleChange"])),
            },
            "primaryNextAppearance": {
                name: len(keys) for name, keys in sorted(cohort_groups.items())},
        },
        "evidence": {
            "origins": len({case["origin"] for case in selected}),
            "roleLabelMismatchCases": role_mismatch,
            "interveningAppearanceCounts": {
                str(key): value for key, value in sorted(intervening.items())},
            "casesWithInterveningAppearance": int(sum(
                value for key, value in intervening.items() if key > 0)),
        },
        "nextAppearanceCheck": {
            "rule": (
                "no verified played appearance with origin_day <= date < "
                "target_date; primary slice only"),
            "selectedCases": len(selected),
            "primaryNextAppearanceCases": len(cohort_groups["next_appearance_all"]),
            "casesTargetNotNextAppearance": int(sum(
                value for key, value in intervening.items() if key > 0)),
        },
        "ii2Composition": {
            "availableAtRun": composed_available,
            "status": (
                "non-reproducible-pending" if composed_available else
                "unavailable"),
            "paramsSha256AtRun": artifacts.get(
                cd.ARM_II2_COMPOSED, {}).get("version", "").split("ii2:")[-1]
            if composed_available else None,
            "runTimeModuleSha": None,
            "runTimeModuleShaNote": (
                "Not recorded by the 04:07-04:16Z run. The run used the II.2 "
                "module prior to ii2's 04:22Z edit (missing-count prior and "
                "WorkloadTracker revision handling); that prior sha is not "
                "recorded in this evidence or in II.2's handoff. Current "
                "module sha is aa7ba816...; composed arm is not "
                "byte-reproducible from current sources until rebuilt."),
            "reproducibleFromCurrentSources": False,
            "currentAdapterStatus": {
                key: value for key, value in cd.ii2_adapter_status().items()
                if key != "params"},
        },
        "cleanRooms": (
            "read-only DB and Task 2 artifacts; no files modified outside "
            "this task's evidence/fixture/model/test scope"),
    }
    write_json(EVIDENCE_DIR / "case-manifest.json", case_manifest)

    store_meta = {
        "directory": str(STORE_DIR.relative_to(ROOT)),
        "records": len(store["records"]),
        "bytes": sum(path.stat().st_size for path in STORE_DIR.iterdir()
                     if path.is_file()),
        "arms": arms,
    }
    component_hashes = {
        "model/challenger_duration.py": cd.sha256_file(
            ROOT / "model/challenger_duration.py"),
        "hazard-params.json": cd.sha256_file(hazard_path),
        "tuning.json": cd.sha256_file(cd.DEFAULT_TUNING),
        "source:dataset_cases": (env.manifest.get("sourceHashes") or {}).get(
            "dataset_cases"),
        "source:dataset_outcomes": (env.manifest.get("sourceHashes") or {}).get(
            "dataset_outcomes"),
    }
    status = cd.ii2_adapter_status()
    if composed_available:
        component_hashes["ii2:model/challenger_robust_workload.py@current"] = (
            status.get("moduleSha256"))
        component_hashes["ii2:model/challenger_robust_workload.py@run"] = (
            "NOT_RECORDED_PRIOR_MODULE")
        component_hashes["ii2:robust-params.json@current"] = (
            status.get("paramsSha256"))
    manifest_path = STORE_DIR / "manifest.json"
    write_json(EVIDENCE_DIR / "run-summary.json", {
        "schemaVersion": "part-2-task-3-run-summary-1",
        "generatedAtUtc": pc.utc_now(),
        "runLog": parse_run_log(),
        "arms": arms,
        "composedArmAvailable": composed_available,
        "manifestSha256": store["manifestSha256"],
        "manifestFileSha256": cd.sha256_file(manifest_path),
        "hashConvention": (
            "manifestSha256 is the canonical manifest hash carried in records "
            "and run-summary; manifestFileSha256 is the store/manifest.json "
            "file digest. Other file hashes are SHA-256 of file bytes."),
        "artifactVersions": {
            arm: artifacts[arm].get("version") for arm in arms},
        "componentHashes": component_hashes,
        "store": store_meta,
        "selection": selection,
        "cohortCounts": case_manifest["cohortCounts"],
        "forecastOutcomes": {
            arm: {
                "issued": sum(
                    1 for record in store["records"]
                    if record["arm"] == arm
                    and record.get("status") == "issued"),
                "abstained": sum(
                    1 for record in store["records"]
                    if record["arm"] == arm
                    and record.get("status") == "abstained"),
                "records": sum(
                    1 for record in store["records"] if record["arm"] == arm),
            } for arm in arms},
        "evaluation": {
            "path": "implementation/prospective-2027/part-2-task-3/"
                    "evaluation-summary.json",
            "primarySlice": evaluation.get("primarySlice"),
            "selection": evaluation.get("selection"),
            "groups": {
                name: {
                    "cases": item.get("caseCount"),
                    "authoritativeCases": item.get("authoritativeCases"),
                    "directory": item.get("directory"),
                } for name, item in (evaluation.get("groups") or {}).items()},
        },
        "durationEffectIsolation": {
            "path": "implementation/prospective-2027/part-2-task-3/"
                    "duration-effect-isolation.json",
            "design": isolation.get("design"),
            "parity": isolation.get("parity"),
            "emissionIdentity": isolation.get("emissionIdentity"),
            "weightFormula": isolation.get("weightFormula"),
            "originChecks": isolation.get("originChecks"),
            "composedParity": isolation.get("composedParity"),
            "byRoleAge": isolation.get("byRoleAge"),
            "hazardCurves": isolation.get("hazardCurves"),
        },
        "ii2Composition": {
            "status": (
                "executed_diagnostic_optional_non_reproducible_pending"
                if composed_available else "unavailable"),
            "frozenParamsSha256": artifacts.get(
                cd.ARM_II2_COMPOSED, {}).get("version", "").split("ii2:")[-1]
            if composed_available else None,
            "runTimeModuleSha": None,
            "currentParamsSha256": status.get("paramsSha256"),
            "currentModuleSha256": status.get("moduleSha256"),
            "note": (
                "Composed arm used frozen II.2 params sha ad6a8848... and the "
                "II.2 module as of the 04:07-04:16Z run (prior to ii2's "
                "04:22Z edit). The run-time module sha was not recorded; the "
                "prior build's missing-count prior handling differs from the "
                "current module aa7ba816..., so the composed arm is not "
                "byte-reproducible from current sources (non-reproducible/"
                "pending) until rebuilt under the pinned current sha. Its "
                "metrics are diagnostic-optional and are not used in the "
                "gate. No robust-only arm is in this store, so "
                "ii2_robust_duration vs fixed is not duration-isolated; "
                "isolate duration via duration_hazard vs constant_hazard "
                "(identical emissions)."),
        },
        "reviewerCorrections": {
            "date": "2026-12-31",
            "review": (
                "implementation/prospective-2027/coordinator/"
                "review-ii1-ii4.md#33-ii3--duration-aware-role-transitions-"
                "pass-with-findings-minormoderate"),
            "verdict": "pass-with-findings; do-not-advance unchanged",
            "applied": [
                "teammate-return hazard increment corrected to returned "
                "0.5377 vs still-absent 0.4775 = +0.060 at age 1 (+0.034 is "
                "vs pooled/default 0.5038); constant +0.042 vs still-absent",
                "run.log preserved unchanged as historical traceback; "
                "run-log-note.md added; timeline explained in report sec 10",
                "II.2 composed arm marked non-reproducible/pending: run-time "
                "module sha not recorded; current aa7ba816...; "
                "build_robust_profile missing-count prior behaviour differs; "
                "composed metrics unchanged and not used in the gate",
                "hash convention stated: canonical manifest hash vs "
                "store/manifest.json file sha; garbled II.2 hash wording "
                "fixed",
            ],
            "metricsAndGateUnchanged": True,
        },
        "commands": [
            "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp "
            "model/.venv/bin/python -m unittest model.test_challenger_duration",
            "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp "
            "model/.venv/bin/python "
            "implementation/prospective-2027/part-2-task-3/build_fixtures.py",
            "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp "
            "model/.venv/bin/python "
            "implementation/prospective-2027/part-2-task-3/run_diagnostic.py",
            "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp "
            "model/.venv/bin/python "
            "implementation/prospective-2027/part-2-task-3/evaluate_slices.py",
            "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp "
            "model/.venv/bin/python "
            "implementation/prospective-2027/part-2-task-3/finalize_artifacts.py",
        ],
    })
    print("[finalize-artifacts] wrote case-manifest.json and run-summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
