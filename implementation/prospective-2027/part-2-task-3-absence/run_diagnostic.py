#!/usr/bin/env python3
"""Bounded retrospective diagnostic: opportunity redistribution after absences.

Part II Task 3 evidence runner.  Reads only retained tracked artifacts (Task 4
`hmm_current` base draws/cases/profiles, Task 2 outcomes/episodes and the Task 5
E1 cohort), fits the predeclared partially pooled absence model on the `fit`
slice, evaluates raw vs adjusted arms on `confirmation_late` and
`diagnostic_repeat` (primary) and runs the timing audit.  Evidence is
`retrospective_diagnostic` with `activationAllowed=false`; inspect
`predeclaration.json` for the frozen design.

Run from the project root with the pinned interpreter:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      implementation/prospective-2027/part-2-task-3-absence/run_diagnostic.py

Use ``--check`` to recompute and compare against the saved evidence without
writing.  After writing the report, run ``finalize_artifacts.py`` to fill the
report hash in ``hashes.json``.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_absence as ca  # noqa: E402
from model import challenger_dispersion as cd  # noqa: E402
from model import online_role_eval as oe  # noqa: E402

EVIDENCE = Path(__file__).resolve().parent
TASK4 = ROOT / "implementation/prospective-2027/part-2-task-4"
MANIFEST_DIR = ROOT / "implementation/evaluation-run-20261230/online-role-updates/case-manifest"
TASK5 = ROOT / "implementation/prospective-2027/part-2-task-5"

SLICES = ("fit", "confirmation_late", "diagnostic_repeat")
PRIMARY_SLICE = "diagnostic_repeat"
SECONDARY_SLICE = "confirmation_late"

PINNED_INPUTS = {
    "implementation/prospective-2027/part-2-task-4/fit/cases.jsonl": "ca3f0da46d23287ea917846bce8556a6686b24c360b237444acf03090d2fae57",
    "implementation/prospective-2027/part-2-task-4/fit/base.npz": "7675e0a754f9f09baee8f9219121c86eabad652353f6c0f40239c1035f4babe1",
    "implementation/prospective-2027/part-2-task-4/fit/profiles.jsonl": "c7916caad415e6a7dc492676160e11662102070a5893730d80ea95a8661ec2f4",
    "implementation/prospective-2027/part-2-task-4/confirmation_late/cases.jsonl": "52b857020586a7d0b6972a6061b49bf255cea4c1b0c5ce9463052e0968ac18cf",
    "implementation/prospective-2027/part-2-task-4/confirmation_late/base.npz": "3b176fb0a15533f245d6f690981feee9c2de58c963e9e404c6e5d8afed17f154",
    "implementation/prospective-2027/part-2-task-4/confirmation_late/profiles.jsonl": "21f359b0a4d27a2a017250d368e1ede5bcb5ce63d1c67f3ec086ec7255a4c4fc",
    "implementation/prospective-2027/part-2-task-4/diagnostic_repeat/cases.jsonl": "e6a5fe656ce46e2c3dbd2790090acca7e1ab121176053c9bee3939133b4df3fb",
    "implementation/prospective-2027/part-2-task-4/diagnostic_repeat/base.npz": "8a93eb1827165f7c5653041d8d37e5765d2915e4d2ebd3e4631c807997d4c630",
    "implementation/prospective-2027/part-2-task-4/diagnostic_repeat/profiles.jsonl": "0adaf998c2608b77343b4afe09956b13014cb4442fe17c0fdc3c0ea3652367ce",
    "implementation/evaluation-run-20261230/online-role-updates/case-manifest/cases.jsonl.gz": "9017aaee489dff2e3253037599007059d79e1501b5428fe5e222e3381959f9d0",
    "implementation/evaluation-run-20261230/online-role-updates/case-manifest/outcomes.jsonl.gz": "0aadce05137f3a51799340d0d578507d85fbe1b83987aeffa6e6615d296de5e4",
    "implementation/evaluation-run-20261230/online-role-updates/case-manifest/episodes.jsonl.gz": "2b0e86888fcac7bbeb85ebe42ddebe3d3185a87dffcb670ebfbfe4839c766cc0",
    "implementation/prospective-2027/part-2-task-5/case-meta.json": "29db6aaeed6fcc7a75cfd7d91d2c5e9ddf828bec71e3ff2b8a0acce4f8fcbde8",
    "implementation/prospective-2027/part-2-task-5/cases.jsonl": "3aece063cc5a1c006618cb93a65a007e1dee822d051bf38c4f7f1e6ccc5e4afe",
    "implementation/prospective-2027/part-2-task-5/predictions.npz": "9d6fa5b6e5b3d1456d9aa85a9b7a666d622f6146d9567e5d8ac0ec3dede7245e",
    "implementation/prospective-2027/part-2-task-5/outcomes.jsonl": "7ec61be5a9a3dc799107e26241641d6e97cfe69bf32affb2591ebfcd1b14ed1d",
}

CODE_FILES = (
    "model/challenger_absence.py",
    "tests/test_challenger_absence.py",
    "model/test_challenger_absence.py",
    "model/fixtures/prospective-2027/absence/build_fixtures.py",
    "implementation/prospective-2027/part-2-task-3-absence/predeclaration.json",
    "implementation/prospective-2027/part-2-task-3-absence/predeclaration.md",
    "implementation/prospective-2027/part-2-task-3-absence/fit-probe.json",
    "implementation/prospective-2027/part-2-task-3-absence/fit_probe.py",
    "implementation/prospective-2027/part-2-task-3-absence/run_diagnostic.py",
)

CONTRAST_METRICS = (
    "fptsCrps", "minutesCrps", "minutesMedianMae", "fptsMedianMae",
    "fptsCoverage50", "fptsCoverage80", "minutesCoverage50", "minutesCoverage80",
    "meanBrier", "minutesMeanSignedError", "minutesMedianSignedError",
    "minutesAbsErrorMean", "minutesAbsErrorMedian",
    "attemptsSignedError", "attemptsAbsError",
    "attemptsRateSignedError", "attemptsRateAbsError",
    "assistsSignedError", "assistsAbsError",
    "assistsRateSignedError", "assistsRateAbsError",
    "ftaSignedError", "ftaAbsError", "ftaRateSignedError", "ftaRateAbsError",
)
KEY_METRICS = (
    "fptsCrps", "minutesCrps", "minutesMedianMae", "fptsCoverage80",
    "minutesCoverage80", "meanBrier", "minutesMeanSignedError",
    "minutesAbsErrorMean", "attemptsRateSignedError", "attemptsRateAbsError",
    "assistsRateSignedError", "assistsRateAbsError",
)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False,
                               ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def file_hashes(paths) -> dict:
    return {str(path): ca.sha256_file(path) for path in paths}


def verify_pinned_inputs() -> dict:
    before = {rel: ca.sha256_file(ROOT / rel) for rel in PINNED_INPUTS}
    mismatches = {rel: {"expected": PINNED_INPUTS[rel], "actual": before[rel]}
                  for rel in PINNED_INPUTS if before[rel] != PINNED_INPUTS[rel]}
    if mismatches:
        raise RuntimeError(
            "pinned input hash mismatch; freeze bytes from git c6a4104 before "
            f"running: {json.dumps(mismatches, indent=2)}")
    return before


# ---------------------------------------------------------------------------
# Cohort loading
# ---------------------------------------------------------------------------


def _lead_slot(case_key: str, case: dict) -> str:
    slot = str(case_key).rsplit("|", 1)[-1].split("@")[0]
    if slot in ("R1", "R3", "R7"):
        return slot
    origin = str(case.get("origin", ""))[:10]
    target = str(case.get("targetDate", ""))[:10]
    try:
        delta = (date.fromisoformat(target) - date.fromisoformat(origin)).days
    except ValueError:
        return "unknown"
    return {1: "R1", 3: "R3", 7: "R7"}.get(delta, "unknown")


def load_manifest_outcomes():
    outcomes = {}
    with gzip.open(MANIFEST_DIR / "outcomes.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            outcomes[(row["targetDate"], row["gameId"], row["playerId"])] = row
    return outcomes


def load_slice(slice_name: str, index: dict, manifest_outcomes: dict) -> dict:
    """Load a retained Task 4 slice and build origin-known absence cohorts."""
    directory = TASK4 / slice_name
    cases = [json.loads(line) for line in
             (directory / "cases.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    npz = np.load(directory / "base.npz")
    counts = npz["counts"]
    line_minutes = npz["lineMinutes"].astype(np.float64)
    base_minutes = npz["baseMinutes"].astype(np.float64)
    base_scores = npz["baseScores"].astype(np.float64)
    usable = npz["usable"]
    profiles = {}
    for line in (directory / "profiles.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        profiles[row["caseKey"]] = cd.profile_from_json(row["profile"])

    expected_weeks = sorted({ca.iso_week(case["targetDate"]) for case in cases})
    records = []
    cohort = collections.Counter()
    audit = collections.Counter()
    actual_parity = {"checked": 0, "mismatches": 0, "maxAbsDiff": 0.0}
    played_conflict_cases = []
    for index_value, case in enumerate(cases):
        if case["status"] != "usable" or not usable[index_value]:
            cohort["unusableCases"] += 1
            continue
        outcome = manifest_outcomes.get(
            (case["targetDate"], case["gameId"], case["playerId"]))
        if outcome is None or not ca._is_verified_played_positive(outcome):
            cohort["missingVerifiedPlayedOutcome"] += 1
            continue
        box = outcome["boxScore"]
        minutes_actual = float(outcome["minutes"])
        actual_fpts = float(case["actualFpts"])
        line = {field: int(box[field]) for field in ca.LINE_FIELDS}
        line["min"] = minutes_actual
        scored = float(oe.fast_score_lines([line], oe.PRIMARY_WEIGHTS)[0])
        actual_parity["checked"] += 1
        diff = abs(scored - actual_fpts)
        actual_parity["maxAbsDiff"] = max(actual_parity["maxAbsDiff"], diff)
        if diff > 1e-9:
            actual_parity["mismatches"] += 1
        selection = ca.select_case_absence(case, index)
        expectations = ca.baseline_expectations(counts[index_value],
                                                line_minutes[index_value])
        residuals = ca.case_residuals(
            minutes_actual, float(box["fga"]), float(box["ast"]),
            float(box["fta"]), expectations)
        lead = _lead_slot(case["caseKey"], case)
        for key, value in selection["counts"].items():
            audit[key] += int(value)
        if selection["counts"].get("playedParticipantExcluded"):
            played_conflict_cases.append({
                "caseKey": case["caseKey"],
                "targetDate": case["targetDate"],
                "receiver": case["playerId"],
                "team": case["team"],
                "playedParticipantExcluded":
                    selection["counts"]["playedParticipantExcluded"],
            })
        record = {
            "baseIndex": index_value,
            "caseKey": case["caseKey"],
            "outcomeId": f"{case['targetDate']}|{case['gameId']}|{case['playerId']}",
            "targetDate": case["targetDate"],
            "isoWeek": ca.iso_week(case["targetDate"]),
            "lead": lead,
            "weight": float(case["weight"]),
            "recipientRole": selection["recipientRole"],
            "recipientRoleSource": selection["recipientRoleSource"],
            "episodeCoverage": selection["episodeCoverage"],
            "group": selection["group"],
            "fallbackReason": selection["fallbackReason"],
            "shares": selection["shares"],
            "absent": selection["absent"],
            "unknownRoleCount": selection["unknownRoleCount"],
            "shareSum": selection["shareSum"],
            "selectionCounts": selection["counts"],
            "caseBaseMedian": case.get("baseMedian"),
            "team": str(case["team"]),
            "actualMinutes": minutes_actual,
            "actualFpts": actual_fpts,
            "actualFga": float(box["fga"]),
            "actualAst": float(box["ast"]),
            "actualFta": float(box["fta"]),
            "expectations": expectations,
            "residuals": residuals,
            "y_min": residuals["y_min"],
            "y_fga": residuals["y_fga"],
            "y_ast": residuals["y_ast"],
            "y_fta": residuals["y_fta"],
        }
        records.append(record)

    # Base-array parity: retained baseScores must equal fast_score_lines of the
    # reconstructed base lines for every usable case.
    base_parity = {"checked": 0, "mismatches": 0, "maxAbsDiff": 0.0}
    for index_value, case in enumerate(cases):
        if case["status"] != "usable" or not usable[index_value]:
            continue
        scores = ca.fast_scores_from_arrays(counts[index_value], line_minutes[index_value])
        diff = float(np.max(np.abs(scores - base_scores[index_value])))
        base_parity["checked"] += 1
        base_parity["maxAbsDiff"] = max(base_parity["maxAbsDiff"], diff)
        if diff > 1e-9:
            base_parity["mismatches"] += 1

    groups = collections.Counter(record["group"] for record in records)
    distinct = lambda group: len({r["outcomeId"] for r in records
                                  if group is None or r["group"] == group})
    summary = {
        "slice": slice_name,
        "targetStart": min(c["targetDate"] for c in cases),
        "targetEnd": max(c["targetDate"] for c in cases),
        "isoWeeks": expected_weeks,
        "retainedCases": len(cases),
        "usableBaseCases": int(np.sum(usable)),
        "cohortCases": len(records),
        "cohortWeightSum": float(sum(r["weight"] for r in records)),
        "cohortDistinctOutcomes": distinct(None),
        "groups": dict(groups),
        "distinctOutcomesByGroup": {
            group: distinct(group) for group in sorted(set(groups))
        },
        "overlapOutcomesControlAndAdjusted": len(
            {r["outcomeId"] for r in records if r["group"] == "adjusted"}
            & {r["outcomeId"] for r in records
               if r["group"] == "no_absence_control"}),
        "weightByGroup": {
            group: float(sum(r["weight"] for r in records if r["group"] == group))
            for group in sorted(set(groups))
        },
        "leadCounts": dict(collections.Counter(r["lead"] for r in records)),
        "recipientRoles": dict(collections.Counter(
            r["recipientRole"] for r in records)),
        "recipientRolesAdjusted": dict(collections.Counter(
            r["recipientRole"] for r in records if r["group"] == "adjusted")),
        "recipientRoleSources": dict(collections.Counter(
            r["recipientRoleSource"] for r in records)),
        "absenceMultiplicity": dict(collections.Counter(
            ("single" if len(r["absent"]) == 1 else
             ("multiple" if len(r["absent"]) > 1 else "none"))
            for r in records)),
        "absenceMultiplicityAdjusted": dict(collections.Counter(
            ("single" if len(r["absent"]) == 1 else "multiple")
            for r in records if r["group"] == "adjusted")),
        "absentRoleInstances": dict(collections.Counter(
            (item["role"] or "unknown") for r in records for item in r["absent"])),
        "adjustedRoleMixes": dict(collections.Counter(
            "+".join(sorted(r["shares"])) for r in records
            if r["group"] == "adjusted")),
        "selectionAudit": dict(audit),
        "playedParticipantExcludedCases": played_conflict_cases,
        "fallbackReasons": dict(collections.Counter(
            r["fallbackReason"] for r in records if r["group"].startswith("fallback_"))),
        "recipientReturnToLineupCases": int(sum(
            1 for r in records
            if r["selectionCounts"].get("returnToLineupRecipient"))),
        "partialUnknownRoleAdjustedCases": int(sum(
            1 for r in records if r["group"] == "adjusted"
            and r["unknownRoleCount"] > 0)),
        "actualFptsParity": actual_parity,
        "baseScoresParity": base_parity,
    }
    return {
        "summary": summary,
        "records": records,
        "counts": counts,
        "lineMinutes": line_minutes,
        "baseMinutes": base_minutes,
        "baseScores": base_scores,
        "usable": usable,
        "profiles": profiles,
        "cases": cases,
    }


def fit_records_from_slice(slice_data: dict) -> list[dict]:
    records = []
    for record in slice_data["records"]:
        records.append({
            "caseKey": record["caseKey"],
            "outcomeId": record["outcomeId"],
            "targetDate": record["targetDate"],
            "recipientRole": record["recipientRole"],
            "shares": record["shares"],
            "w": record["weight"],
            "weight": record["weight"],
            "group": record["group"],
            "y_min": record["y_min"],
            "y_fga": record["y_fga"],
            "y_ast": record["y_ast"],
            "y_fta": record["y_fta"],
        })
    return records


# ---------------------------------------------------------------------------
# Paired evaluation for one slice
# ---------------------------------------------------------------------------


def sub_metrics(records: list[dict], arm_rows: dict, keys: list[str],
                weights: dict) -> dict:
    rows = [arm_rows[key] for key in keys]
    return ca.aggregate_case_metrics(rows, [weights[key] for key in keys])


def contrast_bundle(arm_rows: dict, raw_rows: dict, keys: list[str],
                    records_by_key: dict, arm: str) -> dict:
    weights = {key: records_by_key[key]["weight"] for key in keys}
    dates = [records_by_key[key]["targetDate"] for key in keys]
    outcomes = [records_by_key[key]["outcomeId"] for key in keys]
    result = {}
    for metric in CONTRAST_METRICS:
        deltas = []
        for key in keys:
            left = arm_rows[key].get(metric)
            right = raw_rows[key].get(metric)
            deltas.append(None if left is None or right is None else float(left) - float(right))
        weight_list = [weights[key] for key in keys]
        point = ca.paired_contrast(
            {key: {"delta": delta} for key, delta in zip(keys, deltas)
             if delta is not None},
            [key for key, delta in zip(keys, deltas) if delta is not None],
            weights, "delta")
        week = ca.paired_week_bootstrap(deltas, dates, weight_list)
        outcome = ca.paired_outcome_bootstrap(deltas, outcomes, weight_list)
        r1_keys = [i for i, key in enumerate(keys) if records_by_key[key]["lead"] == "R1"]
        r1_week = ca.paired_week_bootstrap(
            [deltas[i] for i in r1_keys], [dates[i] for i in r1_keys],
            [weight_list[i] for i in r1_keys]) if r1_keys else {
                "available": False, "reason": "NO_R1_CASES"}
        result[metric] = {
            "n": point["n"],
            "delta": point["delta"],
            "weekBlockBootstrap": week,
            "outcomeClusterBootstrap": outcome,
            "r1OnlyWeekBootstrap": r1_week,
        }
    return result


def evaluate_slice(slice_name: str, slice_data: dict, params: dict,
                   *, exact_rescoring: bool = True) -> dict:
    record_by_key = {record["caseKey"]: record for record in slice_data["records"]}
    adjusted = [record for record in slice_data["records"]
                if record["group"] == "adjusted"]
    controls = [record for record in slice_data["records"]
                if record["group"] == "no_absence_control"]
    fallbacks = [record for record in slice_data["records"]
                 if record["group"].startswith("fallback_")]
    adjusted_keys = [record["caseKey"] for record in adjusted]
    control_keys = [record["caseKey"] for record in controls]
    fallback_keys = [record["caseKey"] for record in fallbacks]
    weights = {record["caseKey"]: record["weight"] for record in slice_data["records"]}

    # Per-case metrics for every arm; identity cases are only checked, not scored
    # twice (raw metrics are identical by construction).
    arm_rows = {arm: {} for arm in ca.DEFAULT_ARMS}
    arm_rows_raw = {}
    audit = {
        "identityChecks": 0, "identityMismatches": 0,
        "identityMismatchCases": [],
        "physicalIdentity": {"checkedDraws": 0, "violations": {}, "ok": True},
        "bounds": {arm: {"checkedDraws": 0, "outOfBounds": 0,
                         "inheritedFromBase": 0, "newOutOfBounds": 0,
                         "nonFinite": 0, "ok": True} for arm in ca.DEFAULT_ARMS},
        "rescoring": {arm: {"checkedDraws": 0, "invalidLines": 0,
                            "outOfBoundsMinutes": 0, "maxAbsDiff": 0.0,
                            "withinTolerance": True} for arm in ca.DEFAULT_ARMS},
        "shareAudit": {"cases": 0, "ok": True, "problems": []},
        "caps": {arm: {component: 0 for component in ca.COMPONENT_ORDER}
                 for arm in ca.DEFAULT_ARMS},
        "drift": {},
        "zeroMinuteDraws": 0,
        "baseBelowLowerBoundDraws": 0,
    }
    drift_accum = {arm: {"meanShifts": [], "medianShifts": [],
                         "absMeanShifts": [], "absMedianShifts": []}
                   for arm in ca.DEFAULT_ARMS}

    base_scores_all = slice_data["baseScores"]
    counts_all = slice_data["counts"]
    minutes_all = slice_data["lineMinutes"]
    profiles = slice_data["profiles"]

    def apply_arm(record: dict, arm: str) -> dict:
        base_index = record["baseIndex"]
        counts = counts_all[base_index]
        minutes = minutes_all[base_index]
        scores = base_scores_all[base_index]
        profile = profiles.get(record["caseKey"])
        if arm == "raw":
            effect = ca.arm_effect(params, record, "raw")
            return {
                "counts": counts, "minutes": minutes, "scores": scores,
                "identity": True, "effect": effect,
                "lines": None,
            }
        effect = ca.arm_effect(params, record, arm)
        result = ca.transform_case_draws(
            counts, minutes, profile, effect["multipliers"],
            base_scores=scores)
        return {"counts": result["counts"], "minutes": result["minutes"],
                "scores": result["scores"], "identity": result["identity"],
                "effect": effect, "lines": None, "transform": result}

    def metrics_for(record: dict, applied: dict, lines=None) -> dict:
        counts = applied["counts"]
        idx = ca.FIELD_INDEX
        return ca.case_metrics(
            applied["scores"], applied["minutes"],
            actual_fpts=record["actualFpts"],
            actual_minutes=record["actualMinutes"],
            fga_draws=counts[:, idx["fga"]],
            ast_draws=counts[:, idx["ast"]],
            fta_draws=counts[:, idx["fta"]],
            actual_fga=record["actualFga"],
            actual_ast=record["actualAst"],
            actual_fta=record["actualFta"])

    # Raw per-case metrics for every case (adjusted + controls + fallbacks).
    raw_by_key = {}
    for record in slice_data["records"]:
        applied = apply_arm(record, "raw")
        raw_by_key[record["caseKey"]] = metrics_for(record, applied)
    arm_rows["raw"] = {key: raw_by_key[key] for key in adjusted_keys}

    # Controls / fallback identity: every arm must be bit-for-bit identical.
    for record in controls + fallbacks:
        base_index = record["baseIndex"]
        base_counts = counts_all[base_index]
        base_minutes = minutes_all[base_index]
        base_scores = base_scores_all[base_index]
        for arm in ca.DEFAULT_ARMS:
            audit["identityChecks"] += 1
            applied = apply_arm(record, arm)
            same = (np.array_equal(applied["counts"], base_counts)
                    and np.array_equal(applied["minutes"], base_minutes)
                    and np.array_equal(applied["scores"], base_scores))
            if not same:
                audit["identityMismatches"] += 1
                audit["identityMismatchCases"].append(
                    {"caseKey": record["caseKey"], "arm": arm})

    # Adjusted cohort: apply every arm, score, audit.
    for record in adjusted:
        key = record["caseKey"]
        base_index = record["baseIndex"]
        base_counts = counts_all[base_index]
        base_minutes = minutes_all[base_index]
        share_audit = ca.audit_share_vector(record)
        audit["shareAudit"]["cases"] += 1
        if not share_audit["ok"]:
            audit["shareAudit"]["ok"] = False
            if len(audit["shareAudit"]["problems"]) < 10:
                audit["shareAudit"]["problems"].append(
                    {"caseKey": key, "audit": share_audit})
        for arm in ca.DEFAULT_ARMS:
            applied = apply_arm(record, arm)
            lines = ca.lines_from_arrays(applied["counts"], applied["minutes"])
            row = metrics_for(record, applied)
            arm_rows[arm][key] = row
            # Audits.
            physical = ca.audit_physical_identities(applied["counts"])
            audit["physicalIdentity"]["checkedDraws"] += physical["checkedDraws"]
            for name, count in physical["violations"].items():
                audit["physicalIdentity"]["violations"][name] = (
                    audit["physicalIdentity"]["violations"].get(name, 0) + count)
                if count:
                    audit["physicalIdentity"]["ok"] = False
            if not physical["ok"]:
                audit["physicalIdentity"]["ok"] = False
            bounds = ca.audit_minutes_bounds(applied["minutes"],
                                             ca.DEFAULT_BOUNDS, base_minutes)
            target_bounds = audit["bounds"][arm]
            target_bounds["checkedDraws"] += bounds["checkedDraws"]
            for name in ("outOfBounds", "inheritedFromBase", "newOutOfBounds",
                         "nonFinite"):
                target_bounds[name] += bounds[name]
            target_bounds["ok"] = target_bounds["ok"] and bounds["ok"]
            if exact_rescoring:
                rescoring = ca.audit_exact_rescoring(
                    lines, applied["scores"], minutes_bounds=(0.0, 72.0))
                target_rescore = audit["rescoring"][arm]
                target_rescore["checkedDraws"] += rescoring["checkedDraws"]
                target_rescore["invalidLines"] += rescoring["invalidLines"]
                target_rescore["outOfBoundsMinutes"] += rescoring["outOfBoundsMinutes"]
                target_rescore["maxAbsDiff"] = max(target_rescore["maxAbsDiff"],
                                                   rescoring["maxAbsDiff"])
                target_rescore["withinTolerance"] = (
                    target_rescore["withinTolerance"]
                    and rescoring["withinTolerance"])
            for component, value in applied["effect"].get("capped", {}).items():
                if value:
                    audit["caps"][arm][component] += 1
            # Drift relative to raw minutes.
            mean_shift = float(np.mean(applied["minutes"]) - np.mean(base_minutes))
            median_shift = float(np.median(applied["minutes"]) - np.median(base_minutes))
            if arm != "raw":
                drift_accum[arm]["meanShifts"].append(mean_shift)
                drift_accum[arm]["medianShifts"].append(median_shift)
                drift_accum[arm]["absMeanShifts"].append(abs(mean_shift))
                drift_accum[arm]["absMedianShifts"].append(abs(median_shift))
    audit["zeroMinuteDraws"] = int(sum(
        np.sum(minutes_all[r["baseIndex"]] <= 0.0) for r in adjusted))
    audit["baseBelowLowerBoundDraws"] = int(sum(
        np.sum(minutes_all[r["baseIndex"]] < ca.DEFAULT_BOUNDS[0] - 1e-9)
        for r in adjusted))
    for arm in ca.DEFAULT_ARMS:
        if arm == "raw":
            audit["drift"][arm] = {
                "meanShift": 0.0, "medianShift": 0.0, "maxAbsMeanShift": 0.0,
                "maxAbsMedianShift": 0.0,
                "casesAbsMeanShiftGt0_5": 0, "casesAbsMedianShiftGt0_5": 0,
            }
            continue
        mean_shifts = drift_accum[arm]["meanShifts"]
        median_shifts = drift_accum[arm]["medianShifts"]
        audit["drift"][arm] = {
            "meanShift": float(np.mean(mean_shifts)) if mean_shifts else 0.0,
            "medianShift": float(np.mean(median_shifts)) if median_shifts else 0.0,
            "maxAbsMeanShift": float(np.max(drift_accum[arm]["absMeanShifts"]))
            if mean_shifts else 0.0,
            "maxAbsMedianShift": float(np.max(drift_accum[arm]["absMedianShifts"]))
            if median_shifts else 0.0,
            "casesAbsMeanShiftGt0_5": int(sum(1 for value in
                                              drift_accum[arm]["absMeanShifts"]
                                              if value > 0.5)),
            "casesAbsMedianShiftGt0_5": int(sum(1 for value in
                                                drift_accum[arm]["absMedianShifts"]
                                                if value > 0.5)),
        }

    # Overall aggregates.
    overall = {
        arm: sub_metrics(adjusted, arm_rows[arm], adjusted_keys, weights)
        for arm in ca.DEFAULT_ARMS
    }
    controls_raw = {
        "cases": len(control_keys),
        "weightSum": float(sum(weights[key] for key in control_keys)),
        "metrics": sub_metrics(controls, raw_by_key, control_keys, weights)
        if control_keys else {"cases": 0},
    }
    fallbacks_raw = {
        "cases": len(fallback_keys),
        "weightSum": float(sum(weights[key] for key in fallback_keys)),
        "metrics": sub_metrics(fallbacks, raw_by_key, fallback_keys, weights)
        if fallback_keys else {"cases": 0},
    }

    # Paired contrasts vs raw on the adjusted cohort.
    contrasts = {}
    for arm in ca.DEFAULT_ARMS:
        if arm == "raw":
            continue
        contrasts[arm] = contrast_bundle(arm_rows[arm], arm_rows["raw"],
                                         adjusted_keys, record_by_key, arm)

    # Subgroups.
    def dominant_role(record: dict) -> str:
        shares = record["shares"]
        return max(ca.ROLE_ORDER, key=lambda role: (shares.get(role, 0.0),
                                                    -ca.ROLE_ORDER.index(role)))

    subgroup_defs = {
        "recipientRole": ("low", "mid", "high"),
        "dominantAbsentRole": ("low", "mid", "high"),
        "absenceCount": ("single", "multiple"),
        "leadBin": ("R1", "R3", "R7"),
    }
    def subgroup_keys(axis: str, value: str) -> list[str]:
        keys = []
        for record in adjusted:
            if axis == "recipientRole" and record["recipientRole"] != value:
                continue
            if axis == "dominantAbsentRole" and dominant_role(record) != value:
                continue
            if axis == "absenceCount":
                count = "single" if len(record["absent"]) == 1 else "multiple"
                if count != value:
                    continue
            if axis == "leadBin" and record["lead"] != value:
                continue
            keys.append(record["caseKey"])
        return keys

    subgroup_metrics = {}
    subgroup_contrasts = {}
    for axis, values in subgroup_defs.items():
        subgroup_metrics[axis] = {}
        subgroup_contrasts[axis] = {}
        for value in values:
            keys = subgroup_keys(axis, value)
            subgroup_metrics[axis][value] = {
                "cases": len(keys),
                "distinctOutcomes": len({record_by_key[key]["outcomeId"] for key in keys}),
                "weightSum": float(sum(weights[key] for key in keys)),
                "arms": {
                    arm: sub_metrics(adjusted, arm_rows[arm], keys, weights)
                    for arm in ca.DEFAULT_ARMS
                } if keys else {},
            }
            contrasts_for_value = {}
            for arm in ca.DEFAULT_ARMS:
                if arm == "raw" or not keys:
                    continue
                deltas = {}
                for metric in KEY_METRICS:
                    points = []
                    delta_values = []
                    for key in keys:
                        left = arm_rows[arm][key].get(metric)
                        right = arm_rows["raw"][key].get(metric)
                        if left is None or right is None:
                            continue
                        delta_values.append(float(left) - float(right))
                        points.append(weights[key])
                    deltas[metric] = (
                        {"n": len(delta_values),
                         "delta": float(np.average(delta_values, weights=points))
                         if delta_values else None})
                dates = [record_by_key[key]["targetDate"] for key in keys]
                week_fpts = ca.paired_week_bootstrap(
                    [arm_rows[arm][key]["fptsCrps"] - arm_rows["raw"][key]["fptsCrps"]
                     for key in keys], dates, [weights[key] for key in keys])
                week_minutes = ca.paired_week_bootstrap(
                    [arm_rows[arm][key]["minutesCrps"] - arm_rows["raw"][key]["minutesCrps"]
                     for key in keys], dates, [weights[key] for key in keys])
                contrasts_for_value[arm] = {
                    "metrics": deltas,
                    "fptsCrpsWeekBootstrap": week_fpts,
                    "minutesCrpsWeekBootstrap": week_minutes,
                }
            subgroup_contrasts[axis][value] = contrasts_for_value

    return {
        "schemaVersion": ca.SCHEMA_VERSION + "-evaluation",
        "modelVersion": ca.MODEL_VERSION,
        "slice": slice_name,
        "evidenceRole": "retrospective_diagnostic",
        "activationAllowed": False,
        "generatedAtUtc": now_utc(),
        "arms": list(ca.DEFAULT_ARMS),
        "primaryArms": list(ca.PRIMARY_ARMS),
        "secondaryArms": list(ca.SECONDARY_ARMS),
        "cohort": {
            "adjustedCases": len(adjusted),
            "adjustedDistinctOutcomes": len({record_by_key[key]["outcomeId"]
                                             for key in adjusted_keys}),
            "adjustedWeightSum": float(sum(weights[key] for key in adjusted_keys)),
            "adjustedIsoWeeks": sorted({record_by_key[key]["isoWeek"]
                                        for key in adjusted_keys}),
            "controlCases": len(controls),
            "controlDistinctOutcomes": len({r["outcomeId"] for r in controls}),
            "controlIsoWeeks": sorted({r["isoWeek"] for r in controls}),
            "fallbackCases": len(fallbacks),
            "fallbackReasons": dict(collections.Counter(
                r["fallbackReason"] for r in fallbacks)),
            "recipientRoleCounts": dict(collections.Counter(
                r["recipientRole"] for r in adjusted)),
            "dominantAbsentRoleCounts": dict(collections.Counter(
                dominant_role(r) for r in adjusted)),
            "absenceCounts": dict(collections.Counter(
                ("single" if len(r["absent"]) == 1 else "multiple")
                for r in adjusted)),
            "leadCounts": dict(collections.Counter(r["lead"] for r in adjusted)),
        },
        "overall": overall,
        "controlsRaw": controls_raw,
        "fallbacksRaw": fallbacks_raw,
        "contrasts": contrasts,
        "subgroups": subgroup_metrics,
        "subgroupContrasts": subgroup_contrasts,
        "audits": audit,
    }


# ---------------------------------------------------------------------------
# Timing audit on the Task 5 E1 cohort
# ---------------------------------------------------------------------------


def timing_audit(index: dict, manifest_outcomes: dict) -> dict:
    case_meta = read_json(TASK5 / "case-meta.json")
    task5_cases = [json.loads(line) for line in
                   (TASK5 / "cases.jsonl").read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    task5_outcomes = {row["playerGameKey"]: row for row in
                      (json.loads(line) for line in
                       (TASK5 / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
                       if line.strip())}
    zeros = [row for row in case_meta if row.get("officialZero")]

    # (a) Every official zero is report-known at E1 from the Task 5 report set.
    report_known = {
        "officialZeros": len(zeros),
        "inReport": sum(1 for row in zeros if row.get("inReport") is True),
        "rawStatusCounts": dict(collections.Counter(row.get("reportStatus")
                                                    for row in zeros)),
        "collapsedStatusCounts": dict(collections.Counter(row.get("status")
                                                         for row in zeros)),
        "outcomeStateCounts": dict(collections.Counter(row.get("outcomeState")
                                                       for row in zeros)),
    }
    # (b) Cross-check against the retained Task 2 episode source at E1:
    # a report for the target game is published targetDate-1T23:30Z, before
    # E1 = targetDate-1T23:45Z, so a run covering the target game is E1-known
    # when firstMissedDate <= targetDate.
    representable = collections.Counter()
    exceptions = []
    for row in zeros:
        player = str(row["playerId"])
        game = str(row["gameId"])
        target = str(row["targetDate"])
        team = str(row["team"])
        episodes = index["episodesByPlayer"].get(player, [])
        run_known = [
            ep for ep in index["episodesByGame"].get(game, [])
            if ep["playerId"] == player and str(ep["team"]) == team
            and ep["firstMissedDate"] <= target
        ]
        horizon = [ep for ep in episodes
                   if game in (ep.get("horizonGameIds") or [])
                   or ep.get("returnGameId") == game]
        if run_known:
            representable["runKnownAtE1"] += 1
        elif horizon:
            representable["playedReturnGameHorizonOnly"] += 1
            exceptions.append({
                "playerId": player, "targetDate": target, "gameId": game,
                "reportStatus": row.get("reportStatus"),
                "outcomeState": row.get("outcomeState"),
                "classification": "played_return_game_horizon_only",
                "episodeIds": [ep.get("episodeId") for ep in horizon],
            })
        else:
            representable["missingEpisodeCoverage"] += 1
            exceptions.append({
                "playerId": player, "targetDate": target, "gameId": game,
                "reportStatus": row.get("reportStatus"),
                "outcomeState": row.get("outcomeState"),
                "classification": "no_2025_episode_cover",
                "episodeIds": [],
            })

    # (c) R1/R3/R7 late-report rule on episode runs touching the Task 5 games.
    task5_games = {str(row["gameId"]) for row in case_meta}
    run_pairs = {}
    for game_id in task5_games:
        for episode in index["episodesByGame"].get(game_id, []):
            date_by_game = {game: day for game, day in
                            zip(episode.get("runGameIds") or [],
                                [item.get("date") for item in episode.get("runGames") or []])}
            target = date_by_game.get(game_id)
            if target is None:
                continue
            run_pairs[(episode.get("episodeId"), game_id)] = {
                "firstMissedDate": episode["firstMissedDate"],
                "targetDate": target,
                "team": episode.get("team"),
                "playerId": episode.get("playerId"),
            }
    lead_audit = {}
    for label, offset in (("E1", 0), ("R1", 1), ("R3", 3), ("R7", 7)):
        known = late = start_on_target_known = 0
        late_starts = collections.Counter()
        for key, row in run_pairs.items():
            if label == "E1":
                cutoff = row["targetDate"]
            else:
                cutoff = (date.fromisoformat(row["targetDate"])
                          - timedelta(days=offset)).isoformat()
            if row["firstMissedDate"] <= cutoff:
                known += 1
                if row["firstMissedDate"] == row["targetDate"]:
                    start_on_target_known += 1
            else:
                late += 1
                late_starts[row["firstMissedDate"]] += 1
        lead_audit[label] = {
            "originRule": ("firstMissedDate <= targetDate (E1 follows the "
                           "targetDate-1T23:30Z report edition)"
                           if label == "E1" else
                           f"firstMissedDate <= targetDate-{offset}d (noon-UTC origin)"),
            "runPairs": len(run_pairs),
            "known": known,
            "lateExcluded": late,
            "lateStarts": dict(sorted(late_starts.items())),
            "startOnTargetDateKnown": start_on_target_known,
        }
    start_on_target = sum(
        1 for row in run_pairs.values()
        if row["firstMissedDate"] == row["targetDate"])
    rule_check = {
        "runPairsStartingOnTargetDate": start_on_target,
        "knownAtE1": lead_audit["E1"]["startOnTargetDateKnown"],
        "excludedAtR1": lead_audit["R1"]["lateExcluded"] >= start_on_target
        and lead_audit["R1"]["startOnTargetDateKnown"] == 0,
        "excludedAtR3": lead_audit["R3"]["lateExcluded"] >= start_on_target
        and lead_audit["R3"]["startOnTargetDateKnown"] == 0,
        "excludedAtR7": lead_audit["R7"]["lateExcluded"] >= start_on_target
        and lead_audit["R7"]["startOnTargetDateKnown"] == 0,
        "lateStartsAtR1": sorted(lead_audit["R1"]["lateStarts"]),
        "ok": bool(
            lead_audit["E1"]["startOnTargetDateKnown"] == start_on_target
            and lead_audit["R1"]["lateExcluded"] >= start_on_target
            and lead_audit["R3"]["lateExcluded"] >= start_on_target
            and lead_audit["R7"]["lateExcluded"] >= start_on_target
            and lead_audit["R1"]["startOnTargetDateKnown"] == 0
            and lead_audit["R3"]["startOnTargetDateKnown"] == 0
            and lead_audit["R7"]["startOnTargetDateKnown"] == 0),
    }

    # (d) Cohort-level counts at E1 and at R1/R3/R7 for the 338 modelled cases.
    def selection_for_origin(row: dict, origin_iso: str,
                             report_cutoff_day: str | None = None) -> dict:
        case = {
            "playerId": str(row["playerId"]),
            "team": str(row["team"]),
            "gameId": str(row["gameId"]),
            "targetDate": str(row["targetDate"]),
            "origin": origin_iso,
        }
        return ca.select_case_absence(
            case, index, report_cutoff_day=report_cutoff_day)

    cohort_audit = {}
    for label, offset in (("E1", 0), ("R1", 1), ("R3", 3), ("R7", 7)):
        counter = collections.Counter()
        for row in case_meta:
            target_day = date.fromisoformat(str(row["targetDate"]))
            if label == "E1":
                origin = f"{target_day - timedelta(days=1)}T23:45:00Z"
                selected = selection_for_origin(
                    row, origin, report_cutoff_day=str(row["targetDate"]))
            else:
                origin = (f"{target_day - timedelta(days=offset)}T12:00:00Z")
                selected = selection_for_origin(row, origin)
            counter["cases"] += 1
            counter["group:" + selected["group"]] += 1
            counter["withAbsentTeammates"] += 1 if selected["absent"] else 0
            counter["absentInstances"] += len(selected["absent"])
            counter["unknownRoleInstances"] += selected["unknownRoleCount"]
            counter["multipleAbsenceCases"] += (
                1 if len(selected["absent"]) > 1 else 0)
            counter["adjustedWithPartialUnknownRole"] += (
                1 if selected["group"] == "adjusted"
                and selected["unknownRoleCount"] > 0 else 0)
            for key, value in selected["counts"].items():
                counter[key] += int(value)
            counter["recipientReturnToLineupCases"] += int(
                selected["counts"].get("returnToLineupRecipient", 0))
        cohort_audit[label] = dict(counter)

    # (e) Official-zero coverage of the E1-selected absent teammate set and
    # multiple/missing counts for the modelled cohort.
    return {
        "schemaVersion": ca.SCHEMA_VERSION + "-timing-audit",
        "generatedAtUtc": now_utc(),
        "evidenceRole": "retrospective_diagnostic",
        "cohort": {
            "games": len(task5_games),
            "cases": len(case_meta),
            "officialZeros": len(zeros),
            "teamGames": len({row["teamGameId"] for row in case_meta}),
            "targetDates": sorted({row["targetDate"] for row in case_meta}),
            "e1Origin": "targetDate-1T23:45:00Z (after the 23:30Z report edition)",
        },
        "officialZeroReportKnownAtE1": report_known,
        "officialZeroEpisodeSourceCrossCheck": dict(representable),
        "officialZeroExceptions": exceptions,
        "r1R3R7LateReportRule": {
            "rule": "origin-known iff run covers target game and firstMissedDate <= origin day; "
                    "a run starting on targetDate is late for R1/R3/R7",
            "leadAudit": lead_audit,
            "ruleCheck": rule_check,
        },
        "cohortSelectionByOrigin": cohort_audit,
        "interpretation": {
            "reportKnownAtE1": "All 66 official zeros are report-listed at E1 (inReport=true, raw out/doubtful).",
            "episodeRepresentable": "run-covered ones are origin-known absence runs in the retained Task 2 episode source; "
                                    "played/return-game horizon cases cannot be runs because the player played; "
                                    "missing 2025 episode coverage is a retained-source limitation (not treated as absent).",
            "sharedKeyAndReturn": "returnToLineupTeammates counts every played participant with any prior run returned on/before target; "
                                  "returnToLineupOnTargetTeammates narrows to returnGameId==target or returnDate==targetDate; "
                                  "both are audit-only counts, never adjustment features.",
        },
    }


# ---------------------------------------------------------------------------
# Scorecard tables
# ---------------------------------------------------------------------------


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:+.{digits}f}" if abs(value) >= 0 else f"{value:.{digits}f}"
    return str(value)


def scorecard_markdown(fit_payload: dict, summaries: dict, evaluations: dict,
                       timing: dict) -> str:
    lines = []
    lines.append("# Part II Task 3 — absence redistribution evidence tables\n")
    lines.append("Evidence role: `retrospective_diagnostic`; `activationAllowed=false`. "
                 "Retained `hmm_current` / `released_simulator_core` draws only; "
                 "raw data workspace absent.\n")
    lines.append("## Fit (fit slice only, 2026-03-20..29)\n")
    lines.append("| Outcome | selected k | pooled effect | control pooled | raw cell range | shrunk cell range |")
    lines.append("| --- | ---: | ---: | ---: | --- | --- |")
    params = fit_payload["parameters"]
    for key in params["keys"]:
        raw_cells = [params["raw"][key][r][a] for r in ca.ROLE_ORDER for a in ca.ROLE_ORDER]
        shrunk_cells = [params["shrunk"][key][r][a] for r in ca.ROLE_ORDER for a in ca.ROLE_ORDER]
        lines.append(
            f"| {key} | {params['k'][key]:g} | {params['pooled'][key]:+.4f} | "
            f"{params['controlPooled'][key]:+.4f} | "
            f"[{min(raw_cells):+.3f}, {max(raw_cells):+.3f}] | "
            f"[{min(shrunk_cells):+.3f}, {max(shrunk_cells):+.3f}] |")
    lines.append("")
    lines.append("Fit summary: " + json.dumps(params["fitSummary"], sort_keys=True))
    lines.append("")
    for slice_name in (SECONDARY_SLICE, PRIMARY_SLICE):
        evaluation = evaluations[slice_name]
        lines.append(f"## {slice_name} — adjusted absence cohort "
                     f"({evaluation['cohort']['adjustedCases']} cases, "
                     f"{evaluation['cohort']['adjustedDistinctOutcomes']} outcomes, "
                     f"{len(evaluation['cohort']['adjustedIsoWeeks'])} ISO weeks)\n")
        lines.append("| Arm | FPTS CRPS | Min CRPS | Min medMAE | Min mean signed | FGA rate signed | AST rate signed | Brier | FPTS c80 | Min c80 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm in ca.DEFAULT_ARMS:
            m = evaluation["overall"][arm]
            lines.append(
                f"| {arm} | {m.get('fptsCrps', 0):.4f} | {m.get('minutesCrps', 0):.4f} | "
                f"{m.get('minutesMedianMae', 0):.4f} | "
                f"{m.get('minutesMeanSignedError', 0):+.4f} | "
                f"{m.get('attemptsRateSignedError', 0):+.4f} | "
                f"{m.get('assistsRateSignedError', 0):+.4f} | "
                f"{m.get('meanBrier', 0):.5f} | {m.get('fptsCoverage80', 0):.4f} | "
                f"{m.get('minutesCoverage80', 0):.4f} |")
        lines.append("")
        lines.append("Paired contrasts (arm − raw; ISO-week block bootstrap 95% CI, 2,000 reps, seed 20261220):\n")
        lines.append("| Arm | Metric | delta | week 95% CI | outcome 95% CI | R1-only delta |")
        lines.append("| --- | --- | ---: | --- | --- | ---: |")
        for arm in ca.DEFAULT_ARMS:
            if arm == "raw":
                continue
            for metric in ("fptsCrps", "minutesCrps", "minutesMedianMae",
                           "minutesMeanSignedError", "attemptsRateSignedError",
                           "assistsRateSignedError", "meanBrier",
                           "fptsCoverage80", "minutesCoverage80"):
                item = evaluation["contrasts"][arm][metric]
                week = item["weekBlockBootstrap"]
                outcome = item["outcomeClusterBootstrap"]
                r1 = item["r1OnlyWeekBootstrap"]
                lines.append(
                    f"| {arm} | {metric} | {_fmt(item['delta'], 4)} | "
                    f"[{_fmt(week.get('lower'), 4)}, {_fmt(week.get('upper'), 4)}] | "
                    f"[{_fmt(outcome.get('lower'), 4)}, {_fmt(outcome.get('upper'), 4)}] | "
                    f"{_fmt(r1.get('point'), 4)} |")
        lines.append("")
        lines.append("Subgroup point deltas (arm − raw) for FPTS CRPS / minutes CRPS / minutes mean signed error / "
                     "FGA rate signed / AST rate signed:\n")
        lines.append("| Axis | Value | Arm | FPTS CRPS | Min CRPS | Min signed | FGA rate | AST rate |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for axis, values in evaluation["subgroupContrasts"].items():
            for value in values:
                for arm in ca.DEFAULT_ARMS:
                    if arm == "raw" or arm not in values[value]:
                        continue
                    metrics = values[value][arm]["metrics"]
                    lines.append(
                        f"| {axis} | {value} | {arm} | "
                        f"{_fmt(metrics['fptsCrps']['delta'], 4)} | "
                        f"{_fmt(metrics['minutesCrps']['delta'], 4)} | "
                        f"{_fmt(metrics['minutesMeanSignedError']['delta'], 4)} | "
                        f"{_fmt(metrics['attemptsRateSignedError']['delta'], 4)} | "
                        f"{_fmt(metrics['assistsRateSignedError']['delta'], 4)} |")
        lines.append("")
        audit = evaluation["audits"]
        lines.append("Audits: identity checks "
                     f"{audit['identityChecks']} / mismatches {audit['identityMismatches']}; "
                     f"physical identity ok={audit['physicalIdentity']['ok']}; "
                     f"share audit ok={audit['shareAudit']['ok']}; "
                     f"bounds ok={all(row['ok'] for row in audit['bounds'].values())}; "
                     f"rescoring ok={all(row['withinTolerance'] for row in audit['rescoring'].values())}. "
                     f"Base draws below 0.5 (adjusted cases, inherited by non-minutes arms): "
                     f"{audit['baseBelowLowerBoundDraws']}.\n")
    lines.append("## Cohort counts\n")
    lines.append("| Slice | Usable | Adjusted | Controls | Fallbacks | Adjusted outcomes | Weeks |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for slice_name in SLICES:
        summary = summaries[slice_name]
        lines.append(
            f"| {slice_name} | {summary['cohortCases']} | "
            f"{summary['groups'].get('adjusted', 0)} | "
            f"{summary['groups'].get('no_absence_control', 0)} | "
            f"{sum(v for k, v in summary['groups'].items() if k.startswith('fallback_'))} | "
            f"{summary['distinctOutcomesByGroup'].get('adjusted', 0)} | "
            f"{', '.join(summary['isoWeeks'])} |")
    lines.append("")
    lines.append("## Task 5 E1 timing audit\n")
    lines.append(f"- Official zeros: {timing['officialZeroReportKnownAtE1']['officialZeros']} "
                 f"(inReport {timing['officialZeroReportKnownAtE1']['inReport']}; "
                 f"raw statuses {timing['officialZeroReportKnownAtE1']['rawStatusCounts']}).")
    lines.append(f"- Episode source cross-check: {timing['officialZeroEpisodeSourceCrossCheck']}.")
    for label, row in timing["r1R3R7LateReportRule"]["leadAudit"].items():
        lines.append(f"- {label}: known {row['known']} / late excluded {row['lateExcluded']} "
                     f"of {row['runPairs']} run-game pairs (start on target date known: "
                     f"{row['startOnTargetDateKnown']}).")
    lines.append(f"- Rule check: {json.dumps(timing['r1R3R7LateReportRule']['ruleCheck'], sort_keys=True)}")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_all(*, exact_rescoring: bool = True) -> dict:
    started = time.perf_counter()
    inputs_before = verify_pinned_inputs()
    predeclaration_path = EVIDENCE / "predeclaration.json"
    predeclaration = read_json(predeclaration_path)
    index = ca.load_manifest_index(MANIFEST_DIR)
    manifest_outcomes = load_manifest_outcomes()
    slices = {}
    for slice_name in SLICES:
        slices[slice_name] = load_slice(slice_name, index, manifest_outcomes)

    fit_records = fit_records_from_slice(slices["fit"])
    params = ca.fit_absence_model(fit_records)
    raw_residual_sensitivity = ca.fit_absence_model(
        [record for record in fit_records if record["group"] == "adjusted"])
    fit_payload = {
        "schemaVersion": ca.SCHEMA_VERSION + "-fit-evidence",
        "modelVersion": ca.MODEL_VERSION,
        "generatedAtUtc": now_utc(),
        "evidenceRole": "retrospective_diagnostic",
        "activationAllowed": False,
        "fitSlice": "fit",
        "fitTargets": [slices["fit"]["summary"]["targetStart"],
                       slices["fit"]["summary"]["targetEnd"]],
        "fitIsoWeeks": slices["fit"]["summary"]["isoWeeks"],
        "fitCutoffNote": "Fit uses only 2026-03-20..29 targets and the retained base draws; "
                         "evaluation blocks were not read until after predeclaration.json was hashed.",
        "parameters": params,
        "rawResidualSensitivity": {
            "note": "Audit-only sensitivity: same share-weighted cells/OOF shrinkage with no "
                    "no-absence control offset (c=0). Not an arm; shows the generic-bias component "
                    "removed by the predeclared role-matched control correction.",
            "parameters": raw_residual_sensitivity,
        },
        "predeclarationSha256": ca.sha256_file(predeclaration_path),
        "predeclarationCreatedAtUtc": predeclaration["createdAtUtc"],
    }

    evaluations = {}
    for slice_name in (SECONDARY_SLICE, PRIMARY_SLICE):
        evaluations[slice_name] = evaluate_slice(
            slice_name, slices[slice_name], params,
            exact_rescoring=exact_rescoring)

    timing = timing_audit(index, manifest_outcomes)

    summaries = {slice_name: slices[slice_name]["summary"] for slice_name in SLICES}
    cohort_payload = {
        "schemaVersion": ca.SCHEMA_VERSION + "-cohort-summary",
        "generatedAtUtc": now_utc(),
        "evidenceRole": "retrospective_diagnostic",
        "activationAllowed": False,
        "slices": summaries,
        "task5E1Cohort": {
            "games": timing["cohort"]["games"],
            "cases": timing["cohort"]["cases"],
            "officialZeros": timing["cohort"]["officialZeros"],
        },
    }

    inputs_after = verify_pinned_inputs()
    metadata = {
        "schemaVersion": ca.SCHEMA_VERSION + "-run-metadata",
        "generatedAtUtc": now_utc(),
        "command": ("PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 "
                    "model/.venv/bin/python implementation/prospective-2027/"
                    "part-2-task-3-absence/run_diagnostic.py"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "baselineCommit": "c6a4104f6aae1accc4d4d7bdbb517d0a66dafe6f",
        "evidenceRole": "retrospective_diagnostic",
        "activationAllowed": False,
        "rawDataPresent": False,
        "rawDataBlocker": "model/subagent_work/data -> /home/aether/Documents/fantasy/data broken symlink; "
                          "no data/player-projections.sqlite3, replay DB, prior pools or Task 2 predictions-merged.npz",
        "inputs": PINNED_INPUTS,
        "inputHashesBefore": inputs_before,
        "inputHashesAfter": inputs_after,
        "inputHashesStable": inputs_before == inputs_after,
        "predeclaration": {
            "path": "implementation/prospective-2027/part-2-task-3-absence/predeclaration.json",
            "sha256": ca.sha256_file(predeclaration_path),
            "createdAtUtc": predeclaration["createdAtUtc"],
        },
        "codeHashes": {rel: ca.sha256_file(ROOT / rel) for rel in CODE_FILES
                       if (ROOT / rel).exists()},
        "runtimeSeconds": round(time.perf_counter() - started, 3),
        "notes": {
            "servingPathLimitation": "Retained Task 4 draws are the released hmm_current simulator-core draws "
                                     "(released_simulator_core); the full calibrated serving path "
                                     "(quarter-role-closing-6) is not reconstructible without the missing raw data.",
            "arms": "Primary arms: raw, minutes, attempts, assists, combined. Secondary: "
                    "combined_with_fta_secondary (predeclared secondary arm; FTA rate only).",
            "feasibleRotationAblation": "deferred; see predeclaration.decisionGates.feasibleRotationAblation",
        },
    }
    tables = scorecard_markdown(fit_payload, summaries, evaluations, timing)
    return {
        "fit": fit_payload,
        "cohort": cohort_payload,
        "evaluations": evaluations,
        "timing": timing,
        "metadata": metadata,
        "tables": tables,
    }


def _write_outputs(payload: dict) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    write_json(EVIDENCE / "fit.json", payload["fit"])
    write_json(EVIDENCE / "cohort-summary.json", payload["cohort"])
    write_json(EVIDENCE / "evaluation-confirmation_late.json",
               payload["evaluations"][SECONDARY_SLICE])
    write_json(EVIDENCE / "evaluation-diagnostic_repeat.json",
               payload["evaluations"][PRIMARY_SLICE])
    write_json(EVIDENCE / "timing-audit.json", payload["timing"])
    write_json(EVIDENCE / "run-metadata.json", payload["metadata"])
    (EVIDENCE / "scorecard-tables.md").write_text(payload["tables"], encoding="utf-8")


def _strip_volatile(payload: dict) -> dict:
    payload = json.loads(json.dumps(payload))
    for key in ("generatedAtUtc", "runtimeSeconds", "inputHashesBefore",
                "inputHashesAfter", "inputHashesStable"):
        payload.pop(key, None)
    if "metadata" in payload and isinstance(payload["metadata"], dict):
        for key in ("generatedAtUtc", "runtimeSeconds", "inputHashesBefore",
                    "inputHashesAfter", "inputHashesStable"):
            payload["metadata"].pop(key, None)
    return payload


def check_reproducible() -> dict:
    payload = run_all()
    report = {"files": {}, "ok": True}
    mapping = {
        "fit.json": payload["fit"],
        "cohort-summary.json": payload["cohort"],
        "evaluation-confirmation_late.json": payload["evaluations"][SECONDARY_SLICE],
        "evaluation-diagnostic_repeat.json": payload["evaluations"][PRIMARY_SLICE],
        "timing-audit.json": payload["timing"],
        "run-metadata.json": payload["metadata"],
    }
    for filename, fresh in mapping.items():
        path = EVIDENCE / filename
        if not path.exists():
            report["files"][filename] = {"ok": False, "reason": "missing"}
            report["ok"] = False
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        same = (_strip_volatile(saved) == _strip_volatile(fresh))
        report["files"][filename] = {"ok": same}
        report["ok"] = report["ok"] and same
    tables_path = EVIDENCE / "scorecard-tables.md"
    report["files"]["scorecard-tables.md"] = {
        "ok": tables_path.exists()
        and tables_path.read_text(encoding="utf-8") == payload["tables"]}
    report["ok"] = report["ok"] and report["files"]["scorecard-tables.md"]["ok"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="recompute and compare with saved evidence (no writes)")
    parser.add_argument("--skip-exact-rescoring", action="store_true",
                        help="skip the exact per-draw rescoring audit (debug only)")
    args = parser.parse_args()
    if args.check:
        report = check_reproducible()
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["ok"] else 1)
    payload = run_all(exact_rescoring=not args.skip_exact_rescoring)
    _write_outputs(payload)
    print(json.dumps({
        "status": "written",
        "evidenceDir": str(EVIDENCE),
        "fitStatus": payload["fit"]["parameters"]["status"],
        "fitSelectedK": payload["fit"]["parameters"]["k"],
        "cohorts": {slice_name: {
            "adjusted": payload["cohort"]["slices"][slice_name]["groups"].get("adjusted", 0),
            "control": payload["cohort"]["slices"][slice_name]["groups"].get("no_absence_control", 0),
        } for slice_name in SLICES},
        "runtimeSeconds": payload["metadata"]["runtimeSeconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
