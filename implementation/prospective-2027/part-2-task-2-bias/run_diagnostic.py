#!/usr/bin/env python3
"""Bounded retrospective diagnostic for Part II Task 2 (signed median bias).

Stages (run from the project root with the pinned interpreter)::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py probe
    ... run_diagnostic.py fit
    ... run_diagnostic.py evaluate
    ... run_diagnostic.py all

* ``probe``    – retained-data metadata/availability probe only (no outcome
  bias metrics); verifies input SHA-256s and base-score parity.
* ``fit``      – earlier-block recurrence assessment (fit + confirmation_late)
  and, only if the predeclared attempt gate passes, freezes the shrinkage
  adjustment parameters from the fit slice into ``fit-params.json``.  The
  diagnostic_repeat block is not loaded here.
* ``evaluate`` – opens diagnostic_repeat once, builds the paired bias scorecard
  for all three slices, full-manifest audits, the traceable Jamal Murray
  example and (if attempted) the frozen adjustment comparison with audits,
  paired ISO-week uncertainty and decision-gate assessment.
* ``all``      – probe → fit → evaluate.

All outputs are deterministic (no wall-clock timestamps in content artifacts).
Evidence is a bounded retrospective diagnostic: ``activationAllowed=false``; the
raw-data workspace is absent and the full serving path is not reconstructible.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_bias as cb  # noqa: E402

EVIDENCE = Path(__file__).resolve().parent
TASK4_ROOT = ROOT / "implementation/prospective-2027/part-2-task-4"
TASK2_ROOT = ROOT / "implementation/evaluation-run-20261230/online-role-updates"
TASK8_STORE = ROOT / "implementation/prospective-2027/part-2-task-8/diagnostic-store/forecast-records.jsonl"
TASK2_STORE = ROOT / "implementation/prospective-2027/part-2-task-2/store/forecast-records.jsonl"
INPUT_MANIFEST = ROOT / "implementation/prospective-2027/coordinator/part-2-tasks-2-3-input-manifest.json"
PLAYER_NAMES = ROOT / "model/nba-player-names.json"
CASE_LABELS = TASK2_ROOT / "scorecard/case-labels.jsonl.gz"

SLICE_ORDER = ("fit", "confirmation_late", "diagnostic_repeat")
HELPER_PATHS = (
    "model/challenger_bias.py", "model/online_role_eval.py",
    "model/challenger_dispersion.py", "model/prospective_eval.py",
    "model/scoring_line.py", "model/model.py", "model/fixture_integrity.py",
    "implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py",
)
JAMAL_MURRAY_ID = "1627750"
JAMAL_MURRAY_NAME = "Jamal Murray"

REPORT_GLOB = "implementation/part-2-task-2-signed-median-bias-*.md"


# ---------------------------------------------------------------------------
# Loading / verification helpers
# ---------------------------------------------------------------------------
def verify_input_hashes() -> dict:
    """Compare retained input bytes against the coordinator input manifest."""
    manifest = cb.read_json(INPUT_MANIFEST)
    rows = {}
    for rel, expected in manifest["files"].items():
        path = ROOT / rel
        if not path.exists():
            rows[rel] = {"expected": expected, "actual": None, "match": False,
                         "missing": True}
            continue
        actual = cb.sha256_file(path)
        if isinstance(expected, dict):
            # online_role_eval.py is concurrently edited by unrelated Part I
            # Fix 5b; record the manifest snapshot and the observed bytes.
            rows[rel] = {
                "expected": expected.get("workingTreeAtManifest"),
                "actual": actual,
                "match": actual == expected.get("workingTreeAtManifest"),
                "note": expected.get("note"),
                "concurrentEditExpected": True,
            }
        else:
            rows[rel] = {"expected": expected, "actual": actual,
                         "match": actual == expected}
    for rel in (
        "implementation/evaluation-run-20261230/online-role-updates/scorecard/case-labels.jsonl.gz",
        "model/nba-player-names.json",
    ):
        path = ROOT / rel
        rows[rel] = {"expected": None,
                     "actual": cb.sha256_file(path) if path.exists() else None,
                     "match": path.exists(), "notInCoordinatorManifest": True}
    return {
        "manifest": str(INPUT_MANIFEST.relative_to(ROOT)),
        "files": rows,
        "allManifestHashesMatch": all(
            row["match"] for row in rows.values()
            if not row.get("concurrentEditExpected") and not row.get("notInCoordinatorManifest")),
        "concurrentEditPaths": [rel for rel, row in rows.items()
                                if row.get("concurrentEditExpected")],
    }


def helper_hashes() -> dict:
    return {rel: cb.sha256_file(ROOT / rel) for rel in HELPER_PATHS
            if (ROOT / rel).exists()}


def load_task4_slice(slice_name: str) -> dict:
    directory = TASK4_ROOT / slice_name
    base_npz = np.load(directory / "base.npz", allow_pickle=False)
    base = {key: base_npz[key] for key in base_npz.files}
    cases = cb.read_jsonl(directory / "cases.jsonl")
    profiles = {row["caseKey"]: row["profile"]
                for row in cb.read_jsonl(directory / "profiles.jsonl")}
    return {"cases": cases, "base": base, "profiles": profiles}


def load_task2_manifest(needed_case_ids: set[str],
                        needed_outcome_ids: set[str]) -> dict:
    """Load only cohort Task 2 cases/outcomes; summarize the full manifest."""
    cases = {}
    case_stats = Counter()
    context_fields = (
        "roleChange", "stableRole", "earlyBucket", "debut", "injuryReturn",
        "teammateAbsenceOpening", "hotShootingTrigger", "overtimeTrigger",
        "oneGameSpike",
    )
    with gzip.open(TASK2_ROOT / "case-manifest/cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            case_stats["cases"] += 1
            case_stats[f"block:{row.get('block')}"] += 1
            for field in context_fields:
                if row.get(field):
                    case_stats[f"{field}:true"] += 1
            direction = row.get("roleDirection")
            if direction:
                case_stats[f"roleDirection:{direction}"] += 1
            if row.get("caseId") in needed_case_ids:
                cases[row["caseId"]] = row
    outcomes = []
    cohort_outcomes = {}
    outcome_stats = Counter()
    with gzip.open(TASK2_ROOT / "case-manifest/outcomes.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            outcome_stats["rows"] += 1
            outcome_stats[f"status:{row.get('status')}"] += 1
            outcome_stats[f"resultState:{row.get('resultState')}"] += 1
            outcomes.append(row)
            if row.get("outcomeId") in needed_outcome_ids:
                cohort_outcomes[row["outcomeId"]] = row
    history_index = cb.build_history_index(outcomes)
    case_labels = summarize_case_labels()
    return {
        "cases": cases,
        "outcomes": cohort_outcomes,
        "historyIndex": history_index,
        "caseStats": dict(case_stats),
        "outcomeStats": dict(outcome_stats),
        "caseLabels": case_labels,
        "distinctCaseIds": len(needed_case_ids),
        "distinctOutcomeIds": len(needed_outcome_ids),
    }


def summarize_case_labels() -> dict:
    """Full Task 2 manifest audit from ``scorecard/case-labels.jsonl.gz``."""
    categories = Counter()
    states = Counter()
    blocks = Counter()
    block_category: dict[str, Counter] = defaultdict(Counter)
    triggers = Counter()
    provisional_zero_filled = 0
    dnp_zero_filled = 0
    rows = 0
    with gzip.open(CASE_LABELS, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows += 1
            category = row.get("outcomeCategory")
            state = row.get("outcomeState")
            block = row.get("block")
            categories[category] += 1
            states[state] += 1
            blocks[block] += 1
            block_category[block][category] += 1
            for field in ("hotShootingTrigger", "overtimeTrigger", "oneGameSpike",
                          "teammateAbsenceOpening", "debut", "injuryReturn",
                          "roleChange", "stableRole", "earlyBucket"):
                if row.get(field):
                    triggers[f"{field}:true"] += 1
            if category == "provisional" and row.get("actualMinutes") is not None:
                provisional_zero_filled += 1
            if category == "dnp" and row.get("actualMinutes") is not None:
                dnp_zero_filled += 1
    return {
        "rows": rows,
        "outcomeCategory": dict(sorted(categories.items())),
        "outcomeState": dict(sorted(states.items())),
        "blocks": dict(sorted(blocks.items())),
        "blockOutcomeCategory": {
            block: dict(sorted(counter.items()))
            for block, counter in sorted(block_category.items())
        },
        "triggerCounts": dict(sorted(triggers.items())),
        "provisionalRowsWithActuals": provisional_zero_filled,
        "dnpRowsWithActuals": dnp_zero_filled,
        "note": "DNP and provisional rows never carry zero-filled playing statistics; only authoritative_played rows are in the retained Task 4 slices.",
    }


def outcome_id_for(case: dict) -> str:
    return f"{case['targetDate']}|{case['gameId']}|{case['playerId']}"


def build_case_records(slice_name: str, slice_data: dict, task2: dict,
                       *, include_draws: bool = False) -> tuple[list[dict], dict]:
    """Assemble scorecard records and optional base-draw arrays for one slice."""
    cases = slice_data["cases"]
    base = slice_data["base"]
    profiles = slice_data["profiles"]
    task2_cases = task2["cases"]
    outcomes = task2["outcomes"]
    history_index = task2["historyIndex"]
    recent_workload = cb.match_recent_workload(
        cases, task2["task8Store"], task2["task2Store"])
    players = (cb.read_json(PLAYER_NAMES).get("players") or {})
    # Repeated-origin weight: each distinct usable outcome carries total weight
    # 1, so weight = 1 / (number of usable leads retained for that outcome).
    # When all three R1/R3/R7 leads are usable this is 1/3 (the stored Task 4
    # case weight); the 20 fit / 8 confirmation_late base-unavailable cases move
    # the weight of their outcome's remaining usable leads to 1/n_usable_leads.
    usable_leads = Counter()
    for index, case in enumerate(cases):
        if bool(base["usable"][index]):
            usable_leads[case["playerGameKey"]] += 1
    records = []
    draws = {}
    join_stats = Counter()
    for index, case in enumerate(cases):
        case_key = case["caseKey"]
        t2_case = task2_cases.get(case["legacyCaseId"])
        if t2_case is None:
            raise KeyError(f"missing Task 2 case for {case['legacyCaseId']}")
        join_stats["caseJoins"] += 1
        outcome = outcomes.get(outcome_id_for(case))
        if outcome is None:
            raise KeyError(f"missing Task 2 outcome for {outcome_id_for(case)}")
        join_stats["outcomeJoins"] += 1
        usable = bool(base["usable"][index])
        actual_fpts = float(case["actualFpts"])
        actual_minutes = float(case["actualMinutes"])
        outcome_minutes = outcome.get("minutes")
        outcome_played = outcome.get("playedVerified") is True
        if outcome_played and outcome_minutes is not None:
            if abs(float(outcome_minutes) - actual_minutes) > 1e-9:
                raise ValueError(f"minutes mismatch for {case_key}")
            box_fpts = float(cb.fast_score_lines([outcome["boxScore"]])[0])
            if abs(box_fpts - actual_fpts) > 1e-9:
                raise ValueError(f"FPTS mismatch for {case_key}")
            join_stats["actualMatches"] += 1
        else:
            join_stats["unverifiedOutcome"] += 1
        actual_opportunity = cb.opportunity_from_counts(outcome.get("boxScore") or {})
        actual_rate = actual_opportunity / actual_minutes if actual_minutes > 0 else 0.0
        context = cb.context_from_task2_case(t2_case, case)
        slices = cb.slice_memberships(context)
        std = cb.season_to_date_median_for_case(
            history_index, player_id=str(case["playerId"]),
            season=str(case["season"]), origin_date=str(case["origin"])[:10])
        rw_row = recent_workload["predictions"][case_key]
        base_entry: dict = {"usable": usable}
        if usable:
            counts = base["counts"][index]
            minutes = np.asarray(base["baseMinutes"][index], dtype=np.float64)
            scores = np.asarray(base["baseScores"][index], dtype=np.float64)
            opportunity = cb.opportunity_arrays(counts)
            rates = np.divide(opportunity, minutes, out=np.zeros_like(minutes),
                              where=minutes > 0)
            valid = minutes > 0
            base_entry.update({
                "fptsP50": float(np.median(scores)),
                "fptsMean": float(np.mean(scores)),
                "minutesP50": float(np.median(minutes)),
                "minutesMean": float(np.mean(minutes)),
                "opportunityRateP50": float(np.median(rates[valid])) if valid.any() else 0.0,
                "baseAbove48Draws": int(np.sum(minutes > cb.OT_MINUTES)),
                "baseMaxMinutes": float(minutes.max()),
                "baseMinMinutes": float(minutes.min()),
            })
            if include_draws:
                draws[case_key] = {
                    "counts": counts,
                    "baseMinutes": minutes,
                    "lineMinutes": np.asarray(base["lineMinutes"][index], dtype=np.float64),
                    "baseScores": scores,
                }
        arms = {
            "released_simulator_core": {
                "available": usable,
                "status": "available" if usable else "unavailable",
                **({key: base_entry[key] for key in (
                    "fptsP50", "fptsMean", "minutesP50", "minutesMean",
                    "opportunityRateP50")} if usable else {}),
            },
            "season_to_date_median": {
                "available": bool(std["available"]),
                "status": std["status"],
                "fallback": bool(std.get("fallback")),
                "fptsP50": std.get("fptsP50"),
                "fptsMean": std.get("fptsMean"),
                "minutesP50": std.get("minutesP50"),
                "minutesMean": std.get("minutesMean"),
                "opportunityRateP50": None,
                "sampleSize": std.get("sampleSize"),
                "seasonUsed": std.get("seasonUsed"),
            },
            "recent_workload": {
                "available": bool(rw_row.get("available")),
                "status": "available" if rw_row.get("available") else "unmatched",
                "fptsP50": rw_row.get("fptsP50"),
                "fptsMean": rw_row.get("fptsMean"),
                "minutesP50": rw_row.get("minutesP50"),
                "minutesMean": rw_row.get("minutesMean"),
                "opportunityRateP50": None,
                "source": rw_row.get("source"),
                "seedVersion": rw_row.get("seedVersion"),
            },
        }
        records.append({
            "slice": slice_name,
            "caseKey": case_key,
            "legacyCaseId": case["legacyCaseId"],
            "outcomeId": outcome_id_for(case),
            "outcomeKey": case["playerGameKey"],
            "playerId": str(case["playerId"]),
            "playerName": players.get(str(case["playerId"])),
            "targetDate": str(case["targetDate"])[:10],
            "origin": str(case["origin"]),
            "season": str(case["season"]),
            "isoWeek": cb.iso_week(case["targetDate"]),
            "slotName": t2_case.get("slotName") or _slot_from_case_key(case_key),
            "leadOffsetDays": context.get("leadOffsetDays"),
            "weight": (1.0 / usable_leads[case["playerGameKey"]]
                       if usable and usable_leads.get(case["playerGameKey"]) else
                       float(case.get("weight", 1.0))),
            "recordedWeight": float(case.get("weight", 1.0)),
            "leadsInUsableCohort": usable_leads.get(case["playerGameKey"], 0),
            "seed": int(case.get("seed", 0) or 0),
            "actualFpts": actual_fpts,
            "actualMinutes": actual_minutes,
            "actualOpportunity": float(actual_opportunity),
            "actualOpportunityRate": float(actual_rate),
            "outcomeState": outcome.get("resultState"),
            "outcomePlayedVerified": bool(outcome_played),
            "context": context,
            "slices": slices,
            "base": base_entry,
            "arms": arms,
        })
    match_audit = {
        "rowCounts": recent_workload["counts"],
        "parity": recent_workload["parity"],
        "primaryCases": recent_workload["primaryCases"],
        "secondaryCases": recent_workload["secondaryCases"],
        "threeArmUsable": sum(
            1 for record in records
            if record["base"]["usable"]
            and record["arms"]["season_to_date_median"]["available"]
            and record["arms"]["recent_workload"]["available"]),
        "recordCount": len(records),
        "joinStats": dict(join_stats),
    }
    return records, {"records": records, "draws": draws, "matchAudit": match_audit}


def _slot_from_case_key(case_key: str) -> str | None:
    part = case_key.split("|")[-1]
    if "@" in part:
        return part.split("@", 1)[0]
    return None


def load_all_inputs(*, include_draws_slices: Sequence[str] = ("confirmation_late", "diagnostic_repeat"),
                    load_slices: Sequence[str] = SLICE_ORDER) -> dict:
    """Load retained artifacts, Task 2 manifest and stores."""
    slice_data = {name: load_task4_slice(name) for name in load_slices}
    needed_case_ids = set()
    needed_outcome_ids = set()
    for name in load_slices:
        for case in slice_data[name]["cases"]:
            needed_case_ids.add(case["legacyCaseId"])
            needed_outcome_ids.add(outcome_id_for(case))
    task2 = load_task2_manifest(needed_case_ids, needed_outcome_ids)
    task2["task8Store"] = cb.load_recent_workload_store(TASK8_STORE, "recent_workload")
    task2["task2Store"] = cb.load_recent_workload_store(TASK2_STORE, "recent_workload")
    records, draws, match_audits = {}, {}, {}
    for name in load_slices:
        built_records, built_payload = build_case_records(
            name, slice_data[name], task2,
            include_draws=(name in include_draws_slices))
        records[name] = built_records
        draws[name] = built_payload["draws"]
        match_audits[name] = built_payload["matchAudit"]
    return {
        "slices": slice_data,
        "task2": task2,
        "records": records,
        "draws": draws,
        "matchAudits": match_audits,
    }


# ---------------------------------------------------------------------------
# Audit helpers
# ---------------------------------------------------------------------------
def base_parity_audit(slice_data: Mapping[str, Any]) -> dict:
    """Verify baseScores == fast_score_lines(reconstructed base lines)."""
    base = slice_data["base"]
    counts = base["counts"]
    line_minutes = base["lineMinutes"]
    base_scores = base["baseScores"]
    usable = base["usable"]
    max_diff = 0.0
    exact = 0
    checked = 0
    for index in range(counts.shape[0]):
        if not usable[index]:
            continue
        lines = cb.arrays_to_lines(counts[index], line_minutes[index])
        fast = cb.fast_score_lines(lines)
        diff = float(np.max(np.abs(fast - base_scores[index])))
        max_diff = max(max_diff, diff)
        if np.array_equal(fast, base_scores[index]):
            exact += 1
        checked += 1
    out_of_bounds = int(np.sum((base["baseMinutes"] < cb.MINUTES_BOUNDS[0])
                               | (base["baseMinutes"] > cb.MINUTES_BOUNDS[1])))
    return {
        "checkedUsableCases": checked,
        "exactFastScoreCases": exact,
        "maxAbsDiff": max_diff,
        "exactParity": bool(exact == checked and max_diff == 0.0),
        "baseOutOfBoundsDraws": out_of_bounds,
        "baseAbove48Draws": int(np.sum(base["baseMinutes"] > cb.OT_MINUTES)),
        "drawsCarried": int(base["counts"].shape[0]),
        "drawCount": int(base["counts"].shape[1]),
    }


def repeated_origin_audit(records: Sequence[Mapping[str, Any]]) -> dict:
    usable = [record for record in records if record["base"]["usable"]]
    by_outcome: dict[str, list] = defaultdict(list)
    for record in usable:
        by_outcome[record["outcomeKey"]].append(record)
    lead_counts = Counter(len(rows) for rows in by_outcome.values())
    weight_formula_ok = all(
        abs(record["weight"] - 1.0 / len(by_outcome[record["outcomeKey"]])) < 1e-12
        for record in usable)
    weight_sum = float(sum(record["weight"] for record in usable))
    distinct = len(by_outcome)
    slot_counts = Counter(record["slotName"] for record in usable)
    lead_offset_counts = Counter(record["leadOffsetDays"] for record in usable)
    r1 = [record for record in usable if record["slotName"] == "R1"]
    r1_outcomes = len({record["outcomeKey"] for record in r1})
    # Every outcome's leads must stay in the same slice (paired origin handling).
    same_slice = all(len({row["slice"] for row in rows}) == 1 for rows in by_outcome.values())
    return {
        "cases": len(usable),
        "distinctOutcomes": distinct,
        "weightSum": weight_sum,
        "weightSumEqualsDistinctOutcomes": bool(abs(weight_sum - distinct) < 1e-9),
        "weightFormulaOk": bool(weight_formula_ok),
        "leadsPerOutcome": {str(key): int(value) for key, value in sorted(lead_counts.items())},
        "slotCounts": dict(sorted(slot_counts.items())),
        "leadOffsetCounts": {str(key): int(value) for key, value in sorted(lead_offset_counts.items())},
        "r1OnlyCases": len(r1),
        "r1OnlyDistinctOutcomes": r1_outcomes,
        "allLeadsSameSlice": bool(same_slice),
    }


def cohort_audit(records: Sequence[Mapping[str, Any]]) -> dict:
    usable = [record for record in records if record["base"]["usable"]]
    counts = Counter()
    appearances = Counter()
    for record in usable:
        context = record["context"]
        counts["roleChange"] += int(bool(context["roleChange"]))
        counts["stableRole"] += int(bool(context["stableRole"]))
        counts[f"roleDirection:{context['roleDirection']}"] += 1
        counts["debut"] += int(bool(context["debut"]))
        counts["injuryReturn"] += int(bool(context["injuryReturn"]))
        counts["teammateAbsenceOpening"] += int(bool(context["teammateAbsenceOpening"]))
        counts["hotShootingTrigger"] += int(bool(context["hotShootingTrigger"]))
        counts["overtimeTrigger"] += int(bool(context["overtimeTrigger"]))
        counts["oneGameSpike"] += int(bool(context["oneGameSpike"]))
        counts["earlyBucket"] += int(bool(context["earlyBucket"]))
        counts["sustainedOpeningStart"] += int(bool(context["sustainedOpeningStart"]))
        for key in ("leadBin", "roleBin", "historyBin"):
            counts[f"{key}:{context.get(key)}"] += 1
        value = context["priorVerifiedAppearances"]
        if value is None:
            appearances["missing"] += 1
        elif value == 0:
            appearances["0"] += 1
        elif value <= 5:
            appearances["1-5"] += 1
        elif value <= 10:
            appearances["6-10"] += 1
        else:
            appearances["11+"] += 1
        for horizon, amount in Counter([str(context.get("returnHorizon"))]).items():
            if context["injuryReturn"]:
                counts[f"returnHorizon:{horizon}"] += amount
    return {
        "usableCases": len(usable),
        "counts": dict(sorted(counts.items())),
        "priorVerifiedAppearances": dict(sorted(appearances.items())),
        "zeroHistoryOrDebut": int(sum(
            1 for record in usable
            if record["context"]["debut"]
            or record["context"]["priorVerifiedAppearances"] == 0)),
    }


def slice_summary_counts(records: Sequence[Mapping[str, Any]]) -> dict:
    usable = [record for record in records if record["base"]["usable"]]
    return {
        "cases": len(records),
        "usableCases": len(usable),
        "distinctOutcomes": len({record["outcomeKey"] for record in usable}),
        "weightSum": float(sum(record["weight"] for record in usable)),
        "isoWeeks": sorted({record["isoWeek"] for record in usable}),
        "targetDates": [min(r["targetDate"] for r in usable), max(r["targetDate"] for r in usable)]
        if usable else [],
    }


def jamal_murray_example(records_by_slice: Mapping[str, Sequence[Mapping[str, Any]]],
                         arm_order: Sequence[str] = cb.SCORECARD_ARMS) -> dict:
    rows = []
    for slice_name in SLICE_ORDER:
        for record in records_by_slice.get(slice_name, []):
            if record["playerId"] != JAMAL_MURRAY_ID:
                continue
            arms = {}
            for arm in arm_order:
                row = record["arms"].get(arm) or {}
                if not row.get("available"):
                    arms[arm] = {"available": False, "status": row.get("status")}
                    continue
                arms[arm] = {
                    "available": True,
                    "fptsP50": row.get("fptsP50"),
                    "fptsMean": row.get("fptsMean"),
                    "minutesP50": row.get("minutesP50"),
                    "minutesMean": row.get("minutesMean"),
                    "opportunityRateP50": row.get("opportunityRateP50"),
                    "fptsSignedError": record["actualFpts"] - row["fptsP50"],
                    "minutesSignedError": record["actualMinutes"] - row["minutesP50"],
                    "sampleSize": row.get("sampleSize"),
                    "fallback": row.get("fallback"),
                    "source": row.get("source"),
                }
            rows.append({
                "slice": slice_name,
                "caseKey": record["caseKey"],
                "targetDate": record["targetDate"],
                "origin": record["origin"],
                "slotName": record["slotName"],
                "leadOffsetDays": record["leadOffsetDays"],
                "weight": record["weight"],
                "roleChange": record["context"]["roleChange"],
                "roleDirection": record["context"]["roleDirection"],
                "stableRole": record["context"]["stableRole"],
                "injuryReturn": record["context"]["injuryReturn"],
                "priorVerifiedAppearances": record["context"]["priorVerifiedAppearances"],
                "actualFpts": record["actualFpts"],
                "actualMinutes": record["actualMinutes"],
                "actualOpportunity": record["actualOpportunity"],
                "actualOpportunityRate": record["actualOpportunityRate"],
                "arms": arms,
            })
    rows.sort(key=lambda row: (row["targetDate"], row["origin"], row["caseKey"]))
    return {
        "playerId": JAMAL_MURRAY_ID,
        "playerName": JAMAL_MURRAY_NAME,
        "nameSource": "model/nba-player-names.json players[1627750]",
        "caseCount": len(rows),
        "note": "Traceable player example: dates, lead, prior-game sample sizes, P50s for the arms present, actuals and signed errors (actual - P50).",
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Probe stage
# ---------------------------------------------------------------------------
def stage_probe() -> dict:
    hashes = verify_input_hashes()
    data = load_all_inputs(include_draws_slices=(), load_slices=SLICE_ORDER)
    payload: dict = {
        "schemaVersion": "part-2-task-2-bias-probe-1",
        "evidenceRole": "bounded_retrospective_diagnostic",
        "activationAllowed": False,
        "note": "Metadata/availability probe only; no outcome bias metric is opened here.",
        "inputHashes": hashes,
        "helperHashes": helper_hashes(),
        "slices": {},
        "task2Manifest": {
            "caseStats": data["task2"]["caseStats"],
            "outcomeStats": data["task2"]["outcomeStats"],
            "caseLabels": data["task2"]["caseLabels"],
            "historyIndexStats": data["task2"]["historyIndex"]["stats"],
        },
        "recentWorkloadStores": {
            "task8PrimaryCases": len(data["task2"]["task8Store"]),
            "task2SecondaryCases": len(data["task2"]["task2Store"]),
        },
    }
    for slice_name in SLICE_ORDER:
        records = data["records"][slice_name]
        usable = [record for record in records if record["base"]["usable"]]
        std_avail = Counter(record["arms"]["season_to_date_median"]["status"]
                            for record in usable)
        rw_avail = Counter(
            "matched-primary" if record["arms"]["recent_workload"].get("source") == "primary"
            else ("matched-secondary" if record["arms"]["recent_workload"].get("source") == "secondary"
                  else "unmatched")
            for record in usable)
        payload["slices"][slice_name] = {
            "counts": slice_summary_counts(records),
            "baseParity": base_parity_audit(data["slices"][slice_name]),
            "repeatedOriginAudit": repeated_origin_audit(records),
            "cohortAudit": cohort_audit(records),
            "seasonToDateAvailability": dict(sorted(std_avail.items())),
            "recentWorkloadAvailability": dict(sorted(rw_avail.items())),
            "threeArmUsableCases": data["matchAudits"][slice_name]["threeArmUsable"],
            "matchAudit": data["matchAudits"][slice_name],
        }
    payload["allManifestHashesMatch"] = hashes["allManifestHashesMatch"]
    payload["concurrentEditPaths"] = hashes["concurrentEditPaths"]
    cb.write_json(EVIDENCE / "probe.json", cb.compact_number(payload))
    return payload


# ---------------------------------------------------------------------------
# Fit stage (earlier blocks only)
# ---------------------------------------------------------------------------
def stage_fit() -> dict:
    hashes = verify_input_hashes()
    data = load_all_inputs(include_draws_slices=(), load_slices=("fit", "confirmation_late"))
    recurrence = cb.recurrence_assessment(
        data["records"]["fit"], data["records"]["confirmation_late"])
    payload = {
        "schemaVersion": "part-2-task-2-bias-fit-1",
        "evidenceRole": "bounded_retrospective_diagnostic",
        "activationAllowed": False,
        "fitBlocks": ["fit", "confirmation_late"],
        "evaluationBlockOpened": False,
        "recurrence": recurrence,
        "fitFrozen": False,
        "inputHashesAtFit": hashes["allManifestHashesMatch"],
    }
    if recurrence["attemptGate"]:
        params = cb.fit_center_adjustment(data["records"]["fit"], recurrence)
        cb.write_json(EVIDENCE / "fit-params.json", cb.compact_number(params))
        payload["fitFrozen"] = True
        payload["fitParamsSha256"] = cb.sha256_file(EVIDENCE / "fit-params.json")
        payload["effects"] = params["effects"]
    else:
        payload["effects"] = None
        payload["finding"] = (
            "Recurrence/attempt gate failed on the earlier blocks fit + "
            "confirmation_late; no conditional center adjustment arm is fitted "
            "or evaluated on diagnostic_repeat.")
    cb.write_json(EVIDENCE / "recurrence.json", cb.compact_number(recurrence))
    cb.write_json(EVIDENCE / "fit-summary.json", cb.compact_number(payload))
    return payload


# ---------------------------------------------------------------------------
# Adjustment evaluation
# ---------------------------------------------------------------------------
ADJUSTMENT_CONTRAST_METRICS = (
    "fptsCrps", "minutesCrps", "fptsCoverage50", "fptsCoverage80",
    "fptsWidth50", "fptsWidth80", "minutesCoverage50", "minutesCoverage80",
    "minutesWidth50", "minutesWidth80", "meanBrier",
    "fpts_signed", "minutes_signed", "fpts_mean_signed", "minutes_mean_signed",
    "fpts_abs", "minutes_abs", "fpts_above_p50", "minutes_above_p50",
    "rate_signed",
)


def _per_case_bias(actual: float, p50: float, mean: float) -> dict:
    return {
        "signed": actual - p50,
        "meanSigned": actual - mean,
        "abs": abs(actual - p50),
        "above": float(actual > p50),
    }


def evaluate_adjustment_for_slice(records: Sequence[Mapping[str, Any]],
                                  draws: Mapping[str, Mapping[str, np.ndarray]],
                                  profiles: Mapping[str, Any],
                                  params: Mapping[str, Any] | None, *,
                                  exact_identity_sample: int = 40) -> dict:
    """Evaluate raw vs frozen conditional center adjustment on one slice."""
    usable = [record for record in records if record["base"]["usable"]]
    metric_names = list(ADJUSTMENT_CONTRAST_METRICS)
    raw_metrics: dict[str, list[float]] = {name: [] for name in metric_names}
    adj_metrics: dict[str, list[float]] = {name: [] for name in metric_names}
    weights: list[float] = []
    weeks: list[str] = []
    outcomes: list[str] = []
    eligible: list[bool] = []
    directions: list[str | None] = []
    slots: list[str | None] = []
    audits: list[dict] = []
    effect_counts = Counter()
    identity_cases = 0
    adjusted_cases = 0
    raw_fpts_p50 = []
    adj_fpts_p50 = []
    raw_minutes_p50 = []
    adj_minutes_p50 = []
    raw_rate_p50 = []
    adj_rate_p50 = []
    for index, record in enumerate(usable):
        case_key = record["caseKey"]
        base = draws[case_key]
        actual_fpts = float(record["actualFpts"])
        actual_minutes = float(record["actualMinutes"])
        actual_rate = float(record["actualOpportunityRate"])
        effect = cb.effects_for_context(params, record["context"])
        if effect is None:
            identity_cases += 1
            result = {
                "adjusted": False,
                "lines": cb.arrays_to_lines(base["counts"], base["baseMinutes"]),
                "counts": base["counts"].copy(),
                "minutes": base["baseMinutes"].copy(),
                "scores": base["baseScores"].copy(),
                "diagnostics": {
                    "deltaMinutes": 0.0, "deltaRate": 0.0,
                    "boundClippedDraws": 0,
                    "baseAbove48": int(np.sum(base["baseMinutes"] > cb.OT_MINUTES)),
                    "adjustedAbove48": int(np.sum(base["baseMinutes"] > cb.OT_MINUTES)),
                },
            }
            effect_counts["identity"] += 1
        else:
            delta_minutes, delta_rate = effect
            adjusted_cases += 1
            result = cb.adjust_draws(
                base["counts"], base["baseMinutes"], profiles.get(case_key),
                delta_minutes=delta_minutes, delta_rate=delta_rate,
                base_scores=base["baseScores"])
            effect_counts[f"adjusted:{record['context']['roleDirection']}"] += 1
        # Exact rescoring on every adjusted case; exact rescoring on a
        # deterministic sample of identity cases (identity arrays are proven
        # bit-for-bit equal to raw, whose base-score parity is audited in probe).
        exact = bool(result["adjusted"]) or (index % max(1, exact_identity_sample) == 0)
        audit = cb.audit_adjusted_draws(
            base["counts"], base["baseMinutes"], base["baseScores"], result,
            exact=exact)
        audit["caseKey"] = case_key
        audits.append(audit)
        raw_scores = base["baseScores"]
        raw_minutes = base["baseMinutes"]
        adj_scores = np.asarray(result["scores"], dtype=np.float64)
        adj_minutes = np.asarray(result["minutes"], dtype=np.float64)
        raw_opportunity = cb.opportunity_arrays(base["counts"])
        adj_opportunity = cb.opportunity_arrays(result["counts"])
        raw_valid = raw_minutes > 0
        adj_valid = adj_minutes > 0
        raw_rate = float(np.median(np.divide(
            raw_opportunity, raw_minutes, out=np.zeros_like(raw_minutes),
            where=raw_valid)[raw_valid]))
        adj_rate = float(np.median(np.divide(
            adj_opportunity, adj_minutes, out=np.zeros_like(adj_minutes),
            where=adj_valid)[adj_valid]))
        raw_fpts_metrics = cb.case_distribution_metrics(
            raw_scores, raw_minutes, actual_fpts, actual_minutes)
        adj_fpts_metrics = cb.case_distribution_metrics(
            adj_scores, adj_minutes, actual_fpts, actual_minutes)
        raw_bias_fpts = _per_case_bias(
            actual_fpts, float(np.median(raw_scores)), float(np.mean(raw_scores)))
        adj_bias_fpts = _per_case_bias(
            actual_fpts, float(np.median(adj_scores)), float(np.mean(adj_scores)))
        raw_bias_min = _per_case_bias(
            actual_minutes, float(np.median(raw_minutes)), float(np.mean(raw_minutes)))
        adj_bias_min = _per_case_bias(
            actual_minutes, float(np.median(adj_minutes)), float(np.mean(adj_minutes)))
        raw_bias_rate = _per_case_bias(actual_rate, raw_rate, raw_rate)
        adj_bias_rate = _per_case_bias(actual_rate, adj_rate, adj_rate)
        raw_row = {
            **raw_fpts_metrics,
            "fpts_signed": raw_bias_fpts["signed"],
            "minutes_signed": raw_bias_min["signed"],
            "fpts_mean_signed": raw_bias_fpts["meanSigned"],
            "minutes_mean_signed": raw_bias_min["meanSigned"],
            "fpts_abs": raw_bias_fpts["abs"],
            "minutes_abs": raw_bias_min["abs"],
            "fpts_above_p50": raw_bias_fpts["above"],
            "minutes_above_p50": raw_bias_min["above"],
            "rate_signed": raw_bias_rate["signed"],
        }
        adj_row = {
            **adj_fpts_metrics,
            "fpts_signed": adj_bias_fpts["signed"],
            "minutes_signed": adj_bias_min["signed"],
            "fpts_mean_signed": adj_bias_fpts["meanSigned"],
            "minutes_mean_signed": adj_bias_min["meanSigned"],
            "fpts_abs": adj_bias_fpts["abs"],
            "minutes_abs": adj_bias_min["abs"],
            "fpts_above_p50": adj_bias_fpts["above"],
            "minutes_above_p50": adj_bias_min["above"],
            "rate_signed": adj_bias_rate["signed"],
        }
        for name in metric_names:
            raw_metrics[name].append(float(raw_row[name]))
            adj_metrics[name].append(float(adj_row[name]))
        weights.append(0.0)  # filled with outcome-balanced weights below
        weeks.append(record["isoWeek"])
        outcomes.append(record["outcomeKey"])
        eligible.append(effect is not None)
        directions.append(record["context"]["roleDirection"])
        slots.append(record["slotName"])
        raw_fpts_p50.append(float(np.median(raw_scores)))
        adj_fpts_p50.append(float(np.median(adj_scores)))
        raw_minutes_p50.append(float(np.median(raw_minutes)))
        adj_minutes_p50.append(float(np.median(adj_minutes)))
        raw_rate_p50.append(raw_rate)
        adj_rate_p50.append(adj_rate)
    # Every distinct outcome in the usable cohort carries total weight 1.
    weights_array = cb.outcome_balanced_weights(usable)
    weeks_list = list(weeks)
    raw_summary = {name: cb.weighted_mean(raw_metrics[name], weights_array)
                   for name in metric_names}
    adj_summary = {name: cb.weighted_mean(adj_metrics[name], weights_array)
                   for name in metric_names}
    diff_summary = {name: cb.weighted_mean(
        np.asarray(adj_metrics[name]) - np.asarray(raw_metrics[name]), weights_array)
        for name in metric_names}
    contrasts = {name: cb.week_block_bootstrap(
        np.asarray(adj_metrics[name]) - np.asarray(raw_metrics[name]),
        weights_array, weeks_list) for name in metric_names}

    def issue_bias_summary(mask: np.ndarray) -> dict:
        if not mask.any():
            return {"cases": 0, "distinctOutcomes": 0, "weightSum": 0.0,
                    "isoWeeks": [], "channels": {}}
        selected_records = [usable[i] for i in range(len(usable)) if mask[i]]
        selected_weights = cb.outcome_balanced_weights(selected_records)
        selected_outcomes = [outcomes[i] for i in range(len(outcomes)) if mask[i]]
        selected_weeks = sorted({weeks_list[i] for i in range(len(weeks_list)) if mask[i]})
        channels = {}
        for label, raw_key, adj_key in (
            ("fpts", "fpts_signed", "fpts_signed"),
            ("minutes", "minutes_signed", "minutes_signed"),
            ("opportunity_rate", "rate_signed", "rate_signed"),
        ):
            raw_errors = np.asarray(raw_metrics[raw_key], dtype=np.float64)[mask]
            adj_errors = np.asarray(adj_metrics[adj_key], dtype=np.float64)[mask]
            improvement = cb.paired_bias_improvement_bootstrap(
                raw_errors, adj_errors, selected_weights,
                [weeks_list[i] for i in range(len(weeks_list)) if mask[i]])
            channels[label] = {
                "rawSignedMedianError": cb.weighted_mean(raw_errors, selected_weights),
                "adjustedSignedMedianError": cb.weighted_mean(adj_errors, selected_weights),
                "rawMedianMae": cb.weighted_mean(np.abs(raw_errors), selected_weights),
                "adjustedMedianMae": cb.weighted_mean(np.abs(adj_errors), selected_weights),
                "rawFractionPositive": cb.weighted_mean(
                    (raw_errors > 0).astype(np.float64), selected_weights),
                "adjustedFractionPositive": cb.weighted_mean(
                    (adj_errors > 0).astype(np.float64), selected_weights),
                "improvement": improvement,
            }
        return {
            "cases": int(mask.sum()),
            "distinctOutcomes": len(set(selected_outcomes)),
            "weightSum": float(selected_weights.sum()),
            "isoWeeks": selected_weeks,
            "channels": channels,
        }

    eligible_mask = np.asarray(eligible, dtype=bool)
    all_mask = np.ones(len(usable), dtype=bool)
    r1_mask = np.asarray([slot == "R1" for slot in slots], dtype=bool)
    r1_weight_ok = r1_mask  # R1-only sensitivity uses weight 1 per outcome
    direction_masks = {
        direction: np.asarray([d == direction for d in directions], dtype=bool)
        for direction in cb.ADJUSTED_DIRECTIONS
    }
    bias_improvements = {
        "overall": issue_bias_summary(all_mask),
        "eligibleRoleShift": issue_bias_summary(eligible_mask),
        "r1OnlyEligible": None,
        "byDirection": {direction: issue_bias_summary(mask)
                         for direction, mask in direction_masks.items()},
    }
    if r1_mask.any():
        # Recompute R1-only eligible with weight 1 per outcome.
        r1_indices = [i for i in range(len(usable)) if r1_mask[i] and eligible[i]]
        if r1_indices:
            r1_raw = np.asarray([raw_metrics["fpts_signed"][i] for i in r1_indices])
            r1_adj = np.asarray([adj_metrics["fpts_signed"][i] for i in r1_indices])
            r1_weeks = [weeks_list[i] for i in r1_indices]
            r1_weights = np.ones(len(r1_indices))
            r1_payload = {"cases": len(r1_indices),
                          "weeks": sorted(set(r1_weeks)),
                          "channels": {}}
            for label, raw_key in (
                ("fpts", "fpts_signed"), ("minutes", "minutes_signed"),
                ("opportunity_rate", "rate_signed"),
            ):
                raw_errors = np.asarray([raw_metrics[raw_key][i] for i in r1_indices])
                adj_errors = np.asarray([adj_metrics[raw_key][i] for i in r1_indices])
                r1_payload["channels"][label] = {
                    "rawSignedMedianError": cb.weighted_mean(raw_errors, r1_weights),
                    "adjustedSignedMedianError": cb.weighted_mean(adj_errors, r1_weights),
                    "improvement": cb.paired_bias_improvement_bootstrap(
                        raw_errors, adj_errors, r1_weights, r1_weeks),
                }
            bias_improvements["r1OnlyEligible"] = r1_payload
    audit_summary = cb.aggregate_adjustment_audits(audits)
    # Exact-coverage counts (some identity cases are sampled for exact rescoring).
    exact_checked = sum(1 for audit in audits if audit["rescoring"]["checkedDraws"] > 0)
    return {
        "slice": records[0]["slice"] if records else None,
        "usableCases": len(usable),
        "adjustedCases": adjusted_cases,
        "identityCases": identity_cases,
        "effectCounts": dict(sorted(effect_counts.items())),
        "raw": raw_summary,
        "adjusted": adj_summary,
        "deltaAdjustedMinusRaw": diff_summary,
        "contrasts": contrasts,
        "biasImprovements": bias_improvements,
        "biasScorecard": {
            "withoutAdjustment": {
                "fpts": cb.bias_metrics(
                    [r["actualFpts"] for r in usable],
                    raw_fpts_p50, raw_fpts_p50, weights_array, outcomes),
                "minutes": cb.bias_metrics(
                    [r["actualMinutes"] for r in usable],
                    raw_minutes_p50, raw_minutes_p50, weights_array, outcomes),
            },
            "note": "raw P50s repeated as mean placeholder; distribution summaries are in raw/delta",
        },
        "audits": audit_summary,
        "auditExactCheckedCases": int(exact_checked),
        "cases": len(usable),
        "distinctOutcomes": len(set(outcomes)),
        "weightSum": float(weights_array.sum()),
        "isoWeeks": sorted(set(weeks_list)),
    }


# ---------------------------------------------------------------------------
# Decision gates for the conditional adjustment
# ---------------------------------------------------------------------------
def assess_adjustment_gates(adjustment_eval: Mapping[str, Any],
                            recurrence: Mapping[str, Any],
                            *, raw_crps_full: float | None = None) -> dict:
    """Apply the predeclared D1–D7 diagnostic gates to the later block."""
    eligible = adjustment_eval["biasImprovements"]["eligibleRoleShift"]
    channels = eligible.get("channels", {})

    def improvement_ok(channel: str) -> bool:
        row = channels.get(channel)
        if not row:
            return False
        imp = row["improvement"]
        return bool(imp["improvement"] is not None
                    and imp["improvement"] > 0
                    and imp["ciLow"] is not None and imp["ciLow"] > 0)

    d1 = bool(recurrence.get("attemptGate"))
    d2 = bool(improvement_ok("minutes") and improvement_ok("opportunity_rate")
              and improvement_ok("fpts"))
    raw = adjustment_eval["raw"]
    delta = adjustment_eval["deltaAdjustedMinusRaw"]
    contrasts = adjustment_eval["contrasts"]
    raw_crps = float(raw["fptsCrps"]) if raw_crps_full is None else float(raw_crps_full)
    crps_delta = float(delta["fptsCrps"])
    crps_ci_high = float(contrasts["fptsCrps"]["ciHigh"])
    relative_point = crps_delta / raw_crps if raw_crps else float("nan")
    relative_ci_high = crps_ci_high / raw_crps if raw_crps else float("nan")
    d3 = bool(relative_point <= 0.005 and relative_ci_high <= 0.01)
    coverage_checks = {
        "fptsCoverage50": abs(float(delta["fptsCoverage50"])) <= 0.02,
        "fptsCoverage80": abs(float(delta["fptsCoverage80"])) <= 0.02,
        "minutesCoverage50": abs(float(delta["minutesCoverage50"])) <= 0.02,
        "minutesCoverage80": abs(float(delta["minutesCoverage80"])) <= 0.02,
    }
    brier_ok = bool(float(delta["meanBrier"]) <= 0.001)
    d4 = bool(all(coverage_checks.values()) and brier_ok)
    audit_checks = adjustment_eval["audits"]["checks"]
    d5 = bool(all(bool(value) for value in audit_checks.values()))
    d6 = bool(eligible["distinctOutcomes"] >= 50 and len(eligible["isoWeeks"]) >= 3)
    d7 = bool(
        adjustment_eval["auditExactCheckedCases"] == adjustment_eval["usableCases"]
        or adjustment_eval["audits"]["identity"]["allEqual"])
    gates = {
        "D1_recurrenceGatePassed": d1,
        "D2_eligibleBiasImprovedWithCi": d2,
        "D2_detail": {
            channel: {
                "improvement": channels.get(channel, {}).get("improvement", {}).get("improvement"),
                "ciLow": channels.get(channel, {}).get("improvement", {}).get("ciLow"),
                "ciHigh": channels.get(channel, {}).get("improvement", {}).get("ciHigh"),
                "rawBias": channels.get(channel, {}).get("rawSignedMedianError"),
                "adjustedBias": channels.get(channel, {}).get("adjustedSignedMedianError"),
            } for channel in ("fpts", "minutes", "opportunity_rate")
        },
        "D3_fptsCrpsNoMaterialHarm": d3,
        "D3_detail": {
            "rawFptsCrps": raw_crps, "delta": crps_delta,
            "relativePoint": relative_point, "ciHigh": crps_ci_high,
            "relativeCiHigh": relative_ci_high,
            "limits": {"relativePoint": 0.005, "relativeCiHigh": 0.01},
        },
        "D4_coverageAndBrier": d4,
        "D4_detail": {
            "coverageChecks": coverage_checks,
            "meanBrierDelta": float(delta["meanBrier"]),
            "meanBrierLimit": 0.001,
        },
        "D5_auditsPass": d5,
        "D5_detail": audit_checks,
        "D6_sampleMinima": d6,
        "D6_detail": {
            "eligibleDistinctOutcomes": eligible["distinctOutcomes"],
            "eligibleIsoWeeks": len(eligible["isoWeeks"]),
            "minOutcomes": 50, "minWeeks": 3,
        },
        "D7_chronologyAndIdentity": d7,
        "D7_detail": {
            "identityAllEqual": adjustment_eval["audits"]["identity"]["allEqual"],
            "identityCases": adjustment_eval["audits"]["identity"]["cases"],
            "exactCheckedCases": adjustment_eval["auditExactCheckedCases"],
            "usableCases": adjustment_eval["usableCases"],
        },
    }
    passed = bool(d1 and d2 and d3 and d4 and d5 and d6 and d7)
    failed = [key for key in ("D1_recurrenceGatePassed", "D2_eligibleBiasImprovedWithCi",
                              "D3_fptsCrpsNoMaterialHarm", "D4_coverageAndBrier",
                              "D5_auditsPass", "D6_sampleMinima",
                              "D7_chronologyAndIdentity") if not gates[key]]
    return {
        "gates": gates,
        "diagnosticAdvance": passed,
        "failedCriteria": failed,
        "activationAllowed": False,
        "recommendation": (
            "passes predeclared diagnostic D1-D7; advance at most as a control/"
            "candidate for a future predeclared prospective test; activationAllowed=false"
            if passed else
            "do not advance; diagnostic gates failed: " + ", ".join(failed)),
    }


# ---------------------------------------------------------------------------
# Markdown scorecard rendering
# ---------------------------------------------------------------------------
def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        return f"{value:.{digits}f}"
    return str(value)


def render_scorecard_markdown(scorecard: Mapping[str, Any]) -> str:
    lines = ["# Part II Task 2 — signed median bias scorecard (retrospective diagnostic)", ""]
    for slice_name in SLICE_ORDER:
        payload = scorecard["slices"][slice_name]
        counts = payload["counts"]
        overall = payload["overall"]
        lines.append(f"## {slice_name} ({counts['cases']} cases / {counts['usableCases']} usable / {counts['distinctOutcomes']} outcomes / {', '.join(counts['isoWeeks'])})")
        lines.append("")
        lines.append("| Arm | Avail | Fallback | Unavail | FPTS signed median | FPTS median signed | FPTS mean signed | FPTS MAE | FPTS >P50 | Min signed median | Min median signed | Min mean signed | Min MAE | Min >P50 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in scorecard["armOrder"]:
            availability = overall["availability"][arm]
            summary = overall["summaries"][arm]
            fpts = summary.get("fpts") or {}
            minutes = summary.get("minutes") or {}
            lines.append(
                f"| {arm} | {availability['available']} | {availability['fallback']} | {availability['unavailable']} | "
                f"{_fmt(fpts.get('signedMedianError'))} | {_fmt(fpts.get('medianSignedError'))} | "
                f"{_fmt(fpts.get('meanSignedError'))} | {_fmt(fpts.get('medianMae'))} | {_fmt(fpts.get('fractionAboveP50'))} | "
                f"{_fmt(minutes.get('signedMedianError'))} | {_fmt(minutes.get('medianSignedError'))} | "
                f"{_fmt(minutes.get('meanSignedError'))} | {_fmt(minutes.get('medianMae'))} | {_fmt(minutes.get('fractionAboveP50'))} |")
        lines.append("")
        lines.append("| Contrast | Metric | Point | 95% week CI | Cases / outcomes / weeks |")
        lines.append("|---|---|---:|---|---|")
        for contrast_key, metrics in overall.get("contrasts", {}).items():
            for metric, row in metrics.items():
                lines.append(
                    f"| {contrast_key} | {metric} | {_fmt(row['point'], 4)} | "
                    f"[{_fmt(row['ciLow'], 4)}, {_fmt(row['ciHigh'], 4)}] | "
                    f"{row['cases']} / {row['distinctOutcomes']} / {row['weeks']} |")
        lines.append("")
        lines.append("### Slices")
        lines.append("")
        lines.append("| Slice | Cases | Arm | FPTS signed median | FPTS median signed | FPTS MAE | FPTS >P50 | Min signed median | Min MAE | Min >P50 |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for slice_key, slice_payload in payload.get("sliceBreakdown", {}).items():
            if slice_payload["caseCount"] == 0:
                continue
            for arm in ("released_simulator_core", "season_to_date_median", "recent_workload"):
                summary = slice_payload["summaries"][arm]
                if not summary.get("cases"):
                    continue
                fpts = summary["fpts"]
                minutes = summary["minutes"]
                lines.append(
                    f"| {slice_key} | {slice_payload['caseCount']} | {arm} | "
                    f"{_fmt(fpts['signedMedianError'])} | {_fmt(fpts['medianSignedError'])} | "
                    f"{_fmt(fpts['medianMae'])} | {_fmt(fpts['fractionAboveP50'])} | "
                    f"{_fmt(minutes['signedMedianError'])} | {_fmt(minutes['medianMae'])} | {_fmt(minutes['fractionAboveP50'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Evaluate stage
# ---------------------------------------------------------------------------
def stage_evaluate() -> dict:
    hashes = verify_input_hashes()
    data = load_all_inputs(
        include_draws_slices=("confirmation_late", "diagnostic_repeat"),
        load_slices=SLICE_ORDER)
    records = data["records"]
    draws = data["draws"]
    profiles = {name: data["slices"][name]["profiles"] for name in SLICE_ORDER}
    # 1. Paired bias scorecard for all three slices.
    scorecard: dict = {
        "schemaVersion": "part-2-task-2-bias-scorecard-1",
        "evidenceRole": "bounded_retrospective_diagnostic",
        "diagnostic": True,
        "activationAllowed": False,
        "moduleVersion": cb.MODULE_VERSION,
        "armOrder": list(cb.SCORECARD_ARMS),
        "sliceKeys": list(cb.SLICE_KEYS),
        "sliceLabels": dict(cb.SLICE_LABELS),
        "slices": {},
        "repeatedOriginAudit": {},
        "cohortAudit": {},
        "baseParity": {},
        "recentWorkloadMatch": {},
        "task2Manifest": {
            "caseStats": data["task2"]["caseStats"],
            "outcomeStats": data["task2"]["outcomeStats"],
            "historyIndexStats": data["task2"]["historyIndex"]["stats"],
            "caseLabels": data["task2"]["caseLabels"],
        },
        "inputHashes": hashes,
        "helperHashes": helper_hashes(),
    }
    records_by_slice = {name: records[name] for name in SLICE_ORDER}
    for slice_name in SLICE_ORDER:
        built = cb.build_bias_scorecard(records[slice_name])
        slice_payload = {
            "overall": built["slices"]["overall"],
            "sliceBreakdown": {key: value for key, value in built["slices"].items()
                               if key != "overall"},
            "counts": slice_summary_counts(records[slice_name]),
            "contextAudit": cohort_audit(records[slice_name]),
        }
        scorecard["slices"][slice_name] = slice_payload
        scorecard["repeatedOriginAudit"][slice_name] = repeated_origin_audit(records[slice_name])
        scorecard["cohortAudit"][slice_name] = cohort_audit(records[slice_name])
        scorecard["baseParity"][slice_name] = base_parity_audit(data["slices"][slice_name])
        scorecard["recentWorkloadMatch"][slice_name] = data["matchAudits"][slice_name]
    scorecard["jamalMurray"] = jamal_murray_example(records_by_slice)
    cb.write_json(EVIDENCE / "scorecard.json", cb.compact_number(scorecard))
    (EVIDENCE / "scorecard.md").write_text(
        render_scorecard_markdown(scorecard), encoding="utf-8")

    # 2. Conditional center adjustment evaluation.
    recurrence = cb.read_json(EVIDENCE / "recurrence.json") if (EVIDENCE / "recurrence.json").exists() else None
    fit_params = cb.read_json(EVIDENCE / "fit-params.json") if (EVIDENCE / "fit-params.json").exists() else None
    adjustment: dict = {
        "schemaVersion": "part-2-task-2-bias-adjustment-1",
        "evidenceRole": "bounded_retrospective_diagnostic",
        "diagnostic": True,
        "activationAllowed": False,
        "moduleVersion": cb.MODULE_VERSION,
        "params": fit_params,
        "recurrence": recurrence,
        "attempted": bool(fit_params is not None and recurrence and recurrence.get("attemptGate")),
    }
    if adjustment["attempted"]:
        evaluations = {}
        for slice_name in ("confirmation_late", "diagnostic_repeat"):
            evaluations[slice_name] = evaluate_adjustment_for_slice(
                records[slice_name], draws[slice_name], profiles[slice_name],
                fit_params)
        adjustment["evaluations"] = evaluations
        adjustment["decision"] = assess_adjustment_gates(
            evaluations["diagnostic_repeat"], recurrence)
        adjustment["intermediateConfirmationNote"] = (
            "confirmation_late uses the same frozen fit-params; it is reported "
            "as an intermediate diagnostic and was not used for fitting/tuning.")
    else:
        failed_channels = {}
        passed_channels = []
        if recurrence:
            for channel in cb.ADJUSTMENT_CHANNELS:
                rules = recurrence["channels"][channel]["rules"]
                failed_rules = [rule for rule, value in rules.items() if not value]
                if failed_rules:
                    failed_channels[channel] = failed_rules
                else:
                    passed_channels.append(channel)
        adjustment["decision"] = {
            "activationAllowed": False,
            "diagnosticAdvance": False,
            "finding": (
                "evidence insufficient / not justified: the predeclared recurrence "
                "attempt gate did not pass on the earlier blocks fit + "
                "confirmation_late (all three channels were required); no "
                "conditional center adjustment arm was fitted or evaluated on "
                "diagnostic_repeat, and no arm is forced."),
            "recurrenceAttemptGate": bool(recurrence.get("attemptGate")) if recurrence else None,
            "attemptGateRule": "all three channels (minutes, opportunity_rate, fpts) recur",
            "channelsPassed": passed_channels,
            "channelsFailed": failed_channels,
            "failedCriteria": [
                f"{channel}: " + ", ".join(rules)
                for channel, rules in failed_channels.items()
            ],
            "passedCriteria": [
                f"{channel}: all rules passed" for channel in passed_channels
            ],
        }
    cb.write_json(EVIDENCE / "adjustment.json", cb.compact_number(adjustment))
    return {"scorecard": scorecard, "adjustment": adjustment, "inputHashes": hashes}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["probe", "fit", "evaluate", "all"],
                        help="stage to run")
    args = parser.parse_args(argv)
    if args.stage in ("probe", "all"):
        probe = stage_probe()
        print("probe:", probe["allManifestHashesMatch"],
              "slices:", list(probe["slices"]))
    if args.stage in ("fit", "all"):
        fit = stage_fit()
        print("fit: attemptGate=", fit["recurrence"]["attemptGate"],
              "fitFrozen=", fit["fitFrozen"])
    if args.stage in ("evaluate", "all"):
        result = stage_evaluate()
        adjustment = result["adjustment"]
        print("evaluate: attempted=", adjustment["attempted"],
              "diagnosticAdvance=", adjustment["decision"].get("diagnosticAdvance"))
        print("recurrence gate:", (adjustment.get("recurrence") or {}).get("attemptGate"))
        print("report hash inputs ready; fill report hash in hashes.json last")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
