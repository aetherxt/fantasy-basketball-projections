#!/usr/bin/env python3
"""Score the Part II.3 diagnostic store on the primary next-appearance slice.

Reads the frozen artifacts written by ``run_diagnostic.py`` (store,
hazard-params.json, transition-audit.jsonl) and the shared envelope, then
evaluates matched arms and paired week-block contrasts for:

* the primary next-appearance slice (R1 target is the player's next verified
  appearance: no intervening played appearance on the origin day), which is
  the slice the one-appearance-ahead hazard is defined for;
* role-cohort subsets (early/late role horizon, expansion/contraction,
  verified teammate absence / return / no evidence, active vs reverted at
  origin);
* sensitivity slices including all selected cases and the 235 excluded cases
  whose target is a second appearance ahead (the one-step hazard is not
  horizon-matched there, so those are sensitivity only).

Run:
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp \
        model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-3/evaluate_slices.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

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
PRIMARY_DIR = EVIDENCE_DIR / "scorecards"

METRIC_KEYS = (
    "fptsCrps", "fptsMedianMae", "fptsCoverage50", "fptsCoverage80",
    "meanBrier", "minutesMedianMae", "minutesCoverage50",
    "minutesCoverage80")


def log(message: str) -> None:
    print(f"[evaluate-slices] {message}", flush=True)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")


def compact_contrast(contrast: dict) -> dict:
    """Compact point + paired week-block bootstrap summary for a contrast."""
    if not contrast or "metrics" not in contrast:
        return {"counts": (contrast or {}).get("counts"), "metrics": {}}
    week = ((contrast.get("bootstrap") or {}).get("weekBlock") or {})
    player = ((contrast.get("bootstrap") or {}).get("playerCluster") or {})
    week_metrics = week.get("metrics") or {}
    player_metrics = player.get("metrics") or {}
    out = {
        "counts": contrast.get("counts"),
        "relativeFptsCrpsPct": contrast.get("relativeFptsCrpsPct"),
        "point": {name: contrast["point"].get(name) for name in (
            "fptsCrps", "fptsMedianMae", "meanBrier", "minutesMedianMae")},
        "bootstrap": {},
    }
    for name in ("fptsCrps", "fptsMedianMae", "meanBrier", "minutesMedianMae"):
        item = week_metrics.get(name) or {}
        player_item = player_metrics.get(name) or {}
        out["bootstrap"][name] = {
            "point": item.get("point"),
            "lower95": item.get("lower95"),
            "upper95": item.get("upper95"),
            "playerClusterLower95": player_item.get("lower95"),
            "playerClusterUpper95": player_item.get("upper95"),
        }
    out["bootstrapMeta"] = {
        "weekBlocks": week.get("blocks"),
        "replicates": week.get("replicates"),
        "seed": week.get("seed"),
    }
    return out


def coverage_summary(scorecard: dict, arm: str) -> dict:
    coverage = scorecard.get("coverage", {}).get(arm, {})
    return {
        "cases": coverage.get("cases"),
        "distinctOutcomes": coverage.get("distinctOutcomes"),
        "outcomeStates": coverage.get("outcomeStates"),
        "rawStatusCounts": coverage.get("rawStatusCounts"),
        "forecastCategories": coverage.get("forecastCategories"),
        "forecastCategoriesOnAuthoritative": coverage.get(
            "forecastCategoriesOnAuthoritative"),
        "provenanceKinds": coverage.get("provenanceKinds"),
        "forecastAvailableOnAuthoritative": coverage.get(
            "forecastAvailableOnAuthoritative"),
        "forecastAvailableRate": coverage.get("forecastAvailableRate"),
        "releaseEligibleOnAuthoritative": coverage.get(
            "releaseEligibleOnAuthoritative"),
        "releaseEligibleRate": coverage.get("releaseEligibleRate"),
    }


def arm_metrics(scorecard: dict, arm: str) -> dict:
    common = scorecard["arms"][arm]["common"]
    if not isinstance(common, dict):
        return {}
    metrics = common.get("metrics") or {}
    return {
        "counts": common.get("counts"),
        "metrics": {key: metrics.get(key) for key in METRIC_KEYS},
    }


def main() -> int:
    started = time.perf_counter()
    hazard_params = json.loads(
        (EVIDENCE_DIR / "hazard-params.json").read_text(encoding="utf-8"))
    audit = [json.loads(line) for line in
             (EVIDENCE_DIR / "transition-audit.jsonl").read_text(
                 encoding="utf-8").splitlines() if line.strip()]
    audit_by_key = {entry["caseKey"]: entry for entry in audit}
    store = pc.load_forecast_package(STORE_DIR)
    artifacts = store["manifest"].get("candidateArtifacts") or {}
    arms = [arm for arm in (
        cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION, cd.ARM_II2_COMPOSED)
        if arm in artifacts]
    if not arms:
        raise SystemExit("store manifest lists no candidate arms")
    arm_map: dict[str, dict[str, dict]] = defaultdict(dict)
    for record in store["records"]:
        case_key = (record.get("case") or {}).get("caseKey")
        arm_map[record["arm"]][case_key] = record
    composed_available = cd.ARM_II2_COMPOSED in arms

    env = pe.load_retrospective_envelope(
        blocks=[BLOCK], lead_offsets=[LEAD_OFFSET])
    lead_cases = [
        case for case in env.cases
        if int(round(float(case.get("leadOffsetDays", 0)))) == LEAD_OFFSET]
    role_cases = [case for case in lead_cases if bool(case.get("roleChange"))]
    stable_cases = [
        case for case in lead_cases if not bool(case.get("roleChange"))]
    stable_cases.sort(key=lambda case: (
        __import__("hashlib").sha256(
            f"{SAMPLE_SEED}|{pe.eval_key(case)}".encode()).hexdigest(),
        pe.eval_key(case)))
    selected = role_cases + stable_cases[:max(0, MAX_CASES - len(role_cases))]
    selected.sort(key=lambda case: (
        str(case.get("targetDate")), pe.eval_key(case)))
    case_keys = [pe.eval_key(case) for case in selected]
    assert set(case_keys) <= set(audit_by_key), "audit/case mismatch"
    assert set(case_keys) <= set(arm_map[arms[0]]), "store/case mismatch"
    outcomes = {pe.player_game_key(case): env.outcome_for(case)
                for case in selected}

    def group_of(case) -> dict:
        entry = audit_by_key[pe.eval_key(case)]
        origin_day = cd._origin_day(case)
        trigger_date = (entry.get("role") or {}).get("triggerDate")
        role_change = bool(case.get("roleChange"))
        return {
            "entry": entry,
            "originDay": origin_day,
            "triggerDate": trigger_date,
            "triggerBeforeOrigin": bool(
                trigger_date is not None and trigger_date < origin_day),
            "intervening": int(entry["interveningAppearances"]),
            "roleChange": role_change,
            "index": case.get("roleForecastIndex"),
            "direction": case.get("roleDirection"),
            "active": bool(entry["episodeActiveAtOrigin"]),
            "teammateAbsent": bool(entry["teammateAbsent"]),
            "teammateReturned": bool(
                entry["teammateReturnedBeforeOrigin"]),
        }

    groups: dict[str, list[dict]] = defaultdict(list)
    for case in selected:
        info = group_of(case)
        primary = info["intervening"] == 0
        groups["all_selected"].append(case)
        if not primary:
            groups["intervening_excluded"].append(case)
            continue
        groups["next_appearance_all"].append(case)
        if not info["roleChange"]:
            groups["next_appearance_stable"].append(case)
            continue
        groups["next_appearance_role_cohort"].append(case)
        if info["active"]:
            groups["next_appearance_role_active_at_origin"].append(case)
        else:
            groups["next_appearance_role_reverted_before_origin"].append(case)
        if info["index"] in (1, 2):
            groups["next_appearance_role_early_horizon"].append(case)
        if info["index"] in (3, 4, 5):
            groups["next_appearance_role_late_horizon"].append(case)
        if info["direction"] == "expansion":
            groups["next_appearance_role_expansion"].append(case)
        if info["direction"] == "contraction":
            groups["next_appearance_role_contraction"].append(case)
        if info["teammateAbsent"]:
            groups["next_appearance_role_teammate_absent"].append(case)
            if info["teammateReturned"]:
                groups["next_appearance_role_teammate_returned"].append(case)
        else:
            groups["next_appearance_role_no_teammate_evidence"].append(case)

    all_case_keys = case_keys
    retained = env.retained_predictions(["recent_workload", "hmm_current"])
    forecasts: dict[str, dict[str, dict]] = {
        arm: arm_map[arm] for arm in arms}
    forecasts["retained_recent_workload"] = retained.as_forecast_results(
        "recent_workload", all_case_keys)
    forecasts["retained_hmm_current"] = retained.as_forecast_results(
        "hmm_current", all_case_keys)
    evaluation_arms = arms + [
        "retained_recent_workload", "retained_hmm_current"]
    candidate_arms = [cd.ARM_CONSTANT, cd.ARM_DURATION]
    if composed_available:
        candidate_arms.append(cd.ARM_II2_COMPOSED)
    candidate_arms += ["retained_recent_workload", "retained_hmm_current"]
    contrast_candidates = [cd.ARM_DURATION] + (
        [cd.ARM_II2_COMPOSED] if composed_available else [])

    summary_groups: dict[str, dict] = {}
    for group_name, subset in groups.items():
        directory = PRIMARY_DIR / group_name
        main = pe.evaluate_forecasts(
            subset, forecasts, outcomes, control_arm=cd.ARM_FIXED,
            candidate_arms=candidate_arms, arms=evaluation_arms,
            include_blocks=True)
        pe.write_scorecard(main, directory=directory)
        vs_constant = pe.evaluate_forecasts(
            subset, forecasts, outcomes, control_arm=cd.ARM_CONSTANT,
            candidate_arms=contrast_candidates, arms=evaluation_arms,
            include_blocks=False)
        write_json(directory / "duration-vs-constant.json", {
            "subset": group_name,
            "caseCount": len(subset),
            "contrasts": {
                key: compact_contrast(value)
                for key, value in vs_constant["contrasts"].items()},
        })
        summary_groups[group_name] = {
            "directory": str(directory.relative_to(ROOT)),
            "caseCount": len(subset),
            "distinctOutcomes": main["metadata"]["distinctOutcomes"],
            "authoritativeCases": main["metadata"]["authoritativeCases"],
            "authoritativeOutcomes": main["metadata"][
                "authoritativeOutcomes"],
            "isoWeeks": main["metadata"]["isoWeeks"],
            "weekKeys": main["metadata"]["weekKeys"],
            "coverage": {
                arm: coverage_summary(main, arm) for arm in evaluation_arms},
            "common": {
                arm: arm_metrics(main, arm) for arm in evaluation_arms},
            "contrastsFixedControl": {
                key: compact_contrast(value)
                for key, value in main["contrasts"].items()},
            "durationVsConstant": {
                key: compact_contrast(value)
                for key, value in vs_constant["contrasts"].items()},
        }
        log(f"evaluated {group_name}: cases={len(subset)} "
            f"authoritative={main['metadata']['authoritativeCases']} "
            f"weeks={main['metadata']['isoWeeks']}")

    # ---- Duration-effect isolation ----------------------------------------
    parity = Counter()
    emission_identity = Counter()
    weight_formula = Counter()
    composed_parity = Counter()
    by_age: dict[str, dict] = {}
    origin_checks = Counter()
    for case in selected:
        key = pe.eval_key(case)
        entry = audit_by_key[key]
        info = group_of(case)
        # No-leakage audit: the origin-known trigger must be strictly before
        # the noon-UTC information date (env case label roleTriggerDate is the
        # same trigger resolved from origin-known rows; mismatch count is 0).
        case_trigger = case.get("roleTriggerDate")
        trigger_before = bool(
            case_trigger is not None
            and str(case_trigger)[:10] < info["originDay"])
        origin_checks["cases"] += 1
        origin_checks["roleCases"] += int(info["roleChange"])
        origin_checks["roleTriggerBeforeOrigin"] += int(
            info["roleChange"] and trigger_before)
        origin_checks["roleTriggerNotBeforeOrigin"] += int(
            info["roleChange"] and not trigger_before)
        origin_checks["resolvedAgeMatchesLabel"] += int(
            info["roleChange"]
            and entry["resolvedAge"] == case.get("roleForecastIndex"))
        origin_checks["resolvedDirectionMatchesLabel"] += int(
            info["roleChange"]
            and entry["roleDirection"] == case.get("roleDirection"))
        fpts = {arm: np.asarray(
            arm_map[arm][key]["result"]["fpts"], dtype=np.float64)
            for arm in arms if arm in arm_map and
            arm_map[arm][key].get("result")}
        if not info["roleChange"]:
            identical = (
                np.allclose(fpts[cd.ARM_CONSTANT], fpts[cd.ARM_FIXED],
                            atol=1e-9)
                and np.allclose(fpts[cd.ARM_DURATION], fpts[cd.ARM_FIXED],
                                atol=1e-9))
            parity["stableCasesChecked"] += 1
            parity["stableCasesIdenticalAcrossArms"] += int(identical)
        else:
            identical = np.allclose(
                fpts[cd.ARM_CONSTANT], fpts[cd.ARM_DURATION], atol=1e-9)
            parity["roleCasesChecked"] += 1
            parity["roleCasesIdenticalConstantVsDuration"] += int(identical)
            parity["roleCasesDifferConstantVsDuration"] += int(not identical)
            parity["roleCasesActiveAtOrigin"] += int(info["active"])
            parity["roleCasesRevertedBeforeOrigin"] += int(not info["active"])
        arms_meta = entry["arms"]
        # Fixed-adapter arms (fixed/constant/duration) share identical all/pre
        # profiles; the composed arm has its own robust emission profile.
        fixed_adapter_arms = [
            arm for arm in (cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION)
            if arm in arms_meta]
        pre_values = {
            arms_meta[arm]["preMHat"] for arm in fixed_adapter_arms
            if arms_meta[arm]["preMHat"] is not None}
        all_values = {
            arms_meta[arm]["allMHat"] for arm in fixed_adapter_arms
            if arms_meta[arm]["allMHat"] is not None}
        emission_identity["cases"] += 1
        emission_identity["samePreProfileAcrossFixedAdapterArms"] += int(
            len(pre_values) <= 1)
        emission_identity["sameAllProfileAcrossFixedAdapterArms"] += int(
            len(all_values) <= 1)
        if cd.ARM_II2_COMPOSED in arms_meta:
            composed_parity["cases"] += 1
            composed_parity["sameHazardAsDuration"] += int(
                arms_meta[cd.ARM_II2_COMPOSED]["hazard"]
                == arms_meta[cd.ARM_DURATION]["hazard"])
            composed_parity["sameWeightAsDuration"] += int(
                arms_meta[cd.ARM_II2_COMPOSED]["weight"]
                == arms_meta[cd.ARM_DURATION]["weight"])
            composed_parity["sameAllMHatAsFixed"] += int(
                arms_meta[cd.ARM_II2_COMPOSED]["allMHat"]
                == arms_meta[cd.ARM_FIXED]["allMHat"])
        for arm in (cd.ARM_CONSTANT, cd.ARM_DURATION):
            if arms_meta[arm]["weight"] is not None and \
                    arms_meta[arm]["hazard"] is not None:
                weight_formula["rows"] += 1
                weight_formula["weightEqualsOneMinusHazard"] += int(
                    abs(arms_meta[arm]["weight"]
                        - (1.0 - arms_meta[arm]["hazard"])) < 1e-5)
    for age in (1, 2, 3, 4, 5):
        entries = [
            audit_by_key[key] for key in case_keys
            if audit_by_key[key]["roleChange"]
            and audit_by_key[key]["resolvedAge"] == age
            and audit_by_key[key]["interveningAppearances"] == 0]
        if not entries:
            continue
        def mean_value(getter):
            values = [getter(entry) for entry in entries]
            values = [value for value in values if value is not None]
            return round(float(np.mean(values)), 6) if values else None
        active_entries = [
            entry for entry in entries if entry["episodeActiveAtOrigin"]]
        def mean_active(getter):
            values = [getter(entry) for entry in active_entries]
            values = [value for value in values if value is not None]
            return round(float(np.mean(values)), 6) if values else None
        by_age[str(age)] = {
            "cases": len(entries),
            "activeAtOrigin": len(active_entries),
            "activeOnly": {
                "constantMeanHazard": mean_active(
                    lambda e: e["arms"][cd.ARM_CONSTANT]["hazard"]),
                "durationMeanHazard": mean_active(
                    lambda e: e["arms"][cd.ARM_DURATION]["hazard"]),
                "constantMeanWeight": mean_active(
                    lambda e: e["arms"][cd.ARM_CONSTANT]["weight"]),
                "durationMeanWeight": mean_active(
                    lambda e: e["arms"][cd.ARM_DURATION]["weight"]),
                "constantMeanIssuedMinutes": mean_active(
                    lambda e: e["arms"][cd.ARM_CONSTANT]["minutesMean"]),
                "durationMeanIssuedMinutes": mean_active(
                    lambda e: e["arms"][cd.ARM_DURATION]["minutesMean"]),
            },
            "allCaseMeanHazard": {
                "constant": mean_value(
                lambda e: e["arms"][cd.ARM_CONSTANT]["hazard"]),
                "duration": mean_value(
                lambda e: e["arms"][cd.ARM_DURATION]["hazard"]),
            },
            "allCaseMeanWeight": {
                "constant": mean_value(
                lambda e: e["arms"][cd.ARM_CONSTANT]["weight"]),
                "duration": mean_value(
                lambda e: e["arms"][cd.ARM_DURATION]["weight"]),
            },
            "allCaseMeanIssuedMinutes": {
                "fixed": mean_value(
                lambda e: e["arms"][cd.ARM_FIXED]["minutesMean"]),
                "constant": mean_value(
                lambda e: e["arms"][cd.ARM_CONSTANT]["minutesMean"]),
                "duration": mean_value(
                lambda e: e["arms"][cd.ARM_DURATION]["minutesMean"]),
                "composed": mean_value(
                lambda e: e["arms"].get(cd.ARM_II2_COMPOSED, {}).get(
                    "minutesMean")),
            },
        }
    isolation = {
        "design": (
            "constant_hazard and duration_hazard share identical pre/all "
            "emission profiles (same fixed recent-workload adapter, same "
            "prior pool and tuning), the same moment-matched mixture rule, "
            "the same simulator and the same case seed/320 draws; only the "
            "active-role probability differs (1 - h_const vs 1 - h_dur(age, "
            "direction, verified teammate absence/return))."),
        "parity": dict(sorted(parity.items())),
        "composedParity": dict(sorted(composed_parity.items())),
        "emissionIdentity": dict(sorted(emission_identity.items())),
        "weightFormula": dict(sorted(weight_formula.items())),
        "originChecks": dict(sorted(origin_checks.items())),
        "byRoleAge": by_age,
        "hazardCurves": {
            "constant": hazard_params["constant"]["hazardCurve"],
            "duration": hazard_params["duration"]["hazardCurve"],
        },
    }
    write_json(EVIDENCE_DIR / "duration-effect-isolation.json", isolation)
    write_json(EVIDENCE_DIR / "evaluation-summary.json", {
        "schemaVersion": "part-2-task-3-evaluation-summary-1",
        "generatedAtUtc": pc.utc_now(),
        "primarySlice": (
            "R1 target is the player's next verified appearance "
            "(interveningAppearances == 0); the one-appearance-ahead hazard "
            "is horizon-matched only on this slice"),
        "selection": {
            "selectedCases": len(selected),
            "primaryNextAppearanceCases": len(groups["next_appearance_all"]),
            "excludedInterveningAppearanceCases": len(
                groups["intervening_excluded"]),
            "roleCohortPrimary": len(groups["next_appearance_role_cohort"]),
            "stablePrimary": len(groups["next_appearance_stable"]),
        },
        "arms": evaluation_arms,
        "composedArmAvailable": composed_available,
        "groups": summary_groups,
        "durationEffectIsolation": isolation,
        "elapsedSeconds": round(time.perf_counter() - started, 1),
    })
    log(f"done elapsed={time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
