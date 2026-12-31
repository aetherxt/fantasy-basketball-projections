"""Part II.7 bounded retrospective diagnostic: adaptive ensemble.

Chronology (all Task 2 blocks were already inspected; everything here is
development/diagnostic, never confirmation or release evidence):

* fit block          : Task 2 ``confirmation`` (targets 2026-01-16..2026-04-15),
                       supported-pairs fit cutoff 2026-04-17T00:00:00Z
* dev tuning         : prior fit on confirmation weeks W03-W08; adaptive
                       hyperparameters tuned on later confirmation weeks
                       W09-W15 only
* evaluation evidence: Task 2 ``final_validation`` (targets 2026-10-21..
                       2026-12-15), bounded deterministic weekly-stratified
                       slice of 833 outcomes x 3 leads = 2,499 cases
* updates            : weekly Monday 12:00Z cutoffs; only label revisions with
                       knownFrom <= cutoff enter the recency-weighted component
                       CRPS pool; diagnostic label availability is
                       targetDate + 2 days at 00:00Z

Run from the project root:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-7/run_diagnostic.py
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_ensemble as ce  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402

OUT = Path(__file__).resolve().parent
PLAN = ce.DIAGNOSTIC_PLAN
COMPONENTS = ce.TASK2_COMPONENTS
SLICE_SEED = "part2-task7-adaptive-ensemble-slice-v1"
WEEK_SLICE_OUTCOMES = {
    "2026-W43": 93, "2026-W44": 93, "2026-W45": 93, "2026-W46": 93,
    "2026-W47": 93, "2026-W48": 92, "2026-W49": 92, "2026-W50": 92,
    "2026-W51": 92,
}
PRIMARY_ARMS = ["best_fixed_component", "simple_average_mixture",
                "frozen_mixture", "adaptive_mixture"]


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _round_weights(weights: Mapping) -> dict:
    return {key: round(float(value), 12) for key, value in weights.items()}


# ---------------------------------------------------------------------------
# Panel extraction from the retained paired Task 2 predictions
# ---------------------------------------------------------------------------


def extract_component_panel(env, cases, components):
    """Load only the needed component arrays and keep only the selected rows."""
    ret = env.retained_predictions(list(components), verify=False)
    ret._load()  # index only; arrays are loaded one component at a time
    rows = np.asarray([ret._index[case["legacyCaseId"]] for case in cases],
                      dtype=np.int64)
    forecasts = {component: {} for component in components}
    for component in components:
        payload = ret._load_arm(component)
        fpts = np.asarray(payload["fpts"][rows], dtype=np.float32).copy()
        minutes = np.asarray(payload["minutes"][rows], dtype=np.float32).copy()
        present = np.asarray(payload["present"][rows], dtype=bool)
        ret._arm_cache.pop(component, None)
        for index, case in enumerate(cases):
            if not present[index]:
                continue
            forecasts[component][case["caseKey"]] = {
                "fpts": fpts[index].astype(np.float64),
                "minutes": minutes[index].astype(np.float64),
                "scoringVersion": pc.SCORING_REVISION,
            }
        del fpts, minutes, present, payload
    return forecasts


def labels_from_cases(cases):
    """Diagnostic label events: one revision per verified played outcome."""
    seen = {}
    for case in cases:
        outcome = case.get("outcome") or {}
        if outcome.get("outcomeState") != "verified_played":
            continue
        pg = case["playerGameKey"]
        if pg in seen:
            continue
        seen[pg] = {
            "playerGameKey": pg,
            "revision": 1,
            "revisionId": f"{pg}:task2-rev1",
            "targetDate": case["targetDate"],
            "knownFrom": ce.label_known_from(
                case["targetDate"], lag_days=PLAN["labelAvailabilityLagDays"]),
            "outcomeState": "verified_played",
            "actualFpts": float(outcome["actualFpts"]),
            "actualMinutes": float(outcome["actualMinutes"]),
        }
    return [seen[key] for key in sorted(seen)]


def outcomes_from_cases(cases):
    outcomes = {}
    for case in cases:
        outcome = case.get("outcome") or {}
        pg = case["playerGameKey"]
        if pg in outcomes:
            continue
        outcomes[pg] = {
            "outcomeState": outcome.get("outcomeState"),
            "actualFpts": outcome.get("actualFpts"),
            "actualMinutes": outcome.get("actualMinutes"),
        }
    return outcomes


def presence_from_cases(cases, components=COMPONENTS):
    return ce.component_presence_from_cases(cases, components)


def subset_forecasts(forecasts, cases):
    keys = {case["caseKey"] for case in cases}
    return {component: {key: payload
                        for key, payload in mapping.items()
                        if key in keys}
            for component, mapping in forecasts.items()}


# ---------------------------------------------------------------------------
# Stage A: frozen fit + development tuning on the confirmation block
# ---------------------------------------------------------------------------


def build_fit_and_tuning(started):
    env = pe.load_retrospective_envelope(
        blocks=[PLAN["fitBlock"]], lead_offsets=[1, 3, 7],
        include_features=False, verify_sources=True)
    print(f"[fit] loaded confirmation block: {len(env.cases)} cases "
          f"({time.time() - started:.1f}s)", flush=True)
    presence = presence_from_cases(env.cases)
    common_played = []
    for case in env.cases:
        if (case.get("outcome") or {}).get("outcomeState") != "verified_played":
            continue
        key = case["caseKey"]
        if all(presence[component][key] for component in COMPONENTS):
            common_played.append(case)
    print(f"[fit] common authoritative-played cohort: {len(common_played)} "
          f"cases / {len({c['playerGameKey'] for c in common_played})} "
          "outcomes", flush=True)
    common_played.sort(key=lambda c: (c["targetDate"], c["caseKey"]))
    forecasts = extract_component_panel(env, common_played, COMPONENTS)
    labels = labels_from_cases(common_played)
    print(f"[fit] extracted {len(common_played)} x {len(COMPONENTS)} component "
          f"panels ({time.time() - started:.1f}s)", flush=True)
    fit = ce.fit_fixed_ensemble(
        common_played, forecasts, labels, components=COMPONENTS,
        fit_cutoff_utc=PLAN["fitCutoffUtc"], fit_block=PLAN["fitBlock"],
        draw_count=pc.DRAW_COUNT)
    print(f"[fit] frozen weights {_round_weights(fit['weights'])} "
          f"best={fit['bestComponent']} expectedCrps={fit['expectedCrps']:.6f} "
          f"({time.time() - started:.1f}s)", flush=True)
    # Development split inside the fit block: earlier weeks fit the prior,
    # later weeks select adaptive hyperparameters.
    dev_fit_cases = [case for case in common_played
                     if ce.iso_week(case["targetDate"]) in PLAN["devFitWeeks"]]
    dev_adapt_cases = [case for case in common_played
                       if ce.iso_week(case["targetDate"])
                       in PLAN["devAdaptWeeks"]]
    dev_fit = ce.fit_fixed_ensemble(
        dev_fit_cases, subset_forecasts(forecasts, dev_fit_cases), labels,
        components=COMPONENTS,
        fit_cutoff_utc=PLAN["fitCutoffUtc"], fit_block="confirmation-dev-fit",
        draw_count=pc.DRAW_COUNT)
    print(f"[dev] dev-fit prior {_round_weights(dev_fit['weights'])} "
          f"({len(dev_fit_cases)} cases); tuning on "
          f"{len(dev_adapt_cases)} dev-adapt cases", flush=True)
    tuning = ce.tune_adaptive_hyperparameters(
        dev_adapt_cases, forecasts, labels,
        fixed_weights=dev_fit["weights"], components=COMPONENTS,
        draw_count=pc.DRAW_COUNT)
    print(f"[dev] selected hyperparameters {tuning['selected']} "
          f"devCrpsFrozen={tuning['devCrpsFrozen']:.6f} "
          f"devCrpsSelected={tuning['devCrpsSelected']:.6f} "
          f"eligible={tuning['eligibleCandidateCount']}/{tuning['gridSize']} "
          f"({time.time() - started:.1f}s)", flush=True)
    del env, forecasts, labels, common_played
    gc.collect()
    return fit, dev_fit, tuning


# ---------------------------------------------------------------------------
# Stage B: bounded final_validation slice evaluation
# ---------------------------------------------------------------------------


def select_slice(env):
    presence = presence_from_cases(env.cases)
    by_outcome = defaultdict(list)
    for case in env.cases:
        by_outcome[case["playerGameKey"]].append(case)
    eligible = []
    for pg, cases in by_outcome.items():
        if len(cases) != 3:
            continue
        if not all(all(presence[component][case["caseKey"]]
                       for component in COMPONENTS) for case in cases):
            continue
        if not all((case.get("outcome") or {}).get("outcomeState")
                   == "verified_played" for case in cases):
            continue
        if ce.iso_week(cases[0]["targetDate"]) not in WEEK_SLICE_OUTCOMES:
            continue
        eligible.append(pg)
    by_week = defaultdict(list)
    for pg in eligible:
        week = ce.iso_week(by_outcome[pg][0]["targetDate"])
        by_week[week].append(pg)
    selected_outcomes = []
    selection = {}
    for week in sorted(WEEK_SLICE_OUTCOMES):
        candidates = sorted(
            by_week[week],
            key=lambda pg: (hashlib.sha256(
                f"{SLICE_SEED}|{pg}".encode()).hexdigest(), pg))
        need = WEEK_SLICE_OUTCOMES[week]
        if len(candidates) < need:
            raise SystemExit(
                f"week {week}: only {len(candidates)} eligible outcomes, "
                f"need {need}")
        chosen = candidates[:need]
        selected_outcomes.extend(chosen)
        selection[week] = {
            "eligibleOutcomes": len(candidates),
            "selectedOutcomes": need,
            "selectedCases": need * 3,
        }
    selected_set = set(selected_outcomes)
    cases = []
    for case in env.cases:
        if case["playerGameKey"] in selected_set:
            cases.append(case)
    cases.sort(key=lambda c: (c["targetDate"], c["caseKey"]))
    if len(cases) != PLAN["sliceCases"]:
        raise SystemExit(f"slice selected {len(cases)} cases, expected "
                         f"{PLAN['sliceCases']}")
    return cases, selected_outcomes, selection


def run_evaluation(fit, dev_fit, tuning, started):
    env = pe.load_retrospective_envelope(
        blocks=[PLAN["evaluationBlock"]], lead_offsets=[1, 3, 7],
        include_features=False, verify_sources=True)
    print(f"[eval] loaded final_validation block: {len(env.cases)} cases "
          f"({time.time() - started:.1f}s)", flush=True)
    slice_cases, slice_outcomes, selection = select_slice(env)
    print(f"[eval] bounded slice: {len(slice_cases)} cases / "
          f"{len(slice_outcomes)} outcomes / "
          f"{len({ce.iso_week(c['targetDate']) for c in slice_cases})} weeks",
          flush=True)
    forecasts = extract_component_panel(env, slice_cases, COMPONENTS)
    labels = labels_from_cases(slice_cases)
    outcomes = outcomes_from_cases(slice_cases)
    hyperparameters = dict(tuning["selected"])
    adaptive = ce.AdaptiveEnsemble(
        components=COMPONENTS, fixed_weights=fit["weights"],
        hyperparameters=hyperparameters, pool_cases=slice_cases,
        labels=labels, component_forecasts=forecasts,
        draw_count=pc.DRAW_COUNT)
    weeks = list(PLAN["evaluationWeeks"])
    schedule = {}
    for week in weeks:
        record = adaptive.weights_for_week(week)
        schedule[week] = record
        # Only labels known at or before the cutoff can enter the feed; the
        # update history records the resulting feed count per cutoff.
        cutoff_dt = pc.parse_utc(record["updateCutoffUtc"])
        for case in slice_cases:
            if ce.iso_week(case["targetDate"]) != week:
                continue
            event = adaptive.known_labels_at(record["updateCutoffUtc"]).get(
                case["playerGameKey"])
            if event is not None:
                assert pc.parse_utc(event["knownFrom"]) <= cutoff_dt
    # Verify the first evaluation origin is strictly after the fit cutoff.
    first_origin = min(ce.case_origin_utc(case) for case in slice_cases)
    last_origin = max(ce.case_origin_utc(case) for case in slice_cases)
    assert pc.parse_utc(first_origin) > pc.parse_utc(fit["fitCutoffUtc"])

    best_weights = {component: (1.0 if component == fit["bestComponent"]
                                else 0.0) for component in COMPONENTS}
    equal_weights = {component: 1.0 / len(COMPONENTS)
                     for component in COMPONENTS}
    frozen_results = ce.forecast_panel(
        slice_cases, forecasts, fit["weights"], arm="frozen_mixture",
        components=COMPONENTS, draw_count=pc.DRAW_COUNT,
        fallback_component=fit["bestComponent"],
        fit_cutoff_utc=fit["fitCutoffUtc"])
    equal_results = ce.forecast_panel(
        slice_cases, forecasts, equal_weights, arm="simple_average_mixture",
        components=COMPONENTS, draw_count=pc.DRAW_COUNT,
        fallback_component=fit["bestComponent"],
        fit_cutoff_utc=fit["fitCutoffUtc"])
    best_results = ce.forecast_panel(
        slice_cases, forecasts, best_weights, arm="best_fixed_component",
        components=COMPONENTS, draw_count=pc.DRAW_COUNT,
        fallback_component=fit["bestComponent"],
        fit_cutoff_utc=fit["fitCutoffUtc"])
    adaptive_results, adaptive_schedule = ce.forecast_adaptive_panel(
        adaptive, slice_cases, forecasts, arm="adaptive_mixture",
        fallback_component=fit["bestComponent"],
        fit_cutoff_utc=fit["fitCutoffUtc"])
    results_by_arm = {
        "best_fixed_component": best_results,
        "simple_average_mixture": equal_results,
        "frozen_mixture": frozen_results,
        "adaptive_mixture": adaptive_results,
    }
    mappings = {
        arm: ce.results_to_evaluation_mappings(results)
        for arm, results in results_by_arm.items()}
    for component in COMPONENTS:
        mappings[component] = ce.component_arm_panel(
            slice_cases, forecasts, component, draw_count=pc.DRAW_COUNT)
    print(f"[eval] forecasts built ({time.time() - started:.1f}s)", flush=True)

    primary_scorecard = pe.evaluate_forecasts(
        slice_cases, mappings, outcomes,
        control_arm="best_fixed_component",
        candidate_arms=["simple_average_mixture", "frozen_mixture",
                        "adaptive_mixture"] + list(COMPONENTS))
    secondary_scorecard = pe.evaluate_forecasts(
        slice_cases, mappings, outcomes,
        control_arm="frozen_mixture",
        candidate_arms=["adaptive_mixture", "simple_average_mixture"])
    contrasts = dict(primary_scorecard["contrasts"])
    for name, payload in secondary_scorecard["contrasts"].items():
        contrasts.setdefault(name, payload)
    scorecard = dict(primary_scorecard)
    scorecard["contrasts"] = contrasts
    scorecard["secondaryContrasts"] = secondary_scorecard["contrasts"]
    pe.write_scorecard(scorecard, directory=OUT / "evaluation")
    print(f"[eval] scorecard written ({time.time() - started:.1f}s)",
          flush=True)

    # Contract-shaped forecast store for the four primary arms.
    source_hashes = {
        "task2:predictions-merged": _sha256_file(
            ROOT / "data/eval/20261230/online-role-updates/predictions/"
                   "predictions-merged.npz"),
        "task2:case-labels": _sha256_file(
            ROOT / "implementation/evaluation-run-20261230/online-role-updates/"
                   "scorecard/case-labels.jsonl.gz"),
    }
    component_artifacts = {
        component: {
            "version": ce.COMPONENT_VERSION,
            "sha256": pc.sha256_canonical({
                "source": "task2-retained-paired-arm",
                "arm": component,
                "sourceSha256": source_hashes["task2:predictions-merged"],
                "drawCount": pc.DRAW_COUNT,
                "representation": "aligned-draws-1",
            }),
        } for component in COMPONENTS}
    store_manifest = ce.retrospective_manifest_for_arms(
        PRIMARY_ARMS, fit=fit, artifact_versions={
            arm: ce.ENSEMBLE_VERSION for arm in PRIMARY_ARMS},
        source_hashes=source_hashes)
    records = []
    for arm in PRIMARY_ARMS:
        for case in slice_cases:
            records.append(ce.build_forecast_record(
                store_manifest, case, results_by_arm[arm][case["caseKey"]],
                arm=arm, fit_cutoff_utc=fit["fitCutoffUtc"]))
    store_dir = OUT / "forecast-store"
    append = pc.append_forecast_records(store_dir, records,
                                        manifest=store_manifest)
    store_summary = pc.validate_store(store_dir)
    print(f"[eval] forecast store: appended={append['appended']} "
          f"replayed={append['replayed']} records={store_summary['recordCount']} "
          f"bytes={sum(p.stat().st_size for p in store_dir.iterdir())} "
          f"({time.time() - started:.1f}s)", flush=True)
    store_scorecard = pe.evaluate_store(
        store_dir, slice_cases, outcomes,
        control_arm="best_fixed_component",
        candidate_arms=["simple_average_mixture", "frozen_mixture",
                        "adaptive_mixture"])
    pe.write_scorecard(store_scorecard,
                       directory=OUT / "evaluation" / "store-scorecard")
    # Store and in-memory evaluation must agree on the same cohort.  The
    # contract record rounds fpts/minutes to 6 decimals; CRPS/MAE/Brier agree
    # to <= 1e-5 and an interval-boundary case can flip a coverage indicator
    # (observed max <= 4.1e-4, one 50% minutes-coverage case of 2,499).
    # Contract records round fpts/minutes to 6 decimals; a draw within 5e-7
    # of a strict Brier threshold or of an interval boundary (quantile) can
    # flip, so store and in-memory metrics agree only to a small rounding
    # tolerance.  The in-memory full-precision scorecard is the reported
    # primary table; the store scorecard is the contract-shaped replay.
    agreement = {}
    agreement_counts = {}
    accuracy_metrics = ("fptsCrps", "fptsMedianMae", "meanBrier",
                        "minutesMedianMae")
    interval_metrics = ("fptsCoverage50", "fptsCoverage80",
                        "minutesCoverage50", "minutesCoverage80")
    width_metrics = ("fptsWidth50", "fptsWidth80",
                     "minutesWidth50", "minutesWidth80")
    for arm in PRIMARY_ARMS:
        agreement[arm] = {}
        agreement_counts[arm] = {}
        for metric in (accuracy_metrics + interval_metrics + width_metrics):
            left = float(store_scorecard["arms"][arm]["common"]["metrics"][
                metric])
            right = float(scorecard["arms"][arm]["common"]["metrics"][metric])
            difference = abs(left - right)
            agreement[arm][metric] = difference
            if metric in accuracy_metrics:
                assert difference < 1e-4, (arm, metric, left, right)
            elif metric in interval_metrics:
                assert difference < 0.003, (arm, metric, left, right)
                agreement_counts[arm][metric] = {
                    "storeMinusMemoryCases": round(
                        (left - right) * len(slice_cases)),
                    "cases": len(slice_cases),
                }
            else:
                assert difference < 1e-5, (arm, metric, left, right)
    # Same-cohort check: every primary arm must have the same common counts.
    common_counts = {
        arm: scorecard["arms"][arm]["common"]["counts"]["cases"]
        for arm in PRIMARY_ARMS}
    assert len(set(common_counts.values())) == 1, common_counts
    assert common_counts["frozen_mixture"] == len(slice_cases), common_counts

    # Coverage over the full eligible final_validation block and the slice.
    full_presence = presence_from_cases(env.cases)
    full_coverage = ce.full_cohort_coverage(
        env.cases, components=COMPONENTS,
        arm_weights={
            "best_fixed_component": best_weights,
            "simple_average_mixture": equal_weights,
            "frozen_mixture": fit["weights"],
        },
        fallback_component=fit["bestComponent"],
        adaptive_weights_by_week=adaptive_schedule,
        presence=full_presence)
    slice_presence = presence_from_cases(slice_cases)
    slice_coverage = ce.full_cohort_coverage(
        slice_cases, components=COMPONENTS,
        arm_weights={
            "best_fixed_component": best_weights,
            "simple_average_mixture": equal_weights,
            "frozen_mixture": fit["weights"],
        },
        fallback_component=fit["bestComponent"],
        adaptive_weights_by_week=adaptive_schedule,
        presence=slice_presence)
    coverage = {
        "fullEligibleCohort": {
            "description": (
                "all 30,831 Task 2 final_validation cases (authoritative "
                "played 14,667; verified DNP 5,730; provisional/unverified "
                "10,434); availability/fallback from component presence only"),
            **full_coverage,
        },
        "diagnosticSlice": {
            "description": (
                "bounded 2,499-case common authoritative-played slice; "
                "all components present by construction"),
            **slice_coverage,
        },
    }
    _write_json(OUT / "coverage.json", coverage)
    print(f"[eval] full-block coverage: "
          f"{ {arm: full_coverage['arms'][arm]['forecastAvailable'] for arm in full_coverage['arms']} } "
          f"fallback={ {arm: full_coverage['arms'][arm]['fallback'] for arm in full_coverage['arms']} }",
          flush=True)

    # Ensemble manifest binding the fit cutoff and fit evidence.
    ensemble_manifest = ce.build_ensemble_manifest(
        fit=fit, tuning=tuning, component_artifacts=component_artifacts,
        source_hashes=source_hashes,
        evaluation={
            "firstOriginUtc": first_origin,
            "lastOriginUtc": last_origin,
            "slice": {
                "outcomes": len(slice_outcomes),
                "cases": len(slice_cases),
                "isoWeeks": len(weeks),
                "outcomeSelection": "weekly-stratified sha256 hash sample "
                                    f"seed={SLICE_SEED}",
                "perWeek": selection,
                "targetStart": min(c["targetDate"] for c in slice_cases),
                "targetEnd": max(c["targetDate"] for c in slice_cases),
            },
        },
        hyperparameters=hyperparameters, draw_count=pc.DRAW_COUNT)
    binding = ce.check_fit_cutoff_binding(ensemble_manifest, slice_cases)
    full_binding = ce.check_fit_cutoff_binding(ensemble_manifest, env.cases)
    _write_json(OUT / "ensemble-manifest.json", ensemble_manifest)

    weight_schedule = {
        "frozen_mixture": _round_weights(fit["weights"]),
        "simple_average_mixture": _round_weights(equal_weights),
        "best_fixed_component": {
            "component": fit["bestComponent"],
            "weights": _round_weights(best_weights),
        },
        "adaptive_mixture": {
            "updatePolicy": ce.UPDATE_POLICY,
            "hyperparameters": hyperparameters,
            "weeks": {
                week: {
                    "updateCutoffUtc": record["updateCutoffUtc"],
                    "updated": record["updated"],
                    "reason": record["reason"],
                    "feedCaseCount": record["feedCaseCount"],
                    "feedOutcomeCount": record["feedOutcomeCount"],
                    "feedWeight": round(record["feedWeight"], 9),
                    "componentRecentCrps": (
                        None if record["componentRecentCrps"] is None else
                        _round_weights(record["componentRecentCrps"])),
                    "weights": _round_weights(record["weights"]),
                } for week, record in schedule.items()},
        },
    }
    _write_json(OUT / "weights.json", weight_schedule)

    fit_evidence = {
        "preserved": True,
        "fitCutoffUtc": fit["fitCutoffUtc"],
        "fitBlock": fit["fitBlock"],
        "fit": fit,
        "devFitPrior": {
            "block": dev_fit["fitBlock"],
            "fitCutoffUtc": dev_fit["fitCutoffUtc"],
            "fitCohort": dev_fit["fitCohort"],
            "weights": dev_fit["weights"],
            "componentCrps": dev_fit["componentCrps"],
            "expectedCrps": dev_fit["expectedCrps"],
            "bestComponent": dev_fit["bestComponent"],
        },
        "tuning": tuning,
        "fitEvidenceSha256": ce.fit_evidence_sha256(fit),
        "tuningEvidenceSha256": ensemble_manifest["adaptive"]["tuning"][
            "evidenceSha256"],
        "manifestSha256": pc.sha256_canonical(ensemble_manifest),
    }
    _write_json(OUT / "fit-evidence.json", fit_evidence)

    store_hashes = {
        "manifestSha256": store_summary["manifestSha256"],
        "recordsSha256": store_summary["recordsSha256"],
        "recordCount": store_summary["recordCount"],
        "armCounts": store_summary["armCounts"],
        "statusCounts": store_summary["statusCounts"],
    }
    run = {
        "generatedAtUtc": pc.utc_now(),
        "task": "Part II.7 adaptive ensemble",
        "evidenceKind": "bounded retrospective diagnostic",
        "evidenceLabels": {
            "fitBlock": PLAN["fitBlock"],
            "tuningBlock": "confirmation weeks W09-W15",
            "evaluationBlock": PLAN["evaluationBlock"],
            "evidenceRole": "diagnostic",
            "activationAllowed": False,
            "retrospectiveDiagnostic": True,
            "note": "All Task 2 blocks were already inspected; no release "
                    "decision may follow from this diagnostic.",
        },
        "elapsedSeconds": round(time.time() - started, 3),
        "slice": {
            "cases": len(slice_cases),
            "outcomes": len(slice_outcomes),
            "isoWeeks": len(weeks),
            "selection": selection,
            "firstOriginUtc": first_origin,
            "lastOriginUtc": last_origin,
        },
        "fitCohort": fit["fitCohort"],
        "devTuning": {
            "devWeeks": tuning["devWeeks"],
            "devCaseCount": tuning["devCaseCount"],
            "gridSize": tuning["gridSize"],
            "selected": tuning["selected"],
            "devCrpsFrozen": tuning["devCrpsFrozen"],
            "devCrpsSelected": tuning["devCrpsSelected"],
        },
        "binding": binding,
        "fullBlockBinding": full_binding,
        "store": store_hashes,
        "storeAgreementMaxAbsDiff": agreement,
        "storeAgreementCoverageCaseDifferences": agreement_counts,
        "storeAgreementNotes": (
            "store records round fpts/minutes to 6 decimals; accuracy/width "
            "metrics agree to <1e-4 and interval-coverage indicators can "
            "differ by 1-5 cases of 2,499 when a quantile boundary draw lies "
            "within the 6-decimal rounding of the actual. The in-memory "
            "full-precision scorecard (evaluation/scorecard.json) is the "
            "reported primary table; evaluation/store-scorecard/ is the "
            "contract-store replay."),
        "commonCounts": common_counts,
        "coverageSummary": {
            "fullBlock": {
                arm: full_coverage["arms"][arm]
                for arm in full_coverage["arms"]},
            "fullBlockOutcomeStates": full_coverage["outcomeStates"],
            "fullBlockComponentPresence": full_coverage["componentPresence"],
        },
        "primaryContrasts": {
            name: {
                "counts": payload["counts"],
                "point": payload["point"],
                "bootstrap": payload["bootstrap"],
                "relativeFptsCrpsPct": payload.get("relativeFptsCrpsPct"),
            } for name, payload in scorecard["contrasts"].items()},
    }
    _write_json(OUT / "run.json", run)
    # Artifact hashes for every durable file in the evidence directory.
    hashes = {}
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or path.name == "artifact-hashes.json" \
                or path.name.startswith("_"):
            continue
        if path.suffix in (".pyc",):
            continue
        rel = str(path.relative_to(OUT))
        if rel.startswith("forecast-store/") and path.name == "forecast-records.jsonl":
            continue  # covered by store.recordsSha256 (large file)
        hashes[rel] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    hashes["forecast-store/forecast-records.jsonl"] = {
        "bytes": (store_dir / "forecast-records.jsonl").stat().st_size,
        "sha256": store_summary["recordsSha256"],
    }
    _write_json(OUT / "artifact-hashes.json", hashes)
    return {
        "scorecard": scorecard,
        "store_scorecard": store_scorecard,
        "run": run,
        "fit": fit,
        "tuning": tuning,
        "schedule": schedule,
        "coverage": coverage,
    }


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "_fit-stage-cache.json"
    if cache_path.exists() and os.environ.get("REUSE_FIT") == "1":
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        fit = cached["fit"]
        dev_fit = cached["devFit"]
        tuning = cached["tuning"]
        print(f"[fit] reused cached fit/tuning stage from {cache_path}",
              flush=True)
    else:
        fit, dev_fit, tuning = build_fit_and_tuning(started)
        _write_json(cache_path, {"fit": fit, "devFit": dev_fit,
                                 "tuning": tuning})
    result = run_evaluation(fit, dev_fit, tuning, started)
    scorecard = result["scorecard"]
    print("\n=== primary contrast summary (weighted common cohort) ===")
    for name in ("frozen_mixture - best_fixed_component",
                 "simple_average_mixture - best_fixed_component",
                 "adaptive_mixture - best_fixed_component",
                 "adaptive_mixture - frozen_mixture",
                 "frozen_mixture - simple_average_mixture",
                 "adaptive_mixture - simple_average_mixture"):
        payload = scorecard["contrasts"].get(name)
        if payload is None:
            continue
        point = payload["point"].get("fptsCrps")
        boot = payload["bootstrap"]["weekBlock"]["metrics"]["fptsCrps"]
        print(f"{name}: dCRPS={point:+.5f} "
              f"CI=[{boot['lower95']:+.5f}, {boot['upper95']:+.5f}] "
              f"cases={payload['counts']['cases']}")
    print("\n=== arm metrics ===")
    for arm in PRIMARY_ARMS + list(COMPONENTS):
        metrics = scorecard["arms"][arm]["common"]["metrics"]
        print(f"{arm:24s} CRPS={metrics['fptsCrps']:.5f} "
              f"medMAE={metrics['fptsMedianMae']:.4f} "
              f"cov50={metrics['fptsCoverage50']:.4f} "
              f"cov80={metrics['fptsCoverage80']:.4f} "
              f"brier={metrics['meanBrier']:.5f} "
              f"minMAE={metrics['minutesMedianMae']:.4f} "
              f"minCov50={metrics['minutesCoverage50']:.4f} "
              f"minCov80={metrics['minutesCoverage80']:.4f}")
    print("\n=== adaptive weights by week ===")
    for week, record in result["schedule"].items():
        print(week, record["updateCutoffUtc"],
              {k: round(v, 4) for k, v in record["weights"].items()},
              "feed", record["feedCaseCount"], "updated", record["updated"])
    print(f"\nDone in {time.time() - started:.1f}s; artifacts under {OUT}")


if __name__ == "__main__":
    main()
