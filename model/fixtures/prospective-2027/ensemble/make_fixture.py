"""Build deterministic fixtures for the Part II.7 adaptive ensemble tests.

Run from the project root:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        model/fixtures/prospective-2027/ensemble/make_fixture.py

The fixture is synthetic: it exercises the fit cutoff, delayed finals, a
corrected final revision, a missing component with deterministic fallback,
tie-bearing draws, adaptive weekly updates, rescoreable box-line mixtures and
full-cohort coverage.  It is not real evidence.
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_ensemble as ce  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import scoring_line as sl  # noqa: E402

HERE = Path(__file__).resolve().parent
DRAW_COUNT = 16
COMPONENTS = ("comp_mean", "comp_shift", "comp_trend", "comp_wide")
PRIMARY = dict(pc.PRIMARY_WEIGHTS)
ALTERNATE_WEIGHTS = {
    **PRIMARY,
    "pts": 1.0, "ast": 1.5, "reb": 0.75, "stl": 2.0, "blk": 2.0,
    "tov": -1.0, "fg3m": 0.5,
}
FIT_CUTOFF = "2026-01-19T00:00:00Z"

# (gameId, playerId, targetDate, actualFpts, actualMinutes)
FIT_OUTCOMES = [
    ("0022500001", "100001", "2026-01-12", 24.0, 30.0),
    ("0022500002", "100002", "2026-01-14", 31.5, 34.0),
    ("0022500003", "100003", "2026-01-16", 19.0, 27.0),
]
EVAL_OUTCOMES = [
    ("0022500011", "100011", "2026-02-02", 28.0, 32.0),
    ("0022500012", "100012", "2026-02-04", 18.5, 26.0),
    ("0022500013", "100013", "2026-02-06", 30.0, 35.0),
    ("0022500014", "100014", "2026-02-09", 22.0, 29.0),
]


def _iso(day: str, hour: int = 12) -> str:
    return f"{day}T{hour:02d}:00:00Z"


def _build_cases():
    cases = []
    for lead in (1, 3, 7):
        for game, player, target, _, _ in FIT_OUTCOMES + EVAL_OUTCOMES:
            origin_day = (date.fromisoformat(target) - timedelta(days=lead))
            canonical = pc.build_case(
                season="2026", gameId=game, playerId=player,
                slotName=f"R{lead}",
                scheduledOriginUtc=_iso(origin_day.isoformat()),
                scheduledTipoffUtc=_iso(target, 23), targetDate=target)
            cases.append({
                "caseKey": canonical["caseKey"],
                "canonicalCase": canonical,
                "playerGameKey": pc.player_game_key("2026", game, player),
                "outcome": {
                    "playerGameKey": pc.player_game_key("2026", game, player),
                    "outcomeState": "verified_played",
                },
                "targetDate": target,
                "scheduledOriginUtc": canonical["scheduledOriginUtc"],
                "scheduledTipoffUtc": canonical["scheduledTipoffUtc"],
                "caseWeight": 1.0 / 3.0,
                "seed": 7000 + len(cases),
                "block": "fixture",
                "evidenceRole": "fixture",
                "scoringRevision": pc.SCORING_REVISION,
            })
    cases.sort(key=lambda c: (c["targetDate"], c["caseKey"]))
    return cases


def _draws_for(case, component, y, rng):
    """Generate component draws around the verified outcome."""
    if component == "comp_trend":
        mu = 12.0 + 0.55 * y
        sigma = 5.0
    elif component == "comp_mean":
        mu = 2.0 + 0.9 * y
        sigma = 5.5
    elif component == "comp_wide":
        mu = 4.0 + 0.75 * y
        sigma = 11.0
    else:  # comp_shift: biased but fairly tight
        mu = 5.0 + 0.6 * y
        sigma = 5.5
    fpts = np.round(mu + sigma * rng.standard_normal(DRAW_COUNT), 6)
    minutes = np.round(
        np.clip(26.0 + 5.0 * rng.standard_normal(DRAW_COUNT), 0.0, 48.0), 6)
    return fpts, minutes


def _labels(cases):
    labels = []
    for index, (game, player, target, actual, minutes) in enumerate(
            FIT_OUTCOMES + EVAL_OUTCOMES):
        pg = pc.player_game_key("2026", game, player)
        labels.append({
            "playerGameKey": pg,
            "revision": 1,
            "targetDate": target,
            "knownFrom": ce.label_known_from(target),
            "outcomeState": "verified_played",
            "actualFpts": actual,
            "actualMinutes": minutes,
        })
    # Corrected final: a new revision with a later knownFrom.
    game, player, target, _, _ = EVAL_OUTCOMES[0]
    pg = pc.player_game_key("2026", game, player)
    labels.append({
        "playerGameKey": pg,
        "revision": 2,
        "revisionId": f"{pg}:rev2",
        "targetDate": target,
        "knownFrom": "2026-02-10T00:00:00Z",
        "outcomeState": "verified_played",
        "actualFpts": 29.5,
        "actualMinutes": 33.0,
    })
    return labels


def _build_panel(cases, rng):
    labels = {label["playerGameKey"]: label for label in _labels(cases)
              if label["revision"] == 1}
    forecasts = {component: {} for component in COMPONENTS}
    actual_by_pg = {label["playerGameKey"]: label["actualFpts"]
                    for label in labels.values()}
    for case in cases:
        y = actual_by_pg[case["playerGameKey"]]
        for component in COMPONENTS:
            fpts, minutes = _draws_for(case, component, y, rng)
            forecasts[component][case["caseKey"]] = {
                "fpts": fpts,
                "minutes": minutes,
                "scoringVersion": pc.SCORING_REVISION,
            }
    return forecasts


def _write_jsonl(path, rows):
    path.write_text("".join(pc.canonical_json(row) + "\n" for row in rows),
                    encoding="utf-8")


def _box_lines(rng, count, base_pts):
    fields = {}
    for _ in range(count):
        line = {
            "pts": int(base_pts + rng.integers(-8, 9)),
            "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
            "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0,
            "ast": 0, "stl": 0, "blk": 0, "tov": 0,
            "pf": 0, "tf": 0, "ff": 0,
        }
        line["fgm"] = max(0, min(int(base_pts + rng.integers(-6, 7)), 18))
        line["fg3m"] = int(rng.integers(0, min(6, line["fgm"]) + 1))
        line["fg3a"] = line["fg3m"] + int(rng.integers(0, 6))
        # fga - fg3a (two-point attempts) >= fgm - fg3m (two-point makes)
        line["fga"] = (line["fgm"] + (line["fg3a"] - line["fg3m"])
                       + int(rng.integers(0, 8)))
        line["ftm"] = int(rng.integers(0, 8))
        line["fta"] = line["ftm"] + int(rng.integers(0, 4))
        # Canonical points identity: pts = 2*(fgm-fg3m) + 3*fg3m + ftm.
        line["pts"] = 2 * (line["fgm"] - line["fg3m"]) + 3 * line["fg3m"] + line["ftm"]
        line["oreb"] = int(rng.integers(0, 4))
        line["dreb"] = int(rng.integers(0, 9))
        line["ast"] = int(rng.integers(0, 10))
        line["stl"] = int(rng.integers(0, 4))
        line["blk"] = int(rng.integers(0, 3))
        line["tov"] = int(rng.integers(0, 5))
        line["pf"] = int(rng.integers(0, 5))
        for field, value in line.items():
            fields.setdefault(field, []).append(value)
    return {field: np.asarray(values, dtype=np.int64)
            for field, values in fields.items()}


def _rescoreable_fixture():
    directory = HERE / "rescoreable"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(90210)
    cases = []
    outcomes = []
    for index, target in enumerate(("2026-03-02", "2026-03-03")):
        game = f"002250002{index + 1}"
        player = f"10002{index + 1}"
        canonical = pc.build_case(
            season="2026", gameId=game, playerId=player, slotName="R1",
            scheduledOriginUtc=_iso(
                (date.fromisoformat(target) - timedelta(days=1)).isoformat()),
            scheduledTipoffUtc=_iso(target, 23), targetDate=target)
        cases.append({
            "caseKey": canonical["caseKey"],
            "canonicalCase": canonical,
            "playerGameKey": pc.player_game_key("2026", game, player),
            "targetDate": target,
            "scheduledOriginUtc": canonical["scheduledOriginUtc"],
            "scheduledTipoffUtc": canonical["scheduledTipoffUtc"],
            "caseWeight": 1.0,
            "seed": 8100 + index,
        })
        outcomes.append({
            "playerGameKey": cases[-1]["playerGameKey"],
            "outcomeState": pc.OUTCOME_VERIFIED_PLAYED,
            "actualFpts": 27.0 + index,
            "actualMinutes": 31.0,
        })
    components = ("comp_alpha", "comp_beta")
    draw_count = 8
    boxes = {component: {} for component in components}
    for case in cases:
        for component, base in (("comp_alpha", 22), ("comp_beta", 26)):
            line_fields = _box_lines(rng, draw_count, base)
            minutes = np.round(
                np.clip(30.0 + 4.0 * rng.standard_normal(draw_count),
                        0.0, 48.0), 6)
            boxes[component][case["caseKey"]] = {
                "boxLines": line_fields, "minutes": minutes,
                "scoringVersion": pc.SCORING_REVISION,
            }
    # Component declared fpts are scored under the primary weights.
    for component in components:
        for case in cases:
            payload = boxes[component][case["caseKey"]]
            payload["fpts"] = sl.score_box_arrays(
                payload["boxLines"], PRIMARY, minutes=payload["minutes"])
    expected = {
        "components": list(components),
        "drawCount": draw_count,
        "primaryScoringRevision": pc.SCORING_REVISION,
        "alternateWeights": ALTERNATE_WEIGHTS,
        "alternateScoringRevision": sl.model_module.scoring_version(
            ALTERNATE_WEIGHTS),
        "cases": [case["caseKey"] for case in cases],
        "outcomes": outcomes,
        "forecasts": {},
    }
    weights = {"comp_alpha": 0.5, "comp_beta": 0.5}
    for case in cases:
        result = ce.forecast_ensemble_case(
            case, boxes, weights, components=components,
            ensemble_kind=ce.RESCOREABLE, draw_count=draw_count,
            scoring_revision=pc.SCORING_REVISION,
            scoring_weights=PRIMARY, fallback_component="comp_alpha")
        expected["forecasts"][case["caseKey"]] = {
            "assignment": [int(v) for v in result["componentAssignments"]],
            "fptsPrimary": [float(v) for v in result["fpts"]],
            "minutes": [float(v) for v in result["minutes"]],
        }
    (directory / "expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    # Persist box draws compactly as JSON-safe arrays under npz.
    arrays = {}
    for case_index, case in enumerate(cases):
        for component in components:
            payload = boxes[component][case["caseKey"]]
            arrays[f"{component}__fpts__{case_index}"] = np.asarray(
                payload["fpts"], dtype=np.float64)
            arrays[f"{component}__minutes__{case_index}"] = np.asarray(
                payload["minutes"], dtype=np.float64)
            for field, values in payload["boxLines"].items():
                arrays[f"{component}__box__{field}__{case_index}"] = values
    np.savez(directory / "forecasts.npz", **arrays)
    _write_jsonl(directory / "cases.jsonl", cases)
    print("rescoreable fixture written")


def main():
    rng = np.random.default_rng(20261231)
    cases = _build_cases()
    forecasts = _build_panel(cases, rng)
    labels = _labels(cases)
    # Fit on the earlier chronological fit block only (fit cutoff binding).
    fit = ce.fit_fixed_ensemble(
        cases, forecasts, labels, components=COMPONENTS,
        fit_cutoff_utc=FIT_CUTOFF, draw_count=DRAW_COUNT)
    # Missing component: remove the largest frozen-weight component on one
    # eval case so the declared fallback renormalisation is exercised.
    weight_order = sorted(COMPONENTS, key=lambda c: (-fit["weights"][c], c))
    missing_component = weight_order[0]
    missing_case = next(case for case in cases
                        if case["targetDate"] == "2026-02-09"
                        and case["canonicalCase"]["slotName"] == "R1")
    del forecasts[missing_component][missing_case["caseKey"]]
    fit_after = ce.fit_fixed_ensemble(
        cases, forecasts, labels, components=COMPONENTS,
        fit_cutoff_utc=FIT_CUTOFF, draw_count=DRAW_COUNT)
    assert fit_after["weights"] == fit["weights"]
    # Development tuning: fit prior comes from the earlier fit block; the
    # dev-adapt pool is the later eval block, so no fit outcome enters tuning.
    eval_cases = [case for case in cases if case["targetDate"] >= "2026-02-02"]
    tuning = ce.tune_adaptive_hyperparameters(
        eval_cases, forecasts, labels, fixed_weights=fit["weights"],
        components=COMPONENTS, grid={
            "recencyHalfLifeDays": (7, 14),
            "learningRate": (2.0, 8.0),
            "weightCap": (0.5, 0.7),
        }, tolerance=0.001, min_feed_weight=0.5, draw_count=DRAW_COUNT)
    hyperparameters = tuning["selected"]
    adaptive = ce.AdaptiveEnsemble(
        components=COMPONENTS, fixed_weights=fit["weights"],
        hyperparameters=hyperparameters, pool_cases=eval_cases, labels=labels,
        component_forecasts=forecasts, draw_count=DRAW_COUNT)
    week_records = {
        week: adaptive.weights_for_week(week)
        for week in ("2026-W06", "2026-W07", "2026-W08")}
    frozen_results = ce.forecast_panel(
        eval_cases, forecasts, fit["weights"], arm="frozen_mixture",
        components=COMPONENTS, draw_count=DRAW_COUNT,
        fallback_component=fit["bestComponent"],
        fit_cutoff_utc=fit["fitCutoffUtc"])
    adaptive_results, adaptive_schedule = ce.forecast_adaptive_panel(
        adaptive, eval_cases, forecasts, arm="adaptive_mixture",
        fallback_component=fit["bestComponent"],
        fit_cutoff_utc=fit["fitCutoffUtc"])
    best_weights = {component: (1.0 if component == fit["bestComponent"]
                                else 0.0) for component in COMPONENTS}
    best_results = ce.forecast_panel(
        eval_cases, forecasts, best_weights, arm="best_fixed_component",
        components=COMPONENTS, draw_count=DRAW_COUNT,
        fallback_component=fit["bestComponent"],
        fit_cutoff_utc=fit["fitCutoffUtc"])
    equal_weights = {component: 1.0 / len(COMPONENTS)
                     for component in COMPONENTS}
    equal_results = ce.forecast_panel(
        eval_cases, forecasts, equal_weights, arm="simple_average_mixture",
        components=COMPONENTS, draw_count=DRAW_COUNT,
        fallback_component=fit["bestComponent"],
        fit_cutoff_utc=fit["fitCutoffUtc"])
    presence = {
        component: {case["caseKey"]: (
            case["caseKey"] in forecasts[component]) for case in eval_cases}
        for component in COMPONENTS}
    coverage = ce.full_cohort_coverage(
        eval_cases, components=COMPONENTS,
        arm_weights={
            "best_fixed_component": best_weights,
            "simple_average_mixture": equal_weights,
            "frozen_mixture": fit["weights"],
        },
        fallback_component=fit["bestComponent"],
        adaptive_weights_by_week=adaptive_schedule,
        presence=presence)
    first_origin = min(ce.case_origin_utc(case) for case in eval_cases)
    manifest = ce.build_ensemble_manifest(
        fit=fit, tuning=tuning,
        component_artifacts={
            component: {
                "version": ce.COMPONENT_VERSION,
                "sha256": pc.sha256_canonical({
                    "fixture": "synthetic",
                    "component": component,
                    "drawCount": DRAW_COUNT}),
            } for component in COMPONENTS},
        source_hashes={
            "fixture:cases": pc.sha256_canonical(cases),
            "fixture:labels": pc.sha256_canonical(labels),
        },
        evaluation={
            "firstOriginUtc": first_origin,
            "slice": {"cases": len(eval_cases), "outcomes": 4,
                      "weeks": 2, "sliceSeed": "fixture"},
        },
        hyperparameters=hyperparameters, draw_count=DRAW_COUNT)
    binding = ce.check_fit_cutoff_binding(manifest, eval_cases)

    expected = {
        "drawCount": DRAW_COUNT,
        "components": list(COMPONENTS),
        "fitCutoffUtc": FIT_CUTOFF,
        "missingComponent": missing_component,
        "missingCaseKey": missing_case["caseKey"],
        "fit": {
            "weights": fit["weights"],
            "bestComponent": fit["bestComponent"],
            "expectedCrps": fit["expectedCrps"],
            "componentCrps": fit["componentCrps"],
            "fitCohort": fit["fitCohort"],
            "evidenceSha256": fit["evidenceSha256"]
            if "evidenceSha256" in fit else ce.fit_evidence_sha256(fit),
        },
        "tuning": {
            "selected": tuning["selected"],
            "devCrpsFrozen": tuning["devCrpsFrozen"],
            "devCrpsSelected": tuning["devCrpsSelected"],
            "devWeeks": tuning["devWeeks"],
            "devCaseCount": tuning["devCaseCount"],
            "eligibleCandidateCount": tuning["eligibleCandidateCount"],
        },
        "adaptiveWeeks": {
            week: {
                "updated": record["updated"],
                "reason": record["reason"],
                "feedCaseCount": record["feedCaseCount"],
                "feedOutcomeCount": record["feedOutcomeCount"],
                "weights": record["weights"],
                "componentRecentCrps": record["componentRecentCrps"],
            } for week, record in week_records.items()},
        "forecastCaseKeys": {
            "best_fixed_component": {
                key: {
                    "status": result["status"],
                    "effectiveWeights": result["effectiveWeights"],
                    "assignment": [int(v) for v in
                                   result["componentAssignments"]]
                    if result["componentAssignments"] is not None else None,
                } for key, result in best_results.items()},
            "frozen_mixture": {
                key: {
                    "status": result["status"],
                    "effectiveWeights": result["effectiveWeights"],
                    "assignment": [int(v) for v in
                                   result["componentAssignments"]]
                    if result["componentAssignments"] is not None else None,
                } for key, result in frozen_results.items()},
            "adaptive_mixture": {
                key: {
                    "status": result["status"],
                    "effectiveWeights": result["effectiveWeights"],
                    "assignment": [int(v) for v in
                                   result["componentAssignments"]]
                    if result["componentAssignments"] is not None else None,
                } for key, result in adaptive_results.items()},
        },
        "adaptiveScheduleWeeks": sorted(adaptive_schedule),
        "coverage": coverage,
        "binding": binding,
        "manifestSha256": pc.sha256_canonical(manifest),
    }
    (HERE / "cases.jsonl").write_text(
        "".join(json.dumps(case, sort_keys=True) + "\n" for case in cases),
        encoding="utf-8")
    _write_jsonl(HERE / "labels.jsonl", labels)
    arrays = {}
    for component in COMPONENTS:
        fpts_rows, minutes_rows, present_rows = [], [], []
        for case in cases:
            payload = forecasts[component].get(case["caseKey"])
            present_rows.append(payload is not None)
            if payload is None:
                fpts_rows.append(np.zeros(DRAW_COUNT))
                minutes_rows.append(np.zeros(DRAW_COUNT))
            else:
                fpts_rows.append(np.asarray(payload["fpts"], dtype=np.float64))
                minutes_rows.append(
                    np.asarray(payload["minutes"], dtype=np.float64))
        arrays[f"{component}__fpts"] = np.asarray(fpts_rows, dtype=np.float64)
        arrays[f"{component}__minutes"] = np.asarray(
            minutes_rows, dtype=np.float64)
        arrays[f"{component}__present"] = np.asarray(
            present_rows, dtype=bool)
    arrays["caseKeys"] = np.asarray([case["caseKey"] for case in cases])
    np.savez(HERE / "component-forecasts.npz", **arrays)
    (HERE / "ensemble-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (HERE / "expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    _rescoreable_fixture()
    print(json.dumps({
        "cases": len(cases),
        "fitWeights": {k: round(v, 4) for k, v in fit["weights"].items()},
        "bestComponent": fit["bestComponent"],
        "missingComponent": missing_component,
        "selectedHyperparameters": tuning["selected"],
        "adaptiveWeeks": {
            week: {k: round(v, 4) for k, v in record["weights"].items()}
            for week, record in week_records.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
