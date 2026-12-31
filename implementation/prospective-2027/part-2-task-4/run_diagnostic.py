#!/usr/bin/env python3
"""Bounded retrospective diagnostic for Part II.4 (minutes dispersion).

Two chronological stages, separated so each stays inside the bounded runtime:

* ``fit``     – regenerate coherent ``hmm_current`` base draws on an earlier
  development fold (late-confirmation window 2026-03-20..2026-03-29), fit the
  pooled dispersion scale, raw per-stratum scales and the shrinkage strength
  on out-of-fold final-draw residuals (fold A 03-20..03-24 -> fold B
  03-25..03-29), and freeze the transform parameters in ``fit/params.json``.
* ``diag``    – regenerate base draws on a bounded later diagnostic slice
  (primary: ``diagnostic_repeat`` 2026-12-16..2026-12-28, 320 sampled
  outcomes; secondary: confirmation late weeks 2026-04-05..2026-04-15).
* ``analyze`` – apply raw / pooled / partially pooled / sensitivity variants
  through the same coherent count/shot simulator, build the contract-shaped
  diagnostic store, score with the shared evaluation runner and emit the
  audit tables.

Run from the repository root with::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-4/run_diagnostic.py fit --workers 2

See ``handoff.md`` in this directory for the exact command sequence.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_dispersion as cd  # noqa: E402
from model import online_role_eval as oe  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402
from model import replay_origin as ro  # noqa: E402

EVIDENCE = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"

FIT_CONFIG = {
    "blocks": ["confirmation"],
    "target_start": "2026-03-20",
    "target_end": "2026-03-29",
    "lead_offsets": [1, 3, 7],
}
FIT_FOLD_SPLIT_DATE = "2026-03-24"
#: All fit-fold origins are <= 2026-03-28T12:00Z; diagnostic origins start
#: 2026-12-09T12:00Z.  The fit cutoff is the target-date end of the fit fold.
FIT_CUTOFF_UTC = "2026-03-29T00:00:00Z"
FIT_LABEL = "development_fold_confirmation_2026-03-20_29"

DIAGNOSTIC_SLICES = {
    "diagnostic_repeat": {
        "label": "diagnostic",
        "blocks": ["diagnostic_repeat"],
        "target_start": None,
        "target_end": None,
        "lead_offsets": [1, 3, 7],
        "sample_outcomes": 320,
        "sample_seed": "part-2-task-4-diagnostic-repeat",
        "description": "diagnostic_repeat 2026-12-16..2026-12-28, 320 outcomes",
    },
    "confirmation_late": {
        "label": "diagnostic",
        "blocks": ["confirmation"],
        "target_start": "2026-04-05",
        "target_end": "2026-04-15",
        "lead_offsets": [1, 3, 7],
        "sample_outcomes": 320,
        "sample_seed": "part-2-task-4-confirmation-late",
        "description": "confirmation late weeks 2026-04-05..2026-04-15, 320 outcomes",
    },
}

ARMS = list(cd.DEFAULT_ARMS)
CONTROL_ARM = "raw"
CANDIDATE_ARMS = ["pooled", "partially_pooled", "partially_pooled_rest_gap",
                  "task2_dispersion_1p5"]
COHORT_FIELDS = (
    "debut", "trueRookie", "injuryReturn", "roleChange", "stableRole",
    "oneGameSpike", "overtimeTrigger", "hotShootingTrigger",
    "teammateAbsenceOpening", "sustainedOpeningStart", "earlyBucket",
)
AUDIT_FEATURES = (
    "history_played_count", "hist_games_l3", "hist_games_l8", "hist_games_l20",
    "hmm_evidence_games", "hmm_predictive_p10", "hmm_predictive_p50",
    "hmm_predictive_p90", "hmm_state_reduced", "hmm_state_typical",
    "hmm_state_expanded", "forecast_lead_hours", "rest_days_gap",
    "back_to_back", "quarter_ot_game_rate", "quarter_ot_minutes_mean",
    "target_scheduled_tipoff_known", "ew_minutes_mean", "current_team_minutes_mean",
)


# ---------------------------------------------------------------------------
# Small IO helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Slice selection and evaluation weights
# ---------------------------------------------------------------------------


def _load_cases(blocks, target_start=None, target_end=None, lead_offsets=(1, 3, 7)):
    env = pe.load_retrospective_envelope(
        blocks=list(blocks), target_start=target_start, target_end=target_end,
        lead_offsets=list(lead_offsets), include_features=True)
    return env


def _played_cases(env, target_start=None, target_end=None) -> list[dict]:
    selected = []
    for case in env.cases:
        if case.get("outcome", {}).get("outcomeState") != pc.OUTCOME_VERIFIED_PLAYED:
            continue
        day = str(case.get("targetDate"))
        if target_start is not None and day < str(target_start):
            continue
        if target_end is not None and day > str(target_end):
            continue
        selected.append(case)
    return selected


def _sample_outcomes(cases: list[dict], *, limit: int, seed: str,
                     require_all_leads: bool = False) -> list[dict]:
    """Deterministically sample distinct player-game outcomes.

    Returns all cases (origins) belonging to the sampled outcomes.  When
    ``require_all_leads`` is set only outcomes with all three lead origins are
    eligible (used for the diagnostic_repeat slice where every outcome has
    R1/R3/R7).
    """
    grouped: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        grouped[str(case["playerGameKey"])].append(case)
    keys = sorted(grouped)
    if require_all_leads:
        keys = [key for key in keys
                if len({int(c["leadOffsetDays"]) for c in grouped[key]}) == 3]
    if limit and limit > 0:
        keys.sort(key=lambda key: (
            hashlib.sha256(f"{seed}|{key}".encode()).hexdigest(), key))
        keys = keys[:int(limit)]
    selected = []
    for key in keys:
        selected.extend(grouped[key])
    selected.sort(key=lambda case: (str(case["targetDate"]), case["caseKey"]))
    return selected


def _evaluation_weight(case: dict, origin_counts: dict) -> float:
    """Outcome-level weight: each distinct player-game outcome sums to one.

    All origins of the same outcome are weighted equally, so repeated origins
    are never treated as independent outcomes (matching the Task 2 1/3 case
    weight when all three leads are present).
    """
    count = origin_counts.get(case["playerGameKey"], 1)
    return 1.0 / float(max(1, count))


def _build_case_specs(env, cases: list[dict], *, keep_only_usable: bool = False) -> list[dict]:
    origin_counts = Counter(case["playerGameKey"] for case in cases)
    specs = []
    for case in cases:
        outcome = env.outcome_for(case) or {}
        features = env.features_for(case)
        strata = cd.strata_for(case, features)
        overtime = cd.overtime_flags(case, features)
        if keep_only_usable and not case.get("hmm_currentUsable"):
            continue
        specs.append({
            "caseKey": case["caseKey"],
            "playerGameKey": case["playerGameKey"],
            "legacyCaseId": case.get("legacyCaseId"),
            "targetDate": str(case["targetDate"]),
            "origin": str(case["origin"]),
            "season": str(case.get("season")),
            "league": str(case.get("league") or oe.PRIMARY_LEAGUE),
            "gameId": str(case["gameId"]),
            "playerId": str(case["playerId"]),
            "team": case.get("team"),
            "seed": int(case["seed"]),
            "leadOffsetDays": int(case["leadOffsetDays"]),
            "actualMinutes": float(outcome["actualMinutes"]),
            "actualFpts": float(outcome["actualFpts"]),
            "weight": _evaluation_weight(case, origin_counts),
            "hmmCurrentUsableLabel": bool(case.get("hmm_currentUsable")),
            "strata": strata,
            "overtime": overtime,
            "cohorts": {field: bool(case.get(field)) for field in COHORT_FIELDS},
            "features": {name: features.get(name) for name in AUDIT_FEATURES},
        })
    return specs


# ---------------------------------------------------------------------------
# Worker: origin evidence + coherent base `hmm_current` draws
# ---------------------------------------------------------------------------

_WORKER: dict = {}


def _worker_init(db_path: str) -> None:
    connection = sqlite3.connect(
        "file:" + str(Path(db_path).resolve()) + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    _WORKER.update({"connection": connection,
                    "index": ro.EvidenceIndex(connection)})


def _evidence_for_origin(origin: str, cases: list[dict]) -> dict:
    index = _WORKER["index"]
    first = cases[0]
    evidence = index.evidence(
        origin, target_date=str(origin)[:10], policy="strict",
        calibration_mode="none", include_team=False,
        include_role_events=False, include_injuries=False,
        include_opportunity=False, include_schedule=False,
        league=first.get("league"), season=first.get("season"),
        fallback_weights=dict(oe.PRIMARY_WEIGHTS),
        fallback_scoring_provenance="online_role_eval_primary_fallback")
    ro.attach_production_models(
        index, evidence, fit_models=True, artifacts_only=False,
        include_hmm=True, include_priors=True, include_closing=False,
        allow_legacy=True, fit_mode="retrospective_prefix_fit")
    return evidence


def _case_for_model(spec: dict) -> dict:
    return {
        "playerId": spec["playerId"], "gameId": spec["gameId"],
        "targetDate": spec["targetDate"], "team": spec["team"],
        "seed": spec["seed"], "season": spec["season"], "league": spec["league"],
    }


def _lines_to_arrays(lines) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros((len(lines), len(cd.LINE_FIELDS) - 1), dtype=np.int16)
    minutes = np.zeros(len(lines), dtype=np.float32)
    for index, line in enumerate(lines):
        for column, field in enumerate(cd.LINE_FIELDS[:-1]):
            counts[index, column] = int(line.get(field, 0) or 0)
        minutes[index] = float(line.get("min", 0.0) or 0.0)
    return counts, minutes


def _run_origin(spec: dict) -> dict:
    origin = spec["origin"]
    mode = spec["mode"]
    cases = spec["cases"]
    started = time.perf_counter()
    t0 = time.perf_counter()
    evidence = _evidence_for_origin(origin, cases)
    attach_seconds = time.perf_counter() - t0
    results = []
    for case in cases:
        entry = {"caseKey": case["caseKey"], "status": "unavailable",
                 "reason": None, "counts": None, "lineMinutes": None,
                 "baseMinutes": None, "baseScores": None, "profile": None,
                 "zeroDispersion": True, "baseRange": 0.0, "baseMedian": None,
                 "baseMin": None, "baseMax": None, "baseAbove48Draws": 0,
                 "fitMetrics": None}
        try:
            result, internal = oe.run_hmm_common(
                evidence, _case_for_model(case), include_role=True)
            basis = str(result.get("forecastBasis") or "unknown")
            if basis != "assumes_playing":
                codes = result.get("reasonCodes") or []
                entry["reason"] = ",".join(str(code) for code in codes)[:200] or basis
                results.append(entry)
                continue
            lines = (result.get("_research") or {}).get("lines") or []
            minutes = np.asarray(result.get("_minutesDraws") or [], dtype=np.float64)
            scores = np.asarray(result.get("_draws") or [], dtype=np.float64)
            profile = internal.get("profile")
            if (len(lines) != oe.DRAW_COUNT or len(minutes) != oe.DRAW_COUNT
                    or len(scores) != oe.DRAW_COUNT or profile is None):
                entry["reason"] = "SHORT_OR_MISSING_BASE_DRAWS"
                results.append(entry)
                continue
            counts, line_minutes = _lines_to_arrays(lines)
            base_diag = cd.base_draw_diagnostics(minutes)
            entry.update({
                "status": "usable",
                "counts": counts,
                "lineMinutes": line_minutes,
                "baseMinutes": minutes,
                "baseScores": scores,
                "profile": cd.compact_profile(profile),
                "zeroDispersion": base_diag["zeroDispersion"],
                "baseRange": base_diag["baseRange"],
                "baseMedian": base_diag["baseMedian"],
                "baseMin": base_diag["baseMin"],
                "baseMax": base_diag["baseMax"],
                "baseAbove48Draws": base_diag["baseAbove48Draws"],
            })
            if mode == "fit":
                grid = cd.fit_grid_for_case(
                    lines, minutes, profile, case["actualFpts"],
                    case["actualMinutes"], seed=int(case["seed"]))
                entry["fitMetrics"] = {
                    name: np.asarray(values, dtype=np.float64)
                    for name, values in grid.items()
                }
            results.append(entry)
        except Exception as error:  # noqa: BLE001 - explicit per-case failure
            entry["status"] = "error"
            entry["reason"] = f"{type(error).__name__}: {error}"[:200]
            results.append(entry)
    return {
        "origin": origin,
        "mode": mode,
        "caseKeys": [c["caseKey"] for c in cases],
        "results": results,
        "attachSeconds": round(attach_seconds, 3),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }


# ---------------------------------------------------------------------------
# Generation driver (fit / diag)
# ---------------------------------------------------------------------------


def _generate(slice_name: str, *, mode: str, workers: int,
              limit_outcomes: int | None = None, target_start: str | None = None,
              target_end: str | None = None) -> dict:
    if slice_name == "fit":
        config = dict(FIT_CONFIG)
        label = FIT_LABEL
        sample_seed = "part-2-task-4-fit"
        require_all_leads = False
        configured_limit = 0
    else:
        config = dict(DIAGNOSTIC_SLICES[slice_name])
        label = config["label"]
        sample_seed = config["sample_seed"]
        require_all_leads = (slice_name == "diagnostic_repeat")
        configured_limit = int(config.get("sample_outcomes", 0) or 0)
    config["target_start"] = target_start or config.get("target_start")
    config["target_end"] = target_end or config.get("target_end")
    started = time.perf_counter()
    env = _load_cases(config["blocks"], config["target_start"],
                      config["target_end"], config["lead_offsets"])
    played = _played_cases(env, config["target_start"], config["target_end"])
    sampled = _sample_outcomes(
        played, limit=(configured_limit if limit_outcomes is None else int(limit_outcomes)),
        seed=sample_seed,
        require_all_leads=require_all_leads)
    usable_label = sum(1 for c in sampled if c.get("hmm_currentUsable"))
    print(f"[{mode}:{slice_name}] loaded {len(env.cases)} slice cases; "
          f"authoritative played={len(played)}; sampled cases={len(sampled)} "
          f"outcomes={len({c['playerGameKey'] for c in sampled})}; "
          f"label-usable={usable_label}", flush=True)
    specs = _build_case_specs(env, sampled)
    groups: dict[str, list[dict]] = defaultdict(list)
    for spec in specs:
        groups[str(spec["origin"])].append(spec)
    origin_specs = [{"origin": origin, "mode": mode, "cases": rows}
                    for origin, rows in sorted(groups.items())]
    print(f"[{mode}:{slice_name}] {len(origin_specs)} origin groups; "
          f"workers={workers}", flush=True)
    worker_count = max(1, min(int(workers), len(origin_specs)))
    by_key: dict[str, dict] = {}
    attach_seconds = 0.0
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=worker_count, initializer=_worker_init,
            initargs=(str(DEFAULT_DB),)) as pool:
        futures = [pool.submit(_run_origin, spec) for spec in origin_specs]
        done = 0
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            attach_seconds += float(result["attachSeconds"])
            for entry in result["results"]:
                by_key[entry["caseKey"]] = entry
            done += 1
            if done % 5 == 0 or done == len(origin_specs):
                print(f"[{mode}:{slice_name}] origins {done}/{len(origin_specs)}", flush=True)
    # Assemble in deterministic case order.
    n = len(specs)
    counts = np.zeros((n, oe.DRAW_COUNT, len(cd.LINE_FIELDS) - 1), dtype=np.int16)
    line_minutes = np.zeros((n, oe.DRAW_COUNT), dtype=np.float32)
    base_minutes = np.zeros((n, oe.DRAW_COUNT), dtype=np.float64)
    base_scores = np.zeros((n, oe.DRAW_COUNT), dtype=np.float64)
    usable = np.zeros(n, dtype=bool)
    statuses = []
    metadata = []
    profiles = []
    d_grid = np.asarray(cd.DEFAULT_D_GRID, dtype=np.float64)
    fit_names = ("fptsCrps", "minutesCrps", "meanBrier")
    fit_arrays = ({name: np.full((n, len(d_grid)), np.nan, dtype=np.float64)
                   for name in fit_names} if mode == "fit" else None)
    for index, spec in enumerate(specs):
        entry = by_key.get(spec["caseKey"])
        if entry is None:
            entry = {"status": "error", "reason": "MISSING_WORKER_RESULT"}
        row = dict(spec)
        row["status"] = entry["status"]
        row["reason"] = entry.get("reason")
        row["zeroDispersion"] = bool(entry.get("zeroDispersion", True))
        row["baseRange"] = float(entry.get("baseRange", 0.0) or 0.0)
        row["baseMedian"] = entry.get("baseMedian")
        row["baseMin"] = entry.get("baseMin")
        row["baseMax"] = entry.get("baseMax")
        row["baseAbove48Draws"] = int(entry.get("baseAbove48Draws", 0) or 0)
        row["overtime"]["baseMinutesAbove48"] = bool(
            float(entry.get("baseMax") or 0.0) > 48.0)
        row["overtime"]["baseMinutesMax"] = entry.get("baseMax")
        metadata.append(row)
        statuses.append(entry["status"])
        if entry["status"] == "usable":
            usable[index] = True
            counts[index] = entry["counts"]
            line_minutes[index] = entry["lineMinutes"]
            base_minutes[index] = entry["baseMinutes"]
            base_scores[index] = entry["baseScores"]
            profiles.append({"caseKey": spec["caseKey"], "profile": entry["profile"]})
            if fit_arrays is not None and entry["fitMetrics"] is not None:
                for name in fit_names:
                    fit_arrays[name][index] = entry["fitMetrics"][name]
    out_dir = EVIDENCE / ("fit" if mode == "fit" else slice_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "cases.jsonl", metadata)
    write_jsonl(out_dir / "profiles.jsonl", profiles)
    run_info = {
        "schemaVersion": "prospective-2027-dispersion-artifacts-1",
        "slice": slice_name,
        "mode": mode,
        "label": label,
        "generatedAtUtc": _iso_now(),
        "cases": n,
        "distinctOutcomes": len({spec["playerGameKey"] for spec in specs}),
        "usableCases": int(usable.sum()),
        "statusCounts": dict(Counter(statuses)),
        "originGroups": len(origin_specs),
        "workers": worker_count,
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "attachSecondsSingleCore": round(attach_seconds, 3),
        "fitConfig": config if mode == "fit" else None,
        "source": {
            "database": {"path": str(DEFAULT_DB), "sha256": sha256_file(DEFAULT_DB)},
            "script": {"path": str(Path(__file__).resolve()),
                       "sha256": sha256_file(Path(__file__).resolve())},
        },
    }
    if mode == "fit":
        np.savez_compressed(
            out_dir / "base.npz",
            counts=counts, lineMinutes=line_minutes,
            baseMinutes=base_minutes, baseScores=base_scores,
            usable=usable, dGrid=d_grid,
            **{f"fit_{name}": fit_arrays[name] for name in fit_names})
        run_info["baseSha256"] = sha256_file(out_dir / "base.npz")
        run_info["fitGrid"] = list(cd.DEFAULT_D_GRID)
    else:
        np.savez_compressed(
            out_dir / "base.npz",
            counts=counts, lineMinutes=line_minutes,
            baseMinutes=base_minutes, baseScores=base_scores, usable=usable)
        run_info["baseSha256"] = sha256_file(out_dir / "base.npz")
        run_info["singletonOutcomes"] = int(sum(
            1 for count in Counter(c["playerGameKey"] for c in specs).values()
            if count == 1))
        run_info["outcomesWithAllThreeLeads"] = int(sum(
            1 for key in {c["playerGameKey"] for c in specs}
            if len({c["leadOffsetDays"] for c in specs if c["playerGameKey"] == key}) == 3))
    write_json(out_dir / "run.json", run_info)
    print(f"[{mode}:{slice_name}] usable={int(usable.sum())}/{n} "
          f"statuses={dict(Counter(statuses))} elapsed={run_info['elapsedSeconds']}s",
          flush=True)
    return run_info


# ---------------------------------------------------------------------------
# Fit stage: parameters + in-sample / OOF fit-fold metrics
# ---------------------------------------------------------------------------


def _load_base_artifacts(directory: Path):
    npz = np.load(directory / "base.npz", allow_pickle=False)
    cases = read_jsonl(directory / "cases.jsonl")
    profiles = {row["caseKey"]: cd.profile_from_json(row["profile"])
                for row in read_jsonl(directory / "profiles.jsonl")}
    return npz, cases, profiles


def _fit_metrics_from_grid(base: dict, cases: list[dict], d_grid: np.ndarray,
                           factors: dict[int, float], names=("fptsCrps", "minutesCrps", "meanBrier")) -> dict:
    """Weighted fit-fold metrics from the saved grid arrays (interpolated)."""
    out = {}
    total = 0.0
    usable_idx = [i for i, row in enumerate(cases) if row.get("status") == "usable"]
    accum = {name: 0.0 for name in names}
    for i in usable_idx:
        weight = float(cases[i]["weight"])
        total += weight
        factor = factors[i]
        for name in names:
            accum[name] += weight * float(np.interp(
                factor, d_grid, base[f"fit_{name}"][i]))
    return {name: (accum[name] / total if total > 0 else None) for name in names}


def run_fit_stage(*, workers: int, limit_outcomes: int = 0,
                  target_start: str | None = None,
                  target_end: str | None = None) -> dict:
    started = time.perf_counter()
    run_info = _generate("fit", mode="fit", workers=workers,
                         limit_outcomes=limit_outcomes,
                         target_start=target_start, target_end=target_end)
    directory = EVIDENCE / "fit"
    npz, cases, _profiles = _load_base_artifacts(directory)
    d_grid = np.asarray(npz["dGrid"], dtype=np.float64)
    usable_idx = [i for i, row in enumerate(cases) if row.get("status") == "usable"]
    records = []
    for i in usable_idx:
        row = cases[i]
        records.append({
            "caseKey": row["caseKey"],
            "playerGameKey": row["playerGameKey"],
            "targetDate": row["targetDate"],
            "weight": float(row["weight"]),
            "zeroDispersion": bool(row["zeroDispersion"]),
            "cell": row["strata"]["cell"],
            "restCell": row["strata"]["restCell"],
            "fitMetrics": {
                "fptsCrps": npz["fit_fptsCrps"][i],
                "minutesCrps": npz["fit_minutesCrps"][i],
                "meanBrier": npz["fit_meanBrier"][i],
            },
            "fitMetricsFlat": {
                "fptsCrps": npz["fit_fptsCrps"][i],
                "minutesCrps": npz["fit_minutesCrps"][i],
                "meanBrier": npz["fit_meanBrier"][i],
            },
        })
    # fit_dispersion expects metrics directly under the metric names or in
    # gridMetrics; flatten for the primary call.
    for record in records:
        record["gridMetrics"] = record.pop("fitMetrics")
        record.pop("fitMetricsFlat")
    primary = cd.fit_dispersion(
        records, d_grid=d_grid, fold_split_date=FIT_FOLD_SPLIT_DATE,
        cell_field="cell", bins=cd.DEFAULT_BINS,
        stratum_axes=cd.STRATUM_AXES)
    rest_gap = cd.fit_dispersion(
        records, d_grid=d_grid, fold_split_date=FIT_FOLD_SPLIT_DATE,
        cell_field="restCell", bins=cd.DEFAULT_BINS,
        stratum_axes=("restDaysGap", "roleUncertainty", "historyDepth"))

    # In-sample fit-fold metrics for raw / pooled / partial / Task 2 control.
    all_idx = [i for i in usable_idx if not cases[i]["zeroDispersion"]]
    idx_all = list(usable_idx)
    fold_b_idx = [i for i in usable_idx
                  if str(cases[i]["targetDate"]) > FIT_FOLD_SPLIT_DATE]
    fold_a_idx = [i for i in usable_idx
                  if str(cases[i]["targetDate"]) <= FIT_FOLD_SPLIT_DATE]
    fold_b_usable = [i for i in fold_b_idx if i in set(all_idx)]

    def factors_from(params: dict, cell_field: str, variant: str,
                     indices: list[int]) -> dict[int, float]:
        out = {}
        for i in indices:
            row = cases[i]
            strata = row["strata"]
            out[i] = cd.factor_for_strata(
                params, strata, variant=variant)["factor"]
        return out

    in_sample = {
        "cases": len(idx_all),
        "raw": _fit_metrics_from_grid(npz, cases, d_grid,
                                      {i: 1.0 for i in idx_all}),
        "pooled": _fit_metrics_from_grid(npz, cases, d_grid,
                                         {i: float(primary["pooledFactor"]) for i in idx_all}),
        "task2_dispersion_1p5": _fit_metrics_from_grid(npz, cases, d_grid,
                                                       {i: cd.TASK2_FIXED_FACTOR for i in idx_all}),
    }
    in_sample["partially_pooled"] = _fit_metrics_from_grid(
        npz, cases, d_grid,
        factors_from(primary, "cell", "partially_pooled", idx_all))
    in_sample["partially_pooled_rest_gap"] = _fit_metrics_from_grid(
        npz, cases, d_grid,
        factors_from(rest_gap, "restCell", "partially_pooled_rest_gap", idx_all))

    # Out-of-fold fold-B check (factors fitted on fold A only, exact transform).
    pooled_a = float(primary["pooledFactorFoldA"])
    raw_a_factors = {cell: row["factor"] for cell, row in
                     primary["rawCellSelectionFoldA"].items()}
    counts_a = Counter(cases[i]["strata"]["cell"] for i in
                       [j for j in fold_a_idx if j in set(all_idx)])
    selected_k = float(primary["selectedShrinkageK"])

    def oof_partial_factor(cell: str | None) -> float:
        if cell is None or cell not in raw_a_factors or counts_a.get(cell, 0) <= 0:
            return pooled_a
        n_a = counts_a[cell]
        weight = n_a / (n_a + selected_k) if (n_a + selected_k) > 0 else 0.0
        return weight * raw_a_factors[cell] + (1.0 - weight) * pooled_a

    # Exact fold-B transform metrics through the same simulator.
    oof_metrics = {name: [] for name in (
        "raw", "pooled", "partially_pooled", "task2_dispersion_1p5")}
    oof_weights = []
    counts_arr = npz["counts"]
    line_minutes_arr = npz["lineMinutes"]
    base_minutes_arr = npz["baseMinutes"]
    base_scores_arr = npz["baseScores"]
    profiles = {row["caseKey"]: cd.profile_from_json(row["profile"])
                for row in read_jsonl(directory / "profiles.jsonl")}
    for i in fold_b_usable:
        row = cases[i]
        base_lines = _arrays_to_lines(counts_arr[i], line_minutes_arr[i])
        base_minutes = base_minutes_arr[i]
        profile = profiles[row["caseKey"]]
        weight = float(row["weight"])
        oof_weights.append(weight)
        actual_min = float(row["actualMinutes"])
        actual_fpts = float(row["actualFpts"])
        arm_factors = {
            "raw": 1.0,
            "pooled": pooled_a,
            "partially_pooled": oof_partial_factor(row["strata"]["cell"]),
            "task2_dispersion_1p5": cd.TASK2_FIXED_FACTOR,
        }
        for arm, factor in arm_factors.items():
            if abs(factor - 1.0) < 1e-12:
                scores = base_scores_arr[i]
                minutes = base_minutes
            else:
                result = cd.transform_draws(
                    base_lines, base_minutes, profile, factor,
                    seed=int(row["seed"]), base_scores=base_scores_arr[i])
                scores = result["scores"]
                minutes = result["minutes"]
            metrics = cd.full_metrics_for_draws(
                scores, minutes, actual_fpts, actual_min)
            oof_metrics[arm].append(metrics)
    oof = {"cases": len(fold_b_usable), "weightSum": float(sum(oof_weights))}
    for arm, rows in oof_metrics.items():
        oof[arm] = cd.aggregate_metrics(rows, oof_weights)

    params = {
        "schemaVersion": "prospective-2027-dispersion-params-1",
        "modelVersion": cd.MODEL_VERSION,
        "generatedAtUtc": _iso_now(),
        "fitLabel": FIT_LABEL,
        "fitConfig": FIT_CONFIG,
        "foldSplitDate": FIT_FOLD_SPLIT_DATE,
        "fitCutoffUtc": FIT_CUTOFF_UTC,
        "primary": primary,
        "restGapSensitivity": rest_gap,
        "arms": ARMS,
        "fitFoldMetrics": {"inSample": in_sample, "oofFoldB": oof},
        "fitBase": {
            "cases": len(cases),
            "usableCases": int(npz["usable"].sum()),
            "zeroDispersionCases": int(sum(
                1 for i in usable_idx if cases[i]["zeroDispersion"])),
            "artifactSha256": run_info["baseSha256"],
        },
        "inputs": {
            "database": {"path": str(DEFAULT_DB), "sha256": sha256_file(DEFAULT_DB)},
            "script": {"path": str(Path(__file__).resolve()),
                       "sha256": sha256_file(Path(__file__).resolve())},
            "sourceHashes": {route: sha256_file(path) for route, path in (
                ("fitBase", directory / "base.npz"),
                ("fitCases", directory / "cases.jsonl"),
            )},
        },
    }
    write_json(directory / "params.json", params)
    print(f"[fit] pooled d={primary['pooledFactor']:.2f} "
          f"selected k={primary['selectedShrinkageK']:.0f} "
          f"(foldB OOF raw={oof['raw']['fptsCrps']+oof['raw']['minutesCrps']:.4f} "
          f"pooled={oof['pooled']['fptsCrps']+oof['pooled']['minutesCrps']:.4f} "
          f"partial={oof['partially_pooled']['fptsCrps']+oof['partially_pooled']['minutesCrps']:.4f}) "
          f"elapsed={round(time.perf_counter()-started,1)}s", flush=True)
    return params


# ---------------------------------------------------------------------------
# Base-draw reconstruction
# ---------------------------------------------------------------------------


def _arrays_to_lines(counts_row: np.ndarray, minutes_row: np.ndarray) -> list[dict]:
    lines = []
    fields = cd.LINE_FIELDS[:-1]
    for index in range(len(minutes_row)):
        line = {field: int(counts_row[index, column])
                for column, field in enumerate(fields)}
        line["min"] = float(minutes_row[index])
        lines.append(line)
    return lines


# ---------------------------------------------------------------------------
# Analyze stage
# ---------------------------------------------------------------------------

STRATUM_TABLES = (
    ("leadBin", ("near", "mid", "far")),
    ("roleBin", ("low", "mid", "high")),
    ("historyBin", ("thin", "medium", "deep")),
    ("restGapBin", ("short", "medium", "long")),
)
TAIL_NAMES = (
    "fptsBelow10", "fptsAbove90", "fptsBelow05", "fptsAbove95",
    "minutesBelow10", "minutesAbove90", "minutesBelow05", "minutesAbove95",
)
MAIN_METRIC_NAMES = (
    "fptsCrps", "minutesCrps", "fptsMedianMae", "fptsCoverage50",
    "fptsCoverage80",
    "fptsWidth50", "fptsWidth80", "meanBrier",
    "minutesMedianMae", "minutesCoverage50", "minutesCoverage80",
    "minutesWidth50", "minutesWidth80", *TAIL_NAMES,
)


def _factor_diagnostics(arm: str, factor: float, resolution: dict | None,
                        bounds=(0.5, 58.0)) -> dict:
    return {"factor": float(factor), "variant": arm, "resolution": resolution or {},
            "bounds": list(bounds)}


def _arm_metrics(rows: list[dict], weights: list[float]) -> dict:
    """Weighted metric aggregate for one arm over a subset of cases."""
    return cd.aggregate_metrics(rows, weights, names=list(MAIN_METRIC_NAMES))


def _paired_contrast(case_rows_left: dict[str, dict], case_rows_right: dict[str, dict],
                     weights: dict[str, float], keys: list[str],
                     metric: str) -> dict:
    diffs = []
    ws = []
    for key in keys:
        left = case_rows_left.get(key)
        right = case_rows_right.get(key)
        if left is None or right is None:
            continue
        diffs.append(float(left[metric]) - float(right[metric]))
        ws.append(float(weights.get(key, 0.0)))
    if not diffs:
        return {"n": 0, "delta": None}
    diffs_arr = np.asarray(diffs)
    ws_arr = np.asarray(ws)
    total = ws_arr.sum()
    return {"n": len(diffs), "delta": float((diffs_arr * ws_arr).sum() / total)}


def analyze_slice(slice_name: str, *, workers: int = 2,
                  write_store: bool = True, reset_store: bool = False) -> dict:
    started = time.perf_counter()
    params_path = EVIDENCE / "fit" / "params.json"
    params = read_json(params_path)
    primary = params["primary"]
    rest_gap = params["restGapSensitivity"]
    directory = EVIDENCE / slice_name
    npz, cases, profiles = _load_base_artifacts(directory)
    run_info = read_json(directory / "run.json")
    bounds = tuple(primary["bounds"])
    counts_arr = npz["counts"]
    line_minutes_arr = npz["lineMinutes"]
    base_minutes_arr = npz["baseMinutes"]
    base_scores_arr = npz["baseScores"]
    usable_arr = npz["usable"]

    # Environment cases/outcomes for the shared evaluation runner.
    config = DIAGNOSTIC_SLICES[slice_name]
    env = _load_cases(config["blocks"], config["target_start"],
                      config["target_end"], config["lead_offsets"])
    env_by_key = {case["caseKey"]: case for case in env.cases}
    eval_cases = []
    outcomes = {}
    for row in cases:
        case = env_by_key.get(row["caseKey"])
        if case is None:
            raise KeyError(f"case missing from envelope: {row['caseKey']}")
        copied = dict(case)
        copied["caseWeight"] = float(row["weight"])
        eval_cases.append(copied)
        outcome = env.outcome_for(case)
        if outcome is not None:
            outcomes[case["playerGameKey"]] = outcome

    # Per-case variant transforms.
    arm_case_metrics: dict[str, dict[str, dict]] = {arm: {} for arm in ARMS}
    arm_case_draws: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        arm: {} for arm in ARMS}
    arm_diagnostics: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    arm_weights: list[float] = []
    arm_meta: list[dict] = []
    arm_factors: dict[str, dict[str, float]] = {arm: {} for arm in ARMS}
    rescoring: dict[str, dict] = {}
    for arm in ARMS:
        rescoring[arm] = {"checkedDraws": 0, "invalidLines": 0,
                          "outOfBoundsMinutes": 0, "maxAbsDiff": 0.0,
                          "withinTolerance": True, "failures": []}
    transform_cache_stats = {"transforms": 0}
    for index, row in enumerate(cases):
        if not bool(usable_arr[index]):
            continue
        base_lines = _arrays_to_lines(counts_arr[index], line_minutes_arr[index])
        base_minutes = base_minutes_arr[index]
        base_scores = base_scores_arr[index]
        profile = profiles[row["caseKey"]]
        seed = int(row["seed"])
        weight = float(row["weight"])
        actual_min = float(row["actualMinutes"])
        actual_fpts = float(row["actualFpts"])
        strata = row["strata"]
        arm_weights.append(weight)
        arm_meta.append(row)
        # Unique factors for this case across arms.
        resolved = {}
        for arm in ARMS:
            if arm == "raw":
                resolved[arm] = {"factor": 1.0, "source": "raw", "cell": None,
                                 "shrinkWeight": 0.0}
            elif arm == "pooled":
                resolved[arm] = cd.factor_for_strata(primary, strata, variant="pooled")
            elif arm == "partially_pooled":
                resolved[arm] = cd.factor_for_strata(
                    primary, strata, variant="partially_pooled")
            elif arm == "partially_pooled_rest_gap":
                resolved[arm] = cd.factor_for_strata(
                    rest_gap, strata, variant="partially_pooled_rest_gap")
            elif arm == "task2_dispersion_1p5":
                resolved[arm] = cd.factor_for_strata(
                    primary, strata, variant="task2_fixed")
            else:
                raise ValueError(arm)
        unique: dict[float, dict] = {}
        for arm in ARMS:
            factor = round(float(resolved[arm]["factor"]), 6)
            arm_factors[arm][row["caseKey"]] = factor
            if factor not in unique:
                if abs(factor - 1.0) < 1e-12:
                    result = {
                        "lines": base_lines, "minutes": base_minutes,
                        "scores": base_scores, "factor": 1.0,
                        "center": float(np.median(base_minutes)),
                        "baseMedian": float(np.median(base_minutes)),
                        "newMedian": float(np.median(base_minutes)),
                        "medianShift": 0.0, "absMedianShift": 0.0,
                        "baseMin": float(base_minutes.min()),
                        "baseMax": float(base_minutes.max()),
                        "newMin": float(base_minutes.min()),
                        "newMax": float(base_minutes.max()),
                        "baseRange": float(base_minutes.max() - base_minutes.min()),
                        "zeroDispersion": bool(row["zeroDispersion"]),
                        "lowerBoundDraws": 0, "upperBoundDraws": 0,
                        "lowerClippedDraws": 0, "upperClippedDraws": 0,
                        "baseLowerBoundDraws": int(np.sum(base_minutes <= bounds[0] + 1e-9)),
                        "baseUpperBoundDraws": int(np.sum(base_minutes >= bounds[1] - 1e-9)),
                        "resimulated": False, "bounds": list(bounds),
                        "drawCount": int(len(base_minutes)),
                    }
                else:
                    result = cd.transform_draws(
                        base_lines, base_minutes, profile, factor, seed=seed,
                        bounds=bounds, center=float(np.median(base_minutes)),
                        base_scores=base_scores)
                    transform_cache_stats["transforms"] += 1
                unique[factor] = result
        for arm in ARMS:
            factor = round(float(resolved[arm]["factor"]), 6)
            result = unique[factor]
            metrics = cd.full_metrics_for_draws(
                result["scores"], result["minutes"], actual_fpts, actual_min)
            arm_case_metrics[arm][row["caseKey"]] = metrics
            arm_case_draws[arm][row["caseKey"]] = (
                np.asarray(result["scores"], dtype=np.float64),
                np.asarray(result["minutes"], dtype=np.float64))
            arm_diagnostics[arm].append({
                "caseKey": row["caseKey"], "factor": factor,
                "medianShift": result["medianShift"],
                "absMedianShift": result["absMedianShift"],
                "lowerBoundDraws": result["lowerBoundDraws"],
                "upperBoundDraws": result["upperBoundDraws"],
                "lowerClippedDraws": result["lowerClippedDraws"],
                "upperClippedDraws": result["upperClippedDraws"],
                "baseLowerBoundDraws": result.get("baseLowerBoundDraws", 0),
                "baseUpperBoundDraws": result.get("baseUpperBoundDraws", 0),
                "newMin": result["newMin"], "newMax": result["newMax"],
                "zeroDispersion": bool(row["zeroDispersion"]),
                "drawCount": result["drawCount"],
                "source": resolved[arm]["source"],
                "cell": resolved[arm]["cell"],
                "shrinkWeight": resolved[arm]["shrinkWeight"],
            })
            # Exact rescoring audit: validate and rescore every draw.
            if arm == "raw":
                check = cd.verify_rescoring(base_lines, base_scores)
            else:
                check = cd.verify_rescoring(result["lines"], result["scores"])
            acc = rescoring[arm]
            acc["checkedDraws"] += check["checkedDraws"]
            acc["invalidLines"] += check["invalidLines"]
            acc["outOfBoundsMinutes"] += check["outOfBoundsMinutes"]
            acc["maxAbsDiff"] = max(acc["maxAbsDiff"], check["maxAbsDiff"])
            acc["withinTolerance"] = bool(acc["withinTolerance"] and check["withinTolerance"])
            if check["failures"] and len(acc["failures"]) < 10:
                acc["failures"].extend(check["failures"])

    weights = arm_weights
    keys = [row["caseKey"] for row in arm_meta]
    weights_by_key = {row["caseKey"]: float(row["weight"]) for row in arm_meta}

    def subset_keys(predicate) -> list[str]:
        return [row["caseKey"] for row in arm_meta if predicate(row)]

    # Overall arm table.
    overall = {}
    for arm in ARMS:
        rows = [arm_case_metrics[arm][key] for key in keys]
        table = _arm_metrics(rows, weights)
        table["transform"] = cd.aggregate_variant_diagnostics(
            [diag for diag in arm_diagnostics[arm]], weights)
        overall[arm] = table

    # Paired contrasts (outcome-weighted difference; negative is better).
    contrasts = {}
    for metric in ("fptsCrps", "minutesCrps", "meanBrier", "minutesCoverage80",
                   "fptsCoverage80", "minutesWidth80", "fptsWidth80"):
        row = {}
        for left, right in (("pooled", "raw"),
                            ("partially_pooled", "pooled"),
                            ("partially_pooled", "raw"),
                            ("partially_pooled_rest_gap", "partially_pooled"),
                            ("task2_dispersion_1p5", "raw")):
            row[f"{left}_minus_{right}"] = _paired_contrast(
                arm_case_metrics[left], arm_case_metrics[right],
                weights_by_key, keys, metric)
        contrasts[metric] = row

    # Stratified tables.
    by_stratum: dict[str, dict] = {}
    for field, labels in STRATUM_TABLES:
        table: dict[str, dict] = {}
        for label in labels:
            sub_keys = subset_keys(lambda row, f=field, l=label: str(row["strata"].get(f)) == l)
            sub_weights = [weights_by_key[key] for key in sub_keys]
            entry = {"cases": len(sub_keys),
                     "outcomes": len({row["playerGameKey"] for row in arm_meta
                                      if row["caseKey"] in set(sub_keys)}),
                     "weightSum": float(sum(sub_weights)),
                     "arms": {}}
            for arm in ARMS:
                rows = [arm_case_metrics[arm][key] for key in sub_keys]
                entry["arms"][arm] = _arm_metrics(rows, sub_weights)
                if arm in ("partially_pooled", "partially_pooled_rest_gap"):
                    factors = [arm_factors[arm][key] for key in sub_keys]
                    entry[arm + "Factors"] = {
                        "distinct": len(set(factors)),
                        "meanFactor": float(np.mean(factors)) if factors else None,
                    }
            table[label] = entry
        by_stratum[field] = table
    # Derived near-tip vs multi-day split (lead <= 48h vs > 48h).
    near_keys = subset_keys(lambda row: (row["strata"].get("leadHours") or 1e9) <= 48.0)
    multi_keys = subset_keys(lambda row: (row["strata"].get("leadHours") or 0) > 48.0)
    near_vs_multi = {}
    for name, sub_keys in (("nearTip_le48h", near_keys), ("multiDay_gt48h", multi_keys)):
        sub_weights = [weights_by_key[key] for key in sub_keys]
        entry = {"cases": len(sub_keys),
                 "outcomes": len({row["playerGameKey"] for row in arm_meta
                                  if row["caseKey"] in set(sub_keys)}),
                 "arms": {}}
        for arm in ARMS:
            entry["arms"][arm] = _arm_metrics(
                [arm_case_metrics[arm][key] for key in sub_keys], sub_weights)
        near_vs_multi[name] = entry

    # Sparse buckets: cells with few diagnostic outcomes, and fallback usage.
    cell_counts = Counter(row["strata"]["cell"] for row in arm_meta)
    sparse_threshold = 20
    sparse_cells = sorted([cell for cell, count in cell_counts.items()
                           if count < sparse_threshold])
    sparse_keys = subset_keys(lambda row: row["strata"]["cell"] in set(sparse_cells))
    non_sparse_keys = subset_keys(lambda row: row["strata"]["cell"] not in set(sparse_cells))
    sparse_buckets = {
        "thresholdOutcomes": sparse_threshold,
        "cells": [],
        "sparseSummary": {},
        "nonSparseSummary": {},
        "fallbackCases": {
            arm: int(sum(1 for diag in arm_diagnostics[arm]
                         if diag["source"] in ("pooled_fallback",)))
            for arm in ARMS},
    }
    for cell in sorted(cell_counts):
        fit_row = (primary.get("cellFactors") or {}).get(cell, {})
        sparse_buckets["cells"].append({
            "cell": cell,
            "diagnosticCases": int(cell_counts[cell]),
            "diagnosticOutcomes": int(cell_counts[cell]),
            "fitCases": int(fit_row.get("nCases", 0)),
            "fitOutcomes": int(fit_row.get("nOutcomes", 0)),
            "rawFactor": fit_row.get("rawFactor"),
            "finalFactor": fit_row.get("factor"),
            "shrinkWeight": fit_row.get("shrinkWeight"),
            "fallbackPooled": fit_row.get("fallbackPooled", True),
            "sparse": bool(cell_counts[cell] < sparse_threshold),
        })
    for name, sub_keys in (("sparseSummary", sparse_keys),
                           ("nonSparseSummary", non_sparse_keys)):
        sub_weights = [weights_by_key[key] for key in sub_keys]
        entry = {"cases": len(sub_keys),
                 "outcomes": len({row["playerGameKey"] for row in arm_meta
                                  if row["caseKey"] in set(sub_keys)}),
                 "arms": {}}
        for arm in ARMS:
            entry["arms"][arm] = _arm_metrics(
                [arm_case_metrics[arm][key] for key in sub_keys], sub_weights)
        sparse_buckets[name] = entry
    sparse_buckets["sparseFactorSummary"] = {
        "partially_pooled": {
            "distinctFactors": len({arm_factors["partially_pooled"][key] for key in sparse_keys}),
            "meanShrinkWeight": float(np.mean([
                d["shrinkWeight"] for d in arm_diagnostics["partially_pooled"]
                if d["caseKey"] in set(sparse_keys)])) if sparse_keys else None,
        },
    }

    # Zero / near-zero dispersion.
    zero_keys = subset_keys(lambda row: float(row.get("baseRange", 0.0)) <= 1e-9)
    near_zero_keys = subset_keys(lambda row: 1e-9 < float(row.get("baseRange", 0.0)) <= 0.25)
    zero_dispersion = {
        "zeroDispersionCases": len(zero_keys),
        "nearZeroDispersionCases_le0_25min": len(near_zero_keys),
        "zeroDispersionOutcomes": len({row["playerGameKey"] for row in arm_meta
                                       if row["caseKey"] in set(zero_keys)}),
        "arms": {},
    }
    for name, sub_keys in (("zeroDispersion", zero_keys),
                           ("nearZeroDispersion", near_zero_keys)):
        sub_weights = [weights_by_key[key] for key in sub_keys]
        entry = {}
        for arm in ARMS:
            entry[arm] = _arm_metrics(
                [arm_case_metrics[arm][key] for key in sub_keys], sub_weights)
        zero_dispersion[name] = entry

    # Minute caps / bounds audit.
    minute_caps = {}
    for arm in ARMS:
        diags = arm_diagnostics[arm]
        agg = cd.aggregate_variant_diagnostics(diags, weights)
        capped_keys = [d["caseKey"] for d in diags
                       if d["lowerBoundDraws"] or d["upperBoundDraws"]]
        capped_weights = [weights_by_key[key] for key in capped_keys]
        agg["cappedCases"] = len(capped_keys)
        agg["cappedCaseMetrics"] = {
            arm_name: _arm_metrics(
                [arm_case_metrics[arm_name][key] for key in capped_keys],
                capped_weights)
            for arm_name in ("raw", arm)}
        agg["maxAbsMedianShiftCase"] = max(
            (abs(float(d["medianShift"])), d["caseKey"]) for d in diags
        ) if diags else None
        agg["medianShiftDistribution"] = {
            "positive": sum(1 for d in diags if float(d["medianShift"]) > 1e-9),
            "negative": sum(1 for d in diags if float(d["medianShift"]) < -1e-9),
            "zero": sum(1 for d in diags if abs(float(d["medianShift"])) <= 1e-9),
        }
        minute_caps[arm] = agg
    # Base-draw bound contact.
    base_caps = {
        "casesWithBaseLowerBoundDraws": int(sum(
            1 for row in arm_meta if int(row.get("baseMin") is not None and
                                         float(row.get("baseMin", 9)) <= bounds[0] + 1e-9))),
        "casesWithBaseUpperBoundDraws": int(sum(
            1 for row in arm_meta if int(row.get("baseMax") is not None and
                                         float(row.get("baseMax", 0)) >= bounds[1] - 1e-9))),
        "casesWithBaseAbove48Draws": int(sum(
            1 for row in arm_meta if bool(row.get("overtime", {}).get("baseMinutesAbove48")))),
        "maxBaseMinutes": max(float(row.get("baseMax") or 0.0) for row in arm_meta),
        "maxBaseAbove48Draws": max(int(row.get("baseAbove48Draws", 0)) for row in arm_meta),
    }

    # Overtime audit.
    overtime_audit = {}
    for name, predicate in (
        ("overtimeTriggerCohort", lambda row: bool(row.get("cohorts", {}).get("overtimeTrigger"))),
        ("nonOvertimeTriggerCohort", lambda row: not bool(row.get("cohorts", {}).get("overtimeTrigger"))),
        ("originKnownOtTendency", lambda row: bool(row.get("overtime", {}).get("originKnownOtTendency"))),
        ("baseDrawsAbove48", lambda row: bool(row.get("overtime", {}).get("baseMinutesAbove48"))),
    ):
        sub_keys = subset_keys(predicate)
        sub_weights = [weights_by_key[key] for key in sub_keys]
        entry = {"cases": len(sub_keys),
                 "outcomes": len({row["playerGameKey"] for row in arm_meta
                                  if row["caseKey"] in set(sub_keys)}),
                 "meanActualMinutes": float(np.mean([
                     float(row["actualMinutes"]) for row in arm_meta
                     if row["caseKey"] in set(sub_keys)])) if sub_keys else None,
                 "arms": {}}
        for arm in ARMS:
            entry["arms"][arm] = _arm_metrics(
                [arm_case_metrics[arm][key] for key in sub_keys], sub_weights)
        overtime_audit[name] = entry

    # Rest gap vs forecast lead distinction.
    lead_rest_crosstab = {}
    for lead in ("near", "mid", "far"):
        row = {}
        for rest in ("short", "medium", "long"):
            row[rest] = int(sum(1 for m in arm_meta
                                if m["strata"].get("leadBin") == lead
                                and m["strata"].get("restGapBin") == rest))
        lead_rest_crosstab[lead] = row
    lead_hours = np.asarray([m["strata"].get("leadHours") or np.nan for m in arm_meta], dtype=float)
    rest_gaps = np.asarray([m["strata"].get("restDaysGap") if m["strata"].get("restDaysGap") is not None else np.nan
                            for m in arm_meta], dtype=float)
    mask = np.isfinite(lead_hours) & np.isfinite(rest_gaps)
    lead_rest = {
        "definition": (
            "leadHours = actual replay tipoff minus origin (hours); rest_days_gap "
            "= target date minus last prior played game date (days, as known at "
            "origin).  rest_days_gap is mechanically >= the lead window, so it "
            "mixes forecast lead with days between games; leadHours is the "
            "forecast-lead stratifier used by the primary partially pooled arm."),
        "crosstabLeadBinRestGapBin": lead_rest_crosstab,
        "pearsonCorrelation": float(np.corrcoef(lead_hours[mask], rest_gaps[mask])[0, 1])
        if mask.sum() > 2 else None,
        "leadHoursQuantiles": [float(x) for x in np.quantile(lead_hours, [0, 0.25, 0.5, 0.75, 1])],
        "restDaysGapQuantiles": [float(x) for x in np.nanquantile(rest_gaps, [0, 0.25, 0.5, 0.75, 1])],
        "restGapSensitivity": {
            "pooledFactor": rest_gap["pooledFactor"],
            "selectedShrinkageK": rest_gap["selectedShrinkageK"],
            "cellFactors": {cell: {"rawFactor": row["rawFactor"],
                                   "factor": row["factor"],
                                   "nOutcomes": row["nOutcomes"],
                                   "shrinkWeight": row["shrinkWeight"]}
                            for cell, row in sorted(rest_gap["cellFactors"].items())},
        },
    }

    # Fit summary (development fold) for the report.
    fit_summary = {
        "fitLabel": params.get("fitLabel"),
        "fitConfig": params.get("fitConfig"),
        "foldSplitDate": params.get("foldSplitDate"),
        "fitCutoffUtc": params.get("fitCutoffUtc"),
        "pooledFactor": primary["pooledFactor"],
        "pooledFactorFoldA": primary["pooledFactorFoldA"],
        "pooledFactorFoldB": primary["pooledFactorFoldB"],
        "selectedShrinkageK": primary["selectedShrinkageK"],
        "oosSelection": primary["oof"]["shrinkageSelection"],
        "oofSelected": primary["oof"]["selected"],
        "oofRawCellFoldA": primary["oof"]["rawCellFoldA"],
        "oofPooledFoldA": primary["oof"]["pooledFoldA"],
        "cellFactors": primary["cellFactors"],
        "rawCellSelectionFoldA": primary["rawCellSelectionFoldA"],
        "fitFoldMetrics": params.get("fitFoldMetrics"),
        "fitBase": params.get("fitBase"),
    }

    # Coverage from scorecard / evaluation results is attached below.
    analysis = {
        "schemaVersion": "prospective-2027-dispersion-analysis-1",
        "modelVersion": cd.MODEL_VERSION,
        "slice": slice_name,
        "label": config["label"],
        "description": config["description"],
        "generatedAtUtc": _iso_now(),
        "arms": ARMS,
        "controlArm": CONTROL_ARM,
        "candidateArms": CANDIDATE_ARMS,
        "caseCount": len(cases),
        "usableCaseCount": int(usable_arr.sum()),
        "distinctOutcomesAll": len({row["playerGameKey"] for row in cases}),
        "distinctOutcomesUsable": len({row["playerGameKey"] for row in arm_meta}),
        "weightSum": float(sum(weights)),
        "isoWeeks": sorted({pe.iso_week(str(row["targetDate"])) for row in arm_meta}),
        "overall": overall,
        "contrasts": contrasts,
        "byStratum": by_stratum,
        "nearTipVsMultiDay": near_vs_multi,
        "sparseBuckets": sparse_buckets,
        "zeroDispersion": zero_dispersion,
        "minuteCaps": minute_caps,
        "baseCaps": base_caps,
        "overtime": overtime_audit,
        "leadVsRestGap": lead_rest,
        "fitSummary": fit_summary,
        "rescoringAudit": rescoring,
        "transformCache": transform_cache_stats,
        "evaluationWeights": (
            "each distinct player-game outcome has total weight 1; origins of "
            "the same outcome are weighted equally (1/n_origins)"),
        "inputs": {
            "params": {"path": str(params_path), "sha256": sha256_file(params_path)},
            "base": {"path": str(directory / "base.npz"),
                     "sha256": run_info["baseSha256"]},
            "script": {"path": str(Path(__file__).resolve()),
                       "sha256": sha256_file(Path(__file__).resolve())},
        },
    }

    env_cases = eval_cases
    outcome_map = outcomes
    if write_store:
        store_dir = EVIDENCE / ("store" if slice_name == "diagnostic_repeat"
                                else f"store-{slice_name}")
        if reset_store and store_dir.exists():
            resolved = store_dir.resolve()
            if EVIDENCE.resolve() not in resolved.parents:
                raise RuntimeError(f"refusing to reset store outside evidence dir: {resolved}")
            shutil.rmtree(store_dir)
        source_hashes = {key: value for key, value in
                         (env.manifest.get("sourceHashes") or {}).items()}
        source_hashes["fitParams"] = sha256_file(params_path)
        source_hashes["fitBase"] = sha256_file(EVIDENCE / "fit" / "base.npz")
        source_hashes["diagnosticBase"] = run_info["baseSha256"]
        fit_hashes = {
            arm: {"sha256": sha256_file(params_path),
                  "cutoffUtc": FIT_CUTOFF_UTC}
            for arm in ARMS
        }
        manifest = pe.retrospective_manifest(
            ARMS, protocol_id="prospective-2027-part-2-task-4-dispersion",
            name="Part II.4 role- and lead-aware minutes dispersion diagnostic",
            version=1,
            artifact_versions={arm: f"{cd.MODEL_VERSION}:{slice_name}" for arm in ARMS},
            source_hashes=source_hashes or None,
            fit_hashes=fit_hashes,
            draw_count=oe.DRAW_COUNT)
        case_by_key = {case["caseKey"]: case for case in eval_cases}
        records = []
        for row in cases:
            case = case_by_key[row["caseKey"]]
            for arm in ARMS:
                if row["caseKey"] not in arm_case_draws[arm]:
                    records.append(pe.build_retrospective_record(
                        manifest, case, arm, None, None,
                        model_version=cd.MODEL_VERSION,
                        source="implementation/prospective-2027/part-2-task-4/run_diagnostic.py",
                        fit_cutoff=FIT_CUTOFF_UTC, status="abstained",
                        reason="HMM_CURRENT_UNAVAILABLE",
                        calibration={"applied": False,
                                     "reason": "hmm_current base forecast unavailable"},
                        extra_provenance={"slice": slice_name,
                                          "forecastVariant": arm}))
                    continue
                scores, minutes = arm_case_draws[arm][row["caseKey"]]
                factor_info = None
                if arm == "pooled":
                    factor_info = {"factor": float(primary["pooledFactor"]),
                                   "source": "pooled"}
                elif arm == "partially_pooled":
                    factor_info = cd.factor_for_strata(
                        primary, row["strata"], variant="partially_pooled")
                elif arm == "partially_pooled_rest_gap":
                    factor_info = cd.factor_for_strata(
                        rest_gap, row["strata"], variant="partially_pooled_rest_gap")
                elif arm == "task2_dispersion_1p5":
                    factor_info = {"factor": cd.TASK2_FIXED_FACTOR,
                                   "source": "task2_fixed"}
                else:
                    factor_info = {"factor": 1.0, "source": "raw"}
                records.append(pe.build_retrospective_record(
                    manifest, case, arm, scores, minutes,
                    model_version=cd.MODEL_VERSION,
                    source="implementation/prospective-2027/part-2-task-4/run_diagnostic.py",
                    fit_cutoff=FIT_CUTOFF_UTC,
                    calibration={
                        "applied": arm != "raw",
                        "method": "role_lead_aware_dispersion",
                        "variant": arm,
                        "factorInfo": factor_info,
                        "bounds": list(bounds),
                        "center": "issued base median minutes",
                    },
                    extra_provenance={
                        "slice": slice_name,
                        "forecastVariant": arm,
                        "leadHours": row["strata"].get("leadHours"),
                        "leadBin": row["strata"].get("leadBin"),
                        "roleBin": row["strata"].get("roleBin"),
                        "historyBin": row["strata"].get("historyBin"),
                        "cell": row["strata"].get("cell"),
                        "fitCutoffBasis": "fit fold target dates 2026-03-20..2026-03-29; "
                                          "all fit origins <= 2026-03-28T12:00Z",
                    }))
        pc.append_forecast_records(store_dir, records, manifest=manifest)
        scorecard = pe.evaluate_store(
            store_dir, env_cases, outcome_map,
            control_arm=CONTROL_ARM, candidate_arms=CANDIDATE_ARMS)
        scorecard_dir = EVIDENCE / ("scorecard" if slice_name == "diagnostic_repeat"
                                    else f"scorecard-{slice_name}")
        pe.write_scorecard(scorecard, directory=scorecard_dir)
        analysis["store"] = {
            "path": str(store_dir),
            "manifestSha256": sha256_file(store_dir / "manifest.json")
            if (store_dir / "manifest.json").exists() else None,
            "records": len(records),
            "scorecard": str(scorecard_dir / "scorecard.json"),
            "scorecardSha256": sha256_file(scorecard_dir / "scorecard.json"),
        }
        analysis["coverage"] = {
            arm: scorecard["coverage"][arm] for arm in ARMS
            if arm in scorecard.get("coverage", {})
        }
        analysis["scorecardTables"] = str(scorecard_dir / "scorecard-tables.md")
        analysis["scorecardContrasts"] = scorecard.get("contrasts")
        analysis["scorecardByBlock"] = scorecard.get("byBlock")
    else:
        raise RuntimeError("the bounded diagnostic requires the contract store "
                           "for shared-runner scoring; pass write_store=True")
    analysis_path = EVIDENCE / f"analysis-{slice_name}.json"
    write_json(analysis_path, analysis)
    print(f"[analyze:{slice_name}] cases={len(cases)} usable={int(usable_arr.sum())} "
          f"elapsed={round(time.perf_counter()-started,1)}s", flush=True)
    return analysis


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit_parser = sub.add_parser("fit", help="generate fit-fold base draws and fit parameters")
    fit_parser.add_argument("--workers", type=int, default=2)
    fit_parser.add_argument("--limit-outcomes", type=int, default=0)
    fit_parser.add_argument("--target-start", default=None)
    fit_parser.add_argument("--target-end", default=None)
    diag_parser = sub.add_parser("diag", help="generate diagnostic-slice base draws")
    diag_parser.add_argument("--slice", choices=sorted(DIAGNOSTIC_SLICES),
                             default="diagnostic_repeat")
    diag_parser.add_argument("--workers", type=int, default=2)
    diag_parser.add_argument("--limit-outcomes", type=int, default=None,
                             help="override the slice outcome sample size (0 = all)")
    analyze_parser = sub.add_parser("analyze", help="apply variants, store and audit")
    analyze_parser.add_argument("--slice", choices=sorted(DIAGNOSTIC_SLICES),
                                default="diagnostic_repeat")
    analyze_parser.add_argument("--reset-store", action="store_true")
    analyze_parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.command == "fit":
        run_fit_stage(workers=args.workers, limit_outcomes=args.limit_outcomes,
                      target_start=args.target_start, target_end=args.target_end)
    elif args.command == "diag":
        _generate(args.slice, mode="diag", workers=args.workers,
                  limit_outcomes=args.limit_outcomes)
    elif args.command == "analyze":
        analyze_slice(args.slice, workers=args.workers, write_store=True,
                      reset_store=args.reset_store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
