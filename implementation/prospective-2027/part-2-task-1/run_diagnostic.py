#!/usr/bin/env python3
"""Part II.1 comparable-player opening-role prior: fit, tuning and diagnostic.

Stages
------
fit        Fit the broad parent prior + challenger prior artifact for four
           chronological cutoffs (two development folds, final-validation and
           diagnostic-repeat diagnostic fits) from the read-only Task 2 replay
           database and the archived static bio fields.
tune       Learn effective sample-size shrinkage (kappaMinutes,
           kappaRateMinutes, kappaConversionAttempts, coldStartSigmaScale) on
           the earlier development folds (out-of-fold prior cutoffs) through
           the same simulator used for the diagnostic.
diagnostic Run the bounded retrospective diagnostic on the Task 2 envelope:
           final_validation + diagnostic_repeat R1 cases (cohort-enriched for
           verified debuts and first-through-fifth appearances, plus a
           deterministic hash sample and all missing-bio cases), both arms
           through oe.simulate_profile with 320 aligned draws and the same case
           seed, contract store, scorecard, retained controls, cohort and
           minutes-calibration tables, audit and leakage checks.

All blocks are already-inspected retrospective blocks: development is used
for fitting/tuning only; final_validation and diagnostic_repeat are labelled
diagnostic.  Every forecast record is a ``retrospective_diagnostic`` and no
result here qualifies an arm for release.

Fix 5 prior-update-rule versioning: the archived v1 evidence in this directory
was produced with ``online-role-eval-1`` (rule ``v1_double_empty``, which
double-counted the prior for zero-history profiles).  This driver therefore
defaults to ``--prior-update-rule v1_double_empty`` so ``--stage diagnostic``
on the existing evidence directory reproduces the archived store/scorecards;
pass ``--prior-update-rule v2_single_empty`` (with a new ``--evidence-dir``,
e.g. ``fix5-prior/v2-evidence``) for a corrected rerun under
``online-role-eval-2``.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_prior as cp  # noqa: E402
from model import online_role_eval as oe  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402
from model import replay_origin as ro  # noqa: E402

EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-1"
PRIORS_DIR = EVIDENCE_DIR / "priors"
STORE_DIR = EVIDENCE_DIR / "store"
SCORECARD_DIR = EVIDENCE_DIR / "scorecard"
CONTROLS_SCORECARD_DIR = EVIDENCE_DIR / "scorecard-with-controls"
# Fix 5: default to the archived v1 rule so this driver reproduces the
# evidence in this directory; ``--prior-update-rule v2_single_empty`` (with a
# separate ``--evidence-dir``) runs the corrected prior-once rule.
RUN_PRIOR_UPDATE_RULE = oe.LEGACY_PRIOR_UPDATE_RULE
DB_PATH = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
BIOS_PATH = ROOT / "data/eval/20261230/online-role-updates/player-bios/bios.jsonl.gz"
TUNING_PATH = ROOT / "implementation/evaluation-run-20261230/online-role-updates/tuning.json"
LABELS_PATH = ROOT / "implementation/evaluation-run-20261230/online-role-updates/scorecard/case-labels.jsonl.gz"
CASES_PATH = ROOT / "data/eval/20261230/online-role-updates/cases/cases.jsonl.gz"

SAMPLE_SEED = "part-2-task-1"
TARGET_SLICE_CASES = 1500
TUNE_RETURN_OUTCOMES = 60
TUNE_OTHER_OUTCOMES = 60
TUNE_BAND_FRACTION = 0.005
FINAL_FILL = 250
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261220

# Chronological folds.  Every prior fit uses rows strictly before ``cutoff``
# and is therefore earlier than the earliest origin of the cases it scores.
FOLDS = {
    "dev_early": {
        "cutoff": "2025-11-15",
        "fitOrigin": "2025-11-15T12:00:00+00:00",
        "targetStart": "2025-11-22",
        "targetEnd": "2025-12-13",
        "block": "development",
        "role": "development",
    },
    "dev_late": {
        "cutoff": "2025-12-07",
        "fitOrigin": "2025-12-07T12:00:00+00:00",
        "targetStart": "2025-12-14",
        "targetEnd": "2026-01-15",
        "block": "development",
        "role": "development",
    },
    "final_validation": {
        "cutoff": "2026-10-14",
        "fitOrigin": "2026-10-14T12:00:00+00:00",
        "targetStart": "2026-10-21",
        "targetEnd": "2026-12-15",
        "block": "final_validation",
        "role": "diagnostic",
    },
    "diagnostic_repeat": {
        "cutoff": "2026-12-09",
        "fitOrigin": "2026-12-09T12:00:00+00:00",
        "targetStart": "2026-12-16",
        "targetEnd": "2026-12-28",
        "block": "diagnostic_repeat",
        "role": "diagnostic",
    },
}
TUNE_FOLDS = ("dev_early", "dev_late")
DIAG_FOLDS = ("final_validation", "diagnostic_repeat")

# Small coordinate grid for effective sample-size shrinkage (development only).
SHRINK_GRID = {
    "kappaMinutes": [0.0, 1.0, 2.0, 5.0, 10.0, 20.0],
    "kappaRateMinutes": [0.0, 60.0, 120.0, 240.0, 480.0],
    "kappaConversionAttempts": [0.0, 25.0, 50.0, 100.0, 200.0],
    "coldStartSigmaScale": [0.0, 0.25, 0.5, 0.75],
}
ARMS = ("broad_pool", "stratified_prior")
RETAINED_CONTROLS = ("online_update", "pooled_fixed", "recent_workload")
METRIC_KEYS = (
    "fptsCrps", "fptsMedianMae", "fptsCoverage50", "fptsCoverage80",
    "fptsWidth50", "fptsWidth80", "meanBrier", "minutesMedianMae",
    "minutesCoverage50", "minutesCoverage80", "minutesWidth50",
    "minutesWidth80",
)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str)
                    + "\n", encoding="utf-8")


def _hash_rank(salt: str, case: dict) -> str:
    token = str(case.get("legacyCaseId") or case.get("caseKey"))
    return hashlib.sha256(f"{SAMPLE_SEED}|{salt}|{token}".encode()).hexdigest()


def _hash_top(cases, salt: str, count: int):
    ordered = sorted(cases, key=lambda case: (_hash_rank(salt, case), str(case.get("caseKey"))))
    return ordered[:max(0, int(count))]


def _connect_db() -> sqlite3.Connection:
    con = sqlite3.connect(
        "file:" + str(DB_PATH.resolve()) + "?mode=ro&immutable=1", uri=True)
    con.execute("PRAGMA query_only = ON")
    return con


# ---------------------------------------------------------------------------
# Prior fitting
# ---------------------------------------------------------------------------


def _fit_base_prior(index, con, fold: str, bios_simple: dict) -> tuple[dict, dict]:
    spec = FOLDS[fold]
    cutoff = spec["cutoff"]
    through = (date.fromisoformat(cutoff) - timedelta(days=1)).isoformat()
    evidence = index.evidence(
        spec["fitOrigin"], target_date=spec["targetStart"], policy="strict",
        calibration_mode="none", include_team=True, include_role_events=False,
        include_injuries=False, include_opportunity=False,
        include_schedule=False,
        fallback_weights=dict(oe.PRIMARY_WEIGHTS),
        fallback_scoring_provenance="online_role_eval_primary_fallback")
    final_rows = oe.final_rows_by_player(con, through=through)
    base = oe.fit_prior_pool(
        evidence.get("histories") or {}, cutoff,
        evidence.get("paceByGame") or {}, bios=bios_simple,
        final_rows=final_rows)
    meta = {
        "evidencePlayers": len(evidence.get("histories") or {}),
        "paceEntries": len(evidence.get("paceByGame") or {}),
        "finalPlayers": len(final_rows),
    }
    return base, meta


def _prior_summary(fold: str, artifact: dict, base: dict, meta: dict,
                   artifact_sha: str) -> dict:
    spec = FOLDS[fold]
    rookie = artifact.get("parents", {}).get("rookie_pool") or {}
    return {
        "fold": fold,
        "block": spec["block"],
        "evidenceRole": spec["role"],
        "cutoffDay": spec["cutoff"],
        "fitOrigin": spec["fitOrigin"],
        "targetStart": spec["targetStart"],
        "targetEnd": spec["targetEnd"],
        "artifactPath": str((PRIORS_DIR / f"{fold}.json").relative_to(ROOT)),
        "artifactSha256": artifact_sha,
        "artifactBytes": (PRIORS_DIR / f"{fold}.json").stat().st_size,
        "fitEvidence": meta,
        "rookiePoolStatus": (base.get("rookiePoolStatus")),
        "broadParents": {
            name: {
                "minutesMean": round(float(info.get("minutes", {}).get("mean", 0.0)), 4),
                "minutesStd": round(float(info.get("minutes", {}).get("std", 0.0)), 4),
                "rowCount": int(info.get("rowCount", 0)),
                "playerCount": int(info.get("playerCount", 0)),
            }
            for name, info in artifact.get("parents", {}).items()
        },
        "stratumCounts": {name: len(values) for name, values in
                          (artifact.get("strata") or {}).items()},
        "broadRookieMinutes": {
            "mean": round(float(rookie.get("minutes", {}).get("mean", 0.0)), 4),
            "std": round(float(rookie.get("minutes", {}).get("std", 0.0)), 4),
            "rowCount": int(rookie.get("rowCount", 0)),
        } if rookie else None,
        "biosPlayers": len(artifact.get("bios") or {}),
        "positionKnownPlayers": len(artifact.get("positions") or {}),
        "positionCoverage": 0.0,
    }


def prepare_priors(index, con, *, refit_artifacts: bool):
    """Fit base parent priors and (re)fit/load challenger artifacts per fold."""
    started = time.perf_counter()
    bios_simple = oe.load_bios(BIOS_PATH)
    rich_bios = cp.load_bios_evidence(BIOS_PATH)
    PRIORS_DIR.mkdir(parents=True, exist_ok=True)
    base_by_fold: dict[str, dict] = {}
    artifacts: dict[str, dict] = {}
    summary = {
        "schemaVersion": "part-2-task-1-prior-fit-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "retrospective": True,
            "activationAllowed": False,
            "developmentFolds": list(TUNE_FOLDS),
            "diagnosticFolds": list(DIAG_FOLDS),
            "note": ("all prior fits use data strictly before their cutoff and "
                     "strictly before the earliest origin they score; the "
                     "effective sample-size shrinkage is learned on development "
                     "folds only and frozen for the diagnostic fits"),
        },
        "inputs": {
            "database": {"path": str(DB_PATH.relative_to(ROOT)),
                         "sha256": cp.sha256_file(DB_PATH)},
            "bios": {"path": str(BIOS_PATH.relative_to(ROOT)),
                     "sha256": cp.sha256_file(BIOS_PATH)},
            "tuning": {"path": str(TUNING_PATH.relative_to(ROOT)),
                       "sha256": cp.sha256_file(TUNING_PATH)},
            "script": {"path": str(Path(__file__).resolve().relative_to(ROOT)),
                       "sha256": cp.sha256_file(Path(__file__).resolve())},
            "module": {"path": "model/challenger_prior.py",
                       "sha256": cp.sha256_file(
                           ROOT / "model/challenger_prior.py")},
        },
        "positionCoverage": {
            "knownPlayers": 0,
            "totalPlayers": len(rich_bios),
            "fraction": 0.0,
            "reason": ("no origin-known position source exists in the Task 2 "
                       "replay inputs; the archived bio file has no position "
                       "and the Sleeper player dictionary input is fetched "
                       "2026-12-29, after every diagnostic origin.  Adapter "
                       "supports position via position_map; retrospective "
                       "strata are position-agnostic (age band x draft band)"),
        },
        "folds": {},
        "elapsedSeconds": None,
    }
    for fold, spec in FOLDS.items():
        base, meta = _fit_base_prior(index, con, fold, bios_simple)
        base_by_fold[fold] = base
        path = PRIORS_DIR / f"{fold}.json"
        if refit_artifacts or not path.exists():
            artifact = cp.fit_challenger_prior(
                {}, spec["cutoff"], {}, base_prior=base,
                bios_evidence=rich_bios,
                source_hashes=summary["inputs"])
            sha = cp.write_prior_artifact(artifact, path)
        else:
            artifact = cp.load_prior_artifact(path)
            sha = cp.sha256_file(path)
        artifacts[fold] = artifact
        summary["folds"][fold] = _prior_summary(
            fold, artifact, base, meta, sha)
        print(f"[prior] {fold}: cutoff={spec['cutoff']} "
              f"rookie={base.get('rookiePoolStatus')} "
              f"strata={summary['folds'][fold]['stratumCounts']} "
              f"artifact={sha[:12]}", flush=True)
    summary["elapsedSeconds"] = round(time.perf_counter() - started, 3)
    write_json(EVIDENCE_DIR / "prior-fit-summary.json", summary)
    return base_by_fold, artifacts, summary


# ---------------------------------------------------------------------------
# Case contexts and arm builders
# ---------------------------------------------------------------------------


def evidence_at(index, origin: str, league, season, cache: dict):
    """Origin-known evidence, built exactly as the Task 2 predictor did."""
    if origin not in cache:
        cache[origin] = index.evidence(
            origin, target_date=str(origin)[:10], policy="strict",
            calibration_mode="none", include_team=False,
            include_role_events=False, include_injuries=False,
            include_opportunity=False, include_schedule=False,
            league=league, season=season,
            fallback_weights=dict(oe.PRIMARY_WEIGHTS),
            fallback_scoring_provenance="online_role_eval_primary_fallback")
    return cache[origin]


def case_context(case: dict, index, base_prior: dict, cache: dict) -> dict:
    """Origin-known rows and Task 2 case flags for one envelope case."""
    pid = str(case.get("playerId"))
    target_day = str(case.get("targetDate"))[:10]
    origin = str(case.get("origin"))
    team = case.get("team")
    evidence = evidence_at(index, origin, case.get("league"),
                           case.get("season"), cache)
    rows_all = oe._played_rows((evidence.get("histories") or {}).get(pid, []),
                               target_day)
    fixed_through = case.get("fixedThroughDate")
    rows_fixed = (
        [row for row in rows_all
         if str(row.get("date", ""))[:10] <= str(fixed_through)[:10]]
        if fixed_through else [])
    cohort = oe.assign_case_cohort(rows_fixed, base_prior, target_day)
    use_rookie = bool(case.get("trueRookie")) and int(
        case.get("priorVerifiedAppearances") or 0) <= 5
    return_case = bool(case.get("injuryReturn")) and \
        case.get("returnHorizon") is not None
    post_online = 0
    if return_case:
        for row in rows_all:
            day = str(row.get("date", ""))[:10]
            if fixed_through is None or day > str(fixed_through)[:10]:
                post_online += 1
    return {
        "case": case,
        "caseKey": case["caseKey"],
        "legacyCaseId": case.get("legacyCaseId"),
        "playerId": pid,
        "target": target_day,
        "origin": origin,
        "team": team,
        "game": {"gameId": str(case.get("gameId")), "targetDate": target_day},
        "seed": int(case.get("seed")),
        "rowsAll": rows_all,
        "rowsFixed": rows_fixed,
        "fixedThrough": fixed_through,
        "cohort": cohort,
        "useRookie": use_rookie,
        "returnCase": return_case,
        "postOnline": post_online,
        "firstRowDate": str(rows_all[0].get("date"))[:10] if rows_all else None,
        "lastRowDate": str(rows_all[-1].get("date"))[:10] if rows_all else None,
        "block": case.get("block"),
        "fold": None,
    }


def build_profiles(ctx: dict, base_prior: dict, artifact: dict, params: dict,
                   shrinkage: dict):
    """Build both arm profiles with identical update-rule parameters."""
    out = {}
    try:
        out["broad_pool"] = oe.build_pooled_profile(
            ctx["rowsAll"], ctx["target"], ctx["team"], base_prior, params,
            cohort=ctx["cohort"], use_rookie_pool=ctx["useRookie"],
            return_case=ctx["returnCase"],
            post_return_appearances=ctx["postOnline"],
            as_of_date=ctx["target"], arm_label="broad_pool",
            prior_update_rule=RUN_PRIOR_UPDATE_RULE)
    except Exception as error:  # noqa: BLE001 - reported per case
        out["broad_pool"] = None
        out["broad_error"] = f"{type(error).__name__}: {error}"
    try:
        out["stratified_prior"] = cp.build_challenger_profile(
            ctx["rowsAll"], ctx["target"], ctx["team"], artifact, params,
            player_id=ctx["playerId"], cohort=ctx["cohort"],
            use_rookie_pool=ctx["useRookie"], return_case=ctx["returnCase"],
            post_return_appearances=ctx["postOnline"],
            as_of_date=ctx["target"], arm_label="stratified_prior",
            shrinkage=shrinkage,
            prior_update_rule=RUN_PRIOR_UPDATE_RULE)
    except Exception as error:  # noqa: BLE001 - reported per case
        out["stratified_prior"] = None
        out["stratified_error"] = f"{type(error).__name__}: {error}"
    return out


def simulate_arm(profile, ctx: dict):
    """Simulate one arm with the shared simulator and the case seed."""
    result = oe.simulate_profile(
        profile, player_id=ctx["playerId"], team=ctx["team"],
        game=ctx["game"], weights=oe.PRIMARY_WEIGHTS, seed=ctx["seed"],
        n=oe.DRAW_COUNT)
    fpts = np.asarray(result.get("_draws") or [], dtype=np.float64)
    minutes = np.asarray(result.get("_minutesDraws") or [], dtype=np.float64)
    if fpts.shape != (oe.DRAW_COUNT,) or minutes.shape != (oe.DRAW_COUNT,):
        raise ValueError(f"short draw arrays: {fpts.shape}/{minutes.shape}")
    if not (np.isfinite(fpts).all() and np.isfinite(minutes).all()):
        raise ValueError("non-finite draws")
    if float(minutes.min()) < 0.0 or float(minutes.max()) > 72.0:
        raise ValueError("minutes out of bounds")
    return fpts, minutes


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def flat_metrics(cases, predictions, *, arm: str, mask=None) -> dict:
    """Weighted flat metrics on authoritative played cases.

    ``predictions`` maps caseKey -> {arm: {"fpts": array, "minutes": array}}.
    ``mask`` optionally restricts to a subset of case indices.
    """
    indices = []
    for index, case in enumerate(cases):
        if mask is not None and not mask[index]:
            continue
        outcome = case.get("outcome") or {}
        if outcome.get("outcomeState") != pc.OUTCOME_VERIFIED_PLAYED:
            continue
        pred = predictions.get(case["caseKey"], {}).get(arm)
        if not pred or pred.get("fpts") is None:
            continue
        indices.append(index)
    if not indices:
        return {"counts": {"cases": 0, "distinctOutcomes": 0, "isoWeeks": 0},
                "metrics": {}}
    fpts = np.stack([predictions[cases[i]["caseKey"]][arm]["fpts"] for i in indices])
    minutes = np.stack([predictions[cases[i]["caseKey"]][arm]["minutes"] for i in indices])
    actual_fpts = np.asarray([float(cases[i]["outcome"]["actualFpts"]) for i in indices])
    actual_minutes = np.asarray([float(cases[i]["outcome"]["actualMinutes"]) for i in indices])
    weights = np.asarray([float(cases[i].get("caseWeight", 1.0) or 1.0) for i in indices])
    flat = pe.fpts_flat_metrics(fpts, actual_fpts)
    flat.update(pe.minutes_flat_metrics(minutes, actual_minutes))
    metrics = {key: pe.weighted_mean(flat[key], weights) for key in METRIC_KEYS}
    outcomes = {cases[i]["playerGameKey"] for i in indices}
    weeks = {pe.iso_week(cases[i]["targetDate"]) for i in indices}
    return {
        "counts": {"cases": len(indices),
                   "distinctOutcomes": len(outcomes),
                   "isoWeeks": len(weeks),
                   "weeks": sorted(weeks)},
        "metrics": {key: (None if value is None else round(float(value), 6))
                    for key, value in metrics.items()},
    }


def paired_point_diff(cases, predictions, *, left: str, right: str, mask=None) -> dict:
    """Unweighted paired mean difference (left - right) on authoritative cases."""
    indices = []
    for index, case in enumerate(cases):
        if mask is not None and not mask[index]:
            continue
        outcome = case.get("outcome") or {}
        if outcome.get("outcomeState") != pc.OUTCOME_VERIFIED_PLAYED:
            continue
        pred = predictions.get(case["caseKey"], {})
        if not any(pred.get(arm, {}).get("fpts") is not None for arm in (left, right)):
            continue
        if any(pred.get(arm, {}).get("fpts") is None for arm in (left, right)):
            continue
        indices.append(index)
    if not indices:
        return {"cases": 0, "diff": {}}
    actual_fpts = np.asarray([float(cases[i]["outcome"]["actualFpts"]) for i in indices])
    actual_minutes = np.asarray([float(cases[i]["outcome"]["actualMinutes"]) for i in indices])
    values = {}
    for arm in (left, right):
        fpts = np.stack([predictions[cases[i]["caseKey"]][arm]["fpts"] for i in indices])
        minutes = np.stack([predictions[cases[i]["caseKey"]][arm]["minutes"] for i in indices])
        flat = pe.fpts_flat_metrics(fpts, actual_fpts)
        flat.update(pe.minutes_flat_metrics(minutes, actual_minutes))
        values[arm] = {key: float(np.mean(flat[key])) for key in METRIC_KEYS}
    diff = {key: round(values[left][key] - values[right][key], 6)
            for key in METRIC_KEYS}
    return {"cases": len(indices), "diff": diff}


def _cohort_mask(cases, predicate) -> np.ndarray:
    return np.asarray([bool(predicate(case)) for case in cases], dtype=bool)


# ---------------------------------------------------------------------------
# Tuning (development folds only)
# ---------------------------------------------------------------------------


def _hash_outcome_top(cases, salt: str, count: int):
    """Deterministic hash sample of distinct outcomes; returns all their cases."""
    outcomes: dict[str, list] = {}
    for case in cases:
        outcomes.setdefault(case["playerGameKey"], []).append(case)
    def rank(key):
        return hashlib.sha256(f"{SAMPLE_SEED}|{salt}|{key}".encode()).hexdigest()
    chosen = sorted(outcomes, key=lambda key: (rank(key), key))[:max(0, int(count))]
    chosen_set = set(chosen)
    return [case for case in cases if case["playerGameKey"] in chosen_set]


def tuning_cases(index, base_by_fold: dict, cache: dict):
    """Out-of-fold authoritative development tuning cases (all three leads).

    Focal cases (verified debuts and first-through-fifth appearances) are all
    included; returns and other cases are deterministic outcome-level hash
    samples of 60 distinct outcomes each (all three origins retained, so the
    effective unit remains the outcome).  Only authoritative played outcomes
    enter accuracy tuning, matching the Task 2 tuning rule.
    """
    env = pe.load_retrospective_envelope(
        blocks=["development"], lead_offsets=[1, 3, 7], include_features=False)
    cases = list(env.cases)
    focal = [case for case in cases
             if case.get("debut") or case.get("earlyBucket") in (1, 2, 3, 4)]
    focal_keys = {case["caseKey"] for case in focal}
    returns = [case for case in cases
               if case["caseKey"] not in focal_keys
               and case.get("injuryReturn") and case.get("returnHorizon") is not None]
    others = [case for case in cases
              if case["caseKey"] not in focal_keys
              and not (case.get("injuryReturn") and case.get("returnHorizon") is not None)]
    selected = list(focal)
    selected += _hash_outcome_top(returns, "tune-return", TUNE_RETURN_OUTCOMES)
    selected += _hash_outcome_top(others, "tune-other", TUNE_OTHER_OUTCOMES)
    unique = {case["caseKey"]: case for case in selected}
    selected = sorted(unique.values(), key=lambda case: (case["targetDate"], case["caseKey"]))
    contexts = []
    for case in selected:
        outcome = case.get("outcome") or {}
        if outcome.get("outcomeState") != pc.OUTCOME_VERIFIED_PLAYED:
            continue
        fold = "dev_early" if str(case["targetDate"])[:10] <= FOLDS["dev_early"]["targetEnd"] else "dev_late"
        ctx = case_context(case, index, base_by_fold[fold], cache)
        ctx["fold"] = fold
        ctx["focal"] = bool(case.get("debut") or case.get("earlyBucket") in (1, 2, 3, 4))
        contexts.append(ctx)
    return contexts


def per_case_objective(cases, predictions, *, arm: str) -> dict:
    """Per-case tuning objective: fptsCrps + minutesMedianMae."""
    out = {}
    for case in cases:
        outcome = case.get("outcome") or {}
        if outcome.get("outcomeState") != pc.OUTCOME_VERIFIED_PLAYED:
            continue
        pred = predictions.get(case["caseKey"], {}).get(arm)
        if not pred or pred.get("fpts") is None:
            continue
        fpts = np.asarray([pred["fpts"]], dtype=np.float64)
        minutes = np.asarray([pred["minutes"]], dtype=np.float64)
        fpts_crps = pe.fpts_flat_metrics(
            fpts, np.asarray([float(outcome["actualFpts"])]))["fptsCrps"][0]
        minutes_mae = pe.minutes_flat_metrics(
            minutes, np.asarray([float(outcome["actualMinutes"])]))[
                "minutesMedianMae"][0]
        out[case["caseKey"]] = float(fpts_crps) + float(minutes_mae)
    return out


def _select_with_band(candidates, per_case_objs, contexts, parameter: str):
    """Select a shrinkage value with a one-band pooling rule.

    Candidates within a small practical-equivalence band (0.5% of the best
    tuning objective) of the minimum are treated as tied; ties are broken
    toward the **more strongly pooled** prior (largest kappa; for cold-start
    dispersion the smallest scale).  This avoids selecting a no-shrinkage
    corner value on a small development focal sample when the data cannot
    distinguish it from a pooled variant.
    """
    best_entry = min(candidates,
                     key=lambda entry: (entry["objective"],
                                        entry["shrinkage"]["kappaMinutes"] * 0.0))
    best_obj = float(best_entry["objective"])
    band = float(TUNE_BAND_FRACTION) * max(abs(best_obj), 1e-9)
    cutoff = best_obj + band
    tied = [entry for entry in candidates if entry["objective"] <= cutoff]
    if parameter == "coldStartSigmaScale":
        selected = min(tied, key=lambda entry: (entry["objective"], entry["value"]))
    else:
        selected = max(tied, key=lambda entry: (entry["value"], -entry["objective"]))
    # Paired week-block bootstrap of the objective difference vs the best
    # candidate (diagnostic of how uncertain the tuning choice is).
    best_keys = per_case_objs[id(best_entry)]
    cand_keys = per_case_objs[id(selected)]
    shared = sorted(set(best_keys) & set(cand_keys))
    boot = None
    if len(shared) >= 6:
        diffs = np.asarray([cand_keys[key] - best_keys[key] for key in shared])
        weights = np.full(len(shared), 1.0 / 3.0)
        week_by_key = {ctx["caseKey"]: pe.iso_week(str(ctx["target"]))
                       for ctx in contexts}
        weeks = [week_by_key[key] for key in shared]
        boot_payload = pe.paired_bootstrap(
            {"objective": diffs}, weights, weeks,
            seed=BOOTSTRAP_SEED, replicates=1000)
        wb = boot_payload["weekBlock"]["metrics"]["objective"]
        se = max((wb["upper95"] - wb["lower95"]) / 3.92, 1e-9)
        boot = {
            "point": round(float(wb["point"]), 6),
            "lower95": round(float(wb["lower95"]), 6),
            "upper95": round(float(wb["upper95"]), 6),
            "se": round(float(se), 6),
            "replicates": 1000,
            "seed": BOOTSTRAP_SEED,
            "candidate": selected["value"],
            "bestCandidate": best_entry["value"],
        }
    return {
        "selected": selected,
        "best": best_entry,
        "band": band,
        "cutoff": cutoff,
        "tiedValues": [entry["value"] for entry in tied],
        "pairedBootstrap": boot,
    }


def run_tuning(index, base_by_fold: dict, artifacts: dict, params: dict):
    started = time.perf_counter()
    cache: dict = {}
    contexts = tuning_cases(index, base_by_fold, cache)
    cases = [ctx["case"] for ctx in contexts]
    print(f"[tune] {len(contexts)} authoritative development tuning cases "
          f"across folds {Counter(ctx['fold'] for ctx in contexts)}", flush=True)
    # Broad arm is fixed across shrinkage candidates: compute once.
    broad_pred = {}
    for ctx in contexts:
        profiles = {"broad": oe.build_pooled_profile(
            ctx["rowsAll"], ctx["target"], ctx["team"],
            base_by_fold[ctx["fold"]], params, cohort=ctx["cohort"],
            use_rookie_pool=ctx["useRookie"],
            return_case=ctx["returnCase"],
            post_return_appearances=ctx["postOnline"],
            as_of_date=ctx["target"], arm_label="broad_pool",
            prior_update_rule=RUN_PRIOR_UPDATE_RULE)}
        if profiles["broad"] is None:
            continue
        fpts, minutes = simulate_arm(profiles["broad"], ctx)
        broad_pred[ctx["caseKey"]] = {"broad_pool": {"fpts": fpts, "minutes": minutes}}
    checks = {arm: flat_metrics(cases, broad_pred, arm=arm) for arm in ("broad_pool",)}
    focal_mask = _cohort_mask(cases, lambda case: bool(
        case.get("debut") or case.get("earlyBucket") in (1, 2, 3, 4)))
    checks["broad_pool_focal"] = flat_metrics(cases, broad_pred, arm="broad_pool", mask=focal_mask)
    print(f"[tune] broad arm: {checks['broad_pool']['counts']} "
          f"fptsCrps={checks['broad_pool']['metrics']['fptsCrps']} "
          f"minMAE={checks['broad_pool']['metrics']['minutesMedianMae']}",
          flush=True)

    current = dict(cp.DEFAULT_SHRINKAGE)
    stages = []
    for parameter in ("kappaMinutes", "kappaRateMinutes",
                      "kappaConversionAttempts", "coldStartSigmaScale"):
        stage_started = time.perf_counter()
        candidates = []
        per_case_objs: dict[int, dict] = {}
        for value in SHRINK_GRID[parameter]:
            shrink = dict(current)
            shrink[parameter] = float(value)
            predictions = {}
            failures = 0
            for ctx in contexts:
                profile = cp.build_challenger_profile(
                    ctx["rowsAll"], ctx["target"], ctx["team"],
                    artifacts[ctx["fold"]], params, player_id=ctx["playerId"],
                    cohort=ctx["cohort"], use_rookie_pool=ctx["useRookie"],
                    return_case=ctx["returnCase"],
                    post_return_appearances=ctx["postOnline"],
                    as_of_date=ctx["target"],
                    arm_label="stratified_prior", shrinkage=shrink,
                    prior_update_rule=RUN_PRIOR_UPDATE_RULE)
                if profile is None:
                    failures += 1
                    continue
                try:
                    fpts, minutes = simulate_arm(profile, ctx)
                except Exception:  # noqa: BLE001 - counted, never silently dropped
                    failures += 1
                    continue
                predictions[ctx["caseKey"]] = {
                    "stratified_prior": {"fpts": fpts, "minutes": minutes}}
            metrics = flat_metrics(cases, predictions, arm="stratified_prior")
            focal_metrics = flat_metrics(
                cases, predictions, arm="stratified_prior", mask=focal_mask)
            m = metrics["metrics"]
            objective = float(m["fptsCrps"]) + float(m["minutesMedianMae"])
            entry = {
                "parameter": parameter,
                "value": float(value),
                "shrinkage": shrink,
                "objective": round(objective, 6),
                "objectiveRule": "weighted fptsCrps + weighted minutesMedianMae "
                                 "on authoritative development tuning cases",
                "failures": failures,
                "metrics": m,
                "counts": metrics["counts"],
                "focalMetrics": focal_metrics["metrics"],
                "focalCounts": focal_metrics["counts"],
            }
            candidates.append(entry)
            per_case_objs[id(entry)] = per_case_objective(
                cases, predictions, arm="stratified_prior")
        selection = _select_with_band(candidates, per_case_objs, contexts,
                                      parameter)
        selected = selection["selected"]
        best_entry = selection["best"]
        current[parameter] = float(selected["value"])
        stages.append({
            "parameter": parameter,
            "selectedValue": float(selected["value"]),
            "bestValue": float(best_entry["value"]),
            "band": round(float(selection["band"]), 6),
            "tiedValues": selection["tiedValues"],
            "pairedBootstrap": selection["pairedBootstrap"],
            "selectionRule": ("candidates within 0.5% of the best tuning "
                              "objective are tied; ties prefer the more "
                              "strongly pooled prior (largest kappa; for "
                              "coldStartSigmaScale the smallest scale)"),
            "selectedObjective": selected["objective"],
            "selectedMetrics": selected["metrics"],
            "selectedFocalMetrics": selected["focalMetrics"],
            "candidates": candidates,
            "elapsedSeconds": round(time.perf_counter() - stage_started, 3),
        })
        print(f"[tune] {parameter} -> {selected['value']} "
              f"(best={best_entry['value']}, objective={selected['objective']:.4f}, "
              f"fptsCrps={selected['metrics']['fptsCrps']:.4f}, "
              f"minMAE={selected['metrics']['minutesMedianMae']:.4f}, "
              f"t={stages[-1]['elapsedSeconds']}s)", flush=True)

    # Final selected challenger metrics on the tuning set plus paired diff.
    final_predictions = {}
    for ctx in contexts:
        profile = cp.build_challenger_profile(
            ctx["rowsAll"], ctx["target"], ctx["team"],
            artifacts[ctx["fold"]], params, player_id=ctx["playerId"],
            cohort=ctx["cohort"], use_rookie_pool=ctx["useRookie"],
            return_case=ctx["returnCase"],
            post_return_appearances=ctx["postOnline"],
            as_of_date=ctx["target"], arm_label="stratified_prior",
            shrinkage=current,
            prior_update_rule=RUN_PRIOR_UPDATE_RULE)
        if profile is None:
            continue
        try:
            fpts, minutes = simulate_arm(profile, ctx)
        except Exception:  # noqa: BLE001
            continue
        final_predictions[ctx["caseKey"]] = {
            "broad_pool": broad_pred.get(ctx["caseKey"], {}).get("broad_pool"),
            "stratified_prior": {"fpts": fpts, "minutes": minutes},
        }
    final_metrics = {
        arm: flat_metrics(cases, final_predictions, arm=arm)
        for arm in ("broad_pool", "stratified_prior")
    }
    focal_final = {
        arm: flat_metrics(cases, final_predictions, arm=arm, mask=focal_mask)
        for arm in ("broad_pool", "stratified_prior")
    }
    paired = paired_point_diff(
        cases, final_predictions, left="stratified_prior", right="broad_pool")
    focal_paired = paired_point_diff(
        cases, final_predictions, left="stratified_prior", right="broad_pool",
        mask=focal_mask)
    payload = {
        "schemaVersion": "part-2-task-1-shrinkage-tuning-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "tunedOn": "development",
            "developmentFolds": list(TUNE_FOLDS),
            "priorFitCutoffs": {fold: FOLDS[fold]["cutoff"] for fold in TUNE_FOLDS},
            "confirmationOutcomesOpened": False,
            "finalValidationOpenedForTuning": False,
            "diagnosticRepeatOpenedForTuning": False,
            "caveat": ("tuning cases are authoritative played development R1 "
                       "cases; shrinkage selection is in-sample for the "
                       "development tuning folds and is not diagnostic evidence"),
        },
        "tuningCases": len(cases),
        "tuningOutcomes": len({case["playerGameKey"] for case in cases}),
        "tuningCohorts": dict(Counter(
            "focal" if (case.get("debut") or case.get("earlyBucket") in (1, 2, 3, 4))
            else "injury_return" if case.get("injuryReturn") else "other"
            for case in cases)),
        "tuningFolds": dict(Counter(ctx["fold"] for ctx in contexts)),
        "tuningLeads": dict(Counter(str(case.get("leadOffsetDays")) for case in cases)),
        "selectionRule": ("per-parameter coordinate grid; candidates within "
                          "0.5% of the best tuning objective are tied and ties "
                          "prefer the more strongly pooled prior (largest "
                          "kappa; smallest coldStartSigmaScale)"),
        "grids": SHRINK_GRID,
        "stages": stages,
        "selectedShrinkage": current,
        "developmentMetrics": {
            "broad_pool": checks["broad_pool"],
            "stratified_prior": final_metrics["stratified_prior"],
            "pairedPointDiff": paired,
            "focal": {
                "broad_pool": checks["broad_pool_focal"],
                "stratified_prior": focal_final["stratified_prior"],
                "pairedPointDiff": focal_paired,
            },
        },
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }
    write_json(EVIDENCE_DIR / "tuning-shrinkage.json", payload)
    print(f"[tune] selected shrinkage {current}; "
          f"dev diff fptsCrps={paired['diff'].get('fptsCrps')} "
          f"minMAE={paired['diff'].get('minutesMedianMae')} "
          f"t={payload['elapsedSeconds']}s", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Diagnostic selection and execution
# ---------------------------------------------------------------------------


def select_diagnostic_slice(env_by_fold: dict, *, target: int = TARGET_SLICE_CASES):
    """Cohort-enriched, outcome-blind deterministic selection of R1 cases.

    * all verified-debut cases (``debut``) and all first-through-fifth
      appearance cases (``earlyBucket`` 1..4) from both diagnostic blocks;
    * all cases whose player bio is unavailable (missing draft/age covariates);
    * a deterministic hash sample of the remaining R1 cases (250 from the
      debut-rich final-validation block, the rest from diagnostic_repeat) to
      fill the bounded budget.
    Selection uses only pre-tip cohort/data-coverage flags, never outcomes.
    """
    focal_by_fold: dict[str, list] = {}
    missing_by_fold: dict[str, list] = {}
    rest_by_fold: dict[str, list] = {}
    for fold in DIAG_FOLDS:
        cases = list(env_by_fold[fold].cases)
        focal = [case for case in cases
                 if case.get("debut") or case.get("earlyBucket") in (1, 2, 3, 4)]
        missing = [case for case in cases
                   if not case.get("bioAvailable")
                   and not (case.get("debut")
                            or case.get("earlyBucket") in (1, 2, 3, 4))]
        taken = {case["caseKey"] for case in focal} | \
            {case["caseKey"] for case in missing}
        rest = [case for case in cases if case["caseKey"] not in taken]
        focal_by_fold[fold] = focal
        missing_by_fold[fold] = missing
        rest_by_fold[fold] = rest
    focal_total = sum(len(v) for v in focal_by_fold.values())
    missing_total = sum(len(v) for v in missing_by_fold.values())
    fill_final = int(FINAL_FILL)
    fill_repeat = int(target) - focal_total - missing_total - fill_final
    if fill_repeat < 0:
        fill_final = max(0, int(target) - focal_total - missing_total)
        fill_repeat = 0
    selected = []
    for fold in DIAG_FOLDS:
        fill = fill_final if fold == "final_validation" else fill_repeat
        chosen = list(focal_by_fold[fold]) + list(missing_by_fold[fold]) + \
            _hash_top(rest_by_fold[fold], f"diag-{fold}", fill)
        for case in chosen:
            case = dict(case)
            case["_selection"] = (
                "focal" if (case.get("debut")
                            or case.get("earlyBucket") in (1, 2, 3, 4))
                else "missing_bio" if not case.get("bioAvailable")
                else "hash_fill")
            selected.append(case)
    selected.sort(key=lambda case: (
        {"final_validation": 0, "diagnostic_repeat": 1}[case["block"]],
        case["targetDate"], case["caseKey"]))
    details = {
        "rule": ("R1 only; all debut and earlyBucket 1..4 cases from both "
                 "diagnostic blocks; all bio-unavailable cases; deterministic "
                 "sha256 hash sample of the remaining cases to fill the "
                 "bounded budget"),
        "sampleSeed": SAMPLE_SEED,
        "targetCases": int(target),
        "selectedCases": len(selected),
        "focalCases": focal_total,
        "missingBioCases": missing_total,
        "hashFillCases": len(selected) - focal_total - missing_total,
        "fillByBlock": {"final_validation": fill_final,
                        "diagnostic_repeat": fill_repeat},
        "blockCounts": dict(Counter(case["block"] for case in selected)),
        "focalByBlock": {fold: len(focal_by_fold[fold]) for fold in DIAG_FOLDS},
        "missingBioByBlock": {fold: len(missing_by_fold[fold]) for fold in DIAG_FOLDS},
        "degenerate": (len(selected) == 0),
    }
    return selected, details


def run_diagnostic(index, base_by_fold: dict, artifacts: dict,
                   artifact_shas: dict, params: dict, shrink: dict):
    started = time.perf_counter()
    cache: dict = {}
    env_by_fold = {
        fold: pe.load_retrospective_envelope(
            blocks=[FOLDS[fold]["block"]], lead_offsets=[1],
            include_features=False)
        for fold in DIAG_FOLDS
    }
    selected, selection = select_diagnostic_slice(env_by_fold)
    print(f"[diag] selected {len(selected)} cases: {selection['blockCounts']} "
          f"(focal={selection['focalCases']}, missingBio={selection['missingBioCases']}, "
          f"fill={selection['hashFillCases']})", flush=True)
    outcomes = {}
    for case in selected:
        outcome = case.get("outcome") or {}
        outcomes[case["playerGameKey"]] = outcome
    # Build contexts (origin-known evidence is loaded once per origin).
    contexts = []
    for case in selected:
        fold = case["block"]
        ctx = case_context(case, index, base_by_fold[fold], cache)
        ctx["fold"] = fold
        contexts.append(ctx)
    print(f"[diag] contexts built: {len(contexts)} cases, "
          f"{len(cache)} origins, {round(time.perf_counter()-started,1)}s", flush=True)

    legacy_rule = RUN_PRIOR_UPDATE_RULE == oe.LEGACY_PRIOR_UPDATE_RULE
    # Legacy strings are unchanged so ``--stage diagnostic`` under the
    # default v1 rule reproduces the archived manifest hash / store records;
    # corrected v2 runs carry the new eval/rule versions.
    model_version = (
        "part-2-task-1-opening-role-prior-1" if legacy_rule
        else "part-2-task-1-opening-role-prior-2")
    source = ("implementation/prospective-2027/part-2-task-1/run_diagnostic.py "
              "retrospective reconstruction from read-only Task 2 replay DB")
    fit_hashes = {}
    for fold in DIAG_FOLDS:
        spec = FOLDS[fold]
        fit_hashes[f"broad_pool@{fold}"] = {
            "sha256": pc.sha256_canonical({
                "arm": "broad_pool", "fold": fold, "cutoff": spec["cutoff"],
                "tuning": cp.sha256_file(TUNING_PATH),
                "bios": cp.sha256_file(BIOS_PATH),
                "priorFit": (base_by_fold[fold].get("rookiePool") or {}).get(
                    "rowCount"),
                "sourceHashes": env_by_fold[fold].manifest.get("sourceHashes"),
            }),
            "cutoffUtc": pc.iso_utc(spec["fitOrigin"]),
        }
        fit_hashes[f"stratified_prior@{fold}"] = {
            "sha256": artifact_shas[fold],
            "cutoffUtc": pc.iso_utc(spec["fitOrigin"]),
        }
    source_hashes = dict(env_by_fold["final_validation"].manifest.get("sourceHashes") or {})
    source_hashes["bios_static"] = {"sha256": cp.sha256_file(BIOS_PATH)}
    source_hashes["tuning"] = {"sha256": cp.sha256_file(TUNING_PATH)}
    for fold in DIAG_FOLDS:
        source_hashes[f"prior_artifact:{fold}"] = {"sha256": artifact_shas[fold]}
    artifact_versions = {
        "broad_pool": (
            "online-role-eval-1+task2-pooled-tuning+broad-parent-prior"
            if legacy_rule else
            f"{oe.EVAL_VERSION}+task2-pooled-tuning+broad-parent-prior+"
            f"prior-update-rule={RUN_PRIOR_UPDATE_RULE}"),
        "stratified_prior": (
            ("opening-role-prior-1+partial-pooling+"
             + ",".join(f"{key}={shrink[key]:g}"
                        for key in cp.SHRINKAGE_KEYS)
             + "+pre-tip-covariates")
            if legacy_rule else
            (f"{cp.PRIOR_VERSION}+partial-pooling+"
             + ",".join(f"{key}={shrink[key]:g}"
                        for key in cp.SHRINKAGE_KEYS)
             + f"+pre-tip-covariates+prior-update-rule={RUN_PRIOR_UPDATE_RULE}")),
    }
    manifest = pe.retrospective_manifest(
        list(ARMS),
        protocol_id="part-2-task-1-opening-role-prior-diagnostic",
        name="Part II.1 comparable-player opening-role prior diagnostic",
        version=1,
        artifact_versions=artifact_versions,
        source_hashes=source_hashes,
        fit_hashes=fit_hashes)
    manifest["labels"] = dict(manifest.get("labels") or {})
    manifest["labels"].update({
        "blocks": list(DIAG_FOLDS),
        "evidenceRoles": {"final_validation": "diagnostic",
                          "diagnostic_repeat": "diagnostic"},
        "developmentTuning": "development block R1 (out-of-fold prior cutoffs "
                             "2025-11-15 / 2025-12-07)",
        "positionCoverage": 0.0,
        "note": ("retrospective/diagnostic only; already-inspected blocks; "
                 "activationAllowed=false; diagnostic records never qualify an "
                 "arm for release"),
    })
    if not legacy_rule:
        manifest["labels"]["priorUpdateRule"] = RUN_PRIOR_UPDATE_RULE
    manifest_sha = pc.manifest_sha256(manifest)

    # Build forecasts, audit metadata, and contract records.
    per_case = {}
    audit = {
        "leakage": {
            "casesChecked": 0,
            "debutCases": 0,
            "donorRowsChecked": 0,
            "violations": [],
            "checks": {
                "fitCutoffNotAfterOrigin": 0,
                "personalRowsStrictlyBeforeOrigin": 0,
                "debutZeroPersonalRows": 0,
                "debutPriorAppsZero": 0,
                "onlyStaticPreTipBioFields": 0,
                "draftVerifiedPreTip": 0,
                "donorRowsStrictlyBeforeFitCutoff": 0,
                "targetGameAbsentFromDonorRows": 0,
                "unsupportedStratumFallsBack": 0,
            },
        },
        "cases": [],
        "violations": [],
        "caseOutcomes": {},
    }
    predictions = {}
    records = []
    failures = []
    for ctx in contexts:
        case = ctx["case"]
        fold = ctx["fold"]
        spec = FOLDS[fold]
        fit_origin = spec["fitOrigin"]
        profiles = build_profiles(ctx, base_by_fold[fold], artifacts[fold],
                                  params, shrink)
        arm_results = {}
        for arm in ARMS:
            profile = profiles.get(arm)
            if profile is None:
                arm_results[arm] = {
                    "status": "abstained",
                    "reason": (profiles.get(f"{'broad' if arm == 'broad_pool' else 'stratified'}_error")
                               or "abstained_no_donor_profile")[:80],
                }
                continue
            try:
                fpts, minutes = simulate_arm(profile, ctx)
            except Exception as error:  # noqa: BLE001
                failures.append({"caseKey": ctx["caseKey"], "arm": arm,
                                 "error": f"{type(error).__name__}: {error}"})
                arm_results[arm] = {
                    "status": "error",
                    "reason": f"{type(error).__name__}"[:80],
                }
                continue
            arm_results[arm] = {"status": "issued", "fpts": fpts,
                                "minutes": minutes, "profile": profile}
        per_case[ctx["caseKey"]] = {
            "context": ctx, "profiles": profiles, "arms": arm_results}
        for arm in ARMS:
            result = arm_results[arm]
            evidence_ids = [
                f"origin:{ctx['origin']}",
                f"caseLabel:{ctx['legacyCaseId']}",
                f"fit:{fold}:{artifact_shas[fold][:16]}",
            ]
            extra = {
                "fitFold": fold,
                "fitCutoffDay": spec["cutoff"],
                "artifactSha256": artifact_shas[fold],
                "targetGameExcludedFromFit": True,
                "personalRowsAtOrigin": len(ctx["rowsAll"]),
            }
            if arm == "stratified_prior" and result.get("profile") is not None:
                resolution = result["profile"].get("priorResolution") or {}
                extra["priorResolution"] = {
                    "parent": resolution.get("parent"),
                    "stratum": resolution.get("stratum"),
                    "usedFallback": resolution.get("usedFallback"),
                    "fallbackReason": resolution.get("fallbackReason"),
                    "covariates": resolution.get("covariates"),
                    "shrinkage": resolution.get("shrinkage"),
                }
            if result["status"] in ("issued",):
                record = pe.build_retrospective_record(
                    manifest, case, arm, result["fpts"], result["minutes"],
                    model_version=model_version, source=source,
                    fit_cutoff=fit_origin, evidence_ids=evidence_ids,
                    extra_provenance=extra)
                predictions.setdefault(ctx["caseKey"], {})[arm] = {
                    "fpts": result["fpts"], "minutes": result["minutes"]}
            else:
                record = pe.build_retrospective_record(
                    manifest, case, arm, None, None,
                    model_version=model_version, source=source,
                    fit_cutoff=fit_origin, evidence_ids=evidence_ids,
                    status=result["status"], reason=result["reason"],
                    extra_provenance=extra)
            records.append(record)
        if len(per_case) % 250 == 0:
            print(f"[diag] {len(per_case)}/{len(contexts)} cases "
                  f"({round(time.perf_counter()-started,1)}s)", flush=True)

    # ------------------------------------------------------------------
    # Leakage / covariate audit over every selected case.
    # ------------------------------------------------------------------
    bio_fields_allowed = set(cp._STATIC_BIO_FIELDS)
    token_fields = {"birthdate", "draftYear", "draftRound", "draftNumber",
                    "draftStatus"}
    for ctx in contexts:
        case = ctx["case"]
        fold = ctx["fold"]
        cut = date.fromisoformat(FOLDS[fold]["cutoff"])
        origin = ctx["origin"]
        audit["leakage"]["casesChecked"] += 1
        lc = audit["leakage"]["checks"]
        if str(FOLDS[fold]["fitOrigin"]) <= origin:
            lc["fitCutoffNotAfterOrigin"] += 1
        else:
            audit["violations"].append(
                {"caseKey": ctx["caseKey"], "check": "fitCutoffNotAfterOrigin"})
        if all(str(row.get("date", ""))[:10] < str(origin)[:10]
               for row in ctx["rowsAll"]):
            lc["personalRowsStrictlyBeforeOrigin"] += 1
        else:
            audit["violations"].append(
                {"caseKey": ctx["caseKey"],
                 "check": "personalRowsStrictlyBeforeOrigin"})
        if case.get("debut"):
            audit["leakage"]["debutCases"] += 1
            if not ctx["rowsAll"]:
                lc["debutZeroPersonalRows"] += 1
            else:
                audit["violations"].append(
                    {"caseKey": ctx["caseKey"], "check": "debutZeroPersonalRows"})
            if int(case.get("priorVerifiedAppearances") or 0) == 0:
                lc["debutPriorAppsZero"] += 1
            else:
                audit["violations"].append(
                    {"caseKey": ctx["caseKey"], "check": "debutPriorAppsZero"})
        result = per_case[ctx["caseKey"]]["arms"].get("stratified_prior") or {}
        profile = result.get("profile")
        resolution = (profile or {}).get("priorResolution") or {}
        covs = resolution.get("covariates") or {}
        fields_used = set(covs.get("fieldsUsed") or [])
        if fields_used <= token_fields:
            lc["onlyStaticPreTipBioFields"] += 1
        else:
            audit["violations"].append(
                {"caseKey": ctx["caseKey"], "check": "onlyStaticPreTipBioFields",
                 "fields": sorted(fields_used)})
        if covs.get("draftBand") is None or covs.get("draftVerifiedPreTip"):
            lc["draftVerifiedPreTip"] += 1
        else:
            audit["violations"].append(
                {"caseKey": ctx["caseKey"], "check": "draftVerifiedPreTip"})
        donor_rows = cp.reconstruct_donor_rows(
            resolution.get("_donorRowsForAudit") or []) if False else []
        # Cross-check artifact donor rows actually used by resolve_prior.
        if profile is not None:
            resolved = cp.resolve_prior(
                artifacts[fold], target_day=ctx["target"],
                player_id=ctx["playerId"], cohort=ctx["cohort"],
                use_rookie_pool=ctx["useRookie"],
                return_case=ctx["returnCase"], shrinkage=shrink)
            donor_compact = resolved.get("donorRows") or []
            audit["leakage"]["donorRowsChecked"] += len(donor_compact)
            if all(date.fromisoformat(str(row["date"])[:10]) < cut
                   for row in donor_compact):
                lc["donorRowsStrictlyBeforeFitCutoff"] += 1
            else:
                audit["violations"].append(
                    {"caseKey": ctx["caseKey"],
                     "check": "donorRowsStrictlyBeforeFitCutoff"})
            if all(not (str(row.get("player")) == ctx["playerId"]
                        and str(row.get("date"))[:10] >= str(ctx["target"])[:10])
                   for row in donor_compact):
                lc["targetGameAbsentFromDonorRows"] += 1
            else:
                audit["violations"].append(
                    {"caseKey": ctx["caseKey"],
                     "check": "targetGameAbsentFromDonorRows"})
            if resolution.get("usedFallback"):
                lc["unsupportedStratumFallsBack"] += 1
        else:
            audit["violations"].append(
                {"caseKey": ctx["caseKey"], "check": "challengerProfileBuilt"})

    # ------------------------------------------------------------------
    # Store: contract records, validation, scorecards.
    # ------------------------------------------------------------------
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    append = pc.append_forecast_records(STORE_DIR, records, manifest=manifest)
    store_validation = pc.validate_store(STORE_DIR)
    scorecard = pe.evaluate_store(
        STORE_DIR, contexts_cases(contexts), outcomes,
        control_arm="broad_pool", candidate_arms=["stratified_prior"])
    pe.write_scorecard(scorecard, directory=SCORECARD_DIR)
    print(f"[diag] store records={len(records)} "
          f"appended={append.get('appended')} replayed={len(append.get('replayedKeys') or [])} "
          f"validated={store_validation.get('recordCount')} records "
          f"distinct={store_validation.get('distinctRowKeys')} "
          f"sha={store_validation.get('recordsSha256', '')[:12]}", flush=True)

    # ------------------------------------------------------------------
    # Extended scorecard including retained Task 2 controls.
    # ------------------------------------------------------------------
    arms_extended = ["broad_pool", "stratified_prior", *RETAINED_CONTROLS]
    forecasts = {arm: {} for arm in arms_extended}
    for record in records:
        key = record["case"]["caseKey"]
        existing = forecasts[record["arm"]].get(key)
        if existing is None or record["forecastRevision"] > existing["forecastRevision"]:
            forecasts[record["arm"]][key] = record
    for arm in RETAINED_CONTROLS:
        for fold in DIAG_FOLDS:
            env = env_by_fold[fold]
            keys = [case["caseKey"] for case in selected
                    if case["block"] == FOLDS[fold]["block"]]
            if not keys:
                continue
            retained = env.retained_predictions([arm])
            forecasts[arm].update(retained.as_forecast_results(arm, keys))
    cases_list = contexts_cases(contexts)
    scorecard_extended = pe.evaluate_forecasts(
        cases_list, forecasts, outcomes, control_arm="broad_pool",
        candidate_arms=["stratified_prior", "pooled_fixed", "recent_workload",
                        "online_update"],
        arms=arms_extended,
        bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED)
    pe.write_scorecard(scorecard_extended, directory=CONTROLS_SCORECARD_DIR)
    print(f"[diag] scorecards written; t={round(time.perf_counter()-started,1)}s",
          flush=True)

    # ------------------------------------------------------------------
    # Full-cohort coverage (all R1 cases and all leads) from case labels.
    # ------------------------------------------------------------------
    coverage = cohort_coverage_from_labels()
    write_json(EVIDENCE_DIR / "cohort-coverage.json", coverage)

    # ------------------------------------------------------------------
    # Cohort tables + minutes calibration + debut counts by rookie class.
    # ------------------------------------------------------------------
    cohort_tables = build_cohort_tables(cases_list, predictions)
    write_json(EVIDENCE_DIR / "cohort-tables.json", cohort_tables)
    calibration = build_calibration_tables(cases_list, predictions)
    write_json(EVIDENCE_DIR / "minutes-calibration.json", calibration)

    # ------------------------------------------------------------------
    # Audit cases: verified debut, thin-history promotion, return, missing bio.
    # ------------------------------------------------------------------
    audit_cases = select_audit_cases(contexts, per_case, predictions, params)
    write_json(EVIDENCE_DIR / "audit-cases.json", audit_cases)
    write_json(EVIDENCE_DIR / "leakage-audit.json", audit["leakage"])
    if audit["violations"]:
        raise RuntimeError("leakage audit violations: "
                           + json.dumps(audit["violations"][:5]))

    # Selected slice manifest and compact per-case table.
    slice_rows = []
    for ctx in contexts:
        case = ctx["case"]
        result = per_case[ctx["caseKey"]]["arms"].get("stratified_prior") or {}
        resolution = ((result.get("profile") or {}).get("priorResolution") or {})
        outcome = case.get("outcome") or {}
        slice_rows.append({
            "caseKey": ctx["caseKey"],
            "legacyCaseId": ctx["legacyCaseId"],
            "playerId": ctx["playerId"],
            "targetDate": ctx["target"],
            "origin": ctx["origin"],
            "block": ctx["block"],
            "evidenceRole": case.get("evidenceRole"),
            "selection": case.get("_selection"),
            "cohorts": {
                "debut": bool(case.get("debut")),
                "trueRookie": bool(case.get("trueRookie")),
                "earlyRookie": bool(case.get("earlyRookie")),
                "earlyBucket": case.get("earlyBucket"),
                "injuryReturn": bool(case.get("injuryReturn")),
                "returnHorizon": case.get("returnHorizon"),
                "roleChange": bool(case.get("roleChange")),
                "stableRole": bool(case.get("stableRole")),
                "rookieSeason": case.get("rookieSeason"),
                "priorVerifiedAppearances": case.get("priorVerifiedAppearances"),
            },
            "bioAvailable": bool(case.get("bioAvailable")),
            "outcomeState": outcome.get("outcomeState"),
            "actualMinutes": outcome.get("actualMinutes"),
            "actualFpts": outcome.get("actualFpts"),
            "personalRowsAtOrigin": len(ctx["rowsAll"]),
            "priorParent": resolution.get("parent"),
            "priorStratum": resolution.get("stratum"),
            "priorFallback": resolution.get("usedFallback"),
            "fallbackReason": resolution.get("fallbackReason"),
            "ageBand": (resolution.get("covariates") or {}).get("ageBand"),
            "draftBand": (resolution.get("covariates") or {}).get("draftBand"),
            "position": (resolution.get("covariates") or {}).get("position"),
        })
    write_json(EVIDENCE_DIR / "slice-manifest.json", {
        "schemaVersion": "part-2-task-1-slice-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "sampleSeed": SAMPLE_SEED,
        "selection": selection,
        "caseCount": len(slice_rows),
        "cases": slice_rows,
    })

    artifacts_written = {
        "manifest": {
            "path": str((STORE_DIR / "manifest.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(STORE_DIR / "manifest.json"),
            "canonicalSha256": manifest_sha,
        },
        "storeRecords": {
            "path": str((STORE_DIR / "forecast-records.jsonl").relative_to(ROOT)),
            "sha256": cp.sha256_file(STORE_DIR / "forecast-records.jsonl"),
            "recordCount": len(records),
        },
        "appendLog": {
            "path": str((STORE_DIR / "append-log.jsonl").relative_to(ROOT)),
            "sha256": cp.sha256_file(STORE_DIR / "append-log.jsonl"),
        },
        "scorecard": {
            "path": str((SCORECARD_DIR / "scorecard.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(SCORECARD_DIR / "scorecard.json"),
        },
        "scorecardWithControls": {
            "path": str((CONTROLS_SCORECARD_DIR / "scorecard.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(CONTROLS_SCORECARD_DIR / "scorecard.json"),
        },
        "tuning": {
            "path": str((EVIDENCE_DIR / "tuning-shrinkage.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(EVIDENCE_DIR / "tuning-shrinkage.json"),
        },
        "cohortCoverage": {
            "path": str((EVIDENCE_DIR / "cohort-coverage.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(EVIDENCE_DIR / "cohort-coverage.json"),
        },
        "cohortTables": {
            "path": str((EVIDENCE_DIR / "cohort-tables.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(EVIDENCE_DIR / "cohort-tables.json"),
        },
        "minutesCalibration": {
            "path": str((EVIDENCE_DIR / "minutes-calibration.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(EVIDENCE_DIR / "minutes-calibration.json"),
        },
        "auditCases": {
            "path": str((EVIDENCE_DIR / "audit-cases.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(EVIDENCE_DIR / "audit-cases.json"),
        },
        "leakageAudit": {
            "path": str((EVIDENCE_DIR / "leakage-audit.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(EVIDENCE_DIR / "leakage-audit.json"),
        },
    }
    # Publish the diagnostic-cutoff prior artifact as the canonical adapter
    # artifact (single chronological cutoff 2026-12-09); earlier folds stay in
    # priors/ for callers that need a fit before an earlier origin.
    shutil.copyfile(PRIORS_DIR / "diagnostic_repeat.json",
                    EVIDENCE_DIR / "prior-artifact.json")
    artifact_shas["published"] = cp.sha256_file(EVIDENCE_DIR / "prior-artifact.json")
    hashes = collect_hashes(artifact_shas, shrink)
    write_json(EVIDENCE_DIR / "hashes.json", hashes)
    write_json(EVIDENCE_DIR / "diagnostic-summary.json", {
        "schemaVersion": "part-2-task-1-diagnostic-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "retrospective": True,
            "diagnosticOnly": True,
            "activationAllowed": False,
            "blocks": list(DIAG_FOLDS),
            "evidenceRoles": {"final_validation": "diagnostic",
                              "diagnostic_repeat": "diagnostic"},
            "priorUpdateRule": RUN_PRIOR_UPDATE_RULE,
            "evalVersion": (
                oe.LEGACY_EVAL_VERSION
                if RUN_PRIOR_UPDATE_RULE == oe.LEGACY_PRIOR_UPDATE_RULE
                else oe.EVAL_VERSION),
        },
        "selection": selection,
        "foldCutoffs": {fold: {key: FOLDS[fold][key] for key in
                               ("cutoff", "fitOrigin", "targetStart", "targetEnd")}
                        for fold in DIAG_FOLDS},
        "selectedShrinkage": shrink,
        "artifactShas": artifact_shas,
        "store": {
            "records": len(records),
            "arms": list(ARMS),
            "appended": append.get("appended"),
            "replayed": len(append.get("replayedKeys") or []),
            "recordsSha256": store_validation.get("recordsSha256"),
            "appendLogSha256": append.get("appendLogSha256"),
            "validation": {
                "storeVersion": store_validation.get("storeVersion"),
                "manifestSha256": store_validation.get("manifestSha256"),
                "recordCount": store_validation.get("recordCount"),
                "distinctRowKeys": store_validation.get("distinctRowKeys"),
                "armCounts": store_validation.get("armCounts"),
                "statusCounts": store_validation.get("statusCounts"),
                "recordsSha256": store_validation.get("recordsSha256"),
            },
        },
        "failures": failures,
        "leakageAudit": audit["leakage"],
        "artifacts": artifacts_written,
        "hashes": {
            "path": str((EVIDENCE_DIR / "hashes.json").relative_to(ROOT)),
            "sha256": cp.sha256_file(EVIDENCE_DIR / "hashes.json"),
        },
        "publishedPriorArtifact": {
            "path": str((EVIDENCE_DIR / "prior-artifact.json").relative_to(ROOT)),
            "sha256": artifact_shas["published"],
            "fitCutoff": FOLDS["diagnostic_repeat"]["cutoff"],
        },
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    })
    return {
        "scorecard": scorecard,
        "scorecardExtended": scorecard_extended,
        "contexts": contexts,
        "perCase": per_case,
        "predictions": predictions,
        "records": records,
        "selection": selection,
        "manifest": manifest,
    }


def contexts_cases(contexts) -> list[dict]:
    """Envelope cases in context order (canonical, with outcomes/cohorts)."""
    return [ctx["case"] for ctx in contexts]


# ---------------------------------------------------------------------------
# Cohort coverage, tables and calibration
# ---------------------------------------------------------------------------


def cohort_coverage_from_labels() -> dict:
    """Full-cohort coverage for the diagnostic blocks from Task 2 case labels."""
    blocks = {"final_validation", "diagnostic_repeat"}
    rows = []
    with gzip.open(LABELS_PATH, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("block") in blocks:
                rows.append(row)

    def summarize(subset, *, label: str) -> dict:
        outcome_states = Counter(row.get("outcomeState") for row in subset)
        debut_classes = Counter(row.get("rookieSeason") for row in subset
                                if row.get("debut"))
        early = Counter(row.get("earlyBucket") for row in subset
                        if row.get("earlyBucket") is not None)
        return {
            "label": label,
            "cases": len(subset),
            "distinctOutcomes": len({f"{row['targetDate']}|{row['gameId']}|{row['playerId']}"
                                     for row in subset}),
            "distinctPlayers": len({row["playerId"] for row in subset}),
            "outcomeStates": dict(sorted(outcome_states.items())),
            "debutCases": sum(1 for row in subset if row.get("debut")),
            "debutsByRookieClass": {str(key): value for key, value in
                                    sorted(debut_classes.items(), key=lambda x: str(x[0]))},
            "trueRookieCases": sum(1 for row in subset if row.get("trueRookie")),
            "earlyRookieCases": sum(1 for row in subset if row.get("earlyRookie")),
            "earlyBucketCounts": {str(key): int(value) for key, value in
                                  sorted(early.items())},
            "injuryReturnCases": sum(1 for row in subset if row.get("injuryReturn")),
            "roleChangeCases": sum(1 for row in subset if row.get("roleChange")),
            "stableRoleCases": sum(1 for row in subset if row.get("stableRole")),
            "bioUnavailableCases": sum(1 for row in subset if not row.get("bioAvailable")),
        }

    result = {
        "schemaVersion": "part-2-task-1-cohort-coverage-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "source": str(LABELS_PATH.relative_to(ROOT)),
        "sourceSha256": cp.sha256_file(LABELS_PATH),
        "labels": {
            "note": ("all Task 2 blocks are already inspected; final_validation "
                     "and diagnostic_repeat are evidenceRole diagnostic and are "
                     "never confirmation evidence"),
            "debutDefinition": "trueRookie with priorVerifiedAppearances == 0",
            "firstThroughFifthAppearances": "earlyBucket 0 (debut) and 1..4 "
                                            "(2nd..5th verified appearances)",
        },
        "r1": {},
        "allLeads": {},
    }
    for fold in DIAG_FOLDS:
        block = FOLDS[fold]["block"]
        block_rows = [row for row in rows if row["block"] == block]
        r1 = [row for row in block_rows if int(row["leadOffsetDays"]) == 1]
        result["r1"][block] = summarize(r1, label=f"{block} R1 (selected lead)")
        result["allLeads"][block] = summarize(
            block_rows, label=f"{block} R1+R3+R7")
    combined_r1 = [row for row in rows
                   if int(row["leadOffsetDays"]) == 1]
    combined_all = rows
    result["r1"]["combined"] = summarize(combined_r1, label="both blocks R1")
    result["allLeads"]["combined"] = summarize(combined_all,
                                               label="both blocks R1+R3+R7")
    return result


def _selection_counts(cases) -> dict:
    selection = Counter(case.get("_selection") or "unknown" for case in cases)
    return dict(sorted(selection.items()))


def _cohort_specs():
    """Cohort definitions used in tables; descriptive and label-based."""
    return [
        ("all_matched", "All selected cases", lambda case: True),
        ("final_validation", "final_validation block",
         lambda case: case.get("block") == "final_validation"),
        ("diagnostic_repeat", "diagnostic_repeat block",
         lambda case: case.get("block") == "diagnostic_repeat"),
        ("debut", "Verified debut (earlyBucket 0)",
         lambda case: bool(case.get("debut"))),
        ("appearance_2", "2nd appearance (earlyBucket 1)",
         lambda case: case.get("earlyBucket") == 1),
        ("appearance_3", "3rd appearance (earlyBucket 2)",
         lambda case: case.get("earlyBucket") == 2),
        ("appearance_4", "4th appearance (earlyBucket 3)",
         lambda case: case.get("earlyBucket") == 3),
        ("appearance_5", "5th appearance (earlyBucket 4)",
         lambda case: case.get("earlyBucket") == 4),
        ("appearance_6", "6th appearance (earlyBucket 5)",
         lambda case: case.get("earlyBucket") == 5),
        ("first_through_fifth", "First-through-fifth appearances",
         lambda case: case.get("earlyBucket") in (0, 1, 2, 3, 4)),
        ("true_rookie_6plus", "True rookie, 6+ prior appearances",
         lambda case: bool(case.get("trueRookie"))
         and int(case.get("priorVerifiedAppearances") or 0) >= 6),
        ("injury_return", "Injury return (all horizons)",
         lambda case: bool(case.get("injuryReturn"))),
        ("injury_return_h0", "Injury return, first game back (h0)",
         lambda case: bool(case.get("injuryReturn"))
         and case.get("returnHorizon") == 0),
        ("injury_return_h1_5", "Injury return, horizons 1-5",
         lambda case: bool(case.get("injuryReturn"))
         and case.get("returnHorizon") in (1, 2, 3, 4, 5)),
        ("established", "Other (non-rookie, non-return)",
         lambda case: not case.get("trueRookie")
         and not case.get("injuryReturn")),
        ("missing_bio", "Bio unavailable / missing draft covariates",
         lambda case: not case.get("bioAvailable")),
    ]


def build_cohort_tables(cases, predictions) -> dict:
    tables = []
    for key, label, predicate in _cohort_specs():
        mask = _cohort_mask(cases, predicate)
        subset = [case for case, keep in zip(cases, mask) if keep]
        outcome_states = Counter(
            (case.get("outcome") or {}).get("outcomeState") for case in subset)
        debut_classes = Counter(
            case.get("rookieSeason") for case in subset if case.get("debut"))
        entry = {
            "cohort": key,
            "label": label,
            "coveredCases": len(subset),
            "distinctOutcomes": len({case["playerGameKey"] for case in subset}),
            "outcomeStates": dict(sorted(outcome_states.items())),
            "debutsByRookieClass": {str(k): v for k, v in
                                    sorted(debut_classes.items(), key=lambda x: str(x[0]))},
            "forecastAvailable": {},
            "matched": {},
            "pairedDiffStratifiedMinusBroad": {},
            "fallback": {
                "broad_pool": 0,
                "stratified_prior": sum(
                    1 for case in subset
                    if (predictions.get(case["caseKey"], {})
                        .get("stratified_prior", {}) or {}).get("fpts") is None),
            },
        }
        for arm in ARMS:
            available = sum(1 for case in subset
                            if (predictions.get(case["caseKey"], {})
                                .get(arm, {}) or {}).get("fpts") is not None)
            entry["forecastAvailable"][arm] = available
            entry["matched"][arm] = flat_metrics(cases, predictions, arm=arm, mask=mask)
        entry["pairedDiffStratifiedMinusBroad"] = paired_point_diff(
            cases, predictions, left="stratified_prior", right="broad_pool",
            mask=mask)
        tables.append(entry)
    return {
        "schemaVersion": "part-2-task-1-cohort-tables-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "retrospective": True,
            "diagnosticOnly": True,
            "activationAllowed": False,
            "note": ("report cohort coverage before matched accuracy; matched "
                     "metrics use verified_played (authoritative) outcomes "
                     "only; single-class results are descriptive (no release "
                     "inference); dark/overlapping cohorts are label-based and "
                     "not mutually exclusive"),
        },
        "cases": len(cases),
        "tables": tables,
    }


MINUTES_BINS = (
    (0.0, 10.0, "<10"),
    (10.0, 18.0, "10-18"),
    (18.0, 24.0, "18-24"),
    (24.0, 30.0, "24-30"),
    (30.0, 38.0, "30-38"),
    (38.0, 72.0, "38+"),
)


def build_calibration_tables(cases, predictions) -> dict:
    """Minutes calibration by predicted-median bin for both arms."""
    rows = []
    for index, case in enumerate(cases):
        outcome = case.get("outcome") or {}
        if outcome.get("outcomeState") != pc.OUTCOME_VERIFIED_PLAYED:
            continue
        pred = predictions.get(case["caseKey"], {})
        for arm in ARMS:
            entry = pred.get(arm)
            if not entry or entry.get("fpts") is None:
                continue
            minutes = np.asarray(entry["minutes"], dtype=np.float64)
            rows.append({
                "arm": arm,
                "caseKey": case["caseKey"],
                "predMedian": float(np.median(minutes)),
                "actual": float(outcome["actualMinutes"]),
                "q10": float(np.quantile(minutes, 0.10)),
                "q25": float(np.quantile(minutes, 0.25)),
                "q75": float(np.quantile(minutes, 0.75)),
                "q90": float(np.quantile(minutes, 0.90)),
            })
    tables = []
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        overall = _calibration_row(arm_rows)
        bins = []
        for low, high, label in MINUTES_BINS:
            bucket = [row for row in arm_rows
                      if low <= row["predMedian"] < high]
            bins.append({"bin": label, "low": low, "high": high,
                         **_calibration_row(bucket)})
        tables.append({"arm": arm, "overall": overall, "bins": bins})
    return {
        "schemaVersion": "part-2-task-1-minutes-calibration-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {"retrospective": True, "diagnosticOnly": True,
                   "note": "verified_played matched cases; bins by forecast median minutes"},
        "tables": tables,
    }


def _calibration_row(rows) -> dict:
    if not rows:
        return {"cases": 0}
    actual = np.asarray([row["actual"] for row in rows])
    pred = np.asarray([row["predMedian"] for row in rows])
    cov50 = np.asarray([row["q25"] <= row["actual"] <= row["q75"] for row in rows], dtype=float)
    cov80 = np.asarray([row["q10"] <= row["actual"] <= row["q90"] for row in rows], dtype=float)
    width50 = np.asarray([row["q75"] - row["q25"] for row in rows])
    width80 = np.asarray([row["q90"] - row["q10"] for row in rows])
    return {
        "cases": len(rows),
        "meanPredMedianMinutes": round(float(pred.mean()), 4),
        "meanActualMinutes": round(float(actual.mean()), 4),
        "medianMae": round(float(np.median(np.abs(pred - actual))), 4),
        "meanAbsError": round(float(np.mean(np.abs(pred - actual))), 4),
        "coverage50": round(float(cov50.mean()), 4),
        "coverage80": round(float(cov80.mean()), 4),
        "meanWidth50": round(float(width50.mean()), 4),
        "meanWidth80": round(float(width80.mean()), 4),
    }


# ---------------------------------------------------------------------------
# Audit cases
# ---------------------------------------------------------------------------


def _profile_rate_summary(profile, rows, ctx, params):
    """Personal vs prior rate exposure for an audit case."""
    if profile is None:
        return None
    metadata = profile.get("onlineRoleMetadata") or {}
    multiple = float(params.get("returnHalfLifeMultiplier", 3.0)) \
        if ctx["returnCase"] else 1.0
    h_rate = float(params["rateHalfLifeDays"]) * multiple
    weights = oe._daily_weights(rows, ctx["target"], h_rate, ctx["team"]) \
        if rows else np.zeros(0)
    minutes = np.array([float(r.get("min", 0) or 0) for r in rows], dtype=float)
    exposure = float(np.dot(weights, minutes)) if len(rows) else 0.0
    e0 = float(params["ratePriorMinutes"])
    rates = np.asarray(profile.get("rates"))
    return {
        "rateHalfLifeDays": h_rate,
        "personalRateExposureMinutes": round(exposure, 4),
        "priorRateExposureMinutes": e0,
        "personalRateShare": round(exposure / max(exposure + e0, 1e-9), 4),
        "profileRatesRow0": [round(float(x), 5) for x in rates[0].tolist()],
        "rateColumns": ["fga2", "fga3", "fta"],
        "mHat": metadata.get("mHat"),
        "sigma": metadata.get("sigma"),
        "priorMinutesMean": metadata.get("priorMinutesMean"),
        "priorSource": metadata.get("priorSource"),
        "stratum": metadata.get("stratum"),
        "usedFallback": metadata.get("usedFallback"),
        "fallbackReason": metadata.get("fallbackReason"),
        "exposureWeight": metadata.get("exposureWeight"),
        "rowsUsed": metadata.get("rowsUsed"),
    }


def _percentile_summary(values):
    arr = np.asarray(values, dtype=np.float64)
    if not len(arr):
        return None
    return {
        "median": round(float(np.median(arr)), 4),
        "p10": round(float(np.quantile(arr, 0.10)), 4),
        "p90": round(float(np.quantile(arr, 0.90)), 4),
        "mean": round(float(arr.mean()), 4),
    }


def select_audit_cases(contexts, per_case, predictions, params=None) -> dict:
    """Pick one representative case for each required audit category."""
    by_key = {ctx["caseKey"]: ctx for ctx in contexts}

    def outcome_state(ctx):
        return (ctx["case"].get("outcome") or {}).get("outcomeState")

    def details(ctx):
        case = ctx["case"]
        entry = per_case[ctx["caseKey"]]
        arms = entry["arms"]
        outcome = case.get("outcome") or {}
        resolution = ((arms.get("stratified_prior") or {}).get("profile") or {}).get(
            "priorResolution") or {}
        profile = (arms.get("stratified_prior") or {}).get("profile")
        result = {
            "caseKey": ctx["caseKey"],
            "legacyCaseId": ctx["legacyCaseId"],
            "playerId": ctx["playerId"],
            "targetDate": ctx["target"],
            "origin": ctx["origin"],
            "block": ctx["block"],
            "fold": ctx["fold"],
            "cohorts": {
                "debut": bool(case.get("debut")),
                "trueRookie": bool(case.get("trueRookie")),
                "earlyBucket": case.get("earlyBucket"),
                "injuryReturn": bool(case.get("injuryReturn")),
                "returnHorizon": case.get("returnHorizon"),
                "priorVerifiedAppearances": case.get("priorVerifiedAppearances"),
                "fixedThroughDate": case.get("fixedThroughDate"),
                "bioAvailable": bool(case.get("bioAvailable")),
            },
            "personalHistory": {
                "rowsAll": len(ctx["rowsAll"]),
                "rowsFixed": len(ctx["rowsFixed"]),
                "firstRowDate": ctx["firstRowDate"],
                "lastRowDate": ctx["lastRowDate"],
                "priorVerifiedAppearances": case.get("priorVerifiedAppearances"),
            },
            "outcome": {
                "outcomeState": outcome.get("outcomeState"),
                "actualMinutes": outcome.get("actualMinutes"),
                "actualFpts": outcome.get("actualFpts"),
            },
            "priorResolution": {
                "parent": resolution.get("parent"),
                "stratum": resolution.get("stratum"),
                "usedFallback": resolution.get("usedFallback"),
                "fallbackReason": resolution.get("fallbackReason"),
                "covariates": resolution.get("covariates"),
                "shrinkage": resolution.get("shrinkage"),
            },
            "broadArm": {},
            "challengerArm": {},
        }
        for arm, arm_key in (("broad_pool", "broadArm"),
                             ("stratified_prior", "challengerArm")):
            arm_result = arms.get(arm) or {}
            if arm_result.get("status") != "issued":
                result[arm_key] = {"status": arm_result.get("status"),
                                   "reason": arm_result.get("reason")}
                continue
            fpts = np.asarray(arm_result["fpts"], dtype=np.float64)
            minutes = np.asarray(arm_result["minutes"], dtype=np.float64)
            result[arm_key] = {
                "status": "issued",
                "fpts": _percentile_summary(fpts),
                "minutes": _percentile_summary(minutes),
                "draws": oe.DRAW_COUNT,
                "seed": ctx["seed"],
            }
            if arm == "stratified_prior":
                result[arm_key]["profile"] = _profile_rate_summary(
                    arm_result["profile"], ctx["rowsAll"], ctx,
                    params or {"rateHalfLifeDays": 60, "ratePriorMinutes": 60,
                               "returnHalfLifeMultiplier": 3.0})
        return result

    def pick(predicate):
        for ctx in contexts:
            if predicate(ctx):
                return ctx
        return None

    chosen = {
        "debut_zero_history": pick(lambda ctx: bool(ctx["case"].get("debut"))
                                   and outcome_state(ctx) == pc.OUTCOME_VERIFIED_PLAYED
                                   and not ctx["rowsAll"]
                                   and not ((per_case[ctx["caseKey"]]["arms"].get(
                                       "stratified_prior") or {}).get("profile") or {}
                                       ).get("priorResolution", {}).get("usedFallback")),
        "thin_history_promotion": pick(
            lambda ctx: ctx["case"].get("earlyBucket") in (2, 3, 4)
            and outcome_state(ctx) == pc.OUTCOME_VERIFIED_PLAYED
            and 1 <= len(ctx["rowsAll"]) <= 4
            and not ctx["case"].get("injuryReturn")
            and ctx["fold"] == "diagnostic_repeat"
            and not (((per_case[ctx["caseKey"]]["arms"].get(
                "stratified_prior") or {}).get("profile") or {}
                ).get("priorResolution", {}).get("usedFallback"))
            ) or pick(
            lambda ctx: ctx["case"].get("earlyBucket") in (2, 3, 4)
            and outcome_state(ctx) == pc.OUTCOME_VERIFIED_PLAYED
            and 1 <= len(ctx["rowsAll"]) <= 4
            and not ctx["case"].get("injuryReturn")) or pick(
            lambda ctx: ctx["case"].get("earlyBucket") in (2, 3, 4)
            and outcome_state(ctx) == pc.OUTCOME_VERIFIED_PLAYED
            and 1 <= len(ctx["rowsAll"]) <= 4),
        "return_meaningful_history": pick(
            lambda ctx: bool(ctx["case"].get("injuryReturn"))
            and ctx["case"].get("returnHorizon") == 0
            and outcome_state(ctx) == pc.OUTCOME_VERIFIED_PLAYED
            and len(ctx["rowsFixed"]) >= 8
            and sum(float(r.get("min", 0) or 0) for r in ctx["rowsFixed"]) >= 150.0),
        "missing_draft_data": pick(
            lambda ctx: not ctx["case"].get("bioAvailable")
            and outcome_state(ctx) == pc.OUTCOME_VERIFIED_PLAYED),
    }
    if chosen["debut_zero_history"] is None:
        chosen["debut_zero_history"] = pick(
            lambda ctx: bool(ctx["case"].get("debut"))
            and outcome_state(ctx) == pc.OUTCOME_VERIFIED_PLAYED)
    if chosen["missing_draft_data"] is None:
        chosen["missing_draft_data"] = pick(
            lambda ctx: not ctx["case"].get("bioAvailable"))
    result = {
        "schemaVersion": "part-2-task-1-audit-cases-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {"retrospective": True, "diagnosticOnly": True,
                   "note": ("representative cases for the required audit "
                            "categories; every case is a retrospective "
                            "diagnostic, not a serving forecast")},
        "categories": {},
    }
    for name, ctx in chosen.items():
        if ctx is None:
            result["categories"][name] = None
            continue
        result["categories"][name] = details(ctx)
    return result


# ---------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------


def collect_hashes(artifact_shas: dict, shrink: dict | None = None) -> dict:
    """SHA-256 manifest of inputs, code, prior artifacts and evidence files."""
    files = {
        "inputs": {
            "database": DB_PATH,
            "bios": BIOS_PATH,
            "tuning": TUNING_PATH,
            "labels": LABELS_PATH,
            "cases": CASES_PATH,
        },
        "code": {
            "adapter": ROOT / "model/challenger_prior.py",
            "tests": ROOT / "tests/test_challenger_prior.py",
            "test_symlink": ROOT / "model/test_challenger_prior.py",
            "driver": ROOT / "implementation/prospective-2027/part-2-task-1/run_diagnostic.py",
            "fixtureBuilder": ROOT / "implementation/prospective-2027/part-2-task-1/build_fixtures.py",
        },
        "fixtures": {
            str(path.relative_to(ROOT)): path
            for path in sorted((ROOT / "model/fixtures/prospective-2027/prior").iterdir())
            if path.is_file()
        },
        "priorArtifacts": {
            f"priors/{fold}.json": PRIORS_DIR / f"{fold}.json" for fold in FOLDS
        },
        "evidence": {
            str(path.relative_to(ROOT)): path
            for path in sorted(EVIDENCE_DIR.rglob("*"))
            if path.is_file()
            and path.name not in ("hashes.json", "diagnostic-summary.json")
            and "__pycache__" not in path.parts
        },
    }
    output = {
        "schemaVersion": "part-2-task-1-hashes-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "retrospective": True,
            "diagnosticOnly": True,
            "priorUpdateRule": RUN_PRIOR_UPDATE_RULE,
            "evalVersion": (
                oe.LEGACY_EVAL_VERSION
                if RUN_PRIOR_UPDATE_RULE == oe.LEGACY_PRIOR_UPDATE_RULE
                else oe.EVAL_VERSION),
        },
        "selectedShrinkage": dict(shrink or {}),
        "priorArtifactShas": dict(artifact_shas),
        "groups": {},
    }
    for group, mapping in files.items():
        output["groups"][group] = {
            str(key): {"sha256": cp.sha256_file(path),
                       "bytes": path.stat().st_size}
            for key, path in mapping.items()
            if path.exists()
        }
    return output


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "fit", "tune", "diagnostic"),
                        default="all")
    parser.add_argument("--limit", type=int, default=0,
                        help="override the bounded diagnostic slice size (smoke runs)")
    parser.add_argument("--refit-artifacts", action="store_true",
                        help="force refitting challenger prior artifacts")
    parser.add_argument(
        "--prior-update-rule", choices=oe.PRIOR_UPDATE_RULES,
        default=oe.LEGACY_PRIOR_UPDATE_RULE,
        help=("prior update rule passed to build_pooled_profile / "
              "build_challenger_profile; default v1_double_empty reproduces "
              "the archived online-role-eval-1 evidence in this directory, "
              "pass v2_single_empty with a new --evidence-dir for the "
              "corrected Fix 5 prior-once rule"))
    parser.add_argument(
        "--evidence-dir", type=Path, default=None,
        help=("write stage outputs under this directory (must be inside the "
              "project root); default is the archived evidence directory. "
              "Use e.g. implementation/prospective-2027/part-2-task-1/"
              "fix5-prior/v2-evidence for a corrected rerun so archived v1 "
              "evidence is never mutated"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    global EVIDENCE_DIR, PRIORS_DIR, STORE_DIR, SCORECARD_DIR
    global CONTROLS_SCORECARD_DIR, RUN_PRIOR_UPDATE_RULE
    RUN_PRIOR_UPDATE_RULE = args.prior_update_rule
    if args.evidence_dir is not None:
        requested = args.evidence_dir
        if not requested.is_absolute():
            requested = (ROOT / requested).resolve()
        try:
            requested.relative_to(ROOT)
        except ValueError as error:
            raise SystemExit(
                f"--evidence-dir must be inside the project root: {requested}")
        EVIDENCE_DIR = requested
        PRIORS_DIR = EVIDENCE_DIR / "priors"
        STORE_DIR = EVIDENCE_DIR / "store"
        SCORECARD_DIR = EVIDENCE_DIR / "scorecard"
        CONTROLS_SCORECARD_DIR = EVIDENCE_DIR / "scorecard-with-controls"
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    tuning = json.loads(TUNING_PATH.read_text(encoding="utf-8"))
    params = dict(tuning["pooled"])
    con = _connect_db()
    index = ro.EvidenceIndex(con)
    try:
        refit = args.refit_artifacts or args.stage in ("all", "fit")
        base_by_fold, artifacts, prior_summary = prepare_priors(
            index, con, refit_artifacts=refit)
        artifact_shas = {fold: prior_summary["folds"][fold]["artifactSha256"]
                         for fold in FOLDS}
        if args.stage in ("all", "tune"):
            tuning_payload = run_tuning(index, base_by_fold, artifacts, params)
            shrink = dict(tuning_payload["selectedShrinkage"])
            # Freeze the selected shrinkage into the diagnostic artifacts.
            for fold in DIAG_FOLDS:
                artifact = dict(artifacts[fold])
                artifact["shrinkage"] = dict(shrink)
                path = PRIORS_DIR / f"{fold}.json"
                sha = cp.write_prior_artifact(artifact, path)
                artifacts[fold] = artifact
                artifact_shas[fold] = sha
            prior_summary["folds"][fold]["artifactSha256"] = artifact_shas[fold]
            prior_summary["selectedShrinkage"] = shrink
            write_json(EVIDENCE_DIR / "prior-fit-summary.json", prior_summary)
        elif args.stage == "diagnostic":
            tuning_path = EVIDENCE_DIR / "tuning-shrinkage.json"
            if not tuning_path.exists():
                raise SystemExit(
                    "tuning-shrinkage.json missing; run --stage tune first")
            tuning_payload = json.loads(tuning_path.read_text(encoding="utf-8"))
            shrink = dict(tuning_payload["selectedShrinkage"])
        else:
            shrink = None
        if args.stage in ("all", "diagnostic"):
            if args.limit:
                global TARGET_SLICE_CASES
                TARGET_SLICE_CASES = int(args.limit)
            run_diagnostic(index, base_by_fold, artifacts, artifact_shas,
                           params, shrink)
        print(f"[done] stage={args.stage} total={round(time.perf_counter()-started,1)}s",
              flush=True)
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
