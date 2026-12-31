#!/usr/bin/env python3
"""Part II.2 bounded retrospective diagnostic: robust online workload update.

Fits the robust clip/persistence/decay parameters on earlier chronological
development folds, freezes them to ``robust-params.json``, then simulates the
robust arm and a same-simulator rebuilt ``recent_workload`` control (plus the
retained Task 2 ``recent_workload`` predictions) on a bounded one-step
(lead-1) retrospective slice of the shared envelope.  It stores contract-shaped
predictions, writes a paired scorecard, exports one-step forecast rows and
applies the real Part I.2 episode grade, and records per-game accuracy.

Run from the project root:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      implementation/prospective-2027/part-2-task-2/run_diagnostic.py

All inputs are read-only; artifacts are written under
``implementation/prospective-2027/part-2-task-2/``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_robust_workload as rw  # noqa: E402
from model import episode_grade as eg  # noqa: E402
from model import online_role_eval as oe  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402
from model import replay_origin as ro  # noqa: E402

EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-2"
TASK2_ROOT = ROOT / "data/eval/20261230/online-role-updates"
OUTCOMES_PATH = TASK2_ROOT / "cases/outcomes.jsonl.gz"
EPISODES_PATH = TASK2_ROOT / "cases/episodes.jsonl.gz"
PRIORS_DIR = TASK2_ROOT / "priors"
PREDICTIONS_PATH = TASK2_ROOT / "predictions/predictions-merged.npz"
DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"

ARMS = [rw.ARM_CONTROL, rw.ARM_BASE_REBUILT, rw.ARM_ROBUST]
BASE_ENTITY = rw.ARM_BASE_REBUILT
CANDIDATE = rw.ARM_ROBUST

FIT_WINDOW = ("2025-11-22", "2025-12-05")
VAL_WINDOW = ("2026-01-02", "2026-01-15")
CONFIRMATION_WINDOW = ("2026-01-16", "2026-01-18")
DIAGNOSTIC_WINDOW = ("2026-12-16", "2026-12-18")
#: Task 2 scorecard label block -> prior-pool / case.jsonl block and episode block.
LABEL_BLOCK_TO_TASK2 = {"development": "development", "confirmation": "confirmation",
                        "diagnostic_repeat": "diagnostic", "final_validation": "final_validation"}
TASK2_BLOCK_TO_LABEL = {value: key for key, value in LABEL_BLOCK_TO_TASK2.items()}
FIT_LIMIT = 200
VAL_LIMIT = 150


def sha256_file(path: Path) -> str:
    return pc.sha256_file(path)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
                    encoding="utf-8")


def _json_default(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"not JSON serialisable: {type(value)}")


def load_outcomes() -> tuple[dict[str, dict], list[dict]]:
    """Load Task 2 grading-only outcomes keyed by ``targetDate|gameId|playerId``."""
    by_key: dict[str, dict] = {}
    raw: list[dict] = []
    with gzip.open(OUTCOMES_PATH, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            raw.append(row)
            key = f"{row.get('targetDate')}|{row.get('gameId')}|{row.get('playerId')}"
            by_key[key] = row
    return by_key, raw


def episode_outcome_rows(raw_outcomes: list[dict]) -> list[dict]:
    """Flatten Task 2 grading-only outcomes into episode-grade outcome rows."""
    state_map = {
        "verified_played": ("authoritative_played", True),
        "authoritative_played": ("authoritative_played", True),
        "provisional_played": ("provisional_played", False),
        "verified_dnp": ("verified_dnp", False),
        "pending": ("pending", False),
        "missing": ("missing", False),
    }
    rows: list[dict] = []
    for row in raw_outcomes:
        box = row.get("boxScore") or {}
        state_raw = str(row.get("resultState") or "other")
        state, authoritative = state_map.get(state_raw, (state_raw, False))
        item = {
            "outcomeId": row.get("outcomeId"),
            "playerId": str(row.get("playerId")),
            "gameId": str(row.get("gameId")),
            "targetDate": row.get("targetDate"),
            "season": str(row.get("season")),
            "outcomeState": state,
            "authoritative": authoritative,
            "minutes": row.get("minutes"),
            "fga": box.get("fga"),
            "fta": box.get("fta"),
            "ast": box.get("ast"),
            "fpts": row.get("fpts"),
            "labelRevisionId": "task2-outcomes-1",
        }
        if row.get("resultState") in ("verified_played", "authoritative_played") and box:
            try:
                item["fpts"] = float(oe.fast_score_lines([dict(box)], rw.PRIMARY_WEIGHTS)[0])
            except Exception:  # noqa: BLE001 - fpts is descriptive for follow-up labels
                pass
            item["opportunities"] = float(
                float(box.get("fga", 0) or 0)
                + rw.OPPORTUNITY_FT_WEIGHT * float(box.get("fta", 0) or 0)
                + float(box.get("ast", 0) or 0))
        rows.append(item)
    return rows


def load_episodes(windows: dict[str, tuple[str, str]]) -> tuple[list[dict], dict]:
    """Role-episode roster restricted to the bounded target windows.

    ``windows`` is keyed by the Task 2 scorecard block label
    (``confirmation``, ``diagnostic_repeat``); ``episodes.jsonl`` uses the
    Task 2 case block names (``confirmation``, ``diagnostic``).
    """
    episodes: list[dict] = []
    stats = {"blockEpisodes": Counter(), "selected": 0, "triggerWindow": {},
             "blockMapping": dict(LABEL_BLOCK_TO_TASK2)}
    with gzip.open(EPISODES_PATH, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("recordType") != "roleEpisode":
                continue
            task2_blocks = [b for b in (row.get("blocks") or []) if b in TASK2_BLOCK_TO_LABEL]
            ep_blocks = [TASK2_BLOCK_TO_LABEL[b] for b in task2_blocks
                         if TASK2_BLOCK_TO_LABEL[b] in windows]
            if not ep_blocks:
                continue
            for b in ep_blocks:
                stats["blockEpisodes"][b] += 1
            trigger = date.fromisoformat(str(row.get("triggerDate"))[:10])
            chosen = None
            for block in ep_blocks:
                w0, w1 = windows[block]
                lo = date.fromisoformat(w0) - timedelta(days=8)
                hi = date.fromisoformat(w1) - timedelta(days=1)
                if lo <= trigger <= hi:
                    chosen = block
                    break
            if chosen is None:
                continue
            item = dict(row)
            item["block"] = chosen
            episodes.append(item)
            stats["selected"] += 1
    episodes.sort(key=lambda r: (str(r.get("block")), str(r.get("triggerDate")),
                                 str(r.get("playerId")), str(r.get("episodeId"))))
    stats["blockEpisodes"] = dict(stats["blockEpisodes"])
    stats["triggerWindow"] = {block: [
        (date.fromisoformat(windows[block][0]) - timedelta(days=8)).isoformat(),
        (date.fromisoformat(windows[block][1]) - timedelta(days=1)).isoformat(),
    ] for block in windows}
    return episodes, stats


def verify_loader_against_evidence(db_path: Path, histories: dict, *,
                                   origins: list[str],
                                   origin_players: dict[str, set[str]]) -> dict:
    """Cross-check the direct history loader against ``EvidenceIndex`` histories."""
    import sqlite3
    started = time.perf_counter()
    connection = sqlite3.connect(
        "file:" + str(Path(db_path).resolve()) + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    index = ro.EvidenceIndex(connection)
    checked = []
    mismatches = []
    try:
        for origin in origins:
            origin_iso = rw._iso(origin)
            evidence = index.evidence(
                origin_iso, target_date=str(origin_iso)[:10], policy="strict",
                calibration_mode="none", include_team=False,
                include_role_events=False, include_injuries=False,
                include_opportunity=False, include_schedule=False,
                league="1411448359499075584",
                season=(int(str(origin_iso)[:4]) if int(str(origin_iso)[5:7]) >= 10
                        else int(str(origin_iso)[:4]) - 1),
                fallback_weights=dict(oe.PRIMARY_WEIGHTS),
                fallback_scoring_provenance="online_role_eval_primary_fallback")
            evidence_histories = evidence.get("histories") or {}
            requested = origin_players.get(origin_iso, set())
            players = sorted(requested)
            for player in players:
                ours = (histories.get(origin_iso) or {}).get(player) or []
                theirs = evidence_histories.get(player) or []
                ours_played = [row for row in ours if float(row.get("min", 0) or 0) > 0]
                theirs_played = [row for row in theirs if float(row.get("min", 0) or 0) > 0]
                ours_keys = [(str(r.get("date")), str(r.get("game")), round(float(r.get("min", 0) or 0), 5),
                              r.get("fga"), r.get("fta"), r.get("ast")) for r in ours_played]
                theirs_keys = [(str(r.get("date")), str(r.get("game")), round(float(r.get("min", 0) or 0), 5),
                                r.get("fga"), r.get("fta"), r.get("ast")) for r in theirs_played]
                match = ours_keys == theirs_keys
                checked.append({"origin": origin_iso, "player": str(player),
                                "rows": len(ours), "playedRows": len(ours_played),
                                "evidencePlayedRows": len(theirs_played),
                                "match": match,
                                "maxDate": max((str(r.get("date")) for r in ours), default=None),
                                "bound": ro.known_date_bound(origin_iso, None, policy="strict")})
                if not match:
                    mismatches.append({"origin": origin_iso, "player": str(player),
                                       "ours": ours_keys[:10], "theirs": theirs_keys[:10]})
    finally:
        connection.close()
    return {
        "method": "direct read-only SQLite appearance_revisions/appearances resolution "
                  "cross-checked against replay_origin.EvidenceIndex.evidence(policy='strict')",
        "origins": [rw._iso(o) for o in origins],
        "players": {origin: sorted(str(p) for p in origin_players.get(origin, set()))
                    for origin in [rw._iso(o) for o in origins]},
        "checked": checked,
        "mismatchCount": len(mismatches),
        "mismatches": mismatches[:10],
        "elapsedSeconds": round(time.perf_counter() - started, 2),
    }


def per_game_accuracy(cases: list[dict], outcomes: dict[str, dict],
                      team_predictions: dict[str, dict[str, dict]],
                      arms: list[str]) -> dict:
    """Per-game forecast accuracy for minutes, opportunities and FPTS mean."""
    rows = []
    for case in cases:
        key = f"{case.get('targetDate')}|{case.get('gameId')}|{case.get('playerId')}"
        outcome = outcomes.get(key)
        if not outcome or not outcome.get("playedVerified"):
            continue
        box = outcome.get("boxScore") or {}
        actual_minutes = float(outcome.get("minutes"))
        actual_opp = float(
            float(box.get("fga", 0) or 0)
            + rw.OPPORTUNITY_FT_WEIGHT * float(box.get("fta", 0) or 0)
            + float(box.get("ast", 0) or 0))
        actual_fpts = None
        if box:
            try:
                actual_fpts = float(oe.fast_score_lines([dict(box)], rw.PRIMARY_WEIGHTS)[0])
            except Exception:  # noqa: BLE001
                actual_fpts = outcome.get("actualFpts")
        else:
            actual_fpts = outcome.get("actualFpts")
        row = {"caseId": case.get("caseId"), "block": case.get("block"),
               "playerId": str(case.get("playerId")),
               "targetDate": case.get("targetDate"),
               "actualMinutes": actual_minutes, "actualOpportunity": actual_opp,
               "actualFpts": actual_fpts}
        for arm in arms:
            forecast = (team_predictions.get(arm) or {}).get(case.get("caseKey"))
            if not forecast or not forecast.get("usable"):
                row[f"{arm}"] = None
                continue
            row[f"{arm}"] = {
                "minutesMedian": forecast.get("minutesMedian"),
                "meanOpportunity": forecast.get("meanOpportunity"),
                "meanFpts": forecast.get("meanFpts"),
            }
        rows.append(row)
    summary: dict[str, dict] = {}
    for arm in arms:
        minutes_err = []
        opp_err = []
        fpts_err = []
        for row in rows:
            pred = row.get(arm)
            if not pred or pred.get("minutesMedian") is None:
                continue
            minutes_err.append(float(pred["minutesMedian"]) - row["actualMinutes"])
            if pred.get("meanOpportunity") is not None:
                opp_err.append(float(pred["meanOpportunity"]) - row["actualOpportunity"])
            if pred.get("meanFpts") is not None and row.get("actualFpts") is not None:
                fpts_err.append(float(pred["meanFpts"]) - float(row["actualFpts"]))
        def _stats(errors, scale):
            values = np.asarray(errors, dtype=float)
            if not values.size:
                return {"n": 0}
            absolute = np.abs(values)
            return {
                "n": int(values.size),
                "mae": float(absolute.mean()),
                "medianAbsoluteError": float(np.median(absolute)),
                "bias": float(values.mean()),
                "rmse": float(np.sqrt((values ** 2).mean())),
                "within1": float((absolute <= 1.0 * scale).mean()),
                "within2": float((absolute <= 2.0 * scale).mean()),
                "within05": float((absolute <= 0.5 * scale).mean()),
            }
        summary[arm] = {
            "minutes": _stats(minutes_err, 2.0),
            "opportunity": _stats(opp_err, 2.0),
            "fptsMean": _stats(fpts_err, 5.0),
        }
    return {"schemaVersion": "robust-workload-per-game-accuracy-1", "cases": len(rows),
            "arms": summary, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-dir", type=Path, default=EVIDENCE_DIR)
    parser.add_argument("--fit-limit", type=int, default=FIT_LIMIT)
    parser.add_argument("--val-limit", type=int, default=VAL_LIMIT)
    parser.add_argument("--skip-fit", action="store_true",
                        help="reuse frozen robust-params.json instead of refitting")
    parser.add_argument("--skip-loader-verification", action="store_true")
    parser.add_argument("--skip-episode-grade", action="store_true")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    store_dir = out_dir / "store"
    scorecard_dir = out_dir / "scorecard"

    print("[1/8] loading bounded envelope slices", flush=True)
    env = pe.load_retrospective_envelope(
        blocks=["development", "confirmation", "diagnostic_repeat"],
        lead_offsets=[1], include_features=False)
    fit_cases = env.select(blocks=["development"], lead_offsets=[1],
                           target_start=FIT_WINDOW[0], target_end=FIT_WINDOW[1],
                           limit=args.fit_limit, sample_seed="part-2-task-2-fit")
    val_cases = env.select(blocks=["development"], lead_offsets=[1],
                           target_start=VAL_WINDOW[0], target_end=VAL_WINDOW[1],
                           limit=args.val_limit, sample_seed="part-2-task-2-val")
    eval_cases = (
        env.select(blocks=["confirmation"], lead_offsets=[1],
                   target_start=CONFIRMATION_WINDOW[0], target_end=CONFIRMATION_WINDOW[1])
        + env.select(blocks=["diagnostic_repeat"], lead_offsets=[1],
                     target_start=DIAGNOSTIC_WINDOW[0], target_end=DIAGNOSTIC_WINDOW[1])
    )
    eval_cases.sort(key=lambda case: (str(case.get("block")), str(case.get("targetDate")),
                                      str(case.get("caseKey"))))
    cases_by_id = {str(case.get("legacyCaseId")): case for case in eval_cases}
    print(f"  fit={len(fit_cases)} validation={len(val_cases)} eval={len(eval_cases)} "
          f"({Counter(str(c.get('block')) for c in eval_cases)})", flush=True)

    print("[2/8] loading origin-known histories (read-only SQLite)", flush=True)
    origin_players: dict[str, set[str]] = {}
    for case in fit_cases + val_cases + eval_cases:
        origin_players.setdefault(rw._iso(case.get("origin")), set()).add(str(case.get("playerId")))
    histories, loader_stats = rw.load_origin_histories(args.db, origin_players)
    print(f"  origins={loader_stats['origins']} player-origin pairs="
          f"{loader_stats['originPlayerPairs']} rows={loader_stats['rowsSelected']} "
          f"futureKnownExcluded={loader_stats['futureKnownExcluded']}", flush=True)

    loader_verification = None
    if not args.skip_loader_verification:
        verification_origins = sorted({rw._iso(fit_cases[0].get("origin")),
                                       rw._iso(eval_cases[0].get("origin")),
                                       rw._iso(eval_cases[-1].get("origin"))})
        loader_verification = verify_loader_against_evidence(
            args.db, histories, origins=verification_origins,
            origin_players=origin_players)
        write_json(out_dir / "history-loader-verification.json", loader_verification)
        print(f"  loader vs EvidenceIndex: {len(loader_verification['checked'])} checks, "
              f"mismatches={loader_verification['mismatchCount']}", flush=True)

    print("[3/8] loading prior pools and grading-only outcomes", flush=True)
    prior_pools = {}
    for block in ("development", "confirmation", "diagnostic"):
        with open(PRIORS_DIR / f"{block}.pkl", "rb") as handle:
            prior_pools[block] = pickle.load(handle)
    outcomes_by_key, raw_outcomes = load_outcomes()

    print("[4/8] fitting clip/persistence/decay on earlier development folds", flush=True)
    fit_started = time.perf_counter()
    if args.skip_fit and (out_dir / "robust-params.json").exists():
        params = rw.load_params(out_dir / "robust-params.json")
        fit_payload = json.loads((out_dir / "robust-params.json").read_text(encoding="utf-8"))
        fit_seconds = 0.0
        print("  reusing frozen robust-params.json", flush=True)
    else:
        fit_payload = rw.fit_workload_parameters(
            fit_cases, val_cases, histories, outcomes_by_key,
            prior_pools["development"], rw.DEFAULT_BASE_PARAMS)
        params = rw.normalize_params(fit_payload)
        write_json(out_dir / "robust-params.json", fit_payload)
        fit_seconds = round(time.perf_counter() - fit_started, 2)
        print(f"  fit {fit_seconds}s; selected clip={fit_payload['robust']['clip']} "
              f"persistence={fit_payload['robust']['persistence']} "
              f"fastHL={fit_payload['robust']['fastHalfLifeDays']} "
              f"slowHL={fit_payload['robust']['slowHalfLifeDays']} "
              f"fitObjective={fit_payload['fit']['fitFold']['selected']['objective']:.4f} "
              f"valObjective={fit_payload['fit']['validationFold']['selected']['objective']:.4f} "
              f"(base val={fit_payload['fit']['validationFold']['baseRecentWorkload']['objective']:.4f})",
              flush=True)
    params_sha = sha256_file(out_dir / "robust-params.json")

    print("[5/8] simulating eval slice (rebuilt base + robust) and loading retained control", flush=True)
    retained = env.retained_predictions([rw.ARM_CONTROL], verify=True)
    retained_npz = np.load(PREDICTIONS_PATH, allow_pickle=False)
    retained_index = {str(value): idx for idx, value in enumerate(retained_npz["caseIds"])}
    predictions: dict[str, dict[str, dict]] = {arm: {} for arm in ARMS}
    sim_started = time.perf_counter()
    for index, case in enumerate(eval_cases):
        key = str(case.get("caseKey"))
        legacy = str(case.get("legacyCaseId"))
        origin = rw._iso(case.get("origin"))
        rows = (histories.get(origin) or {}).get(str(case.get("playerId"))) or []
        pool = prior_pools[LABEL_BLOCK_TO_TASK2[str(case.get("block"))]]
        for arm in (rw.ARM_BASE_REBUILT, rw.ARM_ROBUST):
            forecast = rw.forecast_case(case, rows, pool, params, arm=arm)
            prediction = {
                "usable": forecast["usable"],
                "present": forecast["present"],
                "status": forecast["status"],
                "forecastBasis": forecast["forecastBasis"],
                "reason": forecast["reason"],
                "fpts": forecast["fpts"],
                "minutes": forecast["minutes"],
                "minutesMedian": forecast["minutesMedian"],
                "meanOpportunity": forecast["meanOpportunity"],
                "meanFpts": float(np.mean(forecast["fpts"])) if forecast["present"] else None,
            }
            predictions[arm][key] = prediction
        # Retained Task 2 ``recent_workload`` control draws and opportunity means.
        item = retained.status(rw.ARM_CONTROL, key)
        if item["present"]:
            idx = retained_index.get(legacy)
            fga_mean = float(retained_npz[f"{rw.ARM_CONTROL}_fgaMean"][idx])
            fta_mean = float(retained_npz[f"{rw.ARM_CONTROL}_ftaMean"][idx])
            ast_mean = float(retained_npz[f"{rw.ARM_CONTROL}_astMean"][idx])
            mean_opp = fga_mean + rw.OPPORTUNITY_FT_WEIGHT * fta_mean + ast_mean
            predictions[rw.ARM_CONTROL][key] = {
                "usable": True, "present": True, "status": str(item["status"]),
                "forecastBasis": str(item["forecastBasis"] or "assumes_playing"),
                "reason": "",
                "fpts": np.asarray(item["fpts"], dtype=float),
                "minutes": np.asarray(item["minutes"], dtype=float),
                "minutesMedian": float(np.median(item["minutes"])),
                "meanOpportunity": float(mean_opp),
                "meanFpts": float(np.mean(item["fpts"])),
            }
        else:
            predictions[rw.ARM_CONTROL][key] = {
                "usable": False, "present": False,
                "status": str(item["status"]), "forecastBasis": None,
                "reason": f"retained_{item['status']}",
                "fpts": None, "minutes": None, "minutesMedian": None,
                "meanOpportunity": None, "meanFpts": None,
            }
        if (index + 1) % 200 == 0:
            print(f"  simulated {index + 1}/{len(eval_cases)}", flush=True)
    sim_seconds = round(time.perf_counter() - sim_started, 2)
    coverage_counts = {
        arm: {
            "usable": int(sum(1 for p in predictions[arm].values() if p["usable"])),
            "unavailable": int(sum(1 for p in predictions[arm].values() if not p["usable"])),
            "reasons": dict(Counter(p["reason"] for p in predictions[arm].values()
                                    if not p["usable"])),
        }
        for arm in ARMS
    }
    print(f"  simulations {sim_seconds}s; coverage={coverage_counts}", flush=True)
    # Rebuilt-base vs retained control agreement (sanity check of history pipeline).
    rebuilt_agreement = {"compared": 0, "maxFptsAbsDiff": None, "maxMinutesAbsDiff": None,
                         "mismatchedCases": 0}
    diffs_f = []
    diffs_m = []
    for key in predictions[rw.ARM_BASE_REBUILT]:
        ours = predictions[rw.ARM_BASE_REBUILT][key]
        theirs = predictions[rw.ARM_CONTROL][key]
        if not (ours["usable"] and theirs["usable"]):
            continue
        rebuilt_agreement["compared"] += 1
        df = float(np.max(np.abs(np.asarray(ours["fpts"]) - np.asarray(theirs["fpts"]))))
        dm = float(np.max(np.abs(np.asarray(ours["minutes"]) - np.asarray(theirs["minutes"]))))
        diffs_f.append(df)
        diffs_m.append(dm)
        if df > 1e-3 or dm > 1e-3:
            rebuilt_agreement["mismatchedCases"] += 1
    if diffs_f:
        rebuilt_agreement["maxFptsAbsDiff"] = round(max(diffs_f), 6)
        rebuilt_agreement["maxMinutesAbsDiff"] = round(max(diffs_m), 6)
        rebuilt_agreement["meanFptsAbsDiff"] = round(float(np.mean(diffs_f)), 8)
    print(f"  rebuilt base vs retained: {rebuilt_agreement}", flush=True)

    print("[6/8] writing contract store and paired scorecard", flush=True)
    manifest = pe.retrospective_manifest(
        ARMS,
        protocol_id="part-2-task-2-robust-workload-diagnostic",
        name="Part II.2 robust online workload update -- bounded retrospective diagnostic",
        version=1,
        artifact_versions={
            rw.ARM_CONTROL: "task2-retained-recent_workload-1",
            rw.ARM_BASE_REBUILT: f"challenger_robust_workload:{rw.ROBUST_VERSION}:rebuilt-base",
            rw.ARM_ROBUST: f"challenger_robust_workload:{rw.ROBUST_VERSION}:params:{params_sha[:16]}",
        },
        source_hashes=env.manifest.get("sourceHashes") or None,
    )
    records = []
    for arm in ARMS:
        for case in eval_cases:
            key = str(case.get("caseKey"))
            prediction = predictions[arm][key]
            if prediction["usable"]:
                records.append(pe.build_retrospective_record(
                    manifest, case, arm, prediction["fpts"], prediction["minutes"],
                    model_version=f"{rw.ROBUST_VERSION}/{arm}",
                    source=f"part-2-task-2:{arm}",
                    calibration={"applied": False,
                                 "reason": "retrospective diagnostic reconstruction"},
                    extra_provenance={
                        "workloadUpdate": {
                            "arm": arm,
                            "paramsSha256": params_sha if arm != rw.ARM_CONTROL else None,
                            "minutesMedian": prediction["minutesMedian"],
                            "meanOpportunity": prediction["meanOpportunity"],
                            "fitCutoff": "development folds, targets 2025-11-22..2026-01-15",
                        }}))
            else:
                records.append(pe.build_retrospective_record(
                    manifest, case, arm, None, None,
                    model_version=f"{rw.ROBUST_VERSION}/{arm}",
                    source=f"part-2-task-2:{arm}", status="abstained",
                    reason=prediction["reason"] or "UNAVAILABLE",
                    calibration={"applied": False,
                                 "reason": "retrospective diagnostic reconstruction"}))
    append_result = pc.append_forecast_records(store_dir, records, manifest=manifest)
    outcome_map = {str(case.get("playerGameKey")): env.outcome_for(case)
                   for case in eval_cases}
    scorecard = pe.evaluate_store(
        store_dir, eval_cases, outcome_map,
        control_arm=rw.ARM_CONTROL,
        candidate_arms=[rw.ARM_BASE_REBUILT, rw.ARM_ROBUST],
        arms=ARMS)
    scorecard_files = pe.write_scorecard(scorecard, directory=scorecard_dir)
    print(f"  store rows={len(records)} append={append_result}; scorecard written", flush=True)

    print("[7/8] episode forecast export + Part I.2 episode grade", flush=True)
    episode_result = None
    episode_summary = None
    if not args.skip_episode_grade:
        forecast_rows = []
        for arm in ARMS:
            for case in eval_cases:
                key = str(case.get("caseKey"))
                prediction = predictions[arm][key]
                row = rw.episode_forecast_row(case, arm, prediction)
                row["meanFpts"] = prediction.get("meanFpts")
                forecast_rows.append(row)
        episodes, episode_roster_stats = load_episodes(
            {"confirmation": CONFIRMATION_WINDOW,
             "diagnostic_repeat": DIAGNOSTIC_WINDOW})
        grade_outcomes = episode_outcome_rows(raw_outcomes)
        episode_result = rw.run_episode_grade(
            episodes, forecast_rows, grade_outcomes, arms=ARMS)
        episode_summary = rw.summarize_episode_metrics(episode_result)
        episode_summary["roster"] = episode_roster_stats
        episode_summary["windows"] = {"confirmation": list(CONFIRMATION_WINDOW),
                                      "diagnostic": list(DIAGNOSTIC_WINDOW)}
        episode_summary["engine"] = episode_result.get("engine")
        with open(out_dir / "episode-forecasts.jsonl", "w", encoding="utf-8") as handle:
            for row in forecast_rows:
                handle.write(json.dumps(row, sort_keys=True, default=_json_default) + "\n")
        with open(out_dir / "episode-alerts.jsonl", "w", encoding="utf-8") as handle:
            for row in episode_result["alerts"]:
                handle.write(json.dumps(row, sort_keys=True, default=_json_default) + "\n")
        write_json(out_dir / "episode-grade.json", episode_result["metrics"])
        write_json(out_dir / "episode-summary.json", episode_summary)
        print(f"  episodes={len(episodes)} forecastRows={len(forecast_rows)} "
              f"engine={episode_result['engine']}", flush=True)

    print("[8/8] per-game accuracy and run summary", flush=True)
    accuracy = per_game_accuracy(eval_cases, outcomes_by_key, predictions, ARMS)
    write_json(out_dir / "per-game-accuracy.json", accuracy)

    scorecard_meta = {
        "coverage": coverage_counts,
        "contrasts": {},
    }
    for name, payload in (scorecard.get("contrasts") or {}).items():
        bootstrap = payload.get("bootstrap") or {}
        week = (bootstrap.get("weekBlock") or {}).get("metrics", {})
        cluster = (bootstrap.get("playerCluster") or {}).get("metrics", {})
        scorecard_meta["contrasts"][name] = {
            "counts": payload.get("counts"),
            "relativeFptsCrpsPct": payload.get("relativeFptsCrpsPct"),
            "fptsCrps": week.get("fptsCrps"),
            "minutesMedianMae": week.get("minutesMedianMae"),
            "fptsMedianMae": week.get("fptsMedianMae"),
            "meanBrier": week.get("meanBrier"),
            "playerCluster": {
                "fptsCrps": cluster.get("fptsCrps"),
                "minutesMedianMae": cluster.get("minutesMedianMae"),
                "fptsMedianMae": cluster.get("fptsMedianMae"),
                "meanBrier": cluster.get("meanBrier"),
            },
        }
    run_summary = {
        "schemaVersion": "robust-workload-diagnostic-run-1",
        "version": rw.ROBUST_VERSION,
        "createdAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "retrospectiveDiagnostic": True,
            "activationAllowed": False,
            "evidenceRole": {"fit": "development", "validation": "development",
                             "eval": "diagnostic"},
            "blockLabels": {"fit": "development", "validation": "development",
                            "confirmation": "diagnostic", "diagnostic_repeat": "diagnostic"},
            "episodeBlockMapping": dict(LABEL_BLOCK_TO_TASK2),
        },
        "inputs": {
            "db": {"path": str(args.db), "sha256": sha256_file(args.db)},
            "outcomes": {"path": str(OUTCOMES_PATH), "sha256": sha256_file(OUTCOMES_PATH)},
            "episodes": {"path": str(EPISODES_PATH), "sha256": sha256_file(EPISODES_PATH)},
            "predictions": {"path": str(PREDICTIONS_PATH), "sha256": sha256_file(PREDICTIONS_PATH)},
            "priorPools": {block: sha256_file(PRIORS_DIR / f"{block}.pkl")
                           for block in ("development", "confirmation", "diagnostic")},
        },
        "slices": {
            "fit": {"window": list(FIT_WINDOW), "cases": len(fit_cases), "limit": args.fit_limit,
                    "sampleSeed": "part-2-task-2-fit"},
            "validation": {"window": list(VAL_WINDOW), "cases": len(val_cases),
                           "limit": args.val_limit, "sampleSeed": "part-2-task-2-val"},
            "eval": {
                "cases": len(eval_cases),
                "byBlock": dict(Counter(str(c.get("block")) for c in eval_cases)),
                "confirmationWindow": list(CONFIRMATION_WINDOW),
                "diagnosticWindow": list(DIAGNOSTIC_WINDOW),
                "evidenceRoles": dict(Counter(str(c.get("evidenceRole")) for c in eval_cases)),
                "outcomeStates": dict(Counter(
                    str((env.outcome_for(c) or {}).get("outcomeState")) for c in eval_cases)),
                "authoritativePlayed": int(sum(
                    1 for c in eval_cases
                    if (env.outcome_for(c) or {}).get("outcomeState") == "verified_played")),
                "distinctOutcomes": len({str(c.get("playerGameKey")) for c in eval_cases}),
                "distinctPlayers": len({str(c.get("playerId")) for c in eval_cases}),
                "isoWeeks": len({pe.iso_week(str(c.get("targetDate"))[:10]) for c in eval_cases}),
            },
        },
        "historyLoader": {**loader_stats, "verification": loader_verification},
        "fit": {
            "seconds": fit_seconds,
            "params": str(out_dir / "robust-params.json"),
            "paramsSha256": params_sha,
            "selected": {key: fit_payload["robust"][key] for key in
                         ("clip", "persistence", "fastHalfLifeDays", "slowHalfLifeDays",
                          "evidenceThreshold", "minRateEvidenceMinutes", "otPriorMean")},
            "fitFold": fit_payload["fit"]["fitFold"],
            "validationFold": fit_payload["fit"]["validationFold"],
        },
        "simulation": {"seconds": sim_seconds, "arms": ARMS,
                       "coverage": coverage_counts,
                       "rebuiltBaseVsRetained": rebuilt_agreement},
        "store": {"path": str(store_dir), "records": len(records), "append": append_result},
        "scorecard": scorecard_files,
        "contrasts": scorecard_meta["contrasts"],
        "episodeGrade": {
            "summary": episode_summary,
            "alertsPath": str(out_dir / "episode-alerts.jsonl"),
            "gradePath": str(out_dir / "episode-grade.json"),
        } if episode_summary is not None else None,
        "perGameAccuracy": {"path": str(out_dir / "per-game-accuracy.json"),
                            "arms": accuracy["arms"]},
        "elapsedSeconds": round(time.perf_counter() - started, 2),
    }
    write_json(out_dir / "run-summary.json", run_summary)
    print(json.dumps({k: run_summary[k] for k in
                      ("elapsedSeconds", "fit", "simulation", "store")},
                     indent=1, default=_json_default)[:3000])
    print("[done]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
