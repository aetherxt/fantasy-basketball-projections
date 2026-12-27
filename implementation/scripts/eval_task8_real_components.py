"""Portable real component diagnostic for Part II task 8.

Resolves the shared dataset/reports, task 2 development draws, task 3
task8-export lines, task 7 real-head predictions, task 8 predeclaration and
output root from a versioned run manifest or explicit arguments (validated by
``fantasy_projections.ml_replay_runner``).  The script collects matched
chronological development OOF component distributions from:

* task 2 direct score-only development draws,
* task 3 forest-weighted rescoreable box development lines,
* task 7 real-head boosted coherent box development predictions,
* task 1 shared recent-empirical score-only baseline reference,

on their exact canonical case-ID intersection (the task 7 real-head development
cohort), validates identity/scoring/coherence, attempts the frozen predeclared
pipeline (expected blocked by missing earlier folds 1-4 and overlapping
development dates), and runs an explicitly labeled ad-hoc non-gate diagnostic
using the frozen lambda grid and pseudo chronological folds inside the
available development block.

``--check-inputs``/``--dry-run`` resolve and validate every path and hash
without loading component arrays or writing runner output.  Fixture manifests
are accepted for preflight only and are rejected for actual runs.  All outputs
are experimental/inactive development diagnostics.  No production default, API,
migration, schema or DB row is modified.  Raw predictive draws are kept only in
temporary memory and are not persisted by this script.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_components as mc
from fantasy_projections import ml_ensemble as me
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import ml_replay_runner as mrr
from fantasy_projections import model as model_module
from fantasy_projections import replay_origin as replay

DRAW_COUNT = 320
FROZEN_THRESHOLDS = me.DEVELOPMENT_THRESHOLDS
PREDECLARED_COMPONENT_ORDER = [
    "released_baseline", "task2_direct_score", "task3_forest_box",
    "task7_boosted_coherent",
]
COMPONENT_ORDER = PREDECLARED_COMPONENT_ORDER


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, payload, *, sort_keys=False, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = me.to_json_safe(payload)
    text = json.dumps(safe, indent=indent, sort_keys=sort_keys, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_gzip_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def compact_metrics(metrics):
    if not isinstance(metrics, dict):
        return None
    keys = [
        "crps", "strictBeatBrier", "medianMae", "pinballLower10",
        "pinballUpper90", "pinballMedian", "coverage50", "width50",
        "coverage80", "width80", "median", "mean",
    ]
    return {key: metrics.get(key) for key in keys if key in metrics}


def compact_summary(summary):
    if not isinstance(summary, dict):
        return None
    return {
        "cases": summary.get("cases"),
        "distinctOutcomes": summary.get("distinctOutcomes"),
        "weightSum": summary.get("weightSum"),
        "metrics": compact_metrics(summary.get("metrics")),
        "strictBeatBrierByThreshold": summary.get("strictBeatBrierByThreshold"),
    }


def compact_block(result):
    """Compact evaluation block summary keeping gates/bootstrap/subgroups."""
    groups_compact = {}
    for field, group_map in (result.get("subgroups") or {}).get("groups", {}).items():
        groups_compact[field] = {}
        for group, entry in group_map.items():
            ens_metrics = compact_metrics((entry.get("ensemble") or {}).get("metrics"))
            base_metrics = compact_metrics((entry.get("baseline") or {}).get("metrics"))
            groups_compact[field][group] = {
                "field": entry.get("field"), "group": entry.get("group"),
                "cases": entry.get("cases"),
                "distinctOutcomes": entry.get("distinctOutcomes"),
                "weeks": entry.get("weeks"),
                "claimEligible": entry.get("claimEligible"),
                "reportingStatus": entry.get("reportingStatus"),
                "crpsDifference": entry.get("crpsDifference"),
                "crpsImprovementRelative": entry.get("crpsImprovementRelative"),
                "ensembleMetrics": ens_metrics,
                "baselineMetrics": base_metrics,
                "widths": entry.get("widths"),
            }
    subgroups = result.get("subgroups") or {}
    component_compact = {}
    for cid, entry in (result.get("components") or {}).items():
        if not isinstance(entry, dict):
            component_compact[cid] = entry
            continue
        component_compact[cid] = {
            "cases": entry.get("cases"),
            "distinctOutcomes": entry.get("distinctOutcomes"),
            "metrics": compact_metrics(entry.get("metrics")),
            "lockInOdds": entry.get("lockInOdds"),
            "componentMetrics": entry.get("componentMetrics"),
        }
    cohort = dict(result.get("cohort") or {})
    cohort.pop("pairedOutcomeIds", None)
    cohort["pairedOutcomeIdsRetained"] = False
    return {
        "evaluationVersion": result.get("evaluationVersion"),
        "blockName": result.get("blockName"),
        "cohortKind": result.get("cohortKind"),
        "fallbackPolicy": result.get("fallbackPolicy"),
        "scoringVersion": result.get("scoringVersion"),
        "componentIds": result.get("componentIds"),
        "weights": result.get("weights"),
        "equalWeights": result.get("equalWeights"),
        "thresholds": result.get("thresholds"),
        "thresholdRule": result.get("thresholdRule"),
        "cohort": cohort,
        "fallbackAccounting": result.get("fallbackAccounting"),
        "ensemble": {
            "summary": compact_summary(result.get("ensemble", {}).get("summary")),
            "lockInOdds": result.get("ensemble", {}).get("lockInOdds"),
            "allEligibleScoredSummary": compact_summary(
                result.get("ensemble", {}).get("allEligibleScoredSummary")),
            "allEligibleScoredCases": result.get("ensemble", {}).get("allEligibleScoredCases"),
            "diagnosticCasesWithoutBaseline": result.get("ensemble", {}).get(
                "diagnosticCasesWithoutBaseline"),
        },
        "baseline": {
            "componentId": result.get("baseline", {}).get("componentId"),
            "summary": compact_summary(result.get("baseline", {}).get("summary")),
            "lockInOdds": result.get("baseline", {}).get("lockInOdds"),
        },
        "equalWeights": {
            "summary": compact_summary(result.get("equalWeights", {}).get("summary")),
        },
        "components": component_compact,
        "comparisons": result.get("comparisons"),
        "bootstrapWeekBlockCrps": result.get("bootstrapWeekBlockCrps"),
        "bootstrap": result.get("bootstrap"),
        "subgroups": {
            "fields": subgroups.get("fields"),
            "minDistinctOutcomesForClaims": subgroups.get("minDistinctOutcomesForClaims"),
            "minWeeksForClaims": subgroups.get("minWeeksForClaims"),
            "groups": groups_compact,
            "worstSubgroup": subgroups.get("worstSubgroup"),
            "worstClaimEligibleSubgroup": subgroups.get("worstClaimEligibleSubgroup"),
        },
        "checks": result.get("checks"),
        "secondaryChecks": result.get("secondaryChecks"),
        "primaryGatePass": result.get("primaryGatePass"),
        "secondaryGatePass": result.get("secondaryGatePass"),
        "launchGatePass": result.get("launchGatePass"),
        "gatePass": result.get("gatePass"),
        "blockRequirements": result.get("blockRequirements"),
    }


def verify_manifest_files(manifest, base_dir, label):
    """Compare manifest 'files' hashes/bytes to disk; return verification map."""
    out = {}
    files = manifest.get("files") or {}
    for name, expected in files.items():
        target = Path(base_dir) / name
        actual_sha = sha256_file(target) if target.exists() else None
        actual_bytes = target.stat().st_size if target.exists() else None
        if isinstance(expected, dict):
            exp_sha = expected.get("sha256")
            exp_bytes = expected.get("bytes")
        else:
            exp_sha = str(expected)
            exp_bytes = None
        out[name] = {
            "path": str(target),
            "exists": target.exists(),
            "bytes": actual_bytes,
            "sha256": actual_sha,
            "manifestSha256": exp_sha,
            "manifestBytes": exp_bytes,
            "shaMatch": bool(actual_sha is not None and exp_sha == actual_sha),
            "bytesMatch": bool(exp_bytes is None or exp_bytes == actual_bytes),
        }
        if not out[name]["shaMatch"] or not out[name]["bytesMatch"]:
            raise RuntimeError(f"{label}: manifest file verification failed for {name}: {out[name]}")
    return out


def verify_box_coherence(table, fields, label):
    """Check complete 16-field integer box lines and scoring identities."""
    table = np.asarray(table)
    if table.ndim != 2 or table.shape[1] != len(fields):
        raise RuntimeError(f"{label}: unexpected lineTable shape {table.shape}")
    resolved = {field: table[:, idx].astype(np.int64) for idx, field in enumerate(fields)}
    checks = {
        "rows": int(table.shape[0]),
        "fields": list(fields),
        "nonnegRows": int(((table >= 0).all(axis=1)).sum()),
        "ptsIdentityRows": int((resolved["pts"]
                                == 2 * resolved["fgm"] + resolved["fg3m"]
                                + resolved["ftm"]).sum()),
        "fgmLeFgaRows": int((resolved["fgm"] <= resolved["fga"]).sum()),
        "fg3mLeFg3aRows": int((resolved["fg3m"] <= resolved["fg3a"]).sum()),
        "ftmLeFtaRows": int((resolved["ftm"] <= resolved["fta"]).sum()),
        "fg3mLeFgmRows": int((resolved["fg3m"] <= resolved["fgm"]).sum()),
        "fg3aLeFgaRows": int((resolved["fg3a"] <= resolved["fga"]).sum()),
    }
    rows = int(table.shape[0])
    checks["allCoherent"] = bool(
        checks["nonnegRows"] == rows
        and checks["ptsIdentityRows"] == rows
        and checks["fgmLeFgaRows"] == rows
        and checks["fg3mLeFg3aRows"] == rows
        and checks["ftmLeFtaRows"] == rows
        and checks["fg3mLeFgmRows"] == rows
        and checks["fg3aLeFgaRows"] == rows)
    if not checks["allCoherent"]:
        raise RuntimeError(f"{label}: box line coherence check failed: {checks}")
    return checks


def outcome_block(outcome):
    box = {key: int(round(float(value))) for key, value in outcome["boxScore"].items()}
    return {
        "outcomeId": outcome["outcomeId"],
        "playedVerified": bool(outcome["playedVerified"]),
        "boxScore": box,
        "status": outcome.get("status"),
        "outcomeVersion": outcome.get("outcomeVersion"),
    }


def base_record(row, strata, outcome, cutoff, fold=None):
    record = {
        "caseId": row["caseId"],
        "outcomeId": row["outcomeId"],
        "origin": row["origin"],
        "targetDate": row["targetDate"],
        "gameId": row["gameId"],
        "playerId": row["playerId"],
        "featureVersion": mf.FEATURE_VERSION,
        "originVersion": replay.ORIGIN_VERSION,
        "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
        "scoringVersion": model_module.scoring_version(mr.PRIMARY_WEIGHTS),
        "caseWeight": float(row["caseWeight"]),
        "seed": int(row["seed"]),
        "split": "development",
        "trainingCutoff": cutoff,
        "roleBucket": strata.get("roleBucket"),
        "historyBucket": strata.get("historyBucket"),
        "leadBucket": strata.get("leadBucket"),
        "outcome": outcome,
    }
    if fold is not None:
        record["fold"] = int(fold)
    return record


def prediction_block(row, cutoff, *, candidate_id, candidate_version,
                     output_kind, score_draws, forecast_basis, coverage,
                     provenance, box_fields=None, minutes_draws=None,
                     source_versions=None, reason=None):
    prediction = {
        "candidateId": candidate_id,
        "candidateVersion": candidate_version,
        "league": mr.PRIMARY_LEAGUE["leagueId"],
        "scoringVersion": model_module.scoring_version(mr.PRIMARY_WEIGHTS),
        "featureVersion": mf.FEATURE_VERSION,
        "origin": row["origin"],
        "gameId": row["gameId"],
        "playerId": row["playerId"],
        "forecastBasis": forecast_basis,
        "coverage": dict(coverage),
        "trainingCutoff": cutoff,
        "sourceVersions": dict(source_versions or {}),
        "seed": int(row["seed"]),
        "outputKind": output_kind,
        "status": "usable",
        "drawCount": DRAW_COUNT,
        "scoreDraws": np.asarray(score_draws, dtype=np.float64),
        "provenance": dict(provenance),
    }
    if reason is not None:
        prediction["reason"] = reason
    if box_fields is not None:
        prediction["boxScoreDraws"] = {
            field: np.asarray(box_fields[field], dtype=np.int64).copy()
            for field in mc.BOX_FIELDS
        }
    if minutes_draws is not None:
        prediction["minutesDraws"] = np.asarray(minutes_draws, dtype=np.float64)
    return prediction


def bundle_envelope(component_id, component_version, role, cutoff, records,
                    provenance, source_versions):
    return {
        "bundleVersion": me.BUNDLE_VERSION,
        "componentId": component_id,
        "componentVersion": component_version,
        "componentRole": role,
        "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
        "scoringVersion": model_module.scoring_version(mr.PRIMARY_WEIGHTS),
        "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
        "featureVersion": mf.FEATURE_VERSION,
        "originVersion": replay.ORIGIN_VERSION,
        "replayVersion": mr.REPLAY_VERSION,
        "outputContractVersion": mr.OUTPUT_CONTRACT_VERSION,
        "outOfFold": True,
        "trainingCutoff": cutoff,
        "sourceVersions": dict(source_versions),
        "provenance": dict(provenance),
        "cases": records,
    }


def main(argv=None):
    global T2_DIR, T3_DIR, T7_DIR, SHARED_DIR, PREDECL, DRAW_COUNT
    parser = argparse.ArgumentParser(
        description="Portable task 8 real component diagnostic")
    mrr.add_manifest_arguments(parser, runner="task8-real-components")
    args = parser.parse_args(argv)
    preflight = mrr.preflight_from_args(
        "task8-real-components", args, fallback_project_root=ROOT)
    if mrr.is_check_only(args):
        report = mrr.finish_check_inputs(
            preflight, getattr(args, "report_output", None))
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return report
    mrr.raise_for_preflight(preflight)
    resolved = preflight["resolvedPaths"]
    settings = preflight["runnerSettings"]
    DRAW_COUNT = int(settings["drawCount"])
    T2_DIR = Path(resolved["task2DevDraws"]).resolve()
    T3_DIR = Path(resolved["task3ForestExport"]).resolve()
    T7_DIR = Path(resolved["task7RealHeads"]).resolve()
    SHARED_DIR = Path(resolved["sharedDatasetRoot"]).resolve()
    shared_dir = Path(resolved["sharedDatasetDir"]).resolve()
    shared_reports_dir = Path(resolved["sharedReportsDir"]).resolve()
    PREDECL = Path(resolved["predeclaration"]).resolve()
    predecl_sidecar_path = Path(resolved["predeclarationSidecar"]).resolve()
    output_dir = Path(resolved["outputDir"]).resolve()
    if args.overwrite and output_dir.exists():
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise RuntimeError(
                f"refusing to overwrite non-directory output path {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arms_dir = output_dir / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[task8-real] start {timestamp} output={output_dir}", flush=True)

    weights = dict(mr.PRIMARY_WEIGHTS)
    scoring_version = model_module.scoring_version(weights)
    league_id = mr.PRIMARY_LEAGUE["leagueId"]

    # ------------------------------------------------------------------
    # Reload frozen predeclaration and verify its hash sidecar using the
    # preflight-resolved paths and declared sidecar hash mode.
    predecl_info = preflight["inputs"].get("predeclaration") or {}
    predecl_payload = load_json(PREDECL)
    predecl_sha = sha256_file(PREDECL)
    predecl_canonical_sha = mrr.canonical_sha256(predecl_payload)
    predecl_sidecar_text = predecl_sidecar_path.read_text(encoding="utf-8")
    try:
        predecl_sidecar = json.loads(predecl_sidecar_text)
    except json.JSONDecodeError:
        predecl_sidecar = None
    sidecar_mode = predecl_info.get("sidecarHashMode") or "raw"
    if isinstance(predecl_sidecar, dict):
        sidecar_keys = (("rawSha256", "rawFileSha256", "sha256")
                        if sidecar_mode == "raw"
                        else ("canonicalSha256", "canonicalJsonSha256",
                              "sha256"))
        predecl_sidecar_hash = next(
            (predecl_sidecar[key] for key in sidecar_keys
             if isinstance(predecl_sidecar.get(key), str)
             and predecl_sidecar.get(key)),
            None)
    else:
        tokens = predecl_sidecar_text.split()
        predecl_sidecar_hash = tokens[0] if tokens else None
    expected_sidecar_hash = (
        predecl_sha if sidecar_mode == "raw" else predecl_canonical_sha)
    if predecl_sidecar_hash != expected_sidecar_hash:
        raise RuntimeError("task 8 frozen predeclaration hash mismatch")
    if predecl_info.get("rawSha256") not in (None, predecl_sha):
        raise RuntimeError("task 8 predeclaration raw hash disagrees with preflight")
    if predecl_info.get("canonicalSha256") not in (
            None, predecl_canonical_sha):
        raise RuntimeError(
            "task 8 predeclaration canonical hash disagrees with preflight")
    predecl_sidecar_file_sha = sha256_file(predecl_sidecar_path)
    predecl_version = predecl_payload.get("predeclarationVersion")

    # ------------------------------------------------------------------
    # Source hashes / manifests.
    print("[task8-real] verifying source manifests and loading components", flush=True)
    t2_manifest = load_json(T2_DIR / "artifact_manifest.json")
    t2_payload = load_json(T2_DIR / "payload.json")
    t2_hash_check = verify_manifest_files(t2_manifest, T2_DIR, "task2 dev-draws")

    t3_manifest = load_json(T3_DIR / "manifest.json")
    t3_hash_check = verify_manifest_files(t3_manifest, T3_DIR, "task3 task8-export")

    t7_manifest = load_json(T7_DIR / "predictions_manifest.json")
    t7_hash_check = verify_manifest_files(t7_manifest, T7_DIR, "task7 real-heads")

    shared_outcomes_path = shared_dir / "outcomes.jsonl.gz"
    shared_cases_path = shared_dir / "cases.jsonl.gz"
    shared_manifest_path = shared_dir / "manifest.json"
    reserved_report_path = (
        shared_reports_dir / "baseline_replay_reserved_diagnostic.json")
    if sha256_file(shared_outcomes_path) == "":
        raise RuntimeError("empty shared outcomes file")

    # Load task 7 cases (development real-head cohort) and arrays.
    t7_rows = parse_gzip_jsonl(T7_DIR / "cases.jsonl.gz")
    t7_case_order = list(t7_manifest.get("caseOrder") or [])
    if [row["caseId"] for row in t7_rows] != t7_case_order:
        raise RuntimeError("task7 cases.jsonl.gz order disagrees with predictions_manifest caseOrder")
    t7_by_case = {row["caseId"]: row for row in t7_rows}
    if len(t7_by_case) != len(t7_rows):
        raise RuntimeError("duplicate caseId in task7 export")
    with np.load(T7_DIR / "predictions.npz", allow_pickle=False) as archive:
        t7_score = np.asarray(archive["scoreDraws"], dtype=np.float64)
        t7_minutes = np.asarray(archive["minutesDraws"], dtype=np.float64)
        t7_line_index = np.asarray(archive["drawLineIndex"], dtype=np.int64)
        t7_line_table = np.asarray(archive["lineTable"], dtype=np.int64)
        t7_row_seed = np.asarray(archive["rowSeed"], dtype=np.uint64)
        t7_row_weight = np.asarray(archive["rowCaseWeight"], dtype=np.float64)
        t7_row_played = np.asarray(archive["rowPlayedVerified"], dtype=np.uint8)
        t7_row_override = np.asarray(archive["rowOverrideApplied"], dtype=np.uint8)
        t7_row_status = np.asarray(archive["rowStatus"], dtype=np.uint8)
    if t7_score.shape != (len(t7_rows), DRAW_COUNT):
        raise RuntimeError(f"unexpected task7 scoreDraws shape {t7_score.shape}")
    if not np.all(t7_row_played == 1) or not np.all(t7_row_override == 0):
        raise RuntimeError("unexpected task7 played/override flags")

    # Load task 2 arrays; index matched rows.
    with np.load(T2_DIR / "arrays.npz", allow_pickle=False) as archive:
        t2_case_ids = [str(item) for item in archive["caseIds"].tolist()]
        t2_outcome_ids = [str(item) for item in archive["outcomeIds"].tolist()]
        t2_player_ids = [str(item) for item in archive["playerIds"].tolist()]
        t2_game_ids = [str(item) for item in archive["gameIds"].tolist()]
        t2_origins = [str(item) for item in archive["origins"].tolist()]
        t2_target_dates = [str(item) for item in archive["targetDates"].tolist()]
        t2_folds = np.asarray(archive["folds"], dtype=np.int64)
        t2_weights = np.asarray(archive["caseWeights"], dtype=np.float64)
        t2_seeds = np.asarray(archive["seeds"], dtype=np.uint64)
        t2_played = np.asarray(archive["playedVerified"], dtype=np.uint8)
        t2_actual_cents = np.asarray(archive["actualScoreCents"], dtype=np.int64)
        t2_calibrated_draws = np.asarray(archive["calibratedDrawsCents"], dtype=np.int64)
        t2_calibrated_status = np.asarray(
            archive["calibratedPredictionStatusCode"], dtype=np.uint8)
        t2_fallback_reason = np.asarray(
            archive["calibratedFallbackReasonCode"], dtype=np.int16)
    t2_index = {cid: idx for idx, cid in enumerate(t2_case_ids)}
    if len(t2_index) != len(t2_case_ids) or len(t2_case_ids) != 25047:
        raise RuntimeError("unexpected task2 case count/duplication")

    # Load task 3 cases and arrays.
    t3_rows = parse_gzip_jsonl(T3_DIR / "cases.jsonl.gz")
    t3_by_case = {row["caseId"]: row for row in t3_rows}
    if len(t3_by_case) != len(t3_rows) or len(t3_rows) != 25047:
        raise RuntimeError("unexpected task3 case count/duplication")
    with np.load(T3_DIR / "development_lines.npz", allow_pickle=False) as archive:
        t3_line_table = np.asarray(archive["lineTable"], dtype=np.int64)
        t3_line_minutes = np.asarray(archive["lineMinutes"], dtype=np.float64)
        t3_line_scores = np.asarray(archive["lineScoresPrimary"], dtype=np.float64)
        t3_draw_index = np.asarray(archive["drawLineIndex"], dtype=np.int64)
        t3_row_fold = np.asarray(archive["rowFold"], dtype=np.uint8)
        t3_row_played = np.asarray(archive["rowPlayedVerified"], dtype=np.uint8)
        t3_row_override = np.asarray(archive["rowOverrideApplied"], dtype=np.uint8)
    if t3_draw_index.shape != (len(t3_rows), DRAW_COUNT):
        raise RuntimeError(f"unexpected task3 drawLineIndex shape {t3_draw_index.shape}")

    # Load shared outcomes (all shared outcomes; baseline strict cutoff filters).
    outcomes = {}
    with gzip.open(shared_outcomes_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            outcomes[record["outcomeId"]] = record

    # ------------------------------------------------------------------
    # Matched canonical identity/coverage checks across components.
    print("[task8-real] checking canonical identities/coverage", flush=True)
    t7_ids = [row["caseId"] for row in t7_rows]
    t7_set = set(t7_ids)
    if len(t7_set) != len(t7_rows):
        raise RuntimeError("duplicated task7 caseIds")
    missing_t2 = sorted(t7_set - set(t2_case_ids))
    missing_t3 = sorted(t7_set - set(t3_by_case))
    if missing_t2 or missing_t3:
        raise RuntimeError(f"matched cohort missing components: t2={len(missing_t2)} t3={len(missing_t3)}")

    identity_mismatches = Counter()
    shared_outcomes = {}
    t3_override_rows = 0
    t3_table_max_index = int(t3_line_table.shape[0] - 1)
    for case_id in t7_ids:
        row7 = t7_by_case[case_id]
        idx2 = t2_index[case_id]
        row3 = t3_by_case[case_id]
        row_index3 = int(row3["rowIndex"])
        if (t2_outcome_ids[idx2] != row7["outcomeId"]
                or row3["outcomeId"] != row7["outcomeId"]):
            identity_mismatches["outcomeId"] += 1
        if (t2_player_ids[idx2] != row7["playerId"]
                or row3["playerId"] != row7["playerId"]):
            identity_mismatches["playerId"] += 1
        if (t2_game_ids[idx2] != row7["gameId"]
                or row3["gameId"] != row7["gameId"]):
            identity_mismatches["gameId"] += 1
        if (t2_origins[idx2] != row7["origin"]
                or row3["origin"] != row7["origin"]):
            identity_mismatches["origin"] += 1
        if (t2_target_dates[idx2] != row7["targetDate"]
                or row3["targetDate"] != row7["targetDate"]):
            identity_mismatches["targetDate"] += 1
        if int(t2_folds[idx2]) != int(row7["fold"]) or int(row3["fold"]) != int(row7["fold"]):
            identity_mismatches["fold"] += 1
        if (int(t2_seeds[idx2]) != int(row7["seed"])
                or int(row3["seed"]) != int(row7["seed"])):
            identity_mismatches["seed"] += 1
        if (float(t2_weights[idx2]) != float(row7["caseWeight"])
                or float(row3["caseWeight"]) != float(row7["caseWeight"])):
            identity_mismatches["caseWeight"] += 1
        if str(row7.get("scoringVersion")) != scoring_version:
            identity_mismatches["scoringVersion"] += 1
        if (str(row7.get("featureVersion")) != mf.FEATURE_VERSION
                or str(row3.get("featureVersion")) != mf.FEATURE_VERSION):
            identity_mismatches["featureVersion"] += 1
        if int(t2_calibrated_status[idx2]) != 1:
            identity_mismatches["task2UsableStatus"] += 1
        if int(t3_row_fold[row_index3]) != int(row7["fold"]):
            identity_mismatches["task3RowFold"] += 1
        if int(t3_row_played[row_index3]) != 1:
            identity_mismatches["task3Played"] += 1
        if int(t3_row_override[row_index3]) != 0:
            t3_override_rows += 1
        if int(t2_played[idx2]) != 1:
            identity_mismatches["task2Played"] += 1
        outcome = outcomes.get(row7["outcomeId"])
        if outcome is None or not outcome.get("playedVerified") or not outcome.get("boxScore"):
            identity_mismatches["sharedOutcome"] += 1
        else:
            shared_outcomes[case_id] = outcome
    if identity_mismatches:
        raise RuntimeError(f"canonical identity mismatches: {dict(identity_mismatches)}")
    if t3_override_rows:
        raise RuntimeError("unexpected task3 official override rows in matched cohort")

    # Verify actual scoring agreement and outcome coherence.
    actual_max_cents_diff = 0.0
    actual_mismatch = 0
    observed_outcome_coherence = {"outcomes": 0, "nonneg": 0, "ptsIdentity": 0,
                                  "fgmLeFga": 0, "fg3mLeFg3a": 0, "ftmLeFta": 0}
    for case_id in t7_ids:
        outcome = shared_outcomes[case_id]
        score = mf.score_outcome(outcome, weights)
        idx2 = t2_index[case_id]
        diff_cents = abs(round(score * 100.0, 6) - float(t2_actual_cents[idx2]))
        actual_max_cents_diff = max(actual_max_cents_diff, diff_cents)
        if int(round(score * 100)) != int(t2_actual_cents[idx2]):
            actual_mismatch += 1
        box = outcome["boxScore"]
        vals = {key: int(box[key]) for key in mc.BOX_FIELDS}
        observed_outcome_coherence["outcomes"] += 1
        if all(vals[key] >= 0 for key in mc.BOX_FIELDS):
            observed_outcome_coherence["nonneg"] += 1
        if vals["pts"] == 2 * vals["fgm"] + vals["fg3m"] + vals["ftm"]:
            observed_outcome_coherence["ptsIdentity"] += 1
        if vals["fgm"] <= vals["fga"]:
            observed_outcome_coherence["fgmLeFga"] += 1
        if vals["fg3m"] <= vals["fg3a"]:
            observed_outcome_coherence["fg3mLeFg3a"] += 1
        if vals["ftm"] <= vals["fta"]:
            observed_outcome_coherence["ftmLeFta"] += 1
    if actual_mismatch:
        raise RuntimeError(f"actual score mismatch for {actual_mismatch} matched cases")
    if any(observed_outcome_coherence[key] != len(t7_rows)
           for key in ("outcomes", "nonneg", "ptsIdentity", "fgmLeFga",
                       "fg3mLeFg3a", "ftmLeFta")):
        raise RuntimeError(f"observed outcome coherence failed: {observed_outcome_coherence}")

    # Full development coverage counts (record unmatched coverage explicitly).
    t2_status_counts = Counter(int(v) for v in t2_calibrated_status)
    t3_played_count = int(t3_row_played.sum())
    fold_counts = Counter(int(row["fold"]) for row in t7_rows)
    week_blocks = sorted({mr._week_block(row["targetDate"]) for row in t7_rows})
    date_counts = Counter(row["targetDate"] for row in t7_rows)
    source_coverage = {
        "task2DevelopmentRows": len(t2_case_ids),
        "task2CalibratedStatusCounts": {
            "usable": int(t2_status_counts.get(1, 0)),
            "fallback": int(t2_status_counts.get(2, 0)),
        },
        "task2PlayedVerifiedRows": int(t2_played.sum()),
        "task3DevelopmentRows": len(t3_rows),
        "task3PlayedVerifiedRows": t3_played_count,
        "task7RealHeadCohortRows": len(t7_rows),
        "task7StatusCounts": dict(Counter(row["status"] for row in t7_rows)),
        "matchedIntersectionCases": len(t7_rows),
        "matchedDistinctOutcomes": len({row["outcomeId"] for row in t7_rows}),
        "matchedDistinctWeekBlocks": len(week_blocks),
        "matchedWeekBlocks": week_blocks,
        "matchedFoldCounts": {str(key): int(value) for key, value in sorted(fold_counts.items())},
        "matchedTargetDateMin": min(row["targetDate"] for row in t7_rows),
        "matchedTargetDateMax": max(row["targetDate"] for row in t7_rows),
        "matchedDateCounts": {key: int(value) for key, value in sorted(date_counts.items())},
        "unmatchedDevelopmentCasesLackingTask7RealHeads": int(t2_status_counts.get(1, 0)
                                                               + t2_status_counts.get(2, 0)
                                                               - len(t7_rows)),
        "task2FallbackPlayedRowsExcludedFromMatchedCohort": int(
            sum(1 for idx in range(len(t2_case_ids))
                if int(t2_played[idx]) == 1 and int(t2_calibrated_status[idx]) == 2)),
        "allMatchedComponentsUsable": True,
        "reservedDiagnosticComponentCoverage": {
            "status": "unavailable_for_matched_component_diagnostic",
            "note": ("shared reserved diagnostic 2026-12-01..2026-12-15 block has "
                     "only the task 1 baseline replay aggregate report; no task 2, "
                     "task 3 or task 7 reserved-split OOF component distributions "
                     "were exported and the split is diagnostic-only, not holdout"),
            "sharedBaselineReplayReport": str(reserved_report_path),
            "sharedBaselineReplayReportSha256": sha256_file(reserved_report_path),
        },
        "futureConfirmationAndHoldout": {
            "confirmation": "2026-12-16..2027-01-31 pending unobserved future block",
            "untouchedHoldout": "2027-02-01..2027-03-31 pending unobserved future block",
            "databaseCutoff": "2026-12-15",
        },
    }

    # ------------------------------------------------------------------
    # Box table coherence checks on source artifacts.
    print("[task8-real] verifying coherent box lines", flush=True)
    t3_coherence = verify_box_coherence(t3_line_table, mc.BOX_FIELDS, "task3 lineTable")
    t3_recomputed = me.score_box_fields(
        {field: t3_line_table[:, idx] for idx, field in enumerate(mc.BOX_FIELDS)},
        weights)
    t3_score_max_diff = float(np.max(np.abs(t3_recomputed - t3_line_scores)))
    if t3_score_max_diff > 1e-9:
        raise RuntimeError(f"task3 lineScoresPrimary mismatch {t3_score_max_diff}")
    t3_coherence.update({
        "lineScoresPrimaryMaxAbsDiff": t3_score_max_diff,
        "drawLineIndexMin": int(t3_draw_index.min()),
        "drawLineIndexMax": int(t3_draw_index.max()),
        "drawLineIndexInBounds": bool(int(t3_draw_index.min()) >= 0
                                      and int(t3_draw_index.max()) <= t3_table_max_index),
        "matchedDrawLines": int(len(t7_rows) * DRAW_COUNT),
    })
    if not t3_coherence["drawLineIndexInBounds"]:
        raise RuntimeError("task3 drawLineIndex out of bounds")

    t7_coherence = verify_box_coherence(t7_line_table, mc.BOX_FIELDS, "task7 lineTable")
    t7_table_recomputed = me.score_box_fields(
        {field: t7_line_table[:, idx] for idx, field in enumerate(mc.BOX_FIELDS)},
        weights)
    t7_draw_recomputed = t7_table_recomputed[t7_line_index]
    t7_score_max_diff = float(np.max(np.abs(t7_draw_recomputed - t7_score)))
    if t7_score_max_diff > 1e-9:
        raise RuntimeError(f"task7 scoreDraws vs lineTable mismatch {t7_score_max_diff}")
    t7_coherence.update({
        "scoreDrawsVsLineTableMaxAbsDiff": t7_score_max_diff,
        "drawLineIndexMin": int(t7_line_index.min()),
        "drawLineIndexMax": int(t7_line_index.max()),
        "drawLineIndexInBounds": bool(int(t7_line_index.min()) >= 0
                                      and int(t7_line_index.max()) < len(t7_line_table)),
        "uniqueLineRowsUsed": int(len(np.unique(t7_line_index))),
        "matchedDrawLines": int(len(t7_rows) * DRAW_COUNT),
        "coherentWholeLinesPerDraw": True,
    })
    if not t7_coherence["drawLineIndexInBounds"]:
        raise RuntimeError("task7 drawLineIndex out of bounds")

    # ------------------------------------------------------------------
    # Build task 1 shared baseline draws for matched cases (strict cutoff).
    print("[task8-real] computing point-in-time shared baseline draws", flush=True)
    baseline = mr.RecentEmpiricalBaseline(outcomes, scoring_weights=weights)
    baseline_outputs = {}
    baseline_sources = Counter()
    baseline_draws = {}
    for row in t7_rows:
        case_id = row["caseId"]
        seed = int(row["seed"])
        predict_case = {
            "knownDateBound": row["knownDateBound"],
            "targetDate": row["targetDate"],
            "playerId": row["playerId"],
        }
        result = baseline.predict(predict_case, DRAW_COUNT, seed,
                                  scoring_weights=weights)
        if result is None or result.get("scoreDraws") is None:
            raise RuntimeError(f"baseline unavailable for {case_id}")
        draws = np.asarray(result["scoreDraws"], dtype=np.float64)
        if draws.shape != (DRAW_COUNT,) or not np.all(np.isfinite(draws)):
            raise RuntimeError(f"invalid baseline draws for {case_id}")
        baseline_outputs[case_id] = result
        baseline_draws[case_id] = draws
        baseline_sources[str((result.get("provenance") or {}).get("source"))] += 1
    if any(key != "player_recent_scores" for key in baseline_sources):
        raise RuntimeError(f"unexpected baseline sources: {dict(baseline_sources)}")
    max_known_bound = max(row["knownDateBound"] for row in t7_rows)

    # ------------------------------------------------------------------
    # Build raw component bundles (in-memory only; draws are not persisted).
    print("[task8-real] building versioned component bundles", flush=True)
    t2_records = []
    t3_records = []
    t7_records = []
    baseline_records = []
    t7_row_by_case = {row["caseId"]: row for row in t7_rows}
    t3_cutoff_by_fold = {5: "2026-09-30", 6: "2026-10-28"}
    for row7 in t7_rows:
        case_id = row7["caseId"]
        idx2 = t2_index[case_id]
        row3 = t3_by_case[case_id]
        row_index3 = int(row3["rowIndex"])
        fold = int(row7["fold"])
        strata = row7.get("strata") or {}
        outcome = outcome_block(shared_outcomes[case_id])

        # Task 2 direct score-only component.
        cutoff2 = t3_cutoff_by_fold[fold]
        score2 = t2_calibrated_draws[idx2].astype(np.float64) / 100.0
        record2 = base_record(row7, strata, outcome, cutoff2, fold=fold)
        record2["prediction"] = prediction_block(
            row7, cutoff2,
            candidate_id=str(t2_payload.get("candidateId") or "direct_gbdt_score_quantile"),
            candidate_version=str(t2_payload.get("candidateVersion")
                                  or "part2-task2-direct-quantile-1"),
            output_kind="score_only",
            score_draws=score2,
            forecast_basis="direct_calibrated_quantile",
            coverage={"status": "usable", "source": "task2_dev_draws_calibrated"},
            provenance={
                "source": "task2_dev_draws_calibrated_array",
                "sourceArtifact": "artifacts/part2_task2/dev-draws/arrays.npz",
                "sourceArray": "calibratedDrawsCents",
                "scoreEncoding": "cents/100",
                "note": "score-only direct distribution; no box draws exist",
            },
            source_versions=dict(t2_payload.get("sourceVersions") or {}),
        )
        t2_records.append(record2)

        # Task 3 forest rescoreable box component.
        cutoff3 = str(row3["trainingCutoff"])
        if cutoff3 != t3_cutoff_by_fold[fold]:
            raise RuntimeError("task3 cutoff disagrees with fold mapping")
        line_idx3 = t3_draw_index[row_index3]
        box3 = {field: t3_line_table[line_idx3, idx]
                for idx, field in enumerate(mc.BOX_FIELDS)}
        score3 = t3_line_scores[line_idx3]
        record3 = base_record(row7, strata, outcome, cutoff3, fold=fold)
        record3["prediction"] = prediction_block(
            row7, cutoff3,
            candidate_id="forest_historical_box_score_simulator",
            candidate_version="part2-task3-forest-weighted-box-lines-1",
            output_kind="rescoreable_box",
            score_draws=score3,
            forecast_basis="forest_weighted_box_lines",
            coverage={"status": "usable", "source": "task3_forest_weighted_box_lines"},
            provenance={
                "source": "task3_task8_export_development_lines",
                "sourceArtifact": "task8-export/development_lines.npz",
                "lineTable": "whole observed donor box lines; never recombined",
            },
            box_fields=box3,
            minutes_draws=t3_line_minutes[line_idx3],
            source_versions={
                "task3CandidateId": "forest_historical_box_score_simulator",
                "task3CandidateVersion": "part2-task3-forest-weighted-box-lines-1",
                "artifactManifestSha256": t3_manifest.get("manifestSha256"),
            },
        )
        t3_records.append(record3)

        # Task 7 real-head rescoreable box component.
        row_index7 = int(row7["rowIndex"])
        cutoff7 = "2026-09-30"
        line_idx7 = t7_line_index[row_index7]
        box7 = {field: t7_line_table[line_idx7, idx]
                for idx, field in enumerate(mc.BOX_FIELDS)}
        score7 = t7_score[row_index7]
        record7 = base_record(row7, strata, outcome, cutoff7, fold=fold)
        record7["prediction"] = prediction_block(
            row7, cutoff7,
            candidate_id="boosted_components_composer",
            candidate_version="part2-task7-real-heads-dev-1",
            output_kind="rescoreable_box",
            score_draws=score7,
            forecast_basis="boosted_components_combined",
            coverage=dict(row7.get("coverage") or {
                "status": "usable", "reason": "boosted_components_combined"}),
            provenance={
                "source": "task7_real_heads_development_export",
                "sourceArtifact": "implementation/artifacts/part2/task7-real-heads/predictions.npz",
                "exportedArm": "independent_heads__combined",
                "replacesFixturePlaceholder": True,
                "lineTable": "complete coherent 16-field box lines",
            },
            box_fields=box7,
            minutes_draws=t7_minutes[row_index7],
            source_versions={
                "task7CandidateId": "boosted_components_composer",
                "task7CandidateVersion": "part2-task7-real-heads-dev-1",
                "realHeadsTrainingCutoff": cutoff7,
            },
        )
        t7_records.append(record7)

        # Task 1 shared recent-empirical baseline score-only reference.
        cutoff_base = str(row7["knownDateBound"])
        baseline_result = baseline_outputs[case_id]
        record_base = base_record(row7, strata, outcome, cutoff_base, fold=None)
        record_base["prediction"] = prediction_block(
            row7, cutoff_base,
            candidate_id="empirical_recent_scores_baseline",
            candidate_version="part2-task1-baseline-1",
            output_kind="score_only",
            score_draws=baseline_draws[case_id],
            forecast_basis=str(baseline_result.get("forecastBasis")
                               or "empirical_recent_scores"),
            coverage=dict(baseline_result.get("coverage") or {"status": "usable"}),
            provenance={
                "source": "ml_replay.RecentEmpiricalBaseline",
                "strictDateCutoff": cutoff_base,
                "sourcePool": "shared outcomes with date strictly before knownDateBound",
                "historyOutcomes": (baseline_result.get("provenance") or {}).get(
                    "historyOutcomes"),
                "note": ("point-in-time shared recent-empirical baseline reference; "
                         "score_only comparator (production released simulator 16-field "
                         "rescoreable box draws are unavailable)"),
            },
            source_versions={
                "baselineImplementation": "ml_replay.RecentEmpiricalBaseline",
                "baselineCandidateId": "empirical_recent_scores_baseline",
                "baselineCandidateVersion": "part2-task1-baseline-1",
                "seedStream": "empirical-baseline",
            },
        )
        baseline_records.append(record_base)

    raw_bundles = {
        "task2_direct_score": bundle_envelope(
            "task2_direct_score", "part2-task2-direct-quantile-1",
            "direct_score_only_task2",
            "2026-10-28", t2_records,
            {"source": "task2_dev_draws", "drawKind": "direct_score_only",
             "calibrated": True},
            {"task2CandidateId": str(t2_payload.get("candidateId")),
             "task2CandidateVersion": str(t2_payload.get("candidateVersion")),
             "exportVersion": str(t2_payload.get("exportVersion")),
             "sourceVersion": "part2-task2-development-score-draws-1"}),
        "task3_forest_box": bundle_envelope(
            "task3_forest_box", "part2-task3-forest-weighted-box-lines-1",
            "forest_weighted_box_rescoreable_task3",
            "2026-10-28", t3_records,
            {"source": "task3_task8_export", "drawKind": "rescoreable_box",
             "lineTableCount": int(len(t3_line_table))},
            {"task3CandidateId": "forest_historical_box_score_simulator",
             "task3CandidateVersion": "part2-task3-forest-weighted-box-lines-1",
             "exportVersion": t3_manifest.get("exportVersion"),
             "manifestSha256": t3_manifest.get("manifestSha256")}),
        "task7_boosted_coherent": bundle_envelope(
            "task7_boosted_coherent", "part2-task7-real-heads-dev-1",
            "boosted_coherent_box_rescoreable_task7",
            "2026-09-30", t7_records,
            {"source": "task7_real_heads_dev_export", "drawKind": "rescoreable_box",
             "exportedArm": "independent_heads__combined",
             "replacesFixturePlaceholder": True},
            {"task7CandidateId": "boosted_components_composer",
             "task7CandidateVersion": "part2-task7-real-heads-dev-1",
             "predictionsContractVersion": t7_manifest.get("predictionsContractVersion"),
             "realHeadsCutoff": "2026-09-30"}),
        "released_baseline": bundle_envelope(
            "released_baseline", "part2-task1-baseline-1",
            "released_baseline_score_only_comparator",
            max_known_bound, baseline_records,
            {"source": "ml_replay.RecentEmpiricalBaseline",
             "drawKind": "score_only",
             "strictPointInTime": True,
             "representationNote": ("score-only comparator accepted by predeclaration "
                                    "when scoringVersion matches; unchanged production "
                                    "released simulator has no complete 16-field box "
                                    "draws in the shared replay artifacts")},
            {"baselineImplementation": "ml_replay.RecentEmpiricalBaseline",
             "baselineCandidateId": "empirical_recent_scores_baseline",
             "baselineCandidateVersion": "part2-task1-baseline-1",
             "replayVersion": mr.REPLAY_VERSION}),
    }
    # Order bundles with task2 first so build_cohort anchor rows carry task 2
    # fold/cutoff/split/strata while every component still validates identity.
    raw_bundle_order = ["task2_direct_score", "task3_forest_box",
                        "task7_boosted_coherent", "released_baseline"]

    # Component validation summary (also validates canonical identity/outcomes).
    print("[task8-real] validating components with ml_ensemble bundle contract", flush=True)
    normalized_components = {}
    component_validation = {}
    for cid in COMPONENT_ORDER:
        bundle = raw_bundles[cid]
        normalized = me.normalize_component_bundle(
            bundle, scoring_weights=weights, scoring_version=scoring_version,
            league_id=league_id, min_draw_count=DRAW_COUNT)
        normalized_components[cid] = normalized
        cases = normalized["cases"]
        kinds = Counter(cases[c]["component"]["outputKind"] for c in cases)
        statuses = Counter(cases[c]["component"]["status"] for c in cases)
        box_cases = sum(1 for c in cases if cases[c]["component"].get("boxFields"))
        component_validation[cid] = {
            "componentVersion": normalized["componentVersion"],
            "componentRole": normalized["componentRole"],
            "caseCount": len(cases),
            "outputKindCounts": dict(kinds),
            "statusCounts": dict(statuses),
            "casesWithBoxFields": box_cases,
            "coherentBoxDrawsValidated": box_cases * DRAW_COUNT,
            "scoringVersion": normalized["scoringVersion"],
            "scoringWeightsHash": hashlib.sha256(
                json.dumps(normalized["scoringWeights"], sort_keys=True).encode()
            ).hexdigest(),
            "sourceVersions": normalized["sourceVersions"],
            "provenance": normalized["provenance"],
        }
        if len(cases) != len(t7_rows):
            raise RuntimeError(f"{cid} normalized case count unexpected")
    # Release normalized dict before building cohort to bound memory.
    del normalized_components

    # ------------------------------------------------------------------
    # Frozen predeclared pipeline attempts (record exact genuine blockers).
    print("[task8-real] attempting frozen predeclared package pipeline", flush=True)
    package = {
        "componentIds": COMPONENT_ORDER,
        "components": [raw_bundles[cid] for cid in raw_bundle_order],
        "scoringVersion": scoring_version,
        "scoringWeights": weights,
        "leagueId": league_id,
        "ensembleKind": "score_only",
        "baselineComponentId": "released_baseline",
        "evidenceKind": "real",
        "earlierFoldNumbers": [1, 2, 3, 4],
        "splits": {
            "development": "development",
            "confirmation": "confirmation",
            "untouchedHoldout": "untouched_holdout",
        },
        "minDrawCount": DRAW_COUNT,
    }
    frozen_attempts = []
    for attempt_name, fold_numbers in (
            ("frozen_predeclared_earlier_folds_1_4", [1, 2, 3, 4]),
            ("available_fold_numbers_5_6", [5, 6])):
        try:
            result = me.run_package_pipeline(
                package, earlier_fold_numbers=fold_numbers,
                bootstrap_replicates=me.BOOTSTRAP_REPLICATES,
                bootstrap_seed=me.BOOTSTRAP_SEED,
                evidence_kind="real")
            frozen_attempts.append({
                "attempt": attempt_name,
                "earlierFoldNumbers": fold_numbers,
                "succeeded": True,
                "summary": me.compact_pipeline_summary(result),
            })
        except Exception as error:  # expected genuine blocker
            frozen_attempts.append({
                "attempt": attempt_name,
                "earlierFoldNumbers": fold_numbers,
                "succeeded": False,
                "errorType": type(error).__name__,
                "errorMessage": str(error),
            })
    blocker_path = output_dir / "frozen_pipeline_blocker.json"
    write_json(blocker_path, {
        "predeclarationVersion": predecl_version,
        "predeclarationPath": str(PREDECL),
        "predeclarationSha256": predecl_sha,
        "predeclarationCanonicalSha256": predecl_canonical_sha,
        "frozenPredeclarationSidecarSha256": predecl_sidecar_hash,
        "frozenPredeclarationSidecarHashMode": sidecar_mode,
        "frozenPredeclarationSidecarFileSha256": predecl_sidecar_file_sha,
        "attempts": frozen_attempts,
        "diagnosis": [
            "real component exports only contain development folds 5 and 6 "
            "(2026-10-20..2026-11-30); frozen earlier selection folds 1-4 "
            "(2026-01-01..2026-04-30) have no component OOF distributions",
            "task 2/3/7 component training cutoffs (2026-09-30 / 2026-10-28) and "
            "real-head training through 2026-09-30 mean folds 1-4 are not genuine "
            "component OOF predictions and cannot be fabricated",
            "using folds 5 and 6 directly leaks development dates into fit/scale "
            "because all available development cases span the same dates as the "
            "fit folds; frozen pipeline rejects chronologically overlapping "
            "earlier-fold/dev blocks",
            "genuine activation remains pending unobserved confirmation "
            "(2026-12-16..2027-01-31) and untouched holdout (2027-02-01..2027-03-31)",
        ],
        "activationAllowed": False,
        "defaultModelUnchanged": True,
    })
    if any(item["succeeded"] for item in frozen_attempts):
        raise RuntimeError("frozen pipeline unexpectedly succeeded on real data")

    # ------------------------------------------------------------------
    # Build score-only cohort (all four matched real components).
    print("[task8-real] building score-only matched cohort", flush=True)
    score_bundles = [raw_bundles[cid] for cid in raw_bundle_order]
    cohort = me.build_cohort(
        score_bundles, scoring_weights=weights, scoring_version=scoring_version,
        league_id=league_id, ensemble_kind="score_only",
        baseline_component_id="released_baseline", min_draw_count=DRAW_COUNT)
    cohort_cases = cohort["cases"]
    if (len(cohort_cases) != len(t7_rows)
            or cohort["counts"]["eligiblePlayedCases"] != len(t7_rows)
            or cohort["counts"]["matchedCases"] != len(t7_rows)):
        raise RuntimeError(f"unexpected score-only cohort counts: {cohort['counts']}")
    cohort_component_order = list(cohort["componentIds"])
    if set(cohort_component_order) != set(COMPONENT_ORDER):
        raise RuntimeError("score-only cohort component ids mismatch")
    print(f"[task8-real] score-only cohort cases={len(cohort_cases)} "
          f"outcomes={cohort['counts']['distinctEligibleOutcomes']} "
          f"weeks={cohort['counts']['distinctEligibleWeeks']}", flush=True)

    # Ad-hoc pseudo chronological split strictly inside available development.
    early_cases = [case for case in cohort_cases if case["targetDate"] <= "2026-10-26"]
    mid_cases = [case for case in cohort_cases
                 if "2026-10-29" <= case["targetDate"] <= "2026-11-11"]
    late_cases = [case for case in cohort_cases if case["targetDate"] >= "2026-11-14"]
    if len(early_cases) + len(mid_cases) + len(late_cases) != len(cohort_cases):
        raise RuntimeError("ad-hoc pseudo split does not partition cohort")
    if not (max(case["targetDate"] for case in early_cases)
            < min(case["targetDate"] for case in mid_cases)
            and max(case["targetDate"] for case in mid_cases)
            < min(case["targetDate"] for case in late_cases)):
        raise RuntimeError("ad-hoc pseudo split is not strictly chronological")
    pseudo_split_summary = {
        "ad_hoc_early": {
            "cases": len(early_cases),
            "distinctOutcomes": len({case["outcomeId"] for case in early_cases}),
            "weekBlocks": len({case["weekBlock"] for case in early_cases}),
            "targetDateMin": min(case["targetDate"] for case in early_cases),
            "targetDateMax": max(case["targetDate"] for case in early_cases),
            "folds": sorted({case["fold"] for case in early_cases}),
        },
        "ad_hoc_mid": {
            "cases": len(mid_cases),
            "distinctOutcomes": len({case["outcomeId"] for case in mid_cases}),
            "weekBlocks": len({case["weekBlock"] for case in mid_cases}),
            "targetDateMin": min(case["targetDate"] for case in mid_cases),
            "targetDateMax": max(case["targetDate"] for case in mid_cases),
            "folds": sorted({case["fold"] for case in mid_cases}),
        },
        "ad_hoc_late": {
            "cases": len(late_cases),
            "distinctOutcomes": len({case["outcomeId"] for case in late_cases}),
            "weekBlocks": len({case["weekBlock"] for case in late_cases}),
            "targetDateMin": min(case["targetDate"] for case in late_cases),
            "targetDateMax": max(case["targetDate"] for case in late_cases),
            "folds": sorted({case["fold"] for case in late_cases}),
        },
    }
    print(f"[task8-real] pseudo splits early={len(early_cases)} "
          f"mid={len(mid_cases)} late={len(late_cases)}", flush=True)

    # Ad-hoc fit using frozen lambda grid; explicitly NOT predeclared folds.
    print("[task8-real] fitting ad-hoc non-gate ensemble weights", flush=True)
    fit_start = time.time()
    fit = me.fit_ensemble_weights(
        {"ad_hoc_early": early_cases, "ad_hoc_mid": mid_cases},
        component_ids=COMPONENT_ORDER,
        scoring_weights=weights, scoring_version=scoring_version,
        league_id=league_id, ensemble_kind="score_only",
        baseline_component_id="released_baseline",
        development_cases_for_scale=late_cases,
        lambda_multipliers=me.LAMBDA_MULTIPLIERS,
        optimizer_method="slsqp", evidence_kind="real",
        created_utc=timestamp)
    learned_weights = dict(fit["weights"])
    equal_weights = dict(fit["equalWeights"])
    print(f"[task8-real] fit complete in {time.time()-fit_start:.1f}s weights="
          f"{ {k: round(v, 6) for k,v in learned_weights.items()} } "
          f"lambdaMult={fit['finalFit']['selectedLambdaMultiplier']}", flush=True)

    weights_fit_summary_path = output_dir / "weights_fit_summary.json"
    write_json(weights_fit_summary_path, fit)

    # ------------------------------------------------------------------
    # Official activation gate diagnostic on available development only.
    print("[task8-real] evaluating development-only activation gate diagnostic", flush=True)
    evaluation_start = time.time()
    activation_gate = me.evaluate_activation_candidate(
        cohort_cases, [], learned_weights,
        component_ids=COMPONENT_ORDER,
        baseline_component_id="released_baseline",
        thresholds=FROZEN_THRESHOLDS,
        fallback_policy="renormalize",
        evidence_kind="real",
        untouched_holdout_cases=None,
        best_single_fit_component=fit["finalFit"]["bestSingleComponentOnTraining"],
        bootstrap_replicates=me.BOOTSTRAP_REPLICATES,
        bootstrap_seed=me.BOOTSTRAP_SEED)
    print(f"[task8-real] development activation gate finished in "
          f"{time.time()-evaluation_start:.1f}s status={activation_gate['activationStatus']}",
          flush=True)
    eval_full = activation_gate["blocks"]["development"]["common_matched"]
    eval_full_all = activation_gate["blocks"]["development"]["all_eligible"]
    activation_gate_path = output_dir / "arms/activation_gate_result.json"
    write_json(activation_gate_path, activation_gate)
    eval_full_path = output_dir / "arms/full_cohort_learned_block.json"
    write_json(eval_full_path, eval_full)
    eval_late_path = output_dir / "arms/pseudo_late_learned_block.json"

    late_start = time.time()
    eval_late = me.evaluate_block(
        late_cases, learned_weights,
        component_ids=COMPONENT_ORDER,
        baseline_component_id="released_baseline",
        thresholds=FROZEN_THRESHOLDS,
        fallback_policy="renormalize", cohort_kind="common_matched",
        bootstrap_replicates=me.BOOTSTRAP_REPLICATES,
        bootstrap_seed=me.BOOTSTRAP_SEED,
        min_distinct_outcomes=me.PREDECLARED_GATE["developmentMinDistinctOutcomes"],
        min_weeks=me.PREDECLARED_GATE["developmentMinWeeks"],
        best_single_fit_component=fit["finalFit"]["bestSingleComponentOnTraining"],
        block_name="ad_hoc_pseudo_late_development_diagnostic")
    print(f"[task8-real] pseudo-late evaluation finished in "
          f"{time.time()-late_start:.1f}s crps="
          f"{eval_late['ensemble']['summary']['metrics'].get('crps')}", flush=True)
    write_json(eval_late_path, eval_late)

    # ------------------------------------------------------------------
    # Score-only vs rescoreable box separation checks.
    print("[task8-real] checking score-only vs rescoreable-box separation", flush=True)
    rejection_messages = {}
    for attempt_name, ids in (
            ("rescoreable_rejects_task2_direct", ["task2_direct_score",
                                                   "task3_forest_box",
                                                   "task7_boosted_coherent"]),
            ("rescoreable_rejects_released_baseline_score_only",
             ["released_baseline", "task3_forest_box", "task7_boosted_coherent"]),
            ("rescoreable_rejects_all_four",
             ["task2_direct_score", "task3_forest_box",
              "task7_boosted_coherent", "released_baseline"])):
        try:
            me.build_cohort(
                [raw_bundles[cid] for cid in ids],
                scoring_weights=weights, scoring_version=scoring_version,
                league_id=league_id, ensemble_kind="rescoreable_box",
                baseline_component_id="released_baseline",
                min_draw_count=DRAW_COUNT)
            rejection_messages[attempt_name] = {
                "rejected": False, "errorType": None, "errorMessage": None}
        except Exception as error:
            rejection_messages[attempt_name] = {
                "rejected": True, "errorType": type(error).__name__,
                "errorMessage": str(error)}
    for key, value in rejection_messages.items():
        if not value["rejected"]:
            raise RuntimeError(f"rescoreable_box validation failed to reject: {key}")

    # Rescoreable two-component diagnostic using coherent task3/task7 box lines.
    print("[task8-real] building rescoreable-box two-component diagnostic cohort", flush=True)
    rescore_bundles = [raw_bundles["task3_forest_box"],
                       raw_bundles["task7_boosted_coherent"]]
    rescore_cohort = me.build_cohort(
        rescore_bundles, scoring_weights=weights, scoring_version=scoring_version,
        league_id=league_id, ensemble_kind="rescoreable_box",
        baseline_component_id="task3_forest_box",
        min_draw_count=DRAW_COUNT)
    rescore_cases = rescore_cohort["cases"]
    rescore_equal = {
        "task3_forest_box": 0.5,
        "task7_boosted_coherent": 0.5,
    }
    rescore_eval = me.evaluate_block(
        rescore_cases, rescore_equal,
        component_ids=["task3_forest_box", "task7_boosted_coherent"],
        baseline_component_id="task3_forest_box",
        thresholds=FROZEN_THRESHOLDS,
        fallback_policy="renormalize", cohort_kind="common_matched",
        bootstrap_replicates=me.BOOTSTRAP_REPLICATES,
        bootstrap_seed=me.BOOTSTRAP_SEED,
        min_distinct_outcomes=me.PREDECLARED_GATE["developmentMinDistinctOutcomes"],
        min_weeks=me.PREDECLARED_GATE["developmentMinWeeks"],
        block_name="ad_hoc_rescoreable_box_two_component_diagnostic")
    rescore_eval_path = output_dir / "arms/rescoreable_box_equal_block.json"
    write_json(rescore_eval_path, rescore_eval)

    # Sampler behavior checks on first matched real case.
    first_case = rescore_cases[0]
    first_case_id = first_case["caseId"]
    first_row7 = t7_by_case[first_case_id]
    first_index7 = int(first_row7["rowIndex"])
    preds_realscore = {
        "task3_forest_box": raw_bundles["task3_forest_box"]["cases"][
            t7_ids.index(first_case_id)]["prediction"],
        "task7_boosted_coherent": raw_bundles["task7_boosted_coherent"]["cases"][
            t7_ids.index(first_case_id)]["prediction"],
    }
    preds_score = {
        "released_baseline": raw_bundles["released_baseline"]["cases"][
            t7_ids.index(first_case_id)]["prediction"],
        "task2_direct_score": raw_bundles["task2_direct_score"]["cases"][
            t7_ids.index(first_case_id)]["prediction"],
        **preds_realscore,
    }
    sample_case_case = {
        "caseId": first_case_id,
        "origin": first_row7["origin"],
        "targetDate": first_row7["targetDate"],
        "gameId": first_row7["gameId"],
        "playerId": first_row7["playerId"],
        "featureVersion": mf.FEATURE_VERSION,
        "league": league_id,
        "seed": int(first_row7["seed"]),
    }
    sample_rescore = me.sample_ensemble_case(
        sample_case_case, preds_realscore, rescore_equal,
        ensemble_kind="rescoreable_box", scoring_weights=weights,
        scoring_version=scoring_version, draw_count=DRAW_COUNT,
        seed=int(first_row7["seed"]), fallback_policy="renormalize",
        baseline_component_id="task3_forest_box",
        training_cutoff="2026-09-30")
    sample_rescore_again = me.sample_ensemble_case(
        sample_case_case, preds_realscore, rescore_equal,
        ensemble_kind="rescoreable_box", scoring_weights=weights,
        scoring_version=scoring_version, draw_count=DRAW_COUNT,
        seed=int(first_row7["seed"]), fallback_policy="renormalize",
        baseline_component_id="task3_forest_box",
        training_cutoff="2026-09-30")
    rescore_box = sample_rescore["boxScoreDraws"]
    resolved_sample = mr.resolve_component_fields(rescore_box)["fields"]
    rescored_from_fields = me.score_box_fields(resolved_sample, weights)
    sample_rescore_max_diff = float(np.max(np.abs(
        rescored_from_fields - np.asarray(sample_rescore["scoreDraws"]))))
    if sample_rescore_max_diff > 1e-9:
        raise RuntimeError("rescoreable sample score/box disagreement")
    deterministic_sample = bool(
        np.array_equal(np.asarray(sample_rescore["scoreDraws"]),
                       np.asarray(sample_rescore_again["scoreDraws"]))
        and all(np.array_equal(rescore_box[field], sample_rescore_again["boxScoreDraws"][field])
                for field in mc.BOX_FIELDS))
    if not deterministic_sample:
        raise RuntimeError("rescoreable sampler is not deterministic")

    sample_score = me.sample_ensemble_case(
        sample_case_case, preds_score, learned_weights,
        ensemble_kind="score_only", scoring_weights=weights,
        scoring_version=scoring_version, draw_count=DRAW_COUNT,
        seed=int(first_row7["seed"]), fallback_policy="renormalize",
        baseline_component_id="released_baseline",
        training_cutoff="2026-09-30")
    sample_score_again = me.sample_ensemble_case(
        sample_case_case, preds_score, learned_weights,
        ensemble_kind="score_only", scoring_weights=weights,
        scoring_version=scoring_version, draw_count=DRAW_COUNT,
        seed=int(first_row7["seed"]), fallback_policy="renormalize",
        baseline_component_id="released_baseline",
        training_cutoff="2026-09-30")
    if "boxScoreDraws" in sample_score or "minutesDraws" in sample_score:
        raise RuntimeError("score-only sampler exposed box/minute draws")
    if any(key in sample_score["coverage"]["componentRescoring"]["directScoreComponents"]
           for key in ("wrong",)):
        raise RuntimeError("invalid direct component accounting")
    if sorted(sample_score["coverage"]["componentRescoring"]["directScoreComponents"]) != [
            "released_baseline", "task2_direct_score"]:
        raise RuntimeError("score-only direct component list mismatch")
    if sorted(sample_score["coverage"]["componentRescoring"]["rescoredComponents"]) != [
            "task3_forest_box", "task7_boosted_coherent"]:
        raise RuntimeError("score-only rescored component list mismatch")
    score_sample_deterministic = bool(np.array_equal(
        np.asarray(sample_score["scoreDraws"]), np.asarray(sample_score_again["scoreDraws"])))

    sample_score_reject_message = None
    try:
        me.sample_ensemble_case(
            sample_case_case, preds_score, learned_weights,
            ensemble_kind="rescoreable_box", scoring_weights=weights,
            scoring_version=scoring_version, draw_count=DRAW_COUNT,
            seed=int(first_row7["seed"]), fallback_policy="renormalize",
            baseline_component_id="released_baseline",
            training_cutoff="2026-09-30")
    except Exception as error:
        sample_score_reject_message = {
            "rejected": True, "errorType": type(error).__name__,
            "errorMessage": str(error)}
    if sample_score_reject_message is None:
        raise RuntimeError("rescoreable sampler accepted score-only components")

    sampler_checks = {
        "caseId": first_case_id,
        "rescoreableBox": {
            "drawCount": int(len(sample_rescore["scoreDraws"])),
            "hasBoxScoreDraws": True,
            "boxFieldCount": len(rescore_box),
            "scoreVsRescoredBoxMaxAbsDiff": sample_rescore_max_diff,
            "deterministic": deterministic_sample,
            "forecastBasis": sample_rescore.get("forecastBasis"),
            "coverageStatus": (sample_rescore.get("coverage") or {}).get("status"),
            "componentDrawCounts": (sample_rescore.get("coverage") or {}).get(
                "componentDrawCounts"),
            "sampledComponentCounts": (sample_rescore.get("coverage") or {}).get(
                "sampledComponentCounts"),
        },
        "scoreOnly": {
            "drawCount": int(len(sample_score["scoreDraws"])),
            "hasBoxScoreDraws": bool("boxScoreDraws" in sample_score),
            "hasMinutesDraws": bool("minutesDraws" in sample_score),
            "deterministic": score_sample_deterministic,
            "forecastBasis": sample_score.get("forecastBasis"),
            "coverageStatus": (sample_score.get("coverage") or {}).get("status"),
            "componentRescoring": (sample_score.get("coverage") or {}).get(
                "componentRescoring"),
            "componentDrawCounts": (sample_score.get("coverage") or {}).get(
                "componentDrawCounts"),
            "sampledComponentCounts": (sample_score.get("coverage") or {}).get(
                "sampledComponentCounts"),
        },
        "rescoreableRejectsScoreOnlyPredictions": sample_score_reject_message,
        "negativeComponentValidation": rejection_messages,
    }

    # In-memory fallback policy check on a real case copy.
    fallback_check_source = next(case for case in cohort_cases if not case["officialZeroOverride"])
    import copy as _copy
    fallback_case = _copy.deepcopy(fallback_check_source)
    fallback_case["components"]["released_baseline"] = {
        "available": False, "status": "excluded",
        "reason": "in_memory_policy_check", "explicitFallback": False,
        "outputKind": None, "scoreDraws": None, "boxFields": None,
        "minutesDraws": None, "drawCount": 0, "outputScoringVersion": None,
        "rescored": False, "seed": None, "trainingCutoff": None,
        "predictionTrainingCutoff": None,
    }
    fallback_decision = me.case_decision(
        fallback_case, learned_weights, fallback_policy="renormalize",
        baseline_component_id="released_baseline")
    fallback_decision_baseline = me.case_decision(
        fallback_case, learned_weights, fallback_policy="baseline_fallback",
        baseline_component_id="released_baseline")
    fallback_policy_check = {
        "note": ("in-memory policy-behavior check on a copy of a real matched "
                 "case with baseline marked unavailable; not separate predictive "
                 "evidence; matched real cohort itself has zero fallbacks"),
        "renormalize": {
            "fallbackUsed": fallback_decision.get("fallbackUsed"),
            "renormalized": fallback_decision.get("renormalized"),
            "effectiveWeights": fallback_decision.get("effectiveWeights"),
            "reason": fallback_decision.get("reason"),
        },
        "baseline_fallback": {
            "fallbackUsed": fallback_decision_baseline.get("fallbackUsed"),
            "renormalized": fallback_decision_baseline.get("renormalized"),
            "baselineFallback": fallback_decision_baseline.get("baselineFallback"),
            "effectiveWeights": fallback_decision_baseline.get("effectiveWeights"),
            "reason": fallback_decision_baseline.get("reason"),
        },
    }

    # ------------------------------------------------------------------
    # Metadata artifact save + validation.
    print("[task8-real] saving and validating compact ensemble metadata", flush=True)
    calibration_payload = me.calibration_metadata_payload(
        activation_gate, thresholds=FROZEN_THRESHOLDS,
        threshold_provenance={
            "source": me.DEVELOPMENT_THRESHOLD_SOURCE["source"],
            "split": "development",
            "sourceSplitNames": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceSplitNames"],
            "sourceThrough": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceThrough"],
            "sourceOutcomeCount": me.DEVELOPMENT_THRESHOLD_SOURCE["sourceOutcomeCount"],
            "quantiles": me.DEVELOPMENT_THRESHOLD_SOURCE["quantiles"],
            "strictRule": me.DEVELOPMENT_THRESHOLD_SOURCE["strictRule"],
        },
        created_utc=timestamp, evidence_kind="real")
    metadata_payload = {
        "diagnosticKind": "ad_hoc_non_gate_real_development_only",
        "predeclarationVersion": predecl_version,
        "predeclarationSha256": predecl_sha,
        "predeclarationCanonicalSha256": predecl_canonical_sha,
        "activationStatus": activation_gate["activationStatus"],
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "evidenceKind": "real",
        "weights": fit,
        "calibration": calibration_payload,
        "diagnosticCaveats": [
            "ad-hoc pseudo chronological fit folds inside development date span; "
            "not frozen predeclared earlier folds 1-4",
            "score-only diagnostic with task 1 shared recent-empirical baseline "
            "score-only comparator; production released simulator 16-field box "
            "draws unavailable",
            "no genuine untouched confirmation or untouched holdout outcomes; "
            "activation remains false and default model unchanged",
            "ad-hoc weights and metrics are development diagnostics only and are "
            "never an activation claim",
        ],
        "predeclarationDeviations": [
            "earlierFoldNumbers [1,2,3,4] unavailable on real OOF components; "
            "ad-hoc fit used pseudo folds ad_hoc_early (targetDate<=2026-10-26) "
            "and ad_hoc_mid (2026-10-29..2026-11-11) with late development "
            "subset (targetDate>=2026-11-14) for lambda scale and pseudo CV",
            "development cohort restricted to task 7 real-head 1268-case export "
            "intersection, 7 week blocks (<8 predeclared minimum)",
            "rescoreable_box diagnostic omits released_baseline because it has no "
            "complete box draws; uses task3_forest_box as comparator",
        ],
        "rawPredictiveDrawsRetained": False,
    }
    metadata_dir = output_dir / "metadata"
    metadata_manifest = me.save_ensemble_metadata(
        metadata_dir, metadata_payload,
        scoring_version=scoring_version, scoring_weights=weights,
        component_ids=COMPONENT_ORDER,
        training_cutoff=fit["finalFit"]["fitTrainingCutoffMax"],
        evidence_kind="real", created_utc=timestamp)
    loaded_metadata = me.load_ensemble_metadata(metadata_dir)
    metadata_validation = {
        "artifact": str(metadata_dir),
        "manifest": metadata_manifest,
        "loadedManifestSha256": loaded_metadata["manifest"]["manifestSha256"],
        "loadedPayloadSummary": {
            "weightMetadataVersion": loaded_metadata["payload"].get(
                "weightMetadataVersion"),
            "calibrationMetadataVersion": loaded_metadata["payload"].get(
                "calibrationMetadataVersion"),
            "ensembleVersion": loaded_metadata["payload"].get("ensembleVersion"),
            "activationStatus": loaded_metadata["payload"].get("activationStatus"),
            "activationAllowed": loaded_metadata["payload"].get("activationAllowed"),
            "defaultModelUnchanged": loaded_metadata["payload"].get("defaultModelUnchanged"),
            "evidenceKind": loaded_metadata["payload"].get("evidenceKind"),
            "componentIds": loaded_metadata["payload"].get("componentIds"),
            "scoringVersion": loaded_metadata["payload"].get("scoringVersion"),
            "rawPredictiveDrawsRetained": loaded_metadata["payload"].get(
                "rawPredictiveDrawsRetained"),
        },
        "verified": True,
    }

    # CLI metadata validation.
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "JOBLIB_NUM_THREADS"):
        env[key] = "2"
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    cli_command = [
        sys.executable, "-m", "fantasy_projections", "ml",
        "ensemble-validate-metadata", "--artifact", str(metadata_dir)]
    cli_started = time.time()
    cli_proc = subprocess.run(
        cli_command, cwd=str(ROOT), env=env, capture_output=True, text=True,
        timeout=120)
    cli_output = None
    try:
        cli_output = json.loads(cli_proc.stdout) if cli_proc.stdout.strip() else None
    except json.JSONDecodeError:
        cli_output = None
    if cli_proc.returncode != 0 or not isinstance(cli_output, dict):
        raise RuntimeError(
            f"metadata CLI validation failed rc={cli_proc.returncode} "
            f"stdout={cli_proc.stdout[:500]} stderr={cli_proc.stderr[:500]}")
    metadata_cli_validation = {
        "command": cli_command,
        "cwd": str(ROOT),
        "returncode": cli_proc.returncode,
        "seconds": round(time.time() - cli_started, 3),
        "output": cli_output,
        "stderr": cli_proc.stderr,
        "passed": bool(
            cli_proc.returncode == 0
            and cli_output.get("action") == "ensemble-validate-metadata"
            and cli_output.get("activationAllowed") is False
            and cli_output.get("defaultModelUnchanged") is True
            and cli_output.get("rawPredictiveDrawsRetained") is False),
    }
    if not metadata_cli_validation["passed"]:
        raise RuntimeError("metadata CLI validation checks did not pass")
    metadata_cli_path = output_dir / "metadata_validation_cli.json"
    write_json(metadata_cli_path, metadata_cli_validation)

    # ------------------------------------------------------------------
    # Assemble compact evaluation summary and source hashes.
    def metric_cmp(block, key):
        ens = compact_metrics((block["ensemble"]["summary"] or {}).get("metrics")) or {}
        base = compact_metrics((block["baseline"]["summary"] or {}).get("metrics")) or {}
        eq = compact_metrics((block["equalWeights"]["summary"] or {}).get("metrics")) or {}
        comps = {}
        for cid, entry in (block.get("components") or {}).items():
            comps[cid] = compact_metrics((entry or {}).get("metrics"))
        best_comp_id = (block.get("comparisons") or {}).get("bestSingleObservedComponent")
        best_fit_id = (block.get("comparisons") or {}).get("bestSingleSelectedOnFitComponent")
        return {
            "learned": ens,
            "equalWeights": eq,
            "baseline": base,
            "components": comps,
            "bestSingleObservedComponent": best_comp_id,
            "bestSingleObservedMetrics": comps.get(best_comp_id),
            "bestSingleSelectedOnFitComponent": best_fit_id,
            "bestSingleSelectedOnFitMetrics": comps.get(best_fit_id),
            "learnedMinusEqualCrps": (
                float(ens[key]) - float(eq[key]) if ens.get(key) is not None
                and eq.get(key) is not None else None),
            "learnedMinusBestObservedCrps": (
                float(ens[key]) - float((comps.get(best_comp_id) or {}).get(key))
                if ens.get(key) is not None
                and (comps.get(best_comp_id) or {}).get(key) is not None else None),
            "learnedMinusBaselineCrps": (
                float(ens[key]) - float(base[key]) if ens.get(key) is not None
                and base.get(key) is not None else None),
        }

    def compact_subgroup_brief(block):
        subgroups = compact_block(block)["subgroups"]
        group_rows = []
        for field, group_map in (subgroups.get("groups") or {}).items():
            for group, entry in group_map.items():
                group_rows.append({
                    "field": field, "group": group,
                    "cases": entry.get("cases"),
                    "distinctOutcomes": entry.get("distinctOutcomes"),
                    "weeks": entry.get("weeks"),
                    "claimEligible": entry.get("claimEligible"),
                    "reportingStatus": entry.get("reportingStatus"),
                    "crpsDifference": entry.get("crpsDifference"),
                    "crpsImprovementRelative": entry.get("crpsImprovementRelative"),
                })
        return {
            "minDistinctOutcomesForClaims": subgroups.get("minDistinctOutcomesForClaims"),
            "minWeeksForClaims": subgroups.get("minWeeksForClaims"),
            "worstSubgroup": subgroups.get("worstSubgroup"),
            "worstClaimEligibleSubgroup": subgroups.get("worstClaimEligibleSubgroup"),
            "groups": group_rows,
        }

    full_compact = compact_block(eval_full)
    late_compact = compact_block(eval_late)
    rescore_compact = compact_block(rescore_eval)

    def brief(block):
        return {
            "weights": block["weights"],
            "cohort": {
                key: block["cohort"].get(key) for key in (
                    "matchedEligibleCases", "scoredCases", "pairedScoredCases",
                    "excludedCases", "pairedDistinctOutcomes", "pairedDistinctWeeks",
                    "weeks", "officialZeroOverrideCases", "fallbackCounts",
                    "missingComponentCounts", "coverageStatusCounts",
                    "componentEffectiveWeightCases")
            },
            "fallbackAccounting": block["fallbackAccounting"],
            "metrics": metric_cmp(block, "crps"),
            "comparisons": block["comparisons"],
            "bootstrapWeekBlockCrps": block["bootstrapWeekBlockCrps"],
            "checks": block["checks"],
            "secondaryChecks": block["secondaryChecks"],
            "primaryGatePass": block["primaryGatePass"],
            "secondaryGatePass": block["secondaryGatePass"],
            "launchGatePass": block["launchGatePass"],
            "blockRequirements": block["blockRequirements"],
            "subgroups": compact_subgroup_brief(eval_full if block is full_compact else
                                                 (eval_late if block is late_compact else rescore_eval)),
        }

    # Predeclared gate comparison summary (real development only).
    activation_summary = {
        "evidenceKind": activation_gate["evidenceKind"],
        "weights": activation_gate["weights"],
        "developmentGatePass": activation_gate["developmentGatePass"],
        "confirmationGatePass": activation_gate["confirmationGatePass"],
        "untouchedHoldoutGatePass": activation_gate["untouchedHoldoutGatePass"],
        "activationAllowed": activation_gate["activationAllowed"],
        "activationStatus": activation_gate["activationStatus"],
        "activationReason": activation_gate["activationReason"],
        "defaultModelUnchanged": activation_gate["defaultModelUnchanged"],
        "realConfirmationPending": activation_gate["realConfirmationPending"],
        "untouchedHoldoutPending": activation_gate["untouchedHoldoutPending"],
        "blockGateSummary": activation_gate["blockGateSummary"],
        "bootstrapReplicates": activation_gate["bootstrapReplicates"],
        "bootstrapSeed": activation_gate["bootstrapSeed"],
    }

    source_hashes = {
        "task2_dev_draws": {
            "artifactManifestSha256": sha256_file(T2_DIR / "artifact_manifest.json"),
            "payloadSha256": sha256_file(T2_DIR / "payload.json"),
            "arraysNpzSha256": sha256_file(T2_DIR / "arrays.npz"),
            "manifestVerification": t2_hash_check,
        },
        "task3_task8_export": {
            "manifestSha256": sha256_file(T3_DIR / "manifest.json"),
            "developmentLinesNpzSha256": sha256_file(T3_DIR / "development_lines.npz"),
            "casesJsonlGzSha256": sha256_file(T3_DIR / "cases.jsonl.gz"),
            "manifestVerification": t3_hash_check,
        },
        "task7_real_heads": {
            "predictionsManifestSha256": sha256_file(T7_DIR / "predictions_manifest.json"),
            "predictionsNpzSha256": sha256_file(T7_DIR / "predictions.npz"),
            "casesJsonlGzSha256": sha256_file(T7_DIR / "cases.jsonl.gz"),
            "manifestVerification": t7_hash_check,
        },
        "shared_dataset": {
            "outcomesJsonlGzSha256": sha256_file(shared_outcomes_path),
            "casesJsonlGzSha256": sha256_file(shared_cases_path),
            "manifestSha256": sha256_file(shared_manifest_path),
            "baselineReservedReportSha256": sha256_file(reserved_report_path),
        },
        "frozenTask8Predeclaration": {
            "path": str(PREDECL),
            "sha256": predecl_sha,
            "canonicalSha256": predecl_canonical_sha,
            "sidecarSha256": predecl_sidecar_hash,
            "sidecarHashMode": sidecar_mode,
            "sidecarFileSha256": predecl_sidecar_file_sha,
        },
        "integrationCode": {
            "ml_ensemblePySha256": sha256_file(ROOT / "fantasy_projections/ml_ensemble.py"),
            "ml_replayPySha256": sha256_file(ROOT / "fantasy_projections/ml_replay.py"),
            "ml_componentsRealPySha256": sha256_file(
                ROOT / "fantasy_projections/ml_components_real.py"),
            "scriptSha256": sha256_file(Path(__file__)),
        },
    }
    source_hashes_path = output_dir / "source_hashes.json"
    write_json(source_hashes_path, source_hashes)

    summary = {
        "diagnosticVersion": "part2-task8-real-component-diagnostic-1",
        "diagnosticKind": "ad_hoc_non_gate_real_development_only",
        "createdUtc": timestamp,
        "runPreflight": {
            "preflightVersion": preflight["preflightVersion"],
            "manifest": preflight.get("manifest"),
            "identity": preflight["identity"],
            "identitySha256": preflight["identitySha256"],
            "bundleIdentity": preflight["identity"]["bundleIdentity"],
        },
        "command": [sys.executable, str(Path(__file__).resolve()),
                    *sys.argv[1:]],
        "cwd": str(Path.cwd()),
        "seconds": round(time.time() - started, 3),
        "predeclarationVersion": predecl_version,
        "predeclarationSha256": predecl_sha,
        "predeclarationCanonicalSha256": predecl_canonical_sha,
        "scoringVersion": scoring_version,
        "leagueId": league_id,
        "scoringWeights": weights,
        "drawCount": DRAW_COUNT,
        "thresholds": list(FROZEN_THRESHOLDS),
        "bootstrapReplicates": me.BOOTSTRAP_REPLICATES,
        "bootstrapSeed": me.BOOTSTRAP_SEED,
        "lambdaMultipliers": list(me.LAMBDA_MULTIPLIERS),
        "cohort": {
            "definition": (
                "exact canonical case-ID intersection of task 2 dev-draws, task 3 "
                "task8-export, task 7 real-head development export and task 1 "
                "shared RecentEmpiricalBaseline score-only reference on the "
                "2026-10-01..2026-11-30 development block"),
            "cases": len(cohort_cases),
            "distinctOutcomes": cohort["counts"]["distinctEligibleOutcomes"],
            "distinctWeekBlocks": cohort["counts"]["distinctEligibleWeeks"],
            "weekBlocks": sorted({case["weekBlock"] for case in cohort_cases}),
            "folds": {str(k): int(v) for k, v in sorted(
                Counter(int(case["fold"]) for case in cohort_cases).items())},
            "foldCounts": {str(k): int(v) for k, v in sorted(
                Counter(int(case["fold"]) for case in cohort_cases).items())},
            "targetDateMin": min(case["targetDate"] for case in cohort_cases),
            "targetDateMax": max(case["targetDate"] for case in cohort_cases),
            "componentIds": list(cohort["componentIds"]),
            "counts": cohort["counts"],
            "componentSummaries": {
                cid: {
                    "componentVersion": entry["componentVersion"],
                    "componentRole": entry["componentRole"],
                    "caseCount": entry["caseCount"],
                    "trainingCutoff": entry["trainingCutoff"],
                }
                for cid, entry in cohort["components"].items()
            },
        },
        "sourceCoverage": source_coverage,
        "componentValidation": component_validation,
        "identityChecks": {
            "canonicalIdentityMismatches": dict(identity_mismatches),
            "task2PlayedRows": int(t2_played.sum()),
            "matchedAllPlayedVerified": True,
            "matchedSeedsEqualAcrossComponents": True,
            "matchedCaseWeightsEqualAcrossComponents": True,
            "matchedScoringVersion": scoring_version,
            "actualScoreCentsMaxAbsDiff": actual_max_cents_diff,
        },
        "coherenceChecks": {
            "task3LineTable": t3_coherence,
            "task7LineTable": t7_coherence,
            "sharedObservedOutcomes": observed_outcome_coherence,
            "componentBoxLinesValidated": sum(
                item["coherentBoxDrawsValidated"]
                for item in component_validation.values()),
        },
        "baseline": {
            "componentId": "released_baseline",
            "implementation": "ml_replay.RecentEmpiricalBaseline",
            "candidateId": "empirical_recent_scores_baseline",
            "candidateVersion": "part2-task1-baseline-1",
            "representation": "score_only comparator",
            "sourcePool": "shared outcomes strictly before each case knownDateBound",
            "baselineSources": dict(baseline_sources),
            "artifactBlocker": (
                "production current released simulator does not expose 16-field "
                "complete boxScoreDraws in saved replay artifacts; rescoreable_box "
                "released_baseline unavailable"),
        },
        "frozenPipelineAttempts": frozen_attempts,
        "predeclarationDeviations": [
            "genuine frozen pipeline blocked: real component exports contain only "
            "development folds 5/6, no earlier folds 1-4 component OOF distributions; "
            "folds 1-4 would overlap head training data",
            "ad-hoc non-gate diagnostic uses pseudo chronological folds ad_hoc_early "
            "(2026-10-20..2026-10-26, 263 cases) and ad_hoc_mid "
            "(2026-10-29..2026-11-11, 405 cases), with ad_hoc_late "
            "(2026-11-14..2026-11-30, 600 cases) for lambda scale and pseudo CV; "
            "this is NOT a predeclared-fold fit and is not eligible for activation",
            "development matched cohort has 7 week blocks (<8 predeclared minimum) "
            "and restricted to 1268-case task 7 intersection",
            "reserved diagnostic 2026-12-01..2026-12-15 lacks matched task 2/3/7 "
            "component distributions; excluded from ensemble diagnostics",
            "released_baseline represented as score-only task 1 shared recent "
            "empirical baseline comparator; production released simulator box draws "
            "are unavailable",
            "rescoreable_box diagnostic uses task3_forest_box + task7_boosted_coherent "
            "only and task3_forest_box as comparator; predeclared released_baseline "
            "box comparator unavailable",
        ],
        "pseudoSplit": pseudo_split_summary,
        "adHocWeightFit": {
            "weights": learned_weights,
            "equalWeights": equal_weights,
            "penalty": fit["penalty"],
            "finalFit": {
                "lambda": fit["finalFit"]["lambda"],
                "selectedLambdaMultiplier": fit["finalFit"]["selectedLambdaMultiplier"],
                "objective": fit["finalFit"]["objective"],
                "meanCrpsAtWeights": fit["finalFit"]["meanCrpsAtWeights"],
                "meanCrpsEqualWeights": fit["finalFit"]["meanCrpsEqualWeights"],
                "trainingCases": fit["finalFit"]["trainingCases"],
                "trainingComponentCrps": fit["finalFit"]["trainingComponentCrps"],
                "bestSingleComponentOnTraining": fit["finalFit"][
                    "bestSingleComponentOnTraining"],
                "bestSingleOnTrainingCrps": fit["finalFit"]["bestSingleOnTrainingCrps"],
                "learndVsEqualTrainingCrpsDifference": fit["finalFit"][
                    "learnedVsEqualTrainingCrpsDifference"],
                "foldSummary": fit["finalFit"]["foldSummary"],
                "fitTargetDateMin": fit["finalFit"]["fitTargetDateMin"],
                "fitTargetDateMax": fit["finalFit"]["fitTargetDateMax"],
                "fitTrainingCutoffMax": fit["finalFit"]["fitTrainingCutoffMax"],
                "fitOutOfFoldOnly": fit["finalFit"]["fitOutOfFoldOnly"],
            },
        },
        "evaluations": {
            "fullCohortLearned": brief(full_compact),
            "pseudoLateLearned": brief(late_compact),
            "evaluatedOnAllEligibleFull": compact_block(eval_full_all)["comparisons"],
        },
        "evaluationsNotes": {
            "fullCohort": ("ad-hoc learned weights evaluated descriptively on all "
                           "1268 matched development cases, of which 668 cases "
                           "(ad_hoc_early + ad_hoc_mid) were used to fit the final "
                           "weights, so full-cohort learned metrics are partially "
                           "in-sample and descriptive only; gate minimum weeks 8 "
                           "unmet (7); non-gate and development-only"),
            "pseudoLate": ("ad-hoc pseudo-late 600-case subset (targetDate "
                           "2026-11-14..2026-11-30) is strictly after the 2026-11-11 "
                           "fit end and was used only to scale lambda, not to fit "
                           "weights; learned metrics here are the cleanest "
                           "out-of-sample diagnostic but still descriptive, "
                           "non-gate and only 4 week blocks"),
        },
        "activationGate": activation_summary,
        "rescoreableBoxDiagnostic": {
            "status": "ad_hoc_representation_limited_non_gate",
            "componentIds": ["task3_forest_box", "task7_boosted_coherent"],
            "baselineComponentIdUsed": "task3_forest_box",
            "baselineOmissionNote": (
                "predeclared released_baseline has no complete rescoreable box "
                "draws; task3_forest_box used as comparator only for this diagnostic"),
            "negativeValidation": rejection_messages,
            "equalWeights": rescore_equal,
            "evaluationBrief": brief(rescore_compact),
            "coherentBoxDrawsValidated": int(
                component_validation["task3_forest_box"]["coherentBoxDrawsValidated"]
                + component_validation["task7_boosted_coherent"]["coherentBoxDrawsValidated"]),
        },
        "samplerChecks": sampler_checks,
        "fallbackPolicyCheck": fallback_policy_check,
        "metadata": metadata_validation,
        "metadataCli": metadata_cli_validation,
        "metadataArtifactDir": str(metadata_dir),
        "artifacts": {
            "evaluationSummary": str(output_dir / "evaluation_summary.json"),
            "frozenPipelineBlocker": str(blocker_path),
            "weightsFitSummary": str(weights_fit_summary_path),
            "sourceHashes": str(source_hashes_path),
            "arms": {
                "activationGateResult": str(activation_gate_path),
                "fullCohortLearnedBlock": str(eval_full_path),
                "pseudoLateLearnedBlock": str(eval_late_path),
                "rescoreableBoxEqualBlock": str(rescore_eval_path),
            },
            "metadata": str(metadata_dir),
            "metadataCliValidation": str(metadata_cli_path),
        },
        "activationStatus": "experimental_inactive_development_diagnostic_only",
        "activationAllowed": False,
        "defaultForecastChanged": False,
        "defaultModelUnchanged": True,
        "remainingBlockers": [
            "no genuine earlier-fold 1-4 component OOF distributions for lambda CV "
            "and final weight fit (frozen predeclaration unmodified)",
            "no untouched confirmation block (2026-12-16..2027-01-31) outcomes",
            "no untouched holdout block (2027-02-01..2027-03-31) outcomes",
            "no matched task 2/3/7 reserved_diagnostic component exports",
            "no production released simulator complete 16-field box draws for "
            "rescoreable_box baseline; task 1 shared baseline available score-only",
            "task 7 real-head cohort spans 7 ISO week blocks (<8 predeclared min)",
        ],
    }
    # Fix typo-safe field name also expose corrected alias.
    summary["adHocWeightFit"]["finalFit"]["learnedVsEqualTrainingCrpsDifference"] = (
        summary["adHocWeightFit"]["finalFit"].pop("learndVsEqualTrainingCrpsDifference"))
    summary_path = output_dir / "evaluation_summary.json"
    write_json(summary_path, summary)

    # README for the artifact directory.
    readme = f"""# Part II task 8 real component diagnostic (`{timestamp}`)

This directory contains **experimental, inactive, development-only** diagnostic
evidence produced by `implementation/scripts/eval_task8_real_components.py`.
It is not an activation decision and leaves the default forecast model, API,
migrations and production behavior unchanged.

- Matched cohort: {len(cohort_cases)} played cases / {len({row['outcomeId'] for row in t7_rows})} distinct outcomes /
  {len(week_blocks)} ISO week blocks ({', '.join(week_blocks)}), folds 5/6.
- Components: task2 direct (score-only), task3 forest box (rescoreable),
  task7 real-head box (rescoreable), task1 shared recent-empirical baseline
  (score-only comparator).
- Frozen pipeline status: **blocked** (missing earlier folds 1-4 component OOF
  distributions; development dates overlap fit folds); see
  `frozen_pipeline_blocker.json`.
- Ad-hoc non-gate fit: pseudo chronological folds inside development; learned
  weights {json.dumps(learned_weights, sort_keys=True)}.
- Development gate: `{activation_gate['activationStatus']}`;
  activationAllowed={activation_gate['activationAllowed']}; default unchanged.
- Rescoreable-box separation: score-only components are rejected by
  `rescoreable_box`; task 3 + task 7 coherent box lines provide a
  representation-limited diagnostic (released baseline box unavailable).
- Metadata artifact validated locally and through
  `python -m fantasy_projections ml ensemble-validate-metadata --artifact metadata`.

No raw predictive draw arrays are persisted here; source artifact hashes are in
`source_hashes.json` and compact summaries are in `evaluation_summary.json`.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    # SHA256SUMS for all produced files except the checksum file itself.
    files = sorted(p for p in output_dir.rglob("*") if p.is_file()
                   and p.name != "SHA256SUMS")
    lines = []
    for path in files:
        rel = path.relative_to(output_dir)
        lines.append(f"{sha256_file(path)}  {rel.as_posix()}")
    (output_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[task8-real] done in {time.time()-started:.1f}s "
          f"weights={learned_weights} status={activation_gate['activationStatus']}",
          flush=True)
    print(json.dumps({
        "fullCrps": compact_metrics(eval_full["ensemble"]["summary"]["metrics"])["crps"],
        "equalCrps": compact_metrics(eval_full["equalWeights"]["summary"]["metrics"])["crps"],
        "baselineCrps": compact_metrics(eval_full["baseline"]["summary"]["metrics"])["crps"],
        "fullBootstrapCrps": eval_full["bootstrapWeekBlockCrps"],
        "fullPrimaryPass": eval_full["primaryGatePass"],
        "fullSecondaryPass": eval_full["secondaryGatePass"],
        "activationStatus": activation_gate["activationStatus"],
        "activationAllowed": activation_gate["activationAllowed"],
        "metadataCliPassed": metadata_cli_validation["passed"],
        "learnedWeights": learned_weights,
        "lambdaMultiplier": fit["finalFit"]["selectedLambdaMultiplier"],
        "rescoreableEqualCrps": compact_metrics(
            rescore_eval["ensemble"]["summary"]["metrics"])["crps"],
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except mrr.ReplayPreflightError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False,
                         allow_nan=False), file=sys.stderr)
        sys.exit(1)
