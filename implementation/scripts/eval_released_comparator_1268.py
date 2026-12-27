#!/usr/bin/env python3
"""Released-model comparator diagnostic on the canonical 1,268 task7 cohort.

This script is a diagnostic/comparator export builder.  It is NOT release-gate
or activation evidence, selects no model winner, and does not change any
default forecast, database, plan or shared package source.

What it does
------------
1. Loads the canonical task7 development cases (1,268 cases, 7 ISO week blocks,
   14 origin/target dates) and validates canonical case IDs/seeds.
2. Reconstructs primary-scoring actuals from the read-only main database for
   metric reporting and validates the metric code against the stored task7
   candidate evaluation.
3. Instantiates ``ReleasedProductionComparatorProvider`` over the main DB
   opened read-only with ``include_schedule=False``, ``include_calibration=True``
   and the other documented defaults.
4. Predicts 320 draws per case using the case seed and canonical primary
   scoring weights, mirroring A03b provider output validation / status /
   rescoring semantics.
5. Writes a compact (npz) A03b-style comparator package plus JSON manifest,
   per-case metadata, summary metrics and checksums.  Exact reconstruction and
   rescoring are documented in the manifest.  Full A03b JSON is intentionally
   not materialized because the 1,268 x 320 x 16 arrays would be enormous.

Primary run (no team/opponent/homeAway synthesis):
    PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
      implementation/scripts/eval_released_comparator_1268.py

Optional sensitivity run (separately labelled, post-origin team-context
approximation from data/eval/20261227/v2-diagnostic-full):
    ... eval_released_comparator_1268.py \
      --team-source data/eval/20261227/v2-diagnostic-full/cases.jsonl.gz \
      --case-identity-policy task7_plus_team_source_post_origin_sensitivity \
      --output-dir data/eval/20261227/released-comparator/sensitivity-team-context
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import os
import sqlite3
import sys
import time
import traceback
from collections import Counter, OrderedDict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402
from fantasy_projections import replay_origin as ro  # noqa: E402

THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
PRIMARY_WEIGHTS = dict(mr.PRIMARY_WEIGHTS)
ALTERNATE_WEIGHTS = dict(mr.ALTERNATE_WEIGHTS)
MODEL_COUNTS = tuple(model_module.COUNTS)

STATUS_CODES = {
    "usable": 0,
    "fallback": 1,
    "unavailable": 2,
    "excluded": 3,
}
STATUS_NAMES = {value: key for key, value in STATUS_CODES.items()}

CLASS_CODES = {
    "verified_production_reference": 0,
    "historically_reconstructable_reference": 1,
    "non_authoritative_uncalibrated_diagnostic": 2,
    "fixture_stub_non_production": 3,
    "provider_error_unavailable": 4,
    "unknown": 255,
}
CLASS_NAMES = {value: key for key, value in CLASS_CODES.items()}

FORECAST_BASIS_CODES = {
    "assumes_playing": 0,
    "official_status_zero": 1,
    "unavailable": 2,
    "unknown": 255,
}
FORECAST_BASIS_NAMES = {value: key for key, value in FORECAST_BASIS_CODES.items()}

# Documented A03b provider defaults for this diagnostic.  model_version=None
# resolves to the current released VERSION ("quarter-role-closing-6").
PROVIDER_CONFIG = {
    "policy": "strict",
    "model_version": None,
    "scoring_mode": "origin_snapshot",
    "calibration_mode": "artifact_then_uncalibrated",
    "historical_reference": True,
    "fit_models": True,
    "artifacts_only": False,
    "include_role": True,
    "include_closing": True,
    "include_context": True,
    "include_team": True,
    "include_role_events": True,
    "include_injuries": True,
    "include_schedule": False,
    "include_calibration": True,
    "allow_legacy": True,
    "fit_mode": "retrospective_prefix_fit",
}

COMPACT_EXPORT_VERSION = "released-comparator-compact-npz-1"


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_json_atomic(path, payload, *, pretty=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = _json_safe(payload)
    if pretty:
        text = json.dumps(safe, indent=2, sort_keys=True, allow_nan=False) + "\n"
    else:
        text = json.dumps(safe, sort_keys=True, separators=(",", ":"),
                          allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return {"bytes": len(text.encode("utf-8")),
            "sha256": sha256_bytes(text.encode("utf-8"))}


def week_block(day_value):
    parsed = date.fromisoformat(str(day_value)[:10])
    iso = parsed.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _read_jsonl_gz(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_cases(path, limit=0):
    rows = _read_jsonl_gz(path)
    if limit:
        rows = rows[:int(limit)]
    required = ("caseId", "outcomeId", "origin", "targetDate", "gameId",
                "playerId", "seed", "scoringVersion", "caseWeight", "status")
    for index, row in enumerate(rows):
        missing = [field for field in required if row.get(field) is None]
        if missing:
            raise ValueError(f"case at line {index + 1} missing {missing}")
        canonical = "|".join(str(row[field]) for field in (
            "origin", "targetDate", "playerId", "gameId"))
        if str(row["caseId"]) != canonical:
            raise ValueError(
                f"case at line {index + 1} caseId {row['caseId']!r} does not "
                f"match canonical identity {canonical!r}")
    ids = [str(row["caseId"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate canonical caseId values in cases file")
    return rows


def validate_cohort(cases, source_path):
    ids = [str(case["caseId"]) for case in cases]
    weeks = Counter(week_block(case["targetDate"]) for case in cases)
    targets = sorted({str(case["targetDate"]) for case in cases})
    origins = sorted({str(case["origin"]) for case in cases})
    pairs = sorted({(str(case["origin"]), str(case["targetDate"]))
                    for case in cases})
    players = {str(case["playerId"]) for case in cases}
    outcomes = {str(case["outcomeId"]) for case in cases}
    seeds = [int(case["seed"]) for case in cases]
    return {
        "caseCount": len(cases),
        "distinctCaseIds": len(set(ids)),
        "distinctOutcomes": len(outcomes),
        "distinctPlayers": len(players),
        "weekBlockCount": len(weeks),
        "weekBlocks": dict(sorted(weeks.items())),
        "targetDateCount": len(targets),
        "targetDates": targets,
        "originCount": len(origins),
        "originTargetPairCount": len(pairs),
        "foldCounts": dict(sorted(Counter(
            int(case.get("fold")) for case in cases).items())),
        "uniqueSeedCount": len(set(seeds)),
        "caseSetSha256": ro.canonical_json_sha256(sorted(ids)),
        "caseOrderAsLoadedSha256": ro.canonical_json_sha256(ids),
        "casesFile": str(source_path),
        "casesFileSha256": sha256_file(source_path),
    }


def compute_actuals(db_path, cases):
    """Reconstruct final played primary scores from main-DB appearances."""
    resolved = Path(db_path).resolve()
    uri = "file:" + str(resolved) + "?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    con.execute("PRAGMA query_only = ON")
    actuals = {}
    failures = []
    try:
        for case in cases:
            case_id = str(case["caseId"])
            rows = con.execute(
                "SELECT game, player, date, body FROM appearances "
                "WHERE game=? AND player=?",
                (str(case["gameId"]), str(case["playerId"]))).fetchall()
            if len(rows) != 1:
                failures.append({
                    "caseId": case_id,
                    "reason": "APPEARANCE_ROW_COUNT",
                    "count": len(rows),
                })
                continue
            game, player, row_date, body = rows[0]
            if str(row_date)[:10] != str(case["targetDate"])[:10]:
                failures.append({
                    "caseId": case_id,
                    "reason": "APPEARANCE_DATE_MISMATCH",
                    "appearanceDate": str(row_date),
                })
                continue
            row = ro.unpack(body)
            if str(row.get("status")) != "played":
                failures.append({
                    "caseId": case_id,
                    "reason": "APPEARANCE_NOT_PLAYED",
                    "status": row.get("status"),
                })
                continue
            actuals[case_id] = float(model_module.score(row, PRIMARY_WEIGHTS))
    finally:
        con.close()
    return actuals, failures


def _metric_thread_environment():
    return {name: os.environ.get(name) for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "JOBLIB_NUM_THREADS")}


def metric_reference_validation(cases, actuals, predictions_path, summary_path):
    """Recompute the stored task7 candidate means from our actuals/metric code."""
    predictions_path = Path(predictions_path)
    summary_path = Path(summary_path)
    if not predictions_path.exists() or not summary_path.exists():
        return {"available": False, "reason": "reference files unavailable"}
    archive = np.load(predictions_path)
    score_draws = archive["scoreDraws"]
    row_seeds = archive["rowSeed"]
    expected_seeds = np.asarray(
        [int(case["seed"]) for case in cases], dtype=np.uint64)
    if score_draws.shape != (len(cases), 320):
        return {"available": False,
                "reason": f"unexpected reference shape {score_draws.shape}"}
    if not np.array_equal(row_seeds.astype(np.uint64), expected_seeds):
        return {"available": False,
                "reason": "reference rows do not align to task7 case seeds"}
    records = []
    for index, case in enumerate(cases):
        case_id = str(case["caseId"])
        if case_id not in actuals:
            continue
        records.append({
            "caseId": case_id,
            "outcomeId": case.get("outcomeId"),
            "actual": float(actuals[case_id]),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "metrics": mr.case_score_metrics(
                np.asarray(score_draws[index], dtype=float),
                float(actuals[case_id]), THRESHOLDS),
        })
    recomputed = mr.summarize_case_records(records)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pooled = (summary.get("arms", {})
                     .get("independent_heads__combined", {})
                     .get("replay", {})
                     .get("metrics", {})
                     .get("pooledScored", {}))
    stored_metrics = pooled.get("metrics") or {}
    stored_thresholds = pooled.get("strictBeatBrierByThreshold") or {}
    keys = ("crps", "coverage50", "coverage80", "strictBeatBrier")
    diffs = {}
    for key in keys:
        left = recomputed.get("metrics", {}).get(key)
        right = stored_metrics.get(key)
        diffs[key] = (abs(float(left) - float(right))
                      if left is not None and right is not None else None)
    threshold_diffs = {}
    for threshold in THRESHOLDS:
        left = (recomputed.get("strictBeatBrierByThreshold") or {}).get(
            str(threshold))
        right = stored_thresholds.get(str(threshold))
        threshold_diffs[str(threshold)] = (
            abs(float(left) - float(right))
            if left is not None and right is not None else None)
    matched = bool(
        all(value is not None and value <= 1e-12 for value in diffs.values())
        and all(value is not None and value <= 1e-12
                for value in threshold_diffs.values()))
    return {
        "available": True,
        "sourcePredictions": str(predictions_path),
        "sourcePredictionsSha256": sha256_file(predictions_path),
        "sourceEvaluationSummary": str(summary_path),
        "sourceEvaluationSummarySha256": sha256_file(summary_path),
        "candidate": "independent_heads__combined",
        "caseCount": len(records),
        "recomputed": {
            "metrics": {key: recomputed.get("metrics", {}).get(key)
                        for key in keys},
            "strictBeatBrierByThreshold": recomputed.get(
                "strictBeatBrierByThreshold"),
        },
        "stored": {
            "metrics": {key: stored_metrics.get(key) for key in keys},
            "strictBeatBrierByThreshold": stored_thresholds,
        },
        "maxAbsDiff": {**diffs, **{
            f"thresholdBrier:{key}": value
            for key, value in threshold_diffs.items()}},
        "matchedWithin1e-12": matched,
        "note": ("Recomputed stored task7 candidate metrics from DB actuals "
                 "and the shared metric function; confirms actual extraction "
                 "and threshold-Brier convention. Reference context only."),
    }


def collect_provider_metadata(db_path, cases, weights, alternate_weights,
                              draw_count, provider_config):
    resolved = Path(db_path).resolve()
    uri = "file:" + str(resolved) + "?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    con.execute("PRAGMA query_only = ON")
    try:
        index = ro.EvidenceIndex(con)
        provider = ro.ReleasedProductionComparatorProvider(
            index, **provider_config)
        try:
            interface = ro.validate_provider_interface(provider)
            descriptor = ro._to_builtin(provider.describe())
            source_manifest = ro._to_builtin(provider.source_fit_manifest())
            context = ro._prepare_export_context(
                cases, provider, scoring_weights=dict(weights),
                draw_count=int(draw_count),
                alternate_scoring_weights=dict(alternate_weights),
                seed_manifest=None, thresholds=list(THRESHOLDS))
            historical = {}
            for origin, target in sorted({
                    (str(case["origin"]), str(case["targetDate"]))
                    for case in cases}):
                selection = ro.select_historical_calibration_reference(
                    index.artifact_records, origin=origin,
                    target_date=target, policy=provider.policy,
                    scoring_version_value=context["requestedScoringVersion"],
                    known_bound=None, model_version=provider.model_version,
                    allow_legacy=provider.allow_legacy)
                historical[f"{origin}|{target}"] = {
                    "available": bool(selection.get("available")),
                    "reason": selection.get("reason"),
                    "key": selection.get("key"),
                    "candidates": [
                        {
                            "key": item.get("key"),
                            "modelVersion": item.get("modelVersion"),
                            "version": item.get("version"),
                            "fitCutoff": item.get("fitCutoff"),
                            "availableAt": item.get("availableAt"),
                            "legacy": item.get("legacy"),
                            "eligible": item.get("eligible"),
                            "reason": item.get("reason"),
                            "labels": item.get("labels"),
                        }
                        for item in (selection.get("candidates") or [])
                    ],
                }
            calibration_artifacts = [
                item for item in (source_manifest.get("artifactManifest") or [])
                if str(item.get("kind")) == "calibration"]
            source_fit_manifest_file = write_json_atomic(
                Path(_pending_output_dir) / "provider_source_fit_manifest.json",
                source_manifest)
            descriptor_file = write_json_atomic(
                Path(_pending_output_dir) / "provider_describe.json", descriptor)
            return {
                "interface": interface,
                "descriptor": descriptor,
                "sourceManifest": source_manifest,
                "sourceFitManifestCanonicalSha256": ro.canonical_json_sha256(
                    source_manifest),
                "sourceFitManifestSha256": context["sourceFitManifestSha256"],
                "context": context,
                "providerConfig": dict(provider_config),
                "resolvedModelVersion": provider.model_version,
                "historicalCalibrationSelection": historical,
                "calibrationArtifacts": calibration_artifacts,
                "files": {
                    "providerDescribe": descriptor_file,
                    "providerSourceFitManifest": source_fit_manifest_file,
                },
            }
        finally:
            provider.close()
    finally:
        con.close()


# Placeholder set by main() before collect_provider_metadata writes provider
# metadata files; avoids threading an argument through the helper signature.
_pending_output_dir = ""


def _compact_configuration(configuration):
    configuration = configuration or {}
    available = configuration.get("available") or {}
    applied = configuration.get("applied") or {}
    keep_available = (
        "scoring", "scoringSource", "calibrationArtifact",
        "historicalCalibrationArtifact", "roleHmm", "rolePriors",
        "closingModel", "teamHistory", "injuryEvidenceCount",
        "appearanceRows")
    unavailable = []
    for item in configuration.get("unavailable") or []:
        if isinstance(item, dict):
            entry = {"evidence": item.get("evidence"),
                     "reason": item.get("reason")}
            if item.get("availability") is not None:
                entry["availability"] = item.get("availability")
            unavailable.append(entry)
    return {
        "classification": configuration.get("classification"),
        "authoritative": configuration.get("authoritative"),
        "productionEquivalent": configuration.get("productionEquivalent"),
        "verifiedProduction": configuration.get("verifiedProduction"),
        "historicalReference": configuration.get("historicalReference"),
        "diagnosticOnly": configuration.get("diagnosticOnly"),
        "reasons": list(configuration.get("reasons") or []),
        "approximationLabels": list(
            configuration.get("approximationLabels") or []),
        "calibration": _json_safe(configuration.get("calibration") or {}),
        "applied": _json_safe(applied),
        "available": {key: available.get(key) for key in keep_available},
        "modelProvenance": ro._summarize_model_provenance(
            configuration.get("modelProvenance") or {}),
        "unavailable": unavailable,
        "modelVersion": configuration.get("modelVersion"),
        "scoringVersion": configuration.get("scoringVersion"),
    }


def _compact_line_evidence(line_evidence):
    line_evidence = line_evidence or {}
    discipline = line_evidence.get("discipline") or {}
    line_validation = line_evidence.get("lineValidation") or {}
    missing_per_draw = line_evidence.get("missingCountsPerDraw") or []
    missing_fields = sorted({
        field for item in missing_per_draw if isinstance(item, list)
        for field in item})
    errors = list(line_validation.get("errors") or [])
    return {
        "lineDrawCount": line_evidence.get("lineDrawCount"),
        "columns": line_evidence.get("columns"),
        "minutesAligned": line_evidence.get("minutesAligned"),
        "lineEvidenceComplete": line_evidence.get("lineEvidenceComplete"),
        "exportSchemaVersion": line_evidence.get("exportSchemaVersion"),
        "standaloneStatsArm": line_evidence.get("standaloneStatsArm"),
        "standaloneStatsArmDiffersFromScoreArm": line_evidence.get(
            "standaloneStatsArmDiffersFromScoreArm"),
        "discipline": {
            key: discipline.get(key)
            for key in ("requiredByScoring", "verifiedCount", "unverifiedCount",
                        "missingCount", "allVerified", "anyMissing", "status")
        },
        "missingCountFields": missing_fields,
        "missingCountDrawCount": sum(
            1 for item in missing_per_draw if item),
        "lineValidation": {
            key: line_validation.get(key)
            for key in ("available", "valid", "status", "validator",
                        "validatorContractVersion", "validDrawCount",
                        "invalidDrawCount", "wholeLineRescoreExact",
                        "wholeLineRescoreMaxAbsDiff")
        } | {"errors": errors[:5]},
    }


def _compact_provenance(provenance):
    provenance = provenance or {}
    scoring = provenance.get("scoringProvenance") or {}
    unavailable = []
    for item in provenance.get("unavailable") or []:
        if isinstance(item, dict):
            unavailable.append({
                "evidence": item.get("evidence"),
                "reason": item.get("reason"),
            })
    return {
        "approximations": list(provenance.get("approximations") or []),
        "unavailable": unavailable,
        "requestedScoringVersion": provenance.get("requestedScoringVersion"),
        "requestedScoringVersionMatched": provenance.get(
            "requestedScoringVersionMatched"),
        "scoringProvenance": {
            key: scoring.get(key)
            for key in ("source", "sourceClass", "strictPointInTime",
                        "approximation", "scoringVersion",
                        "scoringWeightsSha256", "requestedLeague",
                        "requestedSeason", "scoringProvenanceStatus")
        },
        "note": provenance.get("note"),
    }


def _scenario_ids_for_output(output, case):
    return [str(item) for item in (output.get("scenarioIds") or [])]


def _process_case(provider, case, draw_count, weights, alternate_weights,
                  case_identity_policy, team_source):
    case_id = str(case["caseId"])
    started = time.time()
    seed = int(case["seed"])
    try:
        output = provider.predict(
            case, draw_count=int(draw_count), seed=seed,
            scoring_weights=dict(weights))
        validation = ro.validate_provider_output(
            output, case, provider=provider,
            expected_draw_count=int(draw_count), expected_seed=seed,
            scoring_weights=dict(weights))
        coverage = (dict(output["coverage"])
                    if isinstance(output["coverage"], dict)
                    else {"status": str(output["coverage"])})
        status = str(coverage.get("status", "usable")).casefold()
        override = bool(
            output.get("externalZeroOverride")
            or output.get("overrideApplied")
            or output.get("forecastBasis") == "official_status_zero")
        has_lines = output.get("boxScoreDraws") is not None
        line_evidence = output.get("lineEvidence") or {}
        discipline = (line_evidence.get("discipline")
                      if isinstance(line_evidence, dict) else None) or {}
        flags = dict(output.get("flags") or {})
        used_weights = (output.get("scoringWeights")
                        if output.get("scoringWeights") is not None
                        else dict(weights))
        discipline_required = bool(
            flags.get("disciplineRequiredByScoring")
            or used_weights.get("tf") or used_weights.get("ff"))
        missing_count_evidence = bool(
            isinstance(line_evidence, dict)
            and any(bool(item) for item in
                    (line_evidence.get("missingCountsPerDraw") or [])))
        if (has_lines and not override and isinstance(discipline, dict)
                and discipline.get("allVerified") is False
                and discipline_required and status == "usable"):
            status = "fallback"
            coverage["status"] = "fallback"
            coverage["reason"] = "DISCIPLINE_PARTIALLY_VERIFIED"
            coverage["disciplinePartiallyVerified"] = True
        if (has_lines and not override
                and (missing_count_evidence
                     or (isinstance(line_evidence, dict)
                         and line_evidence.get("lineEvidenceComplete") is False))):
            status = "unavailable"
            coverage["status"] = "unavailable"
            coverage["reason"] = "MISSING_REQUIRED_COUNT_EVIDENCE"
            coverage["rescoringAvailable"] = False
        rescoring_available = bool(
            has_lines and not override and status in {"usable", "fallback"})
        primary = None
        alternate = None
        primary_stored = None
        primary_max_diff = None
        alternate_max_diff = None
        primary_exact = False
        alternate_exact = None
        if override:
            primary = [0.0] * int(draw_count)
            alternate = [0.0] * int(draw_count)
        elif status in {"usable", "fallback"}:
            if has_lines:
                primary = ro.rescore_provider_output(output, dict(weights))
                alternate = ro.rescore_provider_output(
                    output, dict(alternate_weights))
                primary_stored = [float(x) for x in output.get("scoreDraws") or []]
                if len(primary_stored) == len(primary):
                    primary_max_diff = max(
                        (abs(a - b) for a, b in zip(primary, primary_stored)),
                        default=0.0)
                    primary_exact = primary_max_diff <= 1e-9
            else:
                if str(output.get("scoringVersion")) != ro.scoring_version(
                        dict(weights)):
                    raise ValueError(
                        "score-only provider output cannot be rescored under "
                        "different scoring weights")
                primary = [float(x) for x in output.get("scoreDraws") or []]
        score_row = np.full(int(draw_count), np.nan, dtype=np.float64)
        alt_row = np.full(int(draw_count), np.nan, dtype=np.float64)
        minute_row = np.full(int(draw_count), np.nan, dtype=np.float64)
        count_row = np.zeros((int(draw_count), len(MODEL_COUNTS)),
                             dtype=np.int16)
        line_draw_count = 0
        if primary is not None:
            score_row = np.asarray(primary, dtype=np.float64)
        if alternate is not None:
            alt_row = np.asarray(alternate, dtype=np.float64)
        if has_lines and rescoring_available:
            box = output["boxScoreDraws"]
            minute_row = np.asarray(
                output.get("minutesDraws"), dtype=np.float64)
            for column, field in enumerate(MODEL_COUNTS):
                count_row[:, column] = np.asarray(
                    box[field], dtype=np.int16)
            line_draw_count = int(output.get("lineDrawCount")
                                  or len(minute_row))
        scenario_ids = _scenario_ids_for_output(output, case)
        scenario_hash = ro.canonical_json_sha256(scenario_ids)
        primary_stored_hash = (
            hashlib.sha256(np.asarray(primary_stored, dtype="<f8").tobytes()
                           ).hexdigest()
            if primary_stored is not None else None)
        primary_rescored_hash = (
            hashlib.sha256(np.asarray(primary, dtype="<f8").tobytes()
                           ).hexdigest()
            if primary is not None else None)
        classification = str(
            (output.get("configuration") or {}).get("classification")
            or "unknown")
        metadata = {
            "caseId": case_id,
            "outcomeId": case.get("outcomeId"),
            "playerId": str(case.get("playerId")),
            "gameId": str(case.get("gameId")),
            "origin": str(case.get("origin")),
            "targetDate": str(case.get("targetDate"))[:10],
            "league": case.get("league"),
            "weekBlock": week_block(case.get("targetDate")),
            "task7RowIndex": case.get("rowIndex"),
            "task7Fold": case.get("fold"),
            "task7Split": case.get("split"),
            "task7Status": case.get("status"),
            "task7ScoringVersion": case.get("scoringVersion"),
            "task7FeatureVersion": case.get("featureVersion"),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "seed": seed,
            "actual": (None if case.get("_actual") is None
                       else float(case["_actual"])),
            "actualError": case.get("_actualError"),
            "season": case.get("season"),
            "caseEnrichment": _json_safe(case.get("_caseEnrichment") or {}),
            "caseIdentityPolicy": case_identity_policy,
            "teamSource": team_source,
            "providerId": output.get("providerId"),
            "providerVersion": output.get("providerVersion"),
            "providerKind": output.get("providerKind"),
            "modelVersion": output.get("modelVersion"),
            "scoringVersion": output.get("scoringVersion"),
            "trainingCutoff": output.get("trainingCutoff"),
            "sourceVersions": _json_safe(output.get("sourceVersions")),
            "forecastBasis": output.get("forecastBasis"),
            "drawCount": int(output.get("drawCount", draw_count)),
            "lineDrawCount": line_draw_count,
            "coverageStatus": status,
            "coverage": _json_safe(coverage),
            "classification": classification,
            "configuration": _compact_configuration(
                output.get("configuration")),
            "flags": _json_safe(flags),
            "lineEvidence": _compact_line_evidence(line_evidence),
            "externalZeroOverride": override,
            "overrideApplied": bool(
                output.get("overrideApplied") or override),
            "rescoringAvailable": rescoring_available,
            "rescoreVerification": _json_safe(
                output.get("rescoreVerification")),
            "providerRescore": {
                "primaryExact": primary_exact,
                "primaryMaxAbsDiff": primary_max_diff,
                "alternateExact": alternate_exact,
                "alternateMaxAbsDiff": alternate_max_diff,
                "alternateNote": (
                    "alternateExact is null here by design: provider output "
                    "stores only primary scoreDraws. Alternate rescoring of "
                    "the same complete lines is verified and reported in the "
                    "final manifest validation."),
            },
            "providerStoredScoreDrawsSha256": primary_stored_hash,
            "primaryRescoredScoreDrawsSha256": primary_rescored_hash,
            "scenarioIdsCount": len(scenario_ids),
            "scenarioIdsSha256": scenario_hash,
            "providerOutputValidation": {
                key: validation.get(key)
                for key in ("valid", "drawCount", "lineDrawCount",
                            "hasCompleteLines", "rescoringAvailable",
                            "coverageStatus", "forecastBasis",
                            "configurationClassification",
                            "productionComparatorEligible",
                            "externalZeroOverride")
            },
            "provenance": _compact_provenance(output.get("provenance")),
            "providerError": None,
        }
        return {
            "scoreDraws": score_row,
            "alternateScoreDraws": alt_row,
            "minutesDraws": minute_row,
            "counts": count_row,
            "lineDrawCount": line_draw_count,
            "status": status,
            "classification": classification,
            "forecastBasis": str(output.get("forecastBasis") or "unknown"),
            "externalZeroOverride": bool(override),
            "rescoringAvailable": rescoring_available,
            "primaryExact": bool(primary_exact),
            "primaryMaxAbsDiff": primary_max_diff,
            "alternateExact": alternate_exact,
            "alternateMaxAbsDiff": alternate_max_diff,
            "metadata": metadata,
        }
    except Exception as error:  # noqa: BLE001 - explicit per-case failure record
        error_text = f"{type(error).__name__}: {error}"
        metadata = {
            "caseId": case_id,
            "outcomeId": case.get("outcomeId"),
            "playerId": str(case.get("playerId")),
            "gameId": str(case.get("gameId")),
            "origin": str(case.get("origin")),
            "targetDate": str(case.get("targetDate"))[:10],
            "league": case.get("league"),
            "weekBlock": week_block(case.get("targetDate")),
            "task7RowIndex": case.get("rowIndex"),
            "task7Fold": case.get("fold"),
            "task7Split": case.get("split"),
            "task7Status": case.get("status"),
            "task7ScoringVersion": case.get("scoringVersion"),
            "task7FeatureVersion": case.get("featureVersion"),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "seed": seed,
            "actual": (None if case.get("_actual") is None
                       else float(case["_actual"])),
            "actualError": case.get("_actualError"),
            "season": case.get("season"),
            "caseEnrichment": _json_safe(case.get("_caseEnrichment") or {}),
            "caseIdentityPolicy": case_identity_policy,
            "teamSource": team_source,
            "forecastBasis": "unavailable",
            "drawCount": int(draw_count),
            "lineDrawCount": 0,
            "coverageStatus": "unavailable",
            "coverage": {"status": "unavailable", "reason": error_text,
                         "rescoringAvailable": False},
            "classification": "provider_error_unavailable",
            "externalZeroOverride": False,
            "overrideApplied": False,
            "rescoringAvailable": False,
            "providerError": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc()[-4000:],
            },
        }
        return {
            "scoreDraws": np.full(int(draw_count), np.nan, dtype=np.float64),
            "alternateScoreDraws": np.full(
                int(draw_count), np.nan, dtype=np.float64),
            "minutesDraws": np.full(int(draw_count), np.nan,
                                    dtype=np.float64),
            "counts": np.zeros((int(draw_count), len(MODEL_COUNTS)),
                               dtype=np.int16),
            "lineDrawCount": 0,
            "status": "unavailable",
            "classification": "provider_error_unavailable",
            "forecastBasis": "unavailable",
            "externalZeroOverride": False,
            "rescoringAvailable": False,
            "primaryExact": False,
            "primaryMaxAbsDiff": None,
            "alternateExact": None,
            "alternateMaxAbsDiff": None,
            "metadata": metadata,
        }


def process_group(spec):
    """Worker: predict one (origin,targetDate) group and stage compact arrays."""
    group_key = spec["groupKey"]
    cases = spec["cases"]
    db_path = spec["dbPath"]
    draw_count = int(spec["drawCount"])
    weights = dict(spec["weights"])
    alternate_weights = dict(spec["alternateWeights"])
    provider_config = dict(spec["providerConfig"])
    staging_dir = Path(spec["stagingDir"])
    identity_policy = spec.get("caseIdentityPolicy")
    team_source = spec.get("teamSource")
    staging_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    resolved = Path(db_path).resolve()
    uri = "file:" + str(resolved) + "?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    con.execute("PRAGMA query_only = ON")
    provider = None
    metadata_rows = []
    arrays = {key: [] for key in (
        "scoreDraws", "alternateScoreDraws", "minutesDraws")}
    counts_rows = []
    line_counts = []
    statuses = []
    classifications = []
    bases = []
    overrides = []
    rescoring_flags = []
    primary_exact_flags = []
    primary_diffs = []
    alternate_exact_flags = []
    alternate_diffs = []
    case_failures = []
    try:
        index = ro.EvidenceIndex(con)
        provider = ro.ReleasedProductionComparatorProvider(
            index, **provider_config)
        for case in cases:
            result = _process_case(
                provider, case, draw_count, weights, alternate_weights,
                identity_policy, team_source)
            metadata_rows.append(result["metadata"])
            arrays["scoreDraws"].append(result["scoreDraws"])
            arrays["alternateScoreDraws"].append(result["alternateScoreDraws"])
            arrays["minutesDraws"].append(result["minutesDraws"])
            counts_rows.append(result["counts"])
            line_counts.append(int(result["lineDrawCount"]))
            statuses.append(STATUS_CODES.get(result["status"], 255))
            classifications.append(CLASS_CODES.get(
                result["classification"], 255))
            bases.append(FORECAST_BASIS_CODES.get(
                result["forecastBasis"], 255))
            overrides.append(1 if result["externalZeroOverride"] else 0)
            rescoring_flags.append(
                1 if result["rescoringAvailable"] else 0)
            primary_exact_flags.append(
                1 if result["primaryExact"] else 0)
            primary_diffs.append(
                np.nan if result["primaryMaxAbsDiff"] is None
                else float(result["primaryMaxAbsDiff"]))
            alternate_exact_flags.append(
                1 if result["alternateExact"] else 0)
            alternate_diffs.append(
                np.nan if result["alternateMaxAbsDiff"] is None
                else float(result["alternateMaxAbsDiff"]))
            if result["metadata"].get("providerError"):
                case_failures.append({
                    "caseId": result["metadata"]["caseId"],
                    "error": result["metadata"]["providerError"],
                })
        summary = {
            "groupKey": group_key,
            "caseCount": len(cases),
            "elapsedSeconds": round(time.time() - started, 3),
            "statusCounts": dict(Counter(
                STATUS_NAMES.get(code, "unknown") for code in statuses)),
            "classificationCounts": dict(Counter(
                row["classification"] for row in metadata_rows)),
            "forecastBasisCounts": dict(Counter(
                row["forecastBasis"] for row in metadata_rows)),
            "caseFailures": case_failures,
            "sourceFitManifestSha256": ro.canonical_json_sha256(
                provider.source_fit_manifest()),
            "providerDescriptorSha256": ro.canonical_json_sha256(
                provider.describe()),
        }
    except Exception as error:  # noqa: BLE001
        summary = {
            "groupKey": group_key,
            "caseCount": len(cases),
            "elapsedSeconds": round(time.time() - started, 3),
            "fatalError": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc()[-4000:],
            },
        }
        if provider is not None:
            provider.close()
        con.close()
        return summary
    finally:
        if provider is not None:
            provider.close()
        con.close()
    if not metadata_rows:
        return summary
    digest = hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:16]
    npz_path = staging_dir / f"group_{digest}.npz"
    tmp_npz = staging_dir / f"group_{digest}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        scoreDraws=np.stack(arrays["scoreDraws"], axis=0),
        alternateScoreDraws=np.stack(arrays["alternateScoreDraws"], axis=0),
        minutesDraws=np.stack(arrays["minutesDraws"], axis=0),
        counts=np.stack(counts_rows, axis=0),
        lineDrawCount=np.asarray(line_counts, dtype=np.int32),
        rowStatusCode=np.asarray(statuses, dtype=np.uint8),
        rowClassificationCode=np.asarray(classifications, dtype=np.uint8),
        rowForecastBasisCode=np.asarray(bases, dtype=np.uint8),
        rowExternalZeroOverride=np.asarray(overrides, dtype=np.uint8),
        rowRescoringAvailable=np.asarray(rescoring_flags, dtype=np.uint8),
        rowRescoreExact=np.asarray(primary_exact_flags, dtype=np.uint8),
        rowRescoreMaxAbsDiff=np.asarray(primary_diffs, dtype=np.float64),
        rowAlternateRescoreExact=np.asarray(
            alternate_exact_flags, dtype=np.uint8),
        rowAlternateRescoreMaxAbsDiff=np.asarray(
            alternate_diffs, dtype=np.float64),
    )
    os.replace(tmp_npz, npz_path)
    meta_path = staging_dir / f"group_{digest}.json"
    write_json_atomic(meta_path, metadata_rows)
    summary.update({
        "npzFile": str(npz_path),
        "metadataFile": str(meta_path),
        "caseRatePerSecond": round(
            len(cases) / max(time.time() - started, 1e-9), 4),
    })
    return summary


def _expected_scenario_ids(case_id, draw_count, *, external_zero):
    if external_zero:
        return [f"{case_id}::official-zero::{index:04d}"
                for index in range(int(draw_count))]
    return [f"{case_id}::draw::{index:04d}"
            for index in range(int(draw_count))]


def _validate_export(arrays, case_order, cases_by_id, metadata_by_id,
                     weights, alternate_weights, draw_count):
    """Validate identities, physical coherence, rescoring and alternate scores."""
    sl = importlib.import_module("fantasy_projections.scoring_line")
    failures = []
    physical_ok_cases = 0
    primary_exact_cases = 0
    alternate_exact_cases = 0
    max_primary_diff = 0.0
    max_alternate_diff = 0.0
    override_cases = 0
    unavailable_cases = 0
    for row, case_id in enumerate(case_order):
        case = cases_by_id[case_id]
        metadata = metadata_by_id[case_id]
        line_count = int(arrays["lineDrawCount"][row])
        status_code = int(arrays["rowStatusCode"][row])
        status = STATUS_NAMES.get(status_code, "unknown")
        external_zero = bool(arrays["rowExternalZeroOverride"][row])
        if external_zero:
            override_cases += 1
            if line_count != 0:
                failures.append({
                    "caseId": case_id, "reason": "OVERRIDE_WITH_LINES",
                    "lineDrawCount": line_count})
            if not np.all(arrays["scoreDraws"][row] == 0.0):
                failures.append({
                    "caseId": case_id, "reason": "OVERRIDE_NONZERO_SCORES"})
            expected_scenarios = _expected_scenario_ids(
                case_id, draw_count, external_zero=True)
            if ro.canonical_json_sha256(expected_scenarios) != \
                    metadata.get("scenarioIdsSha256"):
                failures.append({
                    "caseId": case_id,
                    "reason": "OVERRIDE_SCENARIO_ID_HASH_MISMATCH"})
            if metadata.get("actual") is None:
                failures.append({
                    "caseId": case_id, "reason": "OVERRIDE_MISSING_ACTUAL"})
            continue
        if status == "unavailable":
            unavailable_cases += 1
            if line_count != 0:
                failures.append({
                    "caseId": case_id, "reason": "UNAVAILABLE_WITH_LINES"})
            if not np.all(np.isnan(arrays["scoreDraws"][row])):
                failures.append({
                    "caseId": case_id, "reason": "UNAVAILABLE_NONNAN_SCORES"})
            if metadata.get("scenarioIdsCount") != 0:
                failures.append({
                    "caseId": case_id, "reason": "UNAVAILABLE_SCENARIOS"})
            continue
        if status not in {"usable", "fallback"}:
            failures.append({
                "caseId": case_id, "reason": "UNEXPECTED_STATUS",
                "status": status})
            continue
        if line_count == 0:
            # Score-only rows are permitted by the contract but this export
            # requires complete lines for rescoring; record explicitly.
            failures.append({
                "caseId": case_id, "reason": "USABLE_WITHOUT_COMPLETE_LINES"})
            continue
        if line_count != int(draw_count):
            failures.append({
                "caseId": case_id, "reason": "LINE_COUNT_MISMATCH",
                "lineDrawCount": line_count})
            continue
        try:
            fields = {
                field: np.asarray(
                    arrays["counts"][row, :line_count, column], dtype=np.int64)
                for column, field in enumerate(MODEL_COUNTS)
            }
            minutes = np.asarray(
                arrays["minutesDraws"][row, :line_count], dtype=np.float64)
            resolved = sl.resolve_box_arrays(
                fields, context=f"case {case_id}", require_complete=True)
            primary = sl.score_box_arrays(
                resolved["fields"], weights, minutes=minutes,
                context=f"case {case_id} primary")
            alternate = sl.score_box_arrays(
                resolved["fields"], alternate_weights, minutes=minutes,
                context=f"case {case_id} alternate")
        except Exception as error:  # noqa: BLE001
            failures.append({
                "caseId": case_id,
                "reason": "CANONICAL_LINE_VALIDATION_FAILED",
                "error": f"{type(error).__name__}: {error}"})
            continue
        stored = np.asarray(
            arrays["scoreDraws"][row, :line_count], dtype=np.float64)
        stored_alternate = np.asarray(
            arrays["alternateScoreDraws"][row, :line_count],
            dtype=np.float64)
        primary_diff = float(np.max(np.abs(primary - stored))) if line_count else 0.0
        alternate_diff = (float(np.max(np.abs(alternate - stored_alternate)))
                          if line_count else 0.0)
        max_primary_diff = max(max_primary_diff, primary_diff)
        max_alternate_diff = max(max_alternate_diff, alternate_diff)
        if primary_diff <= 1e-9:
            primary_exact_cases += 1
        else:
            failures.append({
                "caseId": case_id, "reason": "PRIMARY_RESCORE_MISMATCH",
                "maxAbsDiff": primary_diff})
        if alternate_diff <= 1e-9:
            alternate_exact_cases += 1
        else:
            failures.append({
                "caseId": case_id, "reason": "ALTERNATE_RESCORE_MISMATCH",
                "maxAbsDiff": alternate_diff})
        physical_ok_cases += 1
        expected_scenarios = _expected_scenario_ids(
            case_id, draw_count, external_zero=False)
        if ro.canonical_json_sha256(expected_scenarios) != \
                metadata.get("scenarioIdsSha256"):
            failures.append({
                "caseId": case_id,
                "reason": "SCENARIO_ID_HASH_MISMATCH"})
        if not metadata.get("rescoringAvailable"):
            failures.append({
                "caseId": case_id, "reason": "RESCORING_FLAG_FALSE"})
        if int(arrays["rowRescoreExact"][row]) != 1:
            failures.append({
                "caseId": case_id, "reason": "PROVIDER_RESCORE_FLAG_FALSE"})
    return {
        "caseCount": len(case_order),
        "drawCount": int(draw_count),
        "completeLineCases": physical_ok_cases,
        "physicalIdentityValidatedCases": physical_ok_cases,
        "primaryRescoreExactCases": primary_exact_cases,
        "primaryRescoreMaxAbsDiff": max_primary_diff,
        "alternateRescoreExactCases": alternate_exact_cases,
        "alternateRescoreMaxAbsDiff": max_alternate_diff,
        "externalZeroOverrideCases": override_cases,
        "unavailableCases": unavailable_cases,
        "failures": failures,
        "valid": not failures,
        "note": (
            "Each complete line's 16 counts and aligned minutes are validated "
            "with A16a scoring_line.resolve_box_arrays/score_box_arrays; "
            "primary and alternate scoring use the same underlying lines."),
    }


def _coverage_from_metadata(metadata_rows, classification_counts):
    statuses = Counter()
    bases = Counter()
    configurations = Counter()
    reasons = Counter()
    rescoring_available = 0
    external_zero = 0
    for row in metadata_rows:
        coverage = row.get("coverage") or {}
        status = str(coverage.get("status") or row.get("coverageStatus")
                     or "unknown")
        statuses[status] += 1
        bases[str(row.get("forecastBasis") or "unknown")] += 1
        classifications = str(row.get("classification") or "unknown")
        configurations[classifications] += 1
        if isinstance(coverage, dict) and coverage.get("reason"):
            reasons[str(coverage["reason"])] += 1
        if row.get("rescoringAvailable"):
            rescoring_available += 1
        if row.get("externalZeroOverride"):
            external_zero += 1
    usable = statuses.get("usable", 0)
    fallback = statuses.get("fallback", 0)
    return {
        "byStatus": dict(statuses),
        "byForecastBasis": dict(bases),
        "byConfigurationClass": dict(configurations),
        "reasons": dict(reasons),
        "rescoringAvailableCases": rescoring_available,
        "externalZeroOverrideCases": external_zero,
        "unavailableCases": statuses.get("unavailable", 0),
        "excludedCases": statuses.get("excluded", 0),
        "fallbackCases": fallback,
        "usableCases": usable,
        "verifiedProductionReferenceCases": configurations.get(
            "verified_production_reference", 0),
        "historicallyReconstructableReferenceCases": configurations.get(
            "historically_reconstructable_reference", 0),
        "nonAuthoritativeUncalibratedDiagnosticCases": configurations.get(
            "non_authoritative_uncalibrated_diagnostic", 0),
        "fixtureStubCases": configurations.get(
            "fixture_stub_non_production", 0),
        "productionEquivalentCases": (
            configurations.get("verified_production_reference", 0)
            + configurations.get("historically_reconstructable_reference", 0)),
        "productionEquivalentUsableCases": sum(
            1 for row in metadata_rows
            if row.get("coverageStatus") in {"usable", "fallback"}
            and (row.get("configuration") or {}).get("productionEquivalent")),
        "productionComparatorAvailable": False,
    }


def _summary_metrics(case_order, metadata_by_id, cases_by_id, arrays):
    records = []
    by_status = {}
    by_class = {}
    for row, case_id in enumerate(case_order):
        metadata = metadata_by_id[case_id]
        scores = np.asarray(arrays["scoreDraws"][row], dtype=np.float64)
        actual = metadata.get("actual")
        if actual is None or not np.all(np.isfinite(scores)):
            continue
        metrics = mr.case_score_metrics(scores, float(actual), THRESHOLDS)
        record = {
            "caseId": case_id,
            "outcomeId": metadata.get("outcomeId"),
            "actual": float(actual),
            "caseWeight": float(metadata.get("caseWeight", 1.0)),
            "metrics": metrics,
        }
        records.append(record)
        status = metadata.get("coverageStatus") or "unknown"
        by_status.setdefault(status, []).append(record)
        classification = metadata.get("classification") or "unknown"
        by_class.setdefault(classification, []).append(record)
        compact = {
            key: metrics.get(key)
            for key in ("crps", "medianMae", "coverage50", "coverage80",
                        "width50", "width80", "strictBeatBrier",
                        "pinballLower10", "pinballUpper90",
                        "pinballMedian", "median")
        }
        compact["thresholdBrier"] = {
            str(threshold): (
                float((metrics["strictBeatProbabilities"][threshold]
                       - (1.0 if float(actual) > threshold else 0.0)) ** 2))
            for threshold in THRESHOLDS
        }
        metadata["metrics"] = compact

    def summarize(selection):
        return mr.summarize_case_records(selection) if selection else None

    summary = summarize(records) or {
        "cases": 0, "weightSum": 0.0, "metrics": None,
        "strictBeatBrierByThreshold": {}}
    return {
        "cohortCaseCount": len(case_order),
        "metricCaseCount": len(records),
        "metricWeightSum": summary.get("weightSum"),
        "thresholds": list(THRESHOLDS),
        "pooled": {
            "cases": summary.get("cases"),
            "weightSum": summary.get("weightSum"),
            "distinctOutcomes": summary.get("distinctOutcomes"),
            "metrics": summary.get("metrics"),
            "strictBeatBrierByThreshold": summary.get(
                "strictBeatBrierByThreshold"),
        },
        "byStatus": {key: summarize(value) for key, value in
                     sorted(by_status.items())},
        "byConfigurationClass": {key: summarize(value) for key, value in
                                 sorted(by_class.items())},
        "note": (
            "Diagnostic only.  Metrics computed on cases with finite primary "
            "score draws and a reconstructed DB actual; unavailable cases are "
            "excluded and counted in coverage."),
    }


def _reference_context(summary_path, primary_weights):
    path = Path(summary_path)
    if not path.exists():
        return {"available": False}
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        paired = (summary.get("pairedComparisons") or {}).get(
            "independent_heads__combined_vs_baseline") or {}
        means = paired.get("metricMeans") or {}
        keys = ("crps", "coverage50", "coverage80", "strictBeatBrier")
        left = {key: (means.get(key) or {}).get("leftMean") for key in keys}
        right = {key: (means.get(key) or {}).get("rightMean") for key in keys}
        return {
            "available": True,
            "source": str(path),
            "sourceSha256": sha256_file(path),
            "left": {
                "name": paired.get("left"),
                "metrics": left,
            },
            "right": {
                "name": paired.get("right"),
                "metrics": right,
            },
            "note": (
                "Stored task7 candidate and recent-empirical diagnostic "
                "reference means for context only; not recomputed here and not "
                "a paired comparison with this export."),
        }
    except Exception as error:  # noqa: BLE001
        return {"available": False,
                "reason": f"{type(error).__name__}: {error}"}


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        default="implementation/artifacts/part2/task7-real-heads/"
                "cases.jsonl.gz")
    parser.add_argument("--db", default="data/player-projections.sqlite3")
    parser.add_argument(
        "--output-dir", default="data/eval/20261227/released-comparator")
    parser.add_argument("--draw-count", type=int, default=320)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--case-identity-policy",
        default="canonical_task7_plus_derived_season")
    parser.add_argument("--team-source", default="")
    parser.add_argument(
        "--reference-predictions",
        default="implementation/artifacts/part2/task7-real-heads/"
                "predictions.npz")
    parser.add_argument(
        "--reference-summary",
        default="implementation/artifacts/part2/task7-real-heads/"
                "evaluation/evaluation_summary.json")
    return parser.parse_args(argv)


def _load_team_context(path):
    rows = _read_jsonl_gz(path)
    mapping = {}
    for row in rows:
        case_id = row.get("caseId")
        if case_id is None:
            continue
        mapping[str(case_id)] = row
    return mapping


def main(argv=None):
    global _pending_output_dir
    args = _parse_args(argv)
    started = time.time()
    started_utc = utc_now()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    _pending_output_dir = str(output_dir)
    cases_path = Path(args.cases)
    db_path = Path(args.db)
    db_sha_before = sha256_file(db_path)
    cases = load_cases(cases_path, limit=args.limit)
    if not cases:
        raise RuntimeError("no cases loaded")
    cohort = validate_cohort(cases, cases_path)
    team_source_coverage = None
    if args.team_source:
        team_map = _load_team_context(args.team_source)
        matched = 0
        supplied = {field: 0 for field in (
            "team", "teamAbbr", "opponent", "homeAway")}
        for case in cases:
            source = team_map.get(str(case["caseId"]))
            if not source:
                continue
            matched += 1
            for field in ("team", "teamAbbr", "opponent", "homeAway"):
                if source.get(field) is not None:
                    case[field] = source[field]
                    supplied[field] += 1
        if matched != len(cases):
            raise RuntimeError(
                f"team source matched {matched}/{len(cases)} cases")
        team_source_coverage = {
            "source": str(Path(args.team_source)),
            "sourceSha256": sha256_file(args.team_source),
            "matchedCases": matched,
            "cohortCases": len(cases),
            "fieldSupplyCounts": supplied,
            "note": (
                "SENSITIVITY ONLY. Only non-null fields from the matched "
                "source records are supplied. If opponent/homeAway counts "
                "are zero, those fields are unavailable in the source and "
                "are not synthesized."),
        }
    for case in cases:
        case["season"] = str(ro.nba_season_for_day(case["targetDate"]))
        enrichment = {
            "seasonDerivedFromTargetDate": True,
            "season": case["season"],
        }
        if args.team_source:
            enrichment.update({
                "team": case.get("team"),
                "teamAbbr": case.get("teamAbbr"),
                "opponent": case.get("opponent"),
                "homeAway": case.get("homeAway"),
                "fieldsSupplied": {
                    field: case.get(field) is not None
                    for field in ("team", "teamAbbr", "opponent",
                                  "homeAway")},
                "teamSource": str(Path(args.team_source)),
                "note": (
                    "SENSITIVITY ONLY: team/opponent/homeAway matched by "
                    "canonical caseId from the v2 diagnostic export where "
                    "non-null; these fields are post-origin diagnostic "
                    "approximations, not origin roster/schedule evidence, "
                    "and are not merged into the primary export."),
            })
        else:
            enrichment.update({
                "team": None,
                "teamAbbr": None,
                "opponent": None,
                "homeAway": None,
                "note": (
                    "PRIMARY: canonical task7 cases do not contain "
                    "team/opponent/homeAway and origin roster/schedule "
                    "revisions are unavailable; no values synthesized."),
            })
        case["_caseEnrichment"] = enrichment
    actuals, actual_failures = compute_actuals(db_path, cases)
    actual_errors = {failure["caseId"]: failure for failure in actual_failures}
    for case in cases:
        case_id = str(case["caseId"])
        case["_actual"] = actuals.get(case_id)
        case["_actualError"] = actual_errors.get(case_id)
    reference_validation = metric_reference_validation(
        cases, actuals, args.reference_predictions, args.reference_summary)

    progress_path = output_dir / "progress.json"
    progress = {
        "state": "initializing",
        "startedAtUtc": started_utc,
        "updatedAtUtc": utc_now(),
        "script": str(Path(__file__).resolve()),
        "outputDir": str(output_dir),
        "caseCount": len(cases),
        "drawCount": args.draw_count,
        "workers": min(max(int(args.workers), 1), 4),
        "cohort": cohort,
        "providerConfig": {
            "class": "ReleasedProductionComparatorProvider",
            "calls": PROVIDER_CONFIG,
            "includeSchedule": False,
            "includeCalibration": True,
        },
        "caseIdentityPolicy": args.case_identity_policy,
        "teamSource": str(args.team_source) or None,
        "teamSourceCoverage": team_source_coverage,
        "note": ("IN PROGRESS: comparator diagnostic only; no release-gate or "
                 "activation claim."),
    }
    write_json_atomic(progress_path, progress)

    provider_info = collect_provider_metadata(
        db_path, cases, PRIMARY_WEIGHTS, ALTERNATE_WEIGHTS,
        args.draw_count, PROVIDER_CONFIG)
    context = provider_info["context"]
    case_order = list(context["caseIds"])
    cases_by_id = {str(case["caseId"]): case for case in cases}
    if set(case_order) != set(cases_by_id):
        raise RuntimeError("export context case set differs from loaded cases")
    seed_by_id = {
        case_id: {
            "caseId": case_id,
            "seed": int(entry["seed"]),
            "seedRule": entry["seedRule"],
        }
        for case_id, entry in context["seeds"].items()
    }
    canonical_config = {
        "providerClass": "ReleasedProductionComparatorProvider",
        "providerConfigCalls": {
            key: value for key, value in PROVIDER_CONFIG.items()},
        "resolvedModelVersion": provider_info["resolvedModelVersion"],
        "includeSchedule": False,
        "includeCalibration": True,
        "policy": "strict",
        "scoringMode": "origin_snapshot",
        "calibrationMode": "artifact_then_uncalibrated",
        "historicalReference": True,
        "fitModels": True,
        "artifactsOnly": False,
        "allowLegacy": True,
        "fitMode": "retrospective_prefix_fit",
        "scoringWeights": PRIMARY_WEIGHTS,
        "scoringVersion": context["requestedScoringVersion"],
        "alternateScoringWeights": ALTERNATE_WEIGHTS,
        "alternateScoringVersion": context["alternateScoringVersion"],
        "thresholds": list(THRESHOLDS),
        "caseIdentityPolicy": args.case_identity_policy,
        "teamSource": str(args.team_source) or None,
        "teamSourceCoverage": team_source_coverage,
    }
    initial_manifest = {
        "exportVersion": ro.COMPARATOR_EXPORT_VERSION,
        "compactExportVersion": COMPACT_EXPORT_VERSION,
        "state": "in_progress",
        "createdAtUtc": started_utc,
        "updatedAtUtc": utc_now(),
        "evidenceKind": "real_released_provider_diagnostic",
        "notReleaseGateEvidence": True,
        "noActivationClaim": True,
        "provider": provider_info["descriptor"],
        "providerSourceFitManifest": provider_info["sourceManifest"],
        "providerSourceFitManifestCanonicalSha256": provider_info[
            "sourceFitManifestCanonicalSha256"],
        "sourceFitManifestSha256": provider_info["sourceFitManifestSha256"],
        "providerInterface": provider_info["interface"],
        "providerConfig": canonical_config,
        "scoringVersion": context["requestedScoringVersion"],
        "scoringWeights": PRIMARY_WEIGHTS,
        "scoringWeightsSha256": ro.canonical_json_sha256(PRIMARY_WEIGHTS),
        "alternateScoringVersion": context["alternateScoringVersion"],
        "alternateScoringWeights": ALTERNATE_WEIGHTS,
        "alternateScoringWeightsSha256": ro.canonical_json_sha256(
            ALTERNATE_WEIGHTS),
        "drawCount": args.draw_count,
        "caseCount": len(case_order),
        "caseSet": case_order,
        "caseSetSha256": context["caseSetSha256"],
        "caseOriginSha256": context["caseOriginSha256"],
        "seedManifestSha256": context["seedManifestSha256"],
        "seedManifest": seed_by_id,
        "thresholds": list(THRESHOLDS),
        "thresholdsSha256": context["thresholdsSha256"],
        "a03bExportCacheKey": context["cacheKey"],
        "cohort": cohort,
        "teamSourceCoverage": team_source_coverage,
        "historicalCalibrationSelection": provider_info[
            "historicalCalibrationSelection"],
        "calibrationArtifacts": provider_info["calibrationArtifacts"],
        "providerFlags": {
            "providerId": provider_info["descriptor"].get("providerId"),
            "providerVersion": provider_info["descriptor"].get(
                "providerVersion"),
            "providerKind": provider_info["descriptor"].get("providerKind"),
            "authoritative": provider_info["descriptor"].get("authoritative"),
            "productionEquivalent": provider_info["descriptor"].get(
                "productionEquivalent"),
            "stub": provider_info["descriptor"].get("stub"),
        },
        "metricReferenceValidation": reference_validation,
        "note": ("IN PROGRESS: comparator diagnostic export for the canonical "
                 "1,268-case task7 development cohort; not release-gate or "
                 "activation evidence."),
    }
    write_json_atomic(output_dir / "comparator_manifest.json",
                      initial_manifest)

    groups = OrderedDict()
    for case in sorted(cases, key=lambda item: str(item["caseId"])):
        key = f"{case['origin']}|{case['targetDate']}"
        groups.setdefault(key, []).append(case)
    group_specs = []
    for group_key, group_cases in groups.items():
        group_specs.append({
            "groupKey": group_key,
            "cases": group_cases,
            "dbPath": str(db_path),
            "drawCount": args.draw_count,
            "weights": PRIMARY_WEIGHTS,
            "alternateWeights": ALTERNATE_WEIGHTS,
            "providerConfig": PROVIDER_CONFIG,
            "stagingDir": str(staging_dir),
            "caseIdentityPolicy": args.case_identity_policy,
            "teamSource": str(args.team_source) or None,
        })
    workers = min(max(int(args.workers), 1), 4)
    group_results = {}
    failures = []
    workers_started = time.time()
    progress.update({
        "state": "running",
        "groupsTotal": len(group_specs),
        "groupsCompleted": 0,
        "casesCompleted": 0,
        "providerSourceFitManifestSha256": provider_info[
            "sourceFitManifestSha256"],
        "startedWorkersAtUtc": utc_now(),
        "note": ("RUNNING: comparator diagnostic only; no release-gate or "
                 "activation claim."),
    })
    write_json_atomic(progress_path, progress)
    failed_specs = []
    if workers == 1:
        for spec in group_specs:
            result = process_group(spec)
            group_results[spec["groupKey"]] = result
            if result.get("fatalError"):
                failed_specs.append(spec)
            progress["groupsCompleted"] = len(group_results)
            progress["casesCompleted"] = sum(
                int(item.get("caseCount", 0))
                for item in group_results.values())
            progress["updatedAtUtc"] = utc_now()
            progress["elapsedSeconds"] = round(time.time() - workers_started, 3)
            progress["caseRatePerSecond"] = round(
                progress["casesCompleted"] /
                max(progress["elapsedSeconds"], 1e-9), 4)
            progress["groupSummaries"] = group_results
            write_json_atomic(progress_path, progress)
    else:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=ctx) as executor:
            future_map = {
                executor.submit(process_group, spec): spec
                for spec in group_specs
            }
            for future in concurrent.futures.as_completed(future_map):
                spec = future_map[future]
                try:
                    result = future.result()
                except Exception as error:  # noqa: BLE001
                    result = {
                        "groupKey": spec["groupKey"],
                        "caseCount": len(spec["cases"]),
                        "fatalError": {
                            "type": type(error).__name__,
                            "message": str(error),
                            "traceback": traceback.format_exc()[-4000:],
                        },
                    }
                    failed_specs.append(spec)
                group_results[spec["groupKey"]] = result
                progress["groupsCompleted"] = len(group_results)
                progress["casesCompleted"] = sum(
                    int(item.get("caseCount", 0))
                    for item in group_results.values())
                progress["updatedAtUtc"] = utc_now()
                progress["elapsedSeconds"] = round(
                    time.time() - workers_started, 3)
                progress["caseRatePerSecond"] = round(
                    progress["casesCompleted"] /
                    max(progress["elapsedSeconds"], 1e-9), 4)
                remaining = len(group_specs) - len(group_results)
                if progress["caseRatePerSecond"] > 0:
                    progress["etaSeconds"] = round(
                        progress["caseCount"] / progress["caseRatePerSecond"]
                        - progress["elapsedSeconds"], 1)
                progress["groupSummaries"] = group_results
                write_json_atomic(progress_path, progress)
    # Retry any group that failed at process/group level sequentially so that
    # transient worker failures do not silently drop cases.
    for spec in failed_specs:
        key = spec["groupKey"]
        progress["state"] = "retrying_failed_group"
        progress["retryGroup"] = key
        write_json_atomic(progress_path, progress)
        result = process_group(spec)
        group_results[key] = result
        if result.get("fatalError"):
            failures.append({
                "scope": "group",
                "groupKey": key,
                "error": result["fatalError"],
            })
        else:
            progress.setdefault("recoveredGroups", []).append(key)
    progress["groupsCompleted"] = len(group_results)
    progress["casesCompleted"] = sum(
        int(item.get("caseCount", 0)) for item in group_results.values())

    # Assemble final arrays into manifest.caseSet (lexicographic caseId) order.
    n = len(case_order)
    draw_count = int(args.draw_count)
    final = {
        "scoreDraws": np.full((n, draw_count), np.nan, dtype=np.float64),
        "alternateScoreDraws": np.full((n, draw_count), np.nan,
                                       dtype=np.float64),
        "minutesDraws": np.full((n, draw_count), np.nan, dtype=np.float64),
        "counts": np.zeros((n, draw_count, len(MODEL_COUNTS)),
                           dtype=np.int16),
        "lineDrawCount": np.zeros(n, dtype=np.int32),
        "rowStatusCode": np.full(n, 255, dtype=np.uint8),
        "rowClassificationCode": np.full(n, 255, dtype=np.uint8),
        "rowForecastBasisCode": np.full(n, 255, dtype=np.uint8),
        "rowExternalZeroOverride": np.zeros(n, dtype=np.uint8),
        "rowRescoringAvailable": np.zeros(n, dtype=np.uint8),
        "rowRescoreExact": np.zeros(n, dtype=np.uint8),
        "rowRescoreMaxAbsDiff": np.full(n, np.nan, dtype=np.float64),
        "rowAlternateRescoreExact": np.zeros(n, dtype=np.uint8),
        "rowAlternateRescoreMaxAbsDiff": np.full(n, np.nan,
                                                 dtype=np.float64),
        "rowSeed": np.zeros(n, dtype=np.uint64),
        "rowCaseWeight": np.zeros(n, dtype=np.float64),
        "rowActual": np.full(n, np.nan, dtype=np.float64),
        "rowTask7RowIndex": np.full(n, -1, dtype=np.int32),
    }
    id_to_pos = {case_id: index for index, case_id in enumerate(case_order)}
    metadata_by_id = {}
    present = set()
    for group_result in group_results.values():
        if not group_result.get("npzFile") or not group_result.get(
                "metadataFile"):
            continue
        metadata_rows = json.loads(
            Path(group_result["metadataFile"]).read_text(encoding="utf-8"))
        with np.load(group_result["npzFile"]) as archive:
            for item_index, metadata in enumerate(metadata_rows):
                case_id = str(metadata["caseId"])
                pos = id_to_pos.get(case_id)
                if pos is None:
                    failures.append({
                        "scope": "case",
                        "caseId": case_id,
                        "reason": "CASE_NOT_IN_EXPORT_CASE_SET",
                    })
                    continue
                if case_id in present:
                    failures.append({
                        "scope": "case",
                        "caseId": case_id,
                        "reason": "DUPLICATE_CASE_ROW",
                    })
                    continue
                present.add(case_id)
                metadata_by_id[case_id] = metadata
                final["scoreDraws"][pos] = archive["scoreDraws"][item_index]
                final["alternateScoreDraws"][pos] = archive[
                    "alternateScoreDraws"][item_index]
                final["minutesDraws"][pos] = archive[
                    "minutesDraws"][item_index]
                final["counts"][pos] = archive["counts"][item_index]
                for field in (
                        "lineDrawCount", "rowStatusCode",
                        "rowClassificationCode", "rowForecastBasisCode",
                        "rowExternalZeroOverride", "rowRescoringAvailable",
                        "rowRescoreExact", "rowRescoreMaxAbsDiff",
                        "rowAlternateRescoreExact",
                        "rowAlternateRescoreMaxAbsDiff"):
                    final[field][pos] = archive[field][item_index]
    # Explicit placeholders for any missing case preserve partial outputs and
    # exact causes rather than silently dropping rows.
    missing_case_ids = [case_id for case_id in case_order
                        if case_id not in present]
    for case_id in missing_case_ids:
        pos = id_to_pos[case_id]
        case = cases_by_id[case_id]
        error = {"caseId": case_id, "reason": "GROUP_OR_CASE_OUTPUT_MISSING"}
        failures.append(error)
        metadata_by_id[case_id] = {
            "caseId": case_id,
            "outcomeId": case.get("outcomeId"),
            "playerId": str(case.get("playerId")),
            "gameId": str(case.get("gameId")),
            "origin": str(case.get("origin")),
            "targetDate": str(case.get("targetDate"))[:10],
            "league": case.get("league"),
            "weekBlock": week_block(case.get("targetDate")),
            "task7RowIndex": case.get("rowIndex"),
            "task7Fold": case.get("fold"),
            "task7Split": case.get("split"),
            "task7Status": case.get("status"),
            "task7ScoringVersion": case.get("scoringVersion"),
            "task7FeatureVersion": case.get("featureVersion"),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "seed": int(case["seed"]),
            "actual": (None if case.get("_actual") is None
                       else float(case["_actual"])),
            "season": case.get("season"),
            "caseEnrichment": _json_safe(case.get("_caseEnrichment") or {}),
            "caseIdentityPolicy": args.case_identity_policy,
            "teamSource": str(args.team_source) or None,
            "forecastBasis": "unavailable",
            "drawCount": draw_count,
            "lineDrawCount": 0,
            "coverageStatus": "unavailable",
            "coverage": {"status": "unavailable",
                         "reason": "GROUP_OR_CASE_OUTPUT_MISSING",
                         "rescoringAvailable": False},
            "classification": "provider_error_unavailable",
            "externalZeroOverride": False,
            "overrideApplied": False,
            "rescoringAvailable": False,
            "providerError": error,
        }
    for pos, case_id in enumerate(case_order):
        case = cases_by_id[case_id]
        metadata = metadata_by_id[case_id]
        final["rowSeed"][pos] = np.uint64(int(case["seed"]))
        final["rowCaseWeight"][pos] = np.float64(
            float(case.get("caseWeight", 1.0)))
        if case.get("_actual") is not None:
            final["rowActual"][pos] = np.float64(float(case["_actual"]))
        if case.get("rowIndex") is not None:
            final["rowTask7RowIndex"][pos] = np.int32(int(case["rowIndex"]))
    for case_id in case_order:
        provider_error = metadata_by_id[case_id].get("providerError")
        if provider_error:
            failures.append({
                "scope": "case",
                "caseId": case_id,
                "reason": "PROVIDER_ERROR",
                "error": provider_error,
            })

    # Fill metric fields after final arrays are assembled.
    metrics_summary = _summary_metrics(
        case_order, metadata_by_id, cases_by_id, final)
    validation = _validate_export(
        final, case_order, cases_by_id, metadata_by_id,
        PRIMARY_WEIGHTS, ALTERNATE_WEIGHTS, draw_count)
    coverage = _coverage_from_metadata(
        [metadata_by_id[case_id] for case_id in case_order], None)
    # Additional validation of case identity/seeds/draw count.
    identity_checks = {
        "caseCount": len(case_order),
        "distinctCaseIds": len(set(case_order)),
        "caseSetMatchesTask7": set(case_order) == {
            str(case["caseId"]) for case in cases},
        "seedCount": len(seed_by_id),
        "seedsMatchTask7": all(
            int(seed_by_id[case_id]["seed"]) ==
            int(cases_by_id[case_id]["seed"])
            for case_id in case_order),
        "drawCountMatches": all(
            int(metadata_by_id[case_id].get("drawCount", 0)) == draw_count
            for case_id in case_order),
        "distinctOutcomes": cohort["distinctOutcomes"],
        "weekBlockCount": cohort["weekBlockCount"],
        "task7CaseOrderMatchesByRowIndex": all(
            int(final["rowTask7RowIndex"][pos]) ==
            int(cases_by_id[case_id].get("rowIndex", -1))
            for pos, case_id in enumerate(case_order)),
        "rowSeedArrayMatches": all(
            int(final["rowSeed"][pos]) ==
            int(cases_by_id[case_id]["seed"])
            for pos, case_id in enumerate(case_order)),
    }
    classification_counts = Counter(
        metadata_by_id[case_id].get("classification", "unknown")
        for case_id in case_order)
    status_counts = Counter(
        metadata_by_id[case_id].get("coverageStatus", "unknown")
        for case_id in case_order)
    db_sha_after = sha256_file(db_path)

    # Write final arrays and per-case metadata.
    arrays_path = output_dir / "comparator_arrays.npz"
    tmp_arrays = output_dir / "comparator_arrays.tmp.npz"
    np.savez_compressed(
        tmp_arrays,
        **{key: value for key, value in final.items()},
    )
    os.replace(tmp_arrays, arrays_path)

    cases_out_path = output_dir / "cases.jsonl.gz"
    tmp_cases = output_dir / "cases.jsonl.tmp.gz"
    with gzip.open(tmp_cases, "wt", encoding="utf-8") as handle:
        for case_id in case_order:
            handle.write(json.dumps(
                _json_safe(metadata_by_id[case_id]), sort_keys=True,
                separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(tmp_cases, cases_out_path)

    metrics_summary["referenceContext"] = _reference_context(
        args.reference_summary, PRIMARY_WEIGHTS)
    metrics_summary["metricReferenceValidation"] = reference_validation
    summary_metrics_path = output_dir / "summary_metrics.json"
    write_json_atomic(summary_metrics_path, metrics_summary, pretty=True)

    elapsed_total = time.time() - started
    final_provider_flags = {
        "providerId": provider_info["descriptor"].get("providerId"),
        "providerVersion": provider_info["descriptor"].get("providerVersion"),
        "providerKind": provider_info["descriptor"].get("providerKind"),
        "authoritativeClassFlag": provider_info["descriptor"].get(
            "authoritative"),
        "productionEquivalentClassFlag": provider_info["descriptor"].get(
            "productionEquivalent"),
        "verifiedProductionReference": False,
        "qualifiedAsVerifiedProductionReference": False,
        "productionComparatorAvailable": False,
        "note": (
            "The provider class advertises production-equivalent/authoritative "
            "capabilities by contract, but every frozen historical case is "
            "classified non_authoritative_uncalibrated_diagnostic; this export "
            "does not qualify as a verified production reference."),
    }
    historical_available = any(
        bool(item.get("available"))
        for item in provider_info["historicalCalibrationSelection"].values())
    manifest = dict(initial_manifest)
    manifest.update({
        "state": "complete" if not failures and not actual_failures else
                 "complete_with_failures",
        "updatedAtUtc": utc_now(),
        "elapsedSeconds": round(elapsed_total, 3),
        "providerFlags": final_provider_flags,
        "historicalCalibrationSelectionAvailable": historical_available,
        "classification": (
            "non_authoritative_uncalibrated_diagnostic"
            if classification_counts and set(classification_counts) == {
                "non_authoritative_uncalibrated_diagnostic"}
            else "mixed_or_other"),
        "classificationCounts": dict(classification_counts),
        "statusCounts": dict(status_counts),
        "coverage": coverage,
        "summaryMetrics": {
            "pooled": metrics_summary["pooled"],
            "metricCaseCount": metrics_summary["metricCaseCount"],
            "cohortCaseCount": metrics_summary["cohortCaseCount"],
            "thresholds": metrics_summary["thresholds"],
            "byStatus": metrics_summary["byStatus"],
            "byConfigurationClass": metrics_summary[
                "byConfigurationClass"],
            "referenceContext": metrics_summary.get("referenceContext"),
            "metricReferenceValidation": reference_validation,
        },
        "validation": {
            **validation,
            "identityChecks": identity_checks,
            "providerOutputValidationAllValid": all(
                (metadata_by_id[case_id].get("providerOutputValidation") or
                 {}).get("valid") is True
                for case_id in case_order),
            "providerErrorCases": [
                case_id for case_id in case_order
                if metadata_by_id[case_id].get("providerError")],
            "actualFailures": actual_failures,
            "groupFailures": failures,
            "metricReferenceValidation": reference_validation,
            "metricCaseCount": metrics_summary["metricCaseCount"],
            "cohortCaseCount": metrics_summary["cohortCaseCount"],
        },
        "failures": failures,
        "actualFailures": actual_failures,
        "dbIntegrity": {
            "path": str(db_path.resolve()),
            "sha256Before": db_sha_before,
            "sha256After": db_sha_after,
            "unchanged": db_sha_before == db_sha_after,
        },
        "timing": {
            "startedAtUtc": started_utc,
            "finishedAtUtc": utc_now(),
            "elapsedSeconds": round(elapsed_total, 3),
            "workers": workers,
            "groupElapsedSeconds": {
                key: value.get("elapsedSeconds")
                for key, value in group_results.items()},
            "caseRatePerSecond": (
                round(len(case_order) / max(elapsed_total, 1e-9), 4)),
        },
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "threadEnvironment": _metric_thread_environment(),
            "cwd": str(Path.cwd()),
            "argv": sys.argv,
            "command": " ".join([sys.executable, *sys.argv]),
            "pythonDontWriteBytecode": os.environ.get(
                "PYTHONDONTWRITEBYTECODE"),
        },
        "reconstruction": {
            "arraysFile": "comparator_arrays.npz",
            "casesFile": "cases.jsonl.gz",
            "caseOrder": (
                "manifest.caseSet (lexicographically sorted canonical caseId) "
                "is the row order of every array in comparator_arrays.npz and "
                "the order of records in cases.jsonl.gz. Each case record "
                "carries task7RowIndex for mapping back to the original "
                "cases.jsonl.gz order."),
            "columns": list(MODEL_COUNTS),
            "caseWeight": (
                "rowCaseWeight [caseCount] float64; from task7 caseWeight"),
            "seed": "rowSeed [caseCount] uint64; canonical task7 case seed",
            "actual": (
                "rowActual [caseCount] float64; final DB appearance primary "
                "score reconstructed with canonical primary weights; NaN if "
                "unavailable"),
            "scoreDraws": (
                "float64 [caseCount, drawCount]; primary-weight score for "
                "each draw; NaN for unavailable rows; zeros for official "
                "Out/Doubtful zero override rows"),
            "alternateScoreDraws": (
                "float64 [caseCount, drawCount]; same complete lines "
                "rescored under canonical alternate weights; NaN where no "
                "lines; zeros for official zero"),
            "minutesDraws": (
                "float64 [caseCount, drawCount]; fractional minutes aligned "
                "by draw index; NaN where lineDrawCount == 0"),
            "counts": (
                "int16 [caseCount, drawCount, 16]; complete lines in manifest "
                "reconstruction.columns order; valid for draw indices "
                "0..lineDrawCount-1; zero-filled for rows without lines"),
            "lineDrawCount": (
                "int32 [caseCount]; 0 or drawCount; rows with drawCount have "
                "full complete lines"),
            "rowStatusCode": {
                "dtype": "uint8",
                "mapping": STATUS_NAMES,
            },
            "rowClassificationCode": {
                "dtype": "uint8",
                "mapping": CLASS_NAMES,
            },
            "rowForecastBasisCode": {
                "dtype": "uint8",
                "mapping": FORECAST_BASIS_NAMES,
            },
            "providerStoredScoreDraws": (
                "For each complete-line row, provider stored primary "
                "scoreDraws hash is in per-case metadata "
                "providerStoredScoreDrawsSha256; it must equal "
                "primaryRescoredScoreDrawsSha256."),
            "scenarioIds": (
                "For complete-line rows scenario ID i is "
                "'<caseId>::draw::{i:04d}'; official zero uses "
                "'<caseId>::official-zero::{i:04d}'; unavailable rows have "
                "no scenario IDs. Per-case scenarioIdsSha256 is recorded in "
                "metadata."),
            "exactRescoreExample": (
                "For row r with lineDrawCount == drawCount: build "
                "{col: counts[r, :lineDrawCount, j]} in columns order, "
                "validate with scoring_line.resolve_box_arrays(...), then "
                "score_box_arrays(fields, weights, minutes=minutesDraws[r, "
                ":lineDrawCount]); the result equals scoreDraws[r] within "
                "1e-9. Repeat with alternate weights to obtain "
                "alternateScoreDraws[r]."),
        },
        "limitations": [
            "Diagnostic comparator only; not release-gate, activation or model "
            "winner-selection evidence. Default forecast/model selection is "
            "unchanged.",
            "Canonical task7 cases contain no team/opponent/homeAway. The "
            "primary run does not synthesize them; origin roster/snapshot "
            "identity is unavailable at every cohort origin and the provider "
            "records ROSTER_AT_ORIGIN_UNAVAILABLE/TEAM_ID_MAP_FROM_AFTER_"
            "ORIGIN_SCHEDULE where applicable. Matchup context is therefore "
            "unavailable. A separately labelled sensitivity export may add "
            "post-origin team context; it must not be merged with primary.",
            "No origin league snapshot exists for the Oct-Nov 2026 cohort "
            "origins (saved snapshots start 2026-12-16). Scoring comes from "
            "the provider requested-weights fallback labelled "
            "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS, not an origin "
            "snapshot.",
            "Schedule revisions are absent (schedule_revisions=0). The "
            "provider is instantiated with include_schedule=False; any legacy "
            "saved schedule use is labelled as a post-origin approximation.",
            "All stored calibration artifacts have fitCutoff 2026-12-15, after "
            "every cohort origin; historical calibration selection finds no "
            "eligible artifact. Every case is classified "
            "non_authoritative_uncalibrated_diagnostic. Stored calibration "
            "artifacts are legacy quarter-role-closing-5/quarter-conditional-* "
            "while the current released VERSION is quarter-role-closing-6.",
            "Coverage is fallback where required discipline evidence is only "
            "partially verified; legacy appearance/team rows have blank "
            "known_from/availability labels.",
            "Actuals are reconstructed from final main-DB appearances and "
            "validated against stored task7 candidate metrics; this is "
            "outcome-evaluation truth, not pre-tip evidence for the forecast.",
            "Official Out/Doubtful external-zero override is only applied when "
            "the canonical case carries coverage.statusOverride and "
            "knownStatus category out/doubtful. The task7 cases do not carry "
            "such status; no boxes are fabricated and no played-game line is "
            "invented for unavailable cases.",
        ],
        "files": {},
    })
    manifest["providerSourceFitManifest"] = provider_info["sourceManifest"]
    manifest["sourceFitManifestSha256"] = provider_info[
        "sourceFitManifestSha256"]
    manifest["providerDescribeFile"] = "provider_describe.json"
    manifest["providerSourceFitManifestFile"] = (
        "provider_source_fit_manifest.json")
    # Compute a deterministic export identity over the compact payload.
    manifest["exportChecksum"] = ro.canonical_json_sha256({
        "compactExportVersion": COMPACT_EXPORT_VERSION,
        "caseSetSha256": manifest["caseSetSha256"],
        "caseOriginSha256": manifest["caseOriginSha256"],
        "seedManifestSha256": manifest["seedManifestSha256"],
        "scoringVersion": manifest["scoringVersion"],
        "scoringWeightsSha256": manifest["scoringWeightsSha256"],
        "alternateScoringVersion": manifest["alternateScoringVersion"],
        "alternateScoringWeightsSha256": manifest[
            "alternateScoringWeightsSha256"],
        "drawCount": manifest["drawCount"],
        "thresholdsSha256": manifest["thresholdsSha256"],
        "sourceFitManifestSha256": manifest["sourceFitManifestSha256"],
        "classification": manifest["classification"],
        "arraysFileSha256": sha256_file(arrays_path),
        "casesFileSha256": sha256_file(cases_out_path),
        "metricsFileSha256": sha256_file(summary_metrics_path),
    })
    final_progress = {
        "state": manifest["state"],
        "startedAtUtc": started_utc,
        "updatedAtUtc": utc_now(),
        "elapsedSeconds": round(elapsed_total, 3),
        "caseCount": len(case_order),
        "drawCount": draw_count,
        "casesCompleted": len(present),
        "missingCases": missing_case_ids,
        "groupsTotal": len(group_specs),
        "groupsCompleted": len(group_results),
        "caseRatePerSecond": round(
            len(case_order) / max(elapsed_total, 1e-9), 4),
        "statusCounts": dict(status_counts),
        "classificationCounts": dict(classification_counts),
        "providerFlags": final_provider_flags,
        "coverage": coverage,
        "summaryMetrics": manifest["summaryMetrics"],
        "validationValid": validation["valid"],
        "groupSummaries": group_results,
        "failures": failures,
        "actualFailures": actual_failures,
        "note": ("COMPLETED comparator diagnostic only; no release-gate or "
                 "activation claim."),
    }
    write_json_atomic(progress_path, final_progress)
    manifest["files"] = {
        "comparator_arrays.npz": {
            "bytes": arrays_path.stat().st_size,
            "sha256": sha256_file(arrays_path),
        },
        "cases.jsonl.gz": {
            "bytes": cases_out_path.stat().st_size,
            "sha256": sha256_file(cases_out_path),
        },
        "summary_metrics.json": {
            "bytes": summary_metrics_path.stat().st_size,
            "sha256": sha256_file(summary_metrics_path),
        },
        "provider_describe.json": {
            "bytes": (output_dir / "provider_describe.json").stat().st_size,
            "sha256": sha256_file(output_dir / "provider_describe.json"),
        },
        "provider_source_fit_manifest.json": {
            "bytes": (
                output_dir / "provider_source_fit_manifest.json").stat().st_size,
            "sha256": sha256_file(
                output_dir / "provider_source_fit_manifest.json"),
        },
        "progress.json": {
            "bytes": progress_path.stat().st_size,
            "sha256": sha256_file(progress_path),
        },
    }
    manifest["manifestChecksum"] = ro.canonical_json_sha256({
        key: value for key, value in manifest.items()
        if key != "manifestChecksum"
    })
    write_json_atomic(output_dir / "comparator_manifest.json", manifest)

    checksum_lines = []
    for name in sorted([
            "comparator_arrays.npz", "cases.jsonl.gz",
            "summary_metrics.json", "provider_describe.json",
            "provider_source_fit_manifest.json", "progress.json",
            "comparator_manifest.json"]):
        checksum_lines.append(f"{sha256_file(output_dir / name)}  {name}")
    (output_dir / "SHA256SUMS").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8")

    # Print a concise machine-readable completion summary.
    print(json.dumps({
        "state": manifest["state"],
        "outputDir": str(output_dir),
        "caseCount": len(case_order),
        "drawCount": draw_count,
        "classification": manifest["classification"],
        "classificationCounts": manifest["classificationCounts"],
        "statusCounts": manifest["statusCounts"],
        "coverage": coverage,
        "summaryMetrics": manifest["summaryMetrics"]["pooled"],
        "validationValid": validation["valid"],
        "metricsMatchReference": reference_validation.get(
            "matchedWithin1e-12"),
        "elapsedSeconds": round(elapsed_total, 3),
        "files": manifest["files"],
        "manifestChecksum": manifest.get("manifestChecksum"),
    }, indent=2, sort_keys=True, default=str))
    return 0 if (not failures and not actual_failures
                 and validation["valid"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
