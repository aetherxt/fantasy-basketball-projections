#!/usr/bin/env python
"""Retrospective earlier-fold minutes-head OOF exposures for v2-diagnostic-full.

This script intentionally uses the legacy, lower-level minutes APIs because the
corrected `minutes-oof-fit` path fails closed on this dataset (its manifest is
not a corrected pit-ml split manifest and cases lack per-case inputProvenance).

For each fold it:
  1. Chooses a static fit cutoff strictly before the earliest validation ORIGIN.
  2. Conservatively trains only on targetDate <= (static cutoff date - 1 day).
  3. Uses only authoritative verified-played outcomes and the module's current
     regulation-minute target extraction (DB opened read-only).
  4. Fits the default boosted minutes head (no tuning/default changes).
  5. Emits deterministic 320-draw shared-exposure fixtures for every validation
     case in the fold window, keyed by the case's own seed.

All outputs are retrospective diagnostic only and never authoritative.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path

# Keep OpenMP/BLAS from thrashing cores during single-row tree prediction.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fantasy_projections import ml_features as mf
from fantasy_projections import ml_minutes as mm
from fantasy_projections import ml_minutes_oof as mo
from fantasy_projections import ml_replay as mr
from fantasy_projections import replay_origin as replay


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _file_record(path: Path) -> dict:
    return {
        "bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
    }


def _fold_spec(block: dict) -> dict:
    return {
        "fold": int(block["fold"]),
        "trainEnd": str(block["trainEnd"])[:10],
        "validationStart": str(block["validationStart"])[:10],
        "validationEnd": str(block["validationEnd"])[:10],
    }


def _static_cutoff(block: dict, validation_cases: list[dict]) -> dict:
    """Corrected rolling-fold rule: cutoff strictly before earliest origin."""
    origins = []
    for case in validation_cases:
        raw = case.get("origin")
        if raw in (None, ""):
            continue
        origins.append(replay.canonical_origin(raw))
    if not origins:
        raise ValueError(
            f"fold {block['fold']}: no validation origins to derive fit cutoff")
    earliest_origin = min(origins, key=replay.parse_timestamp)
    earliest_dt = replay.parse_timestamp(earliest_origin)
    natural = earliest_dt - timedelta(microseconds=1)
    train_end_day = date.fromisoformat(str(block["trainEnd"])[:10])
    fold_limit = (
        datetime.combine(
            train_end_day + timedelta(days=1),
            dt_time.min,
            tzinfo=timezone.utc,
        )
        - timedelta(microseconds=1)
    )
    static_dt = min(natural, fold_limit)
    # Conservative label cutoff: a targetDate equal to the cutoff day is not
    # proven available before the cutoff instant, so drop one full UTC day.
    conservative_target_date = (static_dt.date() - timedelta(days=1)).isoformat()
    resolved = replay.resolve_cutoff(static_dt.isoformat(), label="static fit cutoff")
    return {
        "earliestValidationOrigin": earliest_origin,
        "staticFitCutoff": static_dt.isoformat(),
        "staticFitCutoffResolved": resolved,
        "conservativeTrainingTargetDate": conservative_target_date,
        "legacyTrainEnd": str(block["trainEnd"])[:10],
    }


def _training_membership(
    *,
    fold_block: dict,
    eligible_outcomes: dict,
    cases_by_outcome: dict,
    conservative_target_date: str,
    static_cutoff_dt: datetime,
) -> dict:
    training_outcomes = {
        oid: outcome
        for oid, outcome in eligible_outcomes.items()
        if str(outcome.get("targetDate", ""))[:10] <= conservative_target_date
    }
    training_cases = []
    training_weights = []
    outcomes_without_cases = []
    dropped_case_origin = 0
    for oid in sorted(training_outcomes):
        items = cases_by_outcome.get(oid) or []
        usable = []
        for case in items:
            day = str(case.get("targetDate", ""))[:10]
            if not day or day > conservative_target_date:
                continue
            origin = case.get("origin")
            if origin in (None, ""):
                continue
            if replay.parse_timestamp(origin) >= static_cutoff_dt:
                dropped_case_origin += 1
                continue
            usable.append(case)
        if not usable:
            outcomes_without_cases.append(oid)
            continue
        usable.sort(
            key=lambda item: (
                replay.canonical_origin(item["origin"]),
                str(item.get("caseId")),
            )
        )
        weight = 1.0 / float(len(usable))
        for case in usable:
            training_cases.append(case)
            training_weights.append(weight)
    return {
        "trainingOutcomes": training_outcomes,
        "trainingCases": training_cases,
        "trainingWeights": training_weights,
        "outcomesWithoutCases": outcomes_without_cases,
        "casesDroppedForOriginAtOrAfterCutoff": dropped_case_origin,
    }


def _fit_candidate(
    *,
    training_cases: list[dict],
    training_outcomes: dict,
    training_weights: list[float],
    static_cutoff: str,
    scoring: dict,
    fit_metadata: dict,
):
    pre = mm._collect_training_rows(
        training_cases,
        training_outcomes,
        mm.DEFAULT_FEATURE_COLUMNS,
        case_weights=training_weights,
        coverage_threshold=mm.REGULATION_COVERAGE_THRESHOLD,
        minimum_rows=mm.MIN_REGULATION_ROWS,
    )
    target_mode = pre["targetMode"]
    fallback_reason = pre["fallbackReason"]
    candidate = mm.MinutesBoostedCandidate(
        quantiles=mm.DEFAULT_QUANTILES,
        feature_columns=mm.DEFAULT_FEATURE_COLUMNS,
        hgb_settings=mm.HGB_BASE_SETTINGS,
        target_mode=target_mode,
        fallback_reason=fallback_reason,
    )
    metadata = dict(fit_metadata)
    metadata["targetSummary"] = pre["summary"]
    candidate.fit(
        training_cases,
        training_outcomes,
        case_weights=training_weights,
        feature_columns=mf.FEATURE_COLUMNS,
        scoring_weights=scoring["weights"],
        training_cutoff=static_cutoff,
        metadata=metadata,
    )
    return candidate, pre


def _predict_fold_exposures(
    *,
    candidate,
    validation_cases: list[dict],
    fold_spec: dict,
    draw_count: int,
    status_overrides: int,
    limit: int | None,
    progress_every: int = 2000,
) -> dict:
    ordered = sorted(
        validation_cases,
        key=lambda case: (str(case.get("targetDate", ""))[:10],
                          str(case.get("caseId"))),
    )
    if limit is not None:
        ordered = ordered[: max(0, int(limit))]
    # Batch the identical quantile-head forward pass once; sklearn HGB
    # single-row prediction has substantial per-call overhead.  The cached
    # result mirrors candidate._predict_quantiles exactly and all sampling,
    # OT-donor, cap and exposure-contract logic still runs through the public
    # predict_exposure path unchanged.
    batch_meta = None
    original_predict_quantiles = candidate._predict_quantiles
    usable_cases = [case for case in ordered
                    if not mm.is_status_override_case(case)]
    if usable_cases:
        feature_matrix = mm._build_case_feature_matrix(
            usable_cases, candidate.feature_columns)
        finite_counts = np.isfinite(feature_matrix).sum(axis=1)
        raw_batch = candidate.head.predict_raw(feature_matrix)
        pooled = candidate._pooled_quantiles().copy()
        cache = {}
        for index, case in enumerate(usable_cases):
            finite_count = int(finite_counts[index])
            if finite_count == 0:
                result = {
                    "rawQuantiles": pooled.copy(),
                    "fallback": True,
                    "fallbackReason": "all_missing_features_pooled_fallback",
                    "sourceLabel": "all_missing_features_pooled_fallback",
                    "featureFiniteCount": 0,
                }
            else:
                raw = np.asarray(raw_batch[index], dtype=float).copy()
                if candidate.dataset_fallback:
                    result = {
                        "rawQuantiles": raw,
                        "fallback": True,
                        "fallbackReason": (
                            candidate.fallback_reason
                            or "whole_game_minutes_fallback"),
                        "sourceLabel": "whole_game_minutes_fallback",
                        "featureFiniteCount": finite_count,
                    }
                else:
                    result = {
                        "rawQuantiles": raw,
                        "fallback": False,
                        "fallbackReason": None,
                        "sourceLabel": "boosted_minutes_regulation_head",
                        "featureFiniteCount": finite_count,
                    }
            cache[str(case.get("caseId"))] = result
        sample_checks = min(3, len(usable_cases))
        sample_max_diff = 0.0
        for case in usable_cases[:sample_checks]:
            single = original_predict_quantiles(case)
            diff = float(np.max(np.abs(
                np.asarray(single.get("rawQuantiles"), dtype=float)
                - np.asarray(cache[str(case.get("caseId"))]["rawQuantiles"],
                             dtype=float))))
            sample_max_diff = max(sample_max_diff, diff)
        if sample_max_diff > 1e-9:
            raise ValueError(
                "batched and single-row quantile outputs disagree: "
                f"maxAbsDiff={sample_max_diff}")

        def _cached_predict_quantiles(case, _cache=cache):
            result = _cache.get(str(case.get("caseId")))
            if result is None:
                return original_predict_quantiles(case)
            return result

        candidate._predict_quantiles = _cached_predict_quantiles
        batch_meta = {
            "batchHeadUsed": True,
            "caseCount": len(usable_cases),
            "sampleExactnessChecked": sample_checks,
            "sampleMaxAbsRawQuantileDiff": sample_max_diff,
        }
    n_cases = len(ordered)
    # Keep the original float64 shared-exposure draws so the identity
    # gameMinutes == regulationMinutes + overtimeMinutes remains exact.
    game = np.empty((n_cases, draw_count), dtype=np.float64)
    regulation = np.empty((n_cases, draw_count), dtype=np.float64)
    overtime = np.empty((n_cases, draw_count), dtype=np.float64)
    overtime_flag = np.empty((n_cases, draw_count), dtype=np.uint8)
    fallback_flag = np.empty((n_cases, draw_count), dtype=np.uint8)

    case_ids = []
    outcome_ids = []
    target_dates = []
    origins = []
    player_ids = []
    game_ids = []
    seeds = []
    exclusions = []
    seed_derived = 0
    accepted = 0
    max_game_diff = 0.0
    max_reg = 0.0
    max_ot = 0.0
    ot_draws = 0
    fallback_draws = 0
    started = time.perf_counter()
    for index, case in enumerate(ordered):
        if mm.is_status_override_case(case):
            status_overrides += 1
            exclusions.append({
                "caseId": case.get("caseId"),
                "outcomeId": case.get("outcomeId"),
                "reason": "status_override_official_zero_outside_exposure",
            })
            continue
        seed = case.get("seed")
        if seed is None or isinstance(seed, bool):
            seed = mf.case_seed(
                case.get("origin"),
                case.get("targetDate"),
                case.get("gameId"),
                case.get("playerId"),
            )
            seed_derived += 1
        seed = int(seed)
        prediction_case = dict(case)
        prediction_case["foldInfo"] = dict(fold_spec)
        try:
            fixture = candidate.predict_exposure(
                prediction_case,
                draw_count=draw_count,
                seed=seed,
                include_period_profiles=False,
            )
        except mr.ConsumerEvidenceError as error:
            exclusions.append({
                "caseId": case.get("caseId"),
                "outcomeId": case.get("outcomeId"),
                "reason": f"consumer_evidence:{error.reason}",
                "detail": str(error),
            })
            continue
        except Exception as error:  # noqa: BLE001 - report, never fabricate
            exclusions.append({
                "caseId": case.get("caseId"),
                "outcomeId": case.get("outcomeId"),
                "reason": f"predict_error:{type(error).__name__}",
                "detail": str(error),
            })
            continue
        g = np.asarray(fixture["gameMinutes"], dtype=np.float64)
        r = np.asarray(fixture["regulationMinutes"], dtype=np.float64)
        o = np.asarray(fixture["overtimeMinutes"], dtype=np.float64)
        if g.shape != (draw_count,) or r.shape != (draw_count,) \
                or o.shape != (draw_count,):
            exclusions.append({
                "caseId": case.get("caseId"),
                "outcomeId": case.get("outcomeId"),
                "reason": "invalid_draw_shape",
            })
            continue
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(r))
                and np.all(np.isfinite(o))):
            exclusions.append({
                "caseId": case.get("caseId"),
                "outcomeId": case.get("outcomeId"),
                "reason": "nonfinite_draw",
            })
            continue
        diff = float(np.max(np.abs((r + o) - g)))
        max_game_diff = max(max_game_diff, diff)
        if diff > 1e-9:
            exclusions.append({
                "caseId": case.get("caseId"),
                "outcomeId": case.get("outcomeId"),
                "reason": "exposure_identity_mismatch",
                "detail": f"maxAbs(reg+ot-game)={diff}",
            })
            continue
        row = accepted
        game[row] = g
        regulation[row] = r
        overtime[row] = o
        overtime_flag[row] = (o > 0.0).astype(np.uint8)
        fallback_flag[row] = np.asarray(
            fixture.get("fallbackFlags") or [False] * draw_count,
            dtype=np.uint8,
        )
        case_ids.append(str(case.get("caseId")))
        outcome_ids.append(str(case.get("outcomeId")))
        target_dates.append(str(case.get("targetDate", ""))[:10])
        origins.append(str(case.get("origin", "")))
        player_ids.append(str(case.get("playerId", "")))
        game_ids.append(str(case.get("gameId", "")))
        seeds.append(seed)
        accepted += 1
        max_reg = max(max_reg, float(np.max(r)))
        max_ot = max(max_ot, float(np.max(o)))
        ot_draws += int(np.sum(o > 0.0))
        fallback_draws += int(np.sum(np.asarray(
            fixture.get("fallbackFlags") or [False] * draw_count,
            dtype=bool,
        )))
        if progress_every and accepted and accepted % progress_every == 0:
            elapsed = time.perf_counter() - started
            print(
                f"    exposure {accepted}/{n_cases} "
                f"({elapsed:.1f}s, {accepted / max(elapsed, 1e-9):.1f}/s)",
                flush=True,
            )
    # Truncate to accepted rows.  Excluded rows are never represented as
    # fabricated zero-minute or fallback exposure.
    arrays = {
        "caseId": np.asarray(case_ids, dtype="U"),
        "outcomeId": np.asarray(outcome_ids, dtype="U"),
        "targetDate": np.asarray(target_dates, dtype="U"),
        "origin": np.asarray(origins, dtype="U"),
        "playerId": np.asarray(player_ids, dtype="U"),
        "gameId": np.asarray(game_ids, dtype="U"),
        "fold": np.full(accepted, int(fold_spec["fold"]), dtype=np.int16),
        "seed": np.asarray(seeds, dtype=np.uint64),
        "drawCount": np.asarray(draw_count, dtype=np.int32),
        "gameMinutes": game[:accepted],
        "regulationMinutes": regulation[:accepted],
        "overtimeMinutes": overtime[:accepted],
        "overtimeFlag": overtime_flag[:accepted],
        "fallbackFlag": fallback_flag[:accepted],
    }
    candidate._predict_quantiles = original_predict_quantiles
    elapsed = time.perf_counter() - started
    return {
        "arrays": arrays,
        "accepted": accepted,
        "candidateValidationCases": n_cases,
        "statusOverridesExcluded": status_overrides,
        "exclusions": exclusions,
        "seedDerived": seed_derived,
        "maxAbsRegulationPlusOvertimeMinusGame": max_game_diff,
        "maxRegulationMinutes": max_reg,
        "maxOvertimeMinutes": max_ot,
        "overtimeDrawCount": ot_draws,
        "fallbackDrawCount": fallback_draws,
        "batchHead": batch_meta,
        "elapsedSeconds": elapsed,
    }


def _validate_exposure_arrays(arrays: dict, *, draw_count: int,
                              fold: int, window: tuple[str, str],
                              static_cutoff: str) -> dict:
    n = int(arrays["caseId"].shape[0])
    errors = []
    for name, shape in (
        ("gameMinutes", (n, draw_count)),
        ("regulationMinutes", (n, draw_count)),
        ("overtimeMinutes", (n, draw_count)),
        ("overtimeFlag", (n, draw_count)),
        ("fallbackFlag", (n, draw_count)),
    ):
        if tuple(arrays[name].shape) != shape:
            errors.append(f"{name} shape {arrays[name].shape} != {shape}")
    if len(set(arrays["caseId"].tolist())) != n:
        errors.append("duplicate caseId")
    if not np.all(arrays["fold"] == fold):
        errors.append("fold array value mismatch")
    target = arrays["targetDate"]
    if n and (np.any(target < window[0]) or np.any(target > window[1])):
        errors.append("targetDate outside validation window")
    for name in ("gameMinutes", "regulationMinutes", "overtimeMinutes"):
        values = arrays[name]
        if not np.all(np.isfinite(values)):
            errors.append(f"{name} contains nonfinite values")
        if np.any(values < 0):
            errors.append(f"{name} contains negative values")
    if np.any(arrays["overtimeFlag"] != (arrays["overtimeMinutes"] > 0).astype(np.uint8)):
        errors.append("overtimeFlag disagrees with overtimeMinutes")
    identity_diff = (np.abs(arrays["regulationMinutes"]
                            + arrays["overtimeMinutes"]
                            - arrays["gameMinutes"])
                     if n else np.zeros(0, dtype=float))
    max_identity_diff = float(identity_diff.max()) if n else 0.0
    if np.any(identity_diff > 1e-9):
        errors.append("game/regulation/overtime identity exceeds 1e-9 tolerance")
    # Every accepted origin must be strictly after the static fit cutoff.
    cutoff_dt = replay.parse_timestamp(static_cutoff)
    if n:
        origins = arrays["origin"].tolist()
        if any(replay.parse_timestamp(o) <= cutoff_dt for o in origins):
            errors.append("accepted validation origin not after static fit cutoff")
    return {
        "valid": not errors,
        "errors": errors,
        "rowCount": n,
        "drawCount": int(draw_count),
        "maxAbsRegulationPlusOvertimeMinusGame": max_identity_diff,
        "caseIdSha256": hashlib.sha256(
            "\n".join(arrays["caseId"].tolist()).encode("utf-8")).hexdigest(),
        "outcomeIdSha256": hashlib.sha256(
            "\n".join(arrays["outcomeId"].tolist()).encode("utf-8")).hexdigest(),
    }


def _write_npz(path: Path, arrays: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return _file_record(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/eval/20261227/v2-diagnostic-full"))
    parser.add_argument("--db", type=Path,
                        default=Path("data/player-projections.sqlite3"))
    parser.add_argument("--out", type=Path,
                        default=Path("data/eval/20261227/minutes-oof"))
    parser.add_argument("--report", type=Path,
                        default=Path("implementation/evaluation-run-20261227/minutes-oof-report.md"))
    parser.add_argument("--folds", default="1,2,3,4,5,6")
    parser.add_argument("--draw-count", type=int, default=320)
    parser.add_argument("--scoring", default="primary")
    parser.add_argument("--allow-provisional", action="store_true",
                        help="allow provisional-unverified-discipline labels (diagnostic only)")
    parser.add_argument("--limit-validation-cases", type=int, default=None)
    parser.add_argument("--no-save-artifacts", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="reuse existing fold_<n>/minutes_predictions.npz and predictions_index.json")
    parser.add_argument("--include-diagnostic", action="store_true",
                        help="also fit/emit the separate already-inspected reserved_diagnostic block")
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args(argv)

    started_all = time.perf_counter()
    timings = {}
    command = " ".join([Path(sys.executable).as_posix()] + sys.argv)
    requested_folds = [int(item.strip()) for item in str(args.folds).split(",")
                       if item.strip()]
    scoring = mo._scoring_config(args.scoring)
    require_authoritative = not args.allow_provisional
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[load] dataset={args.dataset}", flush=True)
    dataset = mf.read_feature_dataset(args.dataset)
    cases = dataset["cases"]
    outcomes = dataset["outcomes"]
    manifest = dataset["manifest"] or {}
    # Convert per-case feature lists to compact float32 arrays.  Values came
    # from the float32 feature matrix, so this is lossless, and it keeps a
    # full-dataset fit from consuming several gigabytes of Python object heap.
    for case in cases:
        features = case.get("features")
        if isinstance(features, (list, tuple)):
            case["features"] = np.asarray(
                [np.nan if value is None else value for value in features],
                dtype=np.float32,
            )
        case.pop("missingness", None)
    dataset.pop("features", None)
    dataset.pop("missingness", None)
    gc.collect()
    timings["load_dataset_seconds"] = time.perf_counter() - t0
    print(f"[load] cases={len(cases)} outcomes={len(outcomes)} "
          f"({timings['load_dataset_seconds']:.1f}s)", flush=True)

    rolling_folds = {
        int(block["fold"]): block
        for block in (manifest.get("rollingFolds") or [])
    }
    missing_folds = [fold for fold in requested_folds if fold not in rolling_folds]
    if missing_folds:
        raise ValueError(f"folds not present in manifest: {missing_folds}")

    t0 = time.perf_counter()
    print(f"[targets] db={args.db} (read-only)", flush=True)
    targets = mm.extract_regulation_targets(args.db)
    target_summary = mm.summarize_regulation_targets(targets)
    timings["extract_targets_seconds"] = time.perf_counter() - t0
    print(f"[targets] rows={len(targets)} "
          f"verified={target_summary['verifiedRegulationRows']} "
          f"coverage={target_summary['verifiedRegulationCoverage']:.6f} "
          f"({timings['extract_targets_seconds']:.1f}s)", flush=True)

    t0 = time.perf_counter()
    classification = mo.classify_minutes_training_outcomes(
        outcomes,
        scoring_weights=scoring["weights"],
        require_authoritative=require_authoritative,
    )
    eligible = classification["eligible"]
    eligible_augmented = mm.attach_targets_to_outcomes(eligible, targets)
    eligible_with_target = sum(
        1 for outcome in eligible_augmented.values()
        if isinstance(outcome.get("minutesTarget"), dict)
    )
    timings["classify_outcomes_seconds"] = time.perf_counter() - t0
    print(f"[classify] eligible={len(eligible)} "
          f"withTarget={eligible_with_target} "
          f"counts={classification['counts']} "
          f"({timings['classify_outcomes_seconds']:.1f}s)", flush=True)
    classification_counts = dict(classification["counts"])
    del classification
    del eligible
    del targets
    del outcomes
    dataset.pop("outcomes", None)
    gc.collect()

    cases_by_outcome = defaultdict(list)
    for case in cases:
        cases_by_outcome[str(case.get("outcomeId"))].append(case)

    fold_records = {}
    fold_arrays = {}
    all_timings = {}
    for fold in requested_folds:
        block = rolling_folds[fold]
        fold_spec = _fold_spec(block)
        fold_dir = args.out / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        existing_npz = fold_dir / "minutes_predictions.npz"
        existing_index = fold_dir / "predictions_index.json"
        if args.resume and existing_npz.exists() and existing_index.exists():
            record = json.loads(existing_index.read_text(encoding="utf-8"))
            with np.load(existing_npz, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            resumed_validation = _validate_exposure_arrays(
                arrays,
                draw_count=args.draw_count,
                fold=fold,
                window=(record["validationStart"], record["validationEnd"]),
                static_cutoff=record["staticFitCutoff"],
            )
            if not resumed_validation["valid"]:
                raise ValueError(
                    f"fold {fold}: resumed exposure validation failed: "
                    f"{resumed_validation['errors']}")
            fold_records[fold] = record
            fold_arrays[fold] = arrays
            all_timings[f"fold_{fold}"] = {
                "fitSeconds": record["training"].get("fitSeconds"),
                "exposureSeconds": record["validation"].get("exposuresSeconds"),
                "artifactSeconds": (record.get("artifact") or {}).get("seconds"),
                "totalSeconds": None,
                "resumedFromExisting": True,
            }
            print(
                f"[fold {fold}] resumed existing exposure file "
                f"({record['validation']['acceptedExposureCases']} cases) -> "
                f"{existing_npz}",
                flush=True,
            )
            continue
        validation_start = fold_spec["validationStart"]
        validation_end = fold_spec["validationEnd"]
        validation_cases = [
            case for case in cases
            if validation_start <= str(case.get("targetDate", ""))[:10]
            <= validation_end
        ]
        cutoff_info = _static_cutoff(block, validation_cases)
        static_cutoff = cutoff_info["staticFitCutoff"]
        static_cutoff_dt = replay.parse_timestamp(static_cutoff)
        conservative_date = cutoff_info["conservativeTrainingTargetDate"]
        print(
            f"[fold {fold}] validationCases={len(validation_cases)} "
            f"window={validation_start}..{validation_end} "
            f"earliestOrigin={cutoff_info['earliestValidationOrigin']} "
            f"staticCutoff={static_cutoff} "
            f"conservativeTargetDate={conservative_date}",
            flush=True,
        )
        fold_t0 = time.perf_counter()
        membership = _training_membership(
            fold_block=block,
            eligible_outcomes=eligible_augmented,
            cases_by_outcome=cases_by_outcome,
            conservative_target_date=conservative_date,
            static_cutoff_dt=static_cutoff_dt,
        )
        training_cases = membership["trainingCases"]
        training_outcomes = membership["trainingOutcomes"]
        training_weights = membership["trainingWeights"]
        if not training_cases:
            raise ValueError(f"fold {fold}: no earlier training cases")
        # Exact overlap/cutoff checks before any fit.
        training_outcome_ids = set(training_outcomes)
        validation_outcome_ids = {str(c.get("outcomeId")) for c in validation_cases}
        overlap = sorted(training_outcome_ids & validation_outcome_ids)
        if overlap:
            raise ValueError(
                f"fold {fold}: training/validation outcome overlap {overlap[:5]}")
        if any(str(o.get("targetDate", ""))[:10] > conservative_date
               for o in training_outcomes.values()):
            raise ValueError(f"fold {fold}: training label after conservative date")
        if any(str(c.get("targetDate", ""))[:10] > conservative_date
               for c in training_cases):
            raise ValueError(f"fold {fold}: training case after conservative date")
        # Count removals relative to legacy trainEnd for the report.
        legacy_train_end = cutoff_info["legacyTrainEnd"]
        raw_outcomes_legacy = [
            oid for oid, outcome in eligible_augmented.items()
            if str(outcome.get("targetDate", ""))[:10] <= legacy_train_end
        ]
        raw_cases_legacy = [
            case for case in cases
            if str(case.get("targetDate", ""))[:10] <= legacy_train_end
            and str(case.get("outcomeId")) in eligible_augmented
        ]
        removed_outcomes = sorted(set(raw_outcomes_legacy) - training_outcome_ids)
        removed_cases = [
            case for case in raw_cases_legacy
            if str(case.get("outcomeId")) not in training_outcome_ids
        ]
        removed_reasons = Counter()
        for oid in removed_outcomes:
            day = str(eligible_augmented[oid].get("targetDate", ""))[:10]
            if day == str(static_cutoff_dt.date()):
                removed_reasons["static_cutoff_day_conservatively_removed"] += 1
            elif day > str(static_cutoff_dt.date()):
                removed_reasons["after_static_fit_cutoff"] += 1
            else:
                removed_reasons["other"] += 1
        print(
            f"[fold {fold}] trainCases={len(training_cases)} "
            f"trainOutcomes={len(training_outcomes)} "
            f"outcomesWithoutCases={len(membership['outcomesWithoutCases'])} "
            f"removedOutcomesVsLegacy={len(removed_outcomes)} "
            f"removedCasesVsLegacy={len(removed_cases)}",
            flush=True,
        )
        fit_metadata = {
            "scoringVersion": scoring["scoringVersion"],
            "scoringSource": "diagnostic_legacy_fold_fit",
            "featureLevel": mm.FEATURE_LEVEL,
            "input": str(args.dataset),
            "fold": fold,
            "foldLabel": f"fold_{fold}",
            "legacyTrainEnd": legacy_train_end,
            "staticFitCutoff": static_cutoff,
            "earliestValidationOrigin": cutoff_info["earliestValidationOrigin"],
            "conservativeTrainingTargetDate": conservative_date,
            "evidenceKind": "retrospective_diagnostic_legacy_fold",
            "requireAuthoritativeLabels": bool(require_authoritative),
            "inputsNeverUsed": [
                "target_game_actual_minutes",
                "target_game_actual_starter",
                "target_game_margin",
                "future_injury_or_availability",
                "outcome_box_score",
            ],
        }
        t0 = time.perf_counter()
        print(f"[fold {fold}] fitting default boosted minutes head...", flush=True)
        candidate, pre = _fit_candidate(
            training_cases=training_cases,
            training_outcomes=training_outcomes,
            training_weights=training_weights,
            static_cutoff=static_cutoff,
            scoring=scoring,
            fit_metadata=fit_metadata,
        )
        fit_seconds = time.perf_counter() - t0
        fit_manifest = candidate.fit_manifest
        # Independent consumer-evidence validation at the earliest origin.
        replay.validate_fit_manifest(
            fit_manifest,
            origin=cutoff_info["earliestValidationOrigin"],
            fold=fold_spec,
            context=f"fold {fold} minutes fit manifest",
        )
        replay.validate_information_cutoff(
            fit_manifest["fitInformationCutoff"],
            origin=cutoff_info["earliestValidationOrigin"],
            label="fitInformationCutoff",
            fold=fold_spec,
            context=f"fold {fold} minutes fit cutoff",
        )
        training_outcome_ids_used = set(fit_manifest.get("trainingOutcomeIds") or [])
        if training_outcome_ids_used & validation_outcome_ids:
            raise ValueError(f"fold {fold}: fit manifest overlaps validation outcomes")
        print(
            f"[fold {fold}] fit done in {fit_seconds:.1f}s "
            f"usedOutcomes={candidate.training_summary.get('distinctOutcomesUsed')} "
            f"rowsUsed={candidate.training_summary.get('rowsUsed')} "
            f"targetMode={candidate.target_mode}",
            flush=True,
        )

        t0 = time.perf_counter()
        print(f"[fold {fold}] generating {args.draw_count}-draw exposures "
              f"for validation cases...", flush=True)
        exposure = _predict_fold_exposures(
            candidate=candidate,
            validation_cases=validation_cases,
            fold_spec=fold_spec,
            draw_count=args.draw_count,
            status_overrides=0,
            limit=args.limit_validation_cases,
        )
        exposure_seconds = time.perf_counter() - t0
        arrays = exposure["arrays"]
        array_validation = _validate_exposure_arrays(
            arrays,
            draw_count=args.draw_count,
            fold=fold,
            window=(validation_start, validation_end),
            static_cutoff=static_cutoff,
        )
        if not array_validation["valid"]:
            raise ValueError(
                f"fold {fold}: exposure array validation failed: "
                f"{array_validation['errors']}")
        npz_path = fold_dir / "minutes_predictions.npz"
        npz_record = _write_npz(npz_path, arrays)
        fold_arrays[fold] = arrays
        print(
            f"[fold {fold}] exposures accepted={exposure['accepted']}/"
            f"{exposure['candidateValidationCases']} "
            f"excluded={len(exposure['exclusions'])} "
            f"({exposure_seconds:.1f}s) -> {npz_path}",
            flush=True,
        )

        artifact_record = None
        artifact_dir = fold_dir / "artifact"
        if not args.no_save_artifacts:
            t0 = time.perf_counter()
            saved = mm.save_minutes_artifact(
                artifact_dir, candidate, scoring_version=scoring["scoringVersion"])
            artifact_files = {}
            for name in ("manifest.json", "payload.json", "arrays.npz"):
                item = artifact_dir / name
                if item.exists():
                    artifact_files[name] = _file_record(item)
            artifact_record = {
                "directory": str(artifact_dir),
                "arrayCount": saved["arrayCount"],
                "artifactManifestSha256": saved["manifest"].get("manifestSha256"),
                "files": artifact_files,
                "seconds": time.perf_counter() - t0,
            }
        fold_record = {
            "fold": fold,
            "legacyTrainEnd": legacy_train_end,
            "validationStart": validation_start,
            "validationEnd": validation_end,
            "earliestValidationOrigin": cutoff_info["earliestValidationOrigin"],
            "staticFitCutoff": static_cutoff,
            "staticFitCutoffResolved": cutoff_info["staticFitCutoffResolved"],
            "conservativeTrainingTargetDate": conservative_date,
            "training": {
                "cases": len(training_cases),
                "outcomes": len(training_outcomes),
                "outcomesWithoutCases": len(membership["outcomesWithoutCases"]),
                "casesDroppedForOriginAtOrAfterCutoff":
                    membership["casesDroppedForOriginAtOrAfterCutoff"],
                "removedOutcomesVsLegacyTrainWindow": len(removed_outcomes),
                "removedCasesVsLegacyTrainWindow": len(removed_cases),
                "removedOutcomeReasons": dict(removed_reasons),
                "fitManifestTrainingOutcomeCount":
                    len(fit_manifest.get("trainingOutcomeIds") or []),
                "fitManifestTrainingOutcomeDateRange":
                    fit_manifest.get("trainingOutcomeDateRange"),
                "fitManifestMaxInputAvailability":
                    fit_manifest.get("maxInputAvailability"),
                "targetSummary": pre["summary"],
                "candidateTrainingSummary": candidate.training_summary,
                "fitSeconds": fit_seconds,
            },
            "validation": {
                "caseCount": len(validation_cases),
                "outcomeCount": len(validation_outcome_ids),
                "acceptedExposureCases": exposure["accepted"],
                "excludedCaseCount": len(exposure["exclusions"]),
                "statusOverridesExcluded": exposure["statusOverridesExcluded"],
                "exclusions": exposure["exclusions"],
                "seedDerivedCount": exposure["seedDerived"],
                "drawCount": args.draw_count,
                "exposuresSeconds": exposure_seconds,
                "overtimeDrawCount": exposure["overtimeDrawCount"],
                "fallbackDrawCount": exposure["fallbackDrawCount"],
                "batchHead": exposure.get("batchHead"),
                "maxAbsRegulationPlusOvertimeMinusGame":
                    exposure["maxAbsRegulationPlusOvertimeMinusGame"],
                "maxRegulationMinutes": exposure["maxRegulationMinutes"],
                "maxOvertimeMinutes": exposure["maxOvertimeMinutes"],
            },
            "arrays": {
                "path": str(npz_path),
                "file": npz_record,
                "validation": array_validation,
                "schema": {
                    "caseId": "unicode [N]",
                    "outcomeId": "unicode [N]",
                    "targetDate": "unicode [N] YYYY-MM-DD",
                    "origin": "unicode [N] ISO",
                    "playerId": "unicode [N]",
                    "gameId": "unicode [N]",
                    "fold": "int16 [N]",
                    "seed": "uint64 [N] case seed used",
                    "drawCount": "int32 scalar",
                    "gameMinutes": "float64 [N,320]",
                    "regulationMinutes": "float64 [N,320]",
                    "overtimeMinutes": "float64 [N,320]",
                    "overtimeFlag": "uint8 [N,320] (OT > 0)",
                    "fallbackFlag": "uint8 [N,320]",
                },
            },
            "artifact": artifact_record,
        }
        fold_records[fold] = fold_record
        _write_json(fold_dir / "predictions_index.json", fold_record)
        all_timings[f"fold_{fold}"] = {
            "fitSeconds": fit_seconds,
            "exposureSeconds": exposure_seconds,
            "artifactSeconds": (artifact_record or {}).get("seconds"),
            "totalSeconds": time.perf_counter() - fold_t0,
        }
        print(
            f"[fold {fold}] complete ({all_timings[f'fold_{fold}']['totalSeconds']:.1f}s)",
            flush=True,
        )

    diagnostic_record = None
    if args.include_diagnostic:
        diag_start, diag_end = "2026-12-01", "2026-12-15"
        diag_cases = [
            case for case in cases
            if diag_start <= str(case.get("targetDate", ""))[:10] <= diag_end
        ]
        diag_block = {
            "fold": 0,
            "trainEnd": "2026-11-30",
            "validationStart": diag_start,
            "validationEnd": diag_end,
        }
        diag_spec = _fold_spec(diag_block)
        diag_cutoff_info = _static_cutoff(diag_block, diag_cases)
        diag_static_cutoff = diag_cutoff_info["staticFitCutoff"]
        expected_diag_cutoff = "2026-11-24T11:59:59.999999+00:00"
        if (replay.parse_timestamp(diag_static_cutoff)
                != replay.parse_timestamp(expected_diag_cutoff)):
            raise ValueError(
                "reserved_diagnostic cutoff mismatch: "
                f"{diag_static_cutoff} != {expected_diag_cutoff}")
        diag_conservative = diag_cutoff_info["conservativeTrainingTargetDate"]
        diag_static_dt = replay.parse_timestamp(diag_static_cutoff)
        diag_dir = args.out / "diagnostic"
        diag_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[diagnostic] validationCases={len(diag_cases)} "
            f"window={diag_start}..{diag_end} "
            f"earliestOrigin={diag_cutoff_info['earliestValidationOrigin']} "
            f"staticCutoff={diag_static_cutoff} "
            f"conservativeTargetDate={diag_conservative}",
            flush=True,
        )
        diag_t0 = time.perf_counter()
        diag_membership = _training_membership(
            fold_block=diag_block,
            eligible_outcomes=eligible_augmented,
            cases_by_outcome=cases_by_outcome,
            conservative_target_date=diag_conservative,
            static_cutoff_dt=diag_static_dt,
        )
        diag_training_cases = diag_membership["trainingCases"]
        diag_training_outcomes = diag_membership["trainingOutcomes"]
        diag_training_weights = diag_membership["trainingWeights"]
        diag_validation_outcome_ids = {
            str(case.get("outcomeId")) for case in diag_cases
        }
        diag_overlap = sorted(
            set(diag_training_outcomes) & diag_validation_outcome_ids)
        if diag_overlap:
            raise ValueError(
                "reserved_diagnostic training/validation outcome overlap: "
                f"{diag_overlap[:5]}")
        diag_metadata = {
            "scoringVersion": scoring["scoringVersion"],
            "scoringSource": "diagnostic_legacy_fold_fit",
            "featureLevel": mm.FEATURE_LEVEL,
            "input": str(args.dataset),
            "fold": None,
            "foldLabel": "reserved_diagnostic",
            "legacyTrainEnd": "2026-11-30",
            "staticFitCutoff": diag_static_cutoff,
            "earliestValidationOrigin":
                diag_cutoff_info["earliestValidationOrigin"],
            "conservativeTrainingTargetDate": diag_conservative,
            "evidenceKind":
                "retrospective_diagnostic_reserved_split_already_inspected",
            "requireAuthoritativeLabels": bool(require_authoritative),
            "inputsNeverUsed": [
                "target_game_actual_minutes",
                "target_game_actual_starter",
                "target_game_margin",
                "future_injury_or_availability",
                "outcome_box_score",
            ],
        }
        print("[diagnostic] fitting default boosted minutes head...", flush=True)
        diag_candidate, diag_pre = _fit_candidate(
            training_cases=diag_training_cases,
            training_outcomes=diag_training_outcomes,
            training_weights=diag_training_weights,
            static_cutoff=diag_static_cutoff,
            scoring=scoring,
            fit_metadata=diag_metadata,
        )
        diag_fit_seconds = time.perf_counter() - diag_t0
        diag_fit_manifest = diag_candidate.fit_manifest
        replay.validate_fit_manifest(
            diag_fit_manifest,
            origin=diag_cutoff_info["earliestValidationOrigin"],
            fold=diag_spec,
            context="reserved_diagnostic minutes fit manifest",
        )
        replay.validate_information_cutoff(
            diag_fit_manifest["fitInformationCutoff"],
            origin=diag_cutoff_info["earliestValidationOrigin"],
            label="fitInformationCutoff",
            fold=diag_spec,
            context="reserved_diagnostic minutes fit cutoff",
        )
        print(
            f"[diagnostic] fit done in {diag_fit_seconds:.1f}s "
            f"usedOutcomes={diag_candidate.training_summary.get('distinctOutcomesUsed')} "
            f"rowsUsed={diag_candidate.training_summary.get('rowsUsed')}",
            flush=True,
        )
        diag_exposure = _predict_fold_exposures(
            candidate=diag_candidate,
            validation_cases=diag_cases,
            fold_spec=diag_spec,
            draw_count=args.draw_count,
            status_overrides=0,
            limit=args.limit_validation_cases,
        )
        diag_arrays = diag_exposure["arrays"]
        diag_validation = _validate_exposure_arrays(
            diag_arrays,
            draw_count=args.draw_count,
            fold=0,
            window=(diag_start, diag_end),
            static_cutoff=diag_static_cutoff,
        )
        if not diag_validation["valid"]:
            raise ValueError(
                "reserved_diagnostic exposure validation failed: "
                f"{diag_validation['errors']}")
        diag_npz = diag_dir / "minutes_predictions.npz"
        diag_npz_record = _write_npz(diag_npz, diag_arrays)
        diag_artifact_record = None
        if not args.no_save_artifacts:
            diag_artifact_dir = diag_dir / "artifact"
            diag_saved = mm.save_minutes_artifact(
                diag_artifact_dir, diag_candidate,
                scoring_version=scoring["scoringVersion"])
            diag_artifact_files = {}
            for name in ("manifest.json", "payload.json", "arrays.npz"):
                item = diag_artifact_dir / name
                if item.exists():
                    diag_artifact_files[name] = _file_record(item)
            diag_artifact_record = {
                "directory": str(diag_artifact_dir),
                "arrayCount": diag_saved["arrayCount"],
                "artifactManifestSha256":
                    diag_saved["manifest"].get("manifestSha256"),
                "files": diag_artifact_files,
                "seconds": time.perf_counter() - diag_t0 - diag_fit_seconds,
            }
        diagnostic_record = {
            "splitName": "reserved_diagnostic",
            "fold": 0,
            "label": (
                "already-inspected development diagnostic (not an untouched "
                "holdout; kept separate from folds 1-6)"),
            "validationStart": diag_start,
            "validationEnd": diag_end,
            "earliestValidationOrigin":
                diag_cutoff_info["earliestValidationOrigin"],
            "staticFitCutoff": diag_static_cutoff,
            "staticFitCutoffResolved": diag_cutoff_info["staticFitCutoffResolved"],
            "conservativeTrainingTargetDate": diag_conservative,
            "trainEndConstraint": "2026-11-30",
            "training": {
                "cases": len(diag_training_cases),
                "outcomes": len(diag_training_outcomes),
                "outcomesWithoutCases": len(diag_membership["outcomesWithoutCases"]),
                "fitManifestTrainingOutcomeCount":
                    len(diag_fit_manifest.get("trainingOutcomeIds") or []),
                "fitManifestTrainingOutcomeDateRange":
                    diag_fit_manifest.get("trainingOutcomeDateRange"),
                "targetSummary": diag_pre["summary"],
                "candidateTrainingSummary": diag_candidate.training_summary,
                "fitSeconds": diag_fit_seconds,
            },
            "validation": {
                "caseCount": len(diag_cases),
                "outcomeCount": len(diag_validation_outcome_ids),
                "acceptedExposureCases": diag_exposure["accepted"],
                "excludedCaseCount": len(diag_exposure["exclusions"]),
                "statusOverridesExcluded":
                    diag_exposure["statusOverridesExcluded"],
                "exclusions": diag_exposure["exclusions"],
                "seedDerivedCount": diag_exposure["seedDerived"],
                "drawCount": args.draw_count,
                "exposuresSeconds": diag_exposure["elapsedSeconds"],
                "overtimeDrawCount": diag_exposure["overtimeDrawCount"],
                "fallbackDrawCount": diag_exposure["fallbackDrawCount"],
                "batchHead": diag_exposure.get("batchHead"),
                "maxAbsRegulationPlusOvertimeMinusGame":
                    diag_exposure["maxAbsRegulationPlusOvertimeMinusGame"],
                "maxRegulationMinutes": diag_exposure["maxRegulationMinutes"],
                "maxOvertimeMinutes": diag_exposure["maxOvertimeMinutes"],
            },
            "arrays": {
                "path": str(diag_npz),
                "file": diag_npz_record,
                "validation": diag_validation,
            },
            "artifact": diag_artifact_record,
        }
        _write_json(diag_dir / "predictions_index.json", diagnostic_record)
        print(
            f"[diagnostic] accepted={diag_exposure['accepted']}/"
            f"{len(diag_cases)} excluded="
            f"{len(diag_exposure['exclusions'])} -> {diag_npz}",
            flush=True,
        )

    # Release the full case/label working set before materializing the
    # combined float64 exposure file.
    del cases
    del cases_by_outcome
    del eligible_augmented
    del dataset
    if "training_outcomes" in locals():
        del training_outcomes
    if "training_cases" in locals():
        del training_cases
    gc.collect()
    # Combined exposure file for downstream counts/shooting composers.
    if fold_arrays:
        combined = {}
        keys = list(next(iter(fold_arrays.values())).keys())
        for key in keys:
            values = [fold_arrays[fold][key] for fold in requested_folds
                      if fold in fold_arrays]
            if key in ("drawCount",):
                combined[key] = values[0]
            else:
                combined[key] = np.concatenate(values, axis=0)
        combined_path = args.out / "exposure_fixtures.npz"
        combined_record = _write_npz(combined_path, combined)
        slices = {}
        offset = 0
        for fold in requested_folds:
            if fold not in fold_arrays:
                continue
            count = int(fold_arrays[fold]["caseId"].shape[0])
            slices[str(fold)] = {"start": offset, "end": offset + count, "count": count}
            offset += count
        combined_validation = {
            "rowCount": int(combined["caseId"].shape[0]),
            "drawCount": args.draw_count,
            "caseIdUnique": len(set(combined["caseId"].tolist()))
            == int(combined["caseId"].shape[0]),
            "foldSlices": slices,
        }
        _write_json(args.out / "exposure_fixtures_index.json", {
            "schemaVersion": "minutes-oof-exposure-v1",
            "note": "Retrospective diagnostic shared exposure draws; not authoritative.",
            "path": str(combined_path),
            "file": combined_record,
            "arrays": {
                "caseId": "unicode [N]",
                "outcomeId": "unicode [N]",
                "targetDate": "unicode [N] YYYY-MM-DD",
                "origin": "unicode [N] ISO",
                "playerId": "unicode [N]",
                "gameId": "unicode [N]",
                "fold": "int16 [N]",
                "seed": "uint64 [N]",
                "drawCount": "int32 scalar",
                "gameMinutes": "float64 [N,320]",
                "regulationMinutes": "float64 [N,320]",
                "overtimeMinutes": "float64 [N,320]",
                "overtimeFlag": "uint8 [N,320] (OT > 0)",
                "fallbackFlag": "uint8 [N,320]",
            },
            "validation": combined_validation,
            "folds": {
                str(fold): {
                    "legacyTrainEnd": fold_records[fold]["legacyTrainEnd"],
                    "staticFitCutoff": fold_records[fold]["staticFitCutoff"],
                    "conservativeTrainingTargetDate":
                        fold_records[fold]["conservativeTrainingTargetDate"],
                    "validationStart": fold_records[fold]["validationStart"],
                    "validationEnd": fold_records[fold]["validationEnd"],
                    "acceptedExposureCases":
                        fold_records[fold]["validation"]["acceptedExposureCases"],
                    "perFoldPath": fold_records[fold]["arrays"]["path"],
                    "perFoldSha256":
                        fold_records[fold]["arrays"]["file"]["sha256"],
                }
                for fold in requested_folds if fold in fold_records
            },
            "performance": {
                "producer": str(Path(__file__)),
                "command": command,
                "moduleVersion": mm.MODULE_VERSION,
                "featureVersion": mf.FEATURE_VERSION,
            },
        })
    else:
        combined_record = None

    timings["total_seconds"] = time.perf_counter() - started_all
    timings["folds"] = all_timings

    # Dataset/source hashes (records only; source files untouched).
    source_files = {}
    for name in ("cases.jsonl.gz", "outcomes.jsonl.gz", "features.npz",
                 "manifest.json"):
        item = args.dataset / name
        if item.exists():
            source_files[name] = _file_record(item)
    source_files["player-projections.sqlite3"] = _file_record(args.db)

    output_files = {}
    for path in sorted(args.out.rglob("*")):
        if path.is_file() and path.name != "sha256sums.txt":
            output_files[path.relative_to(args.out).as_posix()] = _file_record(path)
    manifest_payload = {
        "manifestVersion": "minutes-oof-diagnostic-1",
        "status": "retrospective_diagnostic_legacy_fold_exposures",
        "authoritative": False,
        "activation": False,
        "note": (
            "Corrected minutes-oof-fit failed closed on this dataset. Results "
            "are retrospective diagnostic only, use current-feature cases "
            "without corrected per-case inputProvenance, and must not be used "
            "for claims of authoritative or activated performance."
        ),
        "command": command,
        "python": sys.executable,
        "moduleVersions": {
            "ml_minutes": mm.MODULE_VERSION,
            "ml_minutes_oof": mo.OOF_MODULE_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "datasetVersion": manifest.get("datasetVersion"),
            "splitManifestVersion": manifest.get("splitManifestVersion"),
        },
        "source": {
            "dataset": str(args.dataset),
            "database": str(args.db),
            "files": source_files,
        },
        "targetExtraction": target_summary,
        "outcomeClassification": {
            "requireAuthoritative": bool(require_authoritative),
            "counts": classification_counts,
            "eligibleWithMinutesTarget": eligible_with_target,
            "scoringVersion": scoring["scoringVersion"],
        },
        "config": {
            "folds": requested_folds,
            "drawCount": args.draw_count,
            "quantiles": list(mm.DEFAULT_QUANTILES),
            "hgbSettings": dict(mm.HGB_BASE_SETTINGS),
            "scoring": scoring["option"],
            "limitValidationCases": args.limit_validation_cases,
            "includeDiagnostic": bool(args.include_diagnostic),
            "trainingRule": (
                "static fit cutoff strictly before earliest validation origin; "
                "training cases/outcomes conservatively restricted to "
                "targetDate <= static cutoff date - 1 day; authoritative "
                "verified-played outcomes only unless --allow-provisional"
            ),
        },
        "folds": {
            str(fold): {
                "legacyTrainEnd": fold_records[fold]["legacyTrainEnd"],
                "validationStart": fold_records[fold]["validationStart"],
                "validationEnd": fold_records[fold]["validationEnd"],
                "earliestValidationOrigin":
                    fold_records[fold]["earliestValidationOrigin"],
                "staticFitCutoff": fold_records[fold]["staticFitCutoff"],
                "conservativeTrainingTargetDate":
                    fold_records[fold]["conservativeTrainingTargetDate"],
                "trainingCases": fold_records[fold]["training"]["cases"],
                "trainingOutcomes": fold_records[fold]["training"]["outcomes"],
                "targetMode": fold_records[fold]["training"]
                    ["candidateTrainingSummary"].get("targetMode"),
                "validationCaseCount":
                    fold_records[fold]["validation"]["caseCount"],
                "acceptedExposureCases":
                    fold_records[fold]["validation"]["acceptedExposureCases"],
                "excludedCaseCount":
                    fold_records[fold]["validation"]["excludedCaseCount"],
                "perFoldNpz": fold_records[fold]["arrays"]["path"],
                "perFoldNpzSha256":
                    fold_records[fold]["arrays"]["file"]["sha256"],
                "artifact": fold_records[fold]["artifact"],
            }
            for fold in requested_folds if fold in fold_records
        },
        "combinedExposure": (
            {
                "path": str(args.out / "exposure_fixtures.npz"),
                "file": combined_record,
                "index": str(args.out / "exposure_fixtures_index.json"),
            } if combined_record else None
        ),
        "diagnostic": diagnostic_record,
        "timings": timings,
        "outputs": output_files,
    }
    _write_json(args.out / "manifest.json", manifest_payload)
    # Portable hash list over output files (manifest included).
    lines = []
    for path in sorted(args.out.rglob("*")):
        if path.is_file() and path.name != "sha256sums.txt":
            lines.append(
                f"{_sha256_file(path)}  {path.relative_to(args.out).as_posix()}")
    sha_path = args.out / "sha256sums.txt"
    sha_path.write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    if not args.skip_report:
        _write_report(args.report, manifest_payload, fold_records,
                      sha_path, args)
    print(f"[done] outputs={args.out} report={args.report} "
          f"total={timings['total_seconds']:.1f}s", flush=True)
    print(f"[done] combined={args.out / 'exposure_fixtures.npz'}", flush=True)
    return 0


def _write_report(path: Path, manifest: dict, fold_records: dict,
                  sha_path: Path, args) -> None:
    lines = []
    lines.append("# Earlier-fold minutes-head OOF diagnostic run (v2-diagnostic-full)")
    lines.append("")
    lines.append("**Status:** retrospective diagnostic only. Not authoritative, "
                 "not activated. The corrected `minutes-oof-fit` path failed "
                 "closed on this dataset, so these are legacy-API fold fits.")
    lines.append("")
    lines.append("## Exact command")
    lines.append("")
    lines.append("```bash")
    lines.append(f"PYTHONDONTWRITEBYTECODE=1 {manifest['command']}")
    lines.append("```")
    lines.append("")
    lines.append("## Why the corrected route failed closed")
    lines.append("")
    lines.append("- Dataset manifest `splitManifestVersion` is "
                 f"`{manifest['moduleVersions'].get('splitManifestVersion')}`, "
                 "not the corrected `pit-ml-split-manifest-3`.")
    lines.append("- Cases have no per-case `inputProvenance`; corrected training "
                 "membership classifies them as `missing_input_provenance`.")
    lines.append("- Rolling fold blocks have no corrected `fitManifest`.")
    lines.append("- No safety check was bypassed; results below use the legacy "
                 "lower-level fit/predict APIs instead.")
    lines.append("")
    lines.append("## Cutoff and exposure semantics used")
    lines.append("")
    lines.append("- Per fold, static fit cutoff = "
                 "min(earliest validation origin - 1 microsecond, legacy "
                 "trainEnd end-of-day - 1 microsecond).")
    lines.append("- Training labels/cases conservatively restricted to "
                 "`targetDate <= static cutoff date - 1 day`, so a label whose "
                 "target date equals the cutoff day is never used.")
    lines.append("- Training outcomes: authoritative verified-played only "
                 f"(requireAuthoritative={manifest['outcomeClassification']['requireAuthoritative']}); "
                 "targets extracted from the read-only main DB via "
                 "`ml_minutes.extract_regulation_targets`.")
    lines.append("- Validation: every case with targetDate in the fold window; "
                 "deterministic 320 draws from the shared-exposure "
                 "`predict_exposure` path using each case's own seed. "
                 "Status-override cases and any evidence-rejected case are "
                 "listed as exclusions, never fabricated.")
    lines.append("")
    lines.append("## Target extraction and label classification")
    lines.append("")
    ts = manifest["targetExtraction"]
    lines.append(f"- Appearance rows: {ts['totalAppearanceRows']}; played: "
                 f"{ts['playedAppearances']}; verified regulation: "
                 f"{ts['verifiedRegulationRows']}; fallback: "
                 f"{ts['fallbackRows']}.")
    lines.append(f"- Verified regulation coverage: "
                 f"{ts['verifiedRegulationCoverage']:.6f}; target mode: "
                 f"`{ts['targetMode']}`; fallback reasons: "
                 f"`{ts['fallbackReasons']}`.")
    lines.append(f"- Overtime rows: {ts['overtime'].get('rowsWithOvertime')} "
                 f"(rate {ts['overtime'].get('rate')}); max OT "
                 f"{ts['overtime'].get('maxOvertimeMinutes')} minutes.")
    lines.append(f"- Outcome classifier counts: "
                 f"`{manifest['outcomeClassification']['counts']}`; eligible "
                 f"with minutes target: "
                 f"{manifest['outcomeClassification']['eligibleWithMinutesTarget']}.")
    lines.append("")
    lines.append("## Per-fold results")
    lines.append("")
    lines.append("| Fold | legacy trainEnd | static fit cutoff | conservative target date | earliest validation origin | train cases | train outcomes | target mode | validation cases | accepted exposure cases | excluded |")
    lines.append("|---|---|---|---|---|---:|---:|---|---:|---:|---:|")
    for fold in manifest["config"]["folds"]:
        record = fold_records.get(fold)
        if not record:
            continue
        lines.append(
            f"| {fold} | {record['legacyTrainEnd']} | "
            f"`{record['staticFitCutoff']}` | "
            f"{record['conservativeTrainingTargetDate']} | "
            f"`{record['earliestValidationOrigin']}` | "
            f"{record['training']['cases']} | "
            f"{record['training']['outcomes']} | "
            f"{record['training']['candidateTrainingSummary'].get('targetMode')} | "
            f"{record['validation']['caseCount']} | "
            f"{record['validation']['acceptedExposureCases']} | "
            f"{record['validation']['excludedCaseCount']} |")
    lines.append("")
    diag = manifest.get("diagnostic")
    if diag:
        lines.append("## Reserved diagnostic block (already inspected; separate from folds 1-6)")
        lines.append("")
        lines.append(f"- Label: {diag.get('label')}.")
        lines.append(
            f"- Window: {diag.get('validationStart')}..{diag.get('validationEnd')}; "
            f"earliest validation origin `{diag.get('earliestValidationOrigin')}`.")
        lines.append(
            f"- Static fit cutoff `{diag.get('staticFitCutoff')}`; training "
            f"targetDate <= {diag.get('conservativeTrainingTargetDate')}.")
        lines.append(
            f"- Training cases/outcomes: "
            f"{diag['training']['cases']}/{diag['training']['outcomes']}; "
            f"target mode "
            f"{diag['training']['candidateTrainingSummary'].get('targetMode')}.")
        lines.append(
            f"- Validation cases accepted/excluded: "
            f"{diag['validation']['acceptedExposureCases']}/"
            f"{diag['validation']['excludedCaseCount']}; drawCount "
            f"{diag['validation']['drawCount']}; otDraws "
            f"{diag['validation']['overtimeDrawCount']}.")
        lines.append(
            f"- NPZ `{diag['arrays']['path']}`; sha256 "
            f"`{diag['arrays']['file']['sha256']}`; identity diff "
            f"{diag['arrays']['validation'].get('maxAbsRegulationPlusOvertimeMinusGame')}.")
        lines.append(
            "- This block is already-inspected December development evidence, "
            "not an untouched holdout, and is excluded from the folds 1-6 "
            "combined exposure file.")
        lines.append("")
    lines.append("## Removed lead-offset training rows")
    lines.append("")
    for fold in manifest["config"]["folds"]:
        record = fold_records.get(fold)
        if not record:
            continue
        tr = record["training"]
        lines.append(
            f"- Fold {fold}: removed vs legacy train window: "
            f"{tr['removedOutcomesVsLegacyTrainWindow']} outcomes / "
            f"{tr['removedCasesVsLegacyTrainWindow']} cases; reasons "
            f"`{tr['removedOutcomeReasons']}`; cases dropped for origin at/after "
            f"static cutoff: {tr['casesDroppedForOriginAtOrAfterCutoff']}.")
    lines.append("")
    lines.append("## Exposure array validation")
    lines.append("")
    for fold in manifest["config"]["folds"]:
        record = fold_records.get(fold)
        if not record:
            continue
        val = record["arrays"]["validation"]
        v = record["validation"]
        lines.append(
            f"- Fold {fold}: valid={val['valid']}, rows={val['rowCount']}, "
            f"drawCount={val['drawCount']}, "
            f"caseIdSha256=`{val['caseIdSha256']}`, "
            f"max|reg+ot-game|={val.get('maxAbsRegulationPlusOvertimeMinusGame')}, "
            f"sourceIdentityDiff={v['maxAbsRegulationPlusOvertimeMinusGame']:.3g}, "
            f"maxReg={v['maxRegulationMinutes']}, "
            f"maxOT={v['maxOvertimeMinutes']}, "
            f"overtimeDraws={v['overtimeDrawCount']}, "
            f"fallbackDraws={v['fallbackDrawCount']}.")
        batch_head = v.get("batchHead")
        if batch_head:
            lines.append(
                f"  - Head batching: cases={batch_head.get('caseCount')}, "
                f"sample exactness checks={batch_head.get('sampleExactnessChecked')}, "
                f"sample max raw-quantile diff="
                f"{batch_head.get('sampleMaxAbsRawQuantileDiff')}.")
    lines.append("")
    lines.append("## Array schema")
    lines.append("")
    lines.append("`data/eval/20261227/minutes-oof/exposure_fixtures.npz` and each "
                 "per-fold `minutes_predictions.npz` use row-aligned arrays:")
    lines.append("")
    lines.append("- `caseId`, `outcomeId`, `targetDate`, `origin`, `playerId`, "
                 "`gameId` (unicode)")
    lines.append("- `fold` (int16), `seed` (uint64 case seed), `drawCount` "
                 "(int32 scalar)")
    lines.append("- `gameMinutes`, `regulationMinutes`, `overtimeMinutes` "
                 "(float64 `[N, 320]`; identity exact within 1e-9)")
    lines.append("- `overtimeFlag` (uint8 `[N, 320]`, 1 iff OT > 0), "
                 "`fallbackFlag` (uint8 `[N, 320]`)")
    lines.append("")
    lines.append("Join rows by `caseId`/`outcomeId`; fold slices and per-fold "
                 "counts are in `exposure_fixtures_index.json`. Per-fold model "
                 "artifacts, where saved, are under `fold_<n>/artifact/`.")
    lines.append("")
    lines.append("## Output files and hashes")
    lines.append("")
    lines.append("| File | Bytes | SHA-256 |")
    lines.append("|---|---:|---|")
    for name, rec in sorted(manifest["outputs"].items()):
        lines.append(f"| `{name}` | {rec['bytes']} | `{rec['sha256']}` |")
    lines.append("")
    lines.append(f"Portable hash list: `{sha_path}`.")
    lines.append("")
    lines.append("## Timings")
    lines.append("")
    timings = manifest["timings"]
    lines.append(f"- Load dataset: {timings.get('load_dataset_seconds'):.1f}s")
    lines.append(f"- Extract targets: {timings.get('extract_targets_seconds'):.1f}s")
    lines.append(f"- Classify outcomes: {timings.get('classify_outcomes_seconds'):.1f}s")
    for fold, info in sorted(timings.get("folds", {}).items(),
                             key=lambda item: item[0]):
        fit_seconds = info.get("fitSeconds")
        exposure_seconds = info.get("exposureSeconds")
        total_seconds = info.get("totalSeconds")
        text = (
            f"- {fold}: fit "
            f"{fit_seconds:.1f}s" if fit_seconds is not None
            else f"- {fold}: fit n/a")
        text += (", exposure "
                 f"{exposure_seconds:.1f}s"
                 if exposure_seconds is not None else ", exposure n/a")
        text += (f", total {total_seconds:.1f}s"
                 if total_seconds is not None else " (resumed existing output)")
        lines.append(text)
    lines.append(f"- Total: {timings.get('total_seconds'):.1f}s")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- The current-feature dataset lacks corrected per-case "
                 "`inputProvenance`; this is a retrospective diagnostic OOF, "
                 "not a corrected/authoritative OOF.")
    lines.append("- Minutes targets come from the current read-only main DB "
                 "appearance rows; most appearance `known_from` values are "
                 "2026-12-16, so target revision availability cannot be "
                 "certified point-in-time. The cutoff is enforced on target "
                 "dates only, conservatively, as requested.")
    lines.append("- Training uses authoritative verified-played outcomes only; "
                 "provisional-unverified-discipline played outcomes are "
                 "excluded from the primary diagnostic fits.")
    lines.append("- No tuning, comparator fitting, cap post-processing, or "
                 "downstream fantasy composition is performed here. Default "
                 "minutes-head settings are used unchanged.")
    lines.append("- Folds 5/6 validation target extraction has some missing "
                 "targets for played outcomes (see coverage counts); exposure "
                 "generation does not depend on validation labels.")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
