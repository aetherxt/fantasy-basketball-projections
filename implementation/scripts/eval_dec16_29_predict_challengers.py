#!/usr/bin/env python3
"""Predict the frozen Dec 16-29 challengers on matched eligible cases.

The test dataset is built separately from a private refreshed database. This
script uses only the frozen artifacts recorded in ``freeze.json``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fantasy_projections import ml_direct as md  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import ml_forest as ff  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402

import eval_dec16_29_build_composed as composed_build  # noqa: E402

TRAINING_OUTCOMES = (
    ROOT / "data/eval/20261227/v2-diagnostic-full/outcomes.jsonl.gz"
)
FREEZE = (
    ROOT / "implementation/evaluation-run-20261229/dec16-29/freeze.json"
)
TRAIN_TARGET_END = "2026-12-15"
DRAW_COUNT = 320
_WORKER_COMPOSED = None
_WORKER_CASES = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def verify_freeze(freeze: dict) -> dict:
    checked = 0
    errors = []
    candidates = []
    for arm in ("direct", "forest"):
        candidates.extend(
            (f"arm:{arm}", entry)
            for entry in (freeze.get("arms", {}).get(arm, {}).get("files") or {}).values()
        )
    composed = freeze.get("arms", {}).get("composed", {})
    for component_name, files in (
            composed.get("componentArtifacts") or {}
    ).items():
        candidates.extend(
            (f"component:{component_name}", entry)
            for entry in files.values()
        )
    candidates.append(
        ("dataset:manifest", freeze["trainingDataset"]["files"]["manifest.json"])
    )
    candidates.append(("weights", freeze["arms"]["frozen_blend"]["source"]))
    for label, entry in candidates:
        path = ROOT / entry["path"]
        if not path.exists():
            errors.append(f"{label}: missing {entry['path']}")
            continue
        checked += 1
        if sha256_file(path) != entry["sha256"]:
            errors.append(f"{label}: hash changed {entry['path']}")
    if errors:
        raise RuntimeError("frozen inputs do not match freeze.json: " + "; ".join(errors))
    return {"filesChecked": checked, "allHashesMatch": True}


def load_training_outcomes() -> dict:
    outcomes = {}
    with gzip.open(TRAINING_OUTCOMES, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if str(record.get("targetDate", ""))[:10] <= TRAIN_TARGET_END:
                outcomes[str(record["outcomeId"])] = record
    return outcomes


def load_candidates(freeze: dict) -> dict:
    direct_artifact = ROOT / freeze["arms"]["direct"]["artifactDir"]
    direct = md.load_candidate(direct_artifact, require_authoritative=False)
    forest_config = freeze["arms"]["forest"]["config"]
    forest_base = ff.ForestDonorCandidate(
        max_depth=int(forest_config["maxDepth"]),
        min_samples_leaf=int(forest_config["minSamplesLeaf"]),
        n_estimators=int(forest_config["nEstimators"]),
        max_features=float(forest_config["maxFeatures"]),
        random_state=int(forest_config["randomState"]),
        n_jobs=int(forest_config["nJobs"]),
    )
    forest = forest_base.load(
        ROOT / freeze["arms"]["forest"]["artifactDir"],
        require_authoritative=False,
    )
    composed = composed_build.build_candidate()["candidate"]
    recent = mr.RecentEmpiricalBaseline(
        load_training_outcomes(), scoring_weights=dict(mr.PRIMARY_WEIGHTS)
    )
    return {
        "direct": direct,
        "forest": forest,
        "composed": composed,
        "recent": recent,
    }


def eligible(case: dict, cutoff: datetime, start: str, end: str) -> tuple[bool, str | None]:
    target_day = str(case.get("targetDate", ""))[:10]
    if not (start <= target_day <= end):
        return False, "TARGET_DATE_OUTSIDE_WINDOW"
    origin_raw = case.get("origin")
    if origin_raw in (None, ""):
        return False, "MISSING_ORIGIN"
    origin = replay.parse_timestamp(origin_raw)
    if origin <= cutoff:
        return False, "ORIGIN_NOT_AFTER_TRAINING_CUTOFF"
    tipoff_raw = case.get("targetScheduledTipoff")
    if tipoff_raw not in (None, ""):
        tipoff = replay.parse_timestamp(tipoff_raw)
        if origin >= tipoff:
            return False, "ORIGIN_AT_OR_AFTER_TIPOFF"
    else:
        day_start = datetime.fromisoformat(target_day + "T00:00:00+00:00")
        if origin >= day_start:
            return False, "ORIGIN_AT_OR_AFTER_TARGET_DAY"
    return True, None


def _score_draws_from_output(output) -> tuple[np.ndarray | None, str | None, str | None]:
    if not isinstance(output, dict):
        return None, "NO_OUTPUT", None
    coverage = output.get("coverage") if isinstance(output.get("coverage"), dict) else {}
    prediction = (output.get("predictionOutcome")
                  if isinstance(output.get("predictionOutcome"), dict) else {})
    status = str(prediction.get("status") or coverage.get("status") or "")
    reason = (prediction.get("reason") or coverage.get("reason")
              or output.get("reason"))
    draws = output.get("scoreDraws")
    if draws is None:
        return None, str(reason or "NO_SCORE_DRAWS"), status or None
    array = np.asarray(draws, dtype=np.float64)
    if array.shape != (DRAW_COUNT,) or not np.all(np.isfinite(array)):
        return None, "INVALID_SCORE_DRAWS", status or None
    return array, None, status or None


def _predict_composed_chunk(indices: list[int]) -> list[tuple]:
    results = []
    composed = _WORKER_COMPOSED
    cases = _WORKER_CASES
    for index in indices:
        case = cases[index]
        try:
            output = composed.predict(
                case, draw_count=DRAW_COUNT, seed=int(case.get("seed")),
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            )
        except Exception as error:
            results.append((
                index, None,
                f"ERROR:{type(error).__name__}:{error}", None,
            ))
            continue
        draws, reason, status = _score_draws_from_output(output)
        results.append((index, draws, reason, status))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/eval/20261229/dec16-29/test-dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/eval/20261229/dec16-29/predictions",
    )
    parser.add_argument(
        "--workers", type=int, default=12,
        help="parallel workers for the composed predictor",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    verification = verify_freeze(freeze)
    dataset = mf.read_feature_dataset(args.dataset)
    cases = list(dataset["cases"])
    cutoff = replay.parse_timestamp(freeze["trainingCutoff"])
    start = freeze["testWindow"]["targetDateStart"]
    end = freeze["testWindow"]["targetDateEnd"]
    eligible_cases = []
    excluded = Counter()
    for case in cases:
        ok, reason = eligible(case, cutoff, start, end)
        if ok:
            eligible_cases.append(case)
        else:
            excluded[reason] += 1
    print(
        f"[predict] {len(eligible_cases)} eligible / {len(cases)} test cases; "
        f"excluded={dict(excluded)}",
        flush=True,
    )
    candidates = load_candidates(freeze)
    arms = ("released_comparator", "direct", "forest", "composed", "recent")
    arrays = {
        "caseIds": np.asarray([str(c.get("caseId")) for c in eligible_cases]),
        "outcomeIds": np.asarray([str(c.get("outcomeId")) for c in eligible_cases]),
        "targetDates": np.asarray([str(c.get("targetDate"))[:10] for c in eligible_cases]),
        "origins": np.asarray([str(c.get("origin")) for c in eligible_cases]),
        "seeds": np.asarray([int(c.get("seed")) for c in eligible_cases], dtype=np.uint64),
    }
    for arm in arms:
        arrays[f"{arm}_scoreDraws"] = np.full(
            (len(eligible_cases), DRAW_COUNT), np.nan, dtype=np.float64
        )
        arrays[f"{arm}_present"] = np.zeros(len(eligible_cases), dtype=bool)
    missing_reasons = {arm: Counter() for arm in arms if arm != "released_comparator"}
    status_counts = {arm: Counter() for arm in arms if arm != "released_comparator"}
    for index, case in enumerate(eligible_cases):
        seed = int(case.get("seed"))
        for arm in ("direct", "forest", "recent"):
            try:
                if arm == "direct":
                    output = candidates[arm].predict(
                        case, draw_count=DRAW_COUNT, seed=seed,
                        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                    )
                elif arm == "forest":
                    output = candidates[arm].predict(
                        case, draw_count=DRAW_COUNT, seed=seed,
                        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                    )
                else:
                    output = candidates[arm].predict(
                        case, DRAW_COUNT, seed,
                        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                    )
            except Exception as error:  # keep missing-arm evidence explicit
                missing_reasons[arm][f"ERROR:{type(error).__name__}:{error}"] += 1
                continue
            draws, reason, status = _score_draws_from_output(output)
            if status:
                status_counts[arm][status] += 1
            if draws is None:
                missing_reasons[arm][str(reason)] += 1
                continue
            arrays[f"{arm}_scoreDraws"][index] = draws
            arrays[f"{arm}_present"][index] = True
        if index and index % 250 == 0:
            print(f"[predict] {index}/{len(eligible_cases)}", flush=True)
    global _WORKER_COMPOSED, _WORKER_CASES
    _WORKER_COMPOSED = candidates["composed"]
    _WORKER_CASES = eligible_cases
    composed_indices = list(range(len(eligible_cases)))
    if args.workers > 1 and len(composed_indices) > 1:
        workers = min(int(args.workers), len(composed_indices))
        target_chunks = max(workers, workers * 4)
        chunk_size = max(1, math.ceil(len(composed_indices) / target_chunks))
        chunks = [
            composed_indices[start:start + chunk_size]
            for start in range(0, len(composed_indices), chunk_size)
        ]
        context = mp.get_context("fork")
        completed = 0
        with context.Pool(processes=workers) as pool:
            for result in pool.imap_unordered(_predict_composed_chunk, chunks):
                for index, draws, reason, status in result:
                    if status:
                        status_counts["composed"][status] += 1
                    if draws is None:
                        missing_reasons["composed"][str(reason)] += 1
                        continue
                    arrays["composed_scoreDraws"][index] = draws
                    arrays["composed_present"][index] = True
                completed += len(result)
                print(
                    f"[predict] composed {completed}/{len(composed_indices)}",
                    flush=True,
                )
    else:
        for index, draws, reason, status in _predict_composed_chunk(
                composed_indices):
            if status:
                status_counts["composed"][status] += 1
            if draws is None:
                missing_reasons["composed"][str(reason)] += 1
                continue
            arrays["composed_scoreDraws"][index] = draws
            arrays["composed_present"][index] = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.output_dir / "challengers.npz"
    np.savez_compressed(npz_path, **arrays)
    summary = {
        "schemaVersion": "dec16-29-challenger-predictions-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "diagnosticOnly": True,
            "authoritative": False,
            "activationAllowed": False,
            "historicalReconstruction": True,
            "testOutcomesUsedForPrediction": False,
        },
        "freezeFile": str(FREEZE.relative_to(ROOT)),
        "freezeFileSha256": sha256_file(FREEZE),
        "freezeVerification": verification,
        "dataset": str(args.dataset.relative_to(ROOT)),
        "datasetManifestSha256": sha256_file(args.dataset / "manifest.json"),
        "eligibleCaseCount": len(eligible_cases),
        "testCaseCount": len(cases),
        "excludedCases": dict(excluded),
        "armPresentCounts": {
            arm: int(arrays[f"{arm}_present"].sum())
            for arm in arms if arm != "released_comparator"
        },
        "armMissingReasonCounts": {
            arm: dict(counter) for arm, counter in missing_reasons.items()
        },
        "armStatusCounts": {
            arm: dict(counter) for arm, counter in status_counts.items()
        },
        "scoreDrawCount": DRAW_COUNT,
        "composedWorkers": int(args.workers),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }
    summary_path = args.output_dir / "challenger-predictions-summary.json"
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
