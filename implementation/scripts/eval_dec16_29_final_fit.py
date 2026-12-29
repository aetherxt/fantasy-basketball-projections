#!/usr/bin/env python3
"""Fit the final Dec 16-29 challengers using training data through Dec 15.

This script only reads the existing `pit-ml-features-2` diagnostic dataset,
which ends on 2026-12-15. It does not load or inspect December 16-29 outcomes.
The frozen training cutoff is 2026-12-16T11:59:59.999999Z; the conservative
training label target-date end is 2026-12-15.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_direct as md  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import ml_forest as ff  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402

DATASET = ROOT / "data/eval/20261227/v2-diagnostic-full"
OUT_ROOT = ROOT / "data/eval/20261229/dec16-29/final-fit"
TRAIN_CUTOFF = "2026-12-16T11:59:59.999999+00:00"
TRAIN_TARGET_END = "2026-12-15"
DIRECT_TUNING = (
    ROOT / "implementation/artifacts/part2/task2-direct/summaries/tuning.json"
)
DIRECT_CALIBRATION = (
    ROOT / "data/eval/20261227/direct-oof/diagnostic/calibration.json"
)
FOREST_CONFIG = {
    "nEstimators": 200,
    "maxDepth": 10,
    "minSamplesLeaf": 40,
    "maxFeatures": 0.75,
    "randomState": 20261220,
    "nJobs": 2,
}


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


def load_training_dataset() -> dict:
    dataset = mf.read_feature_dataset(DATASET)
    cases = list(dataset["cases"])
    features = dataset["features"]
    keep = [
        index
        for index, case in enumerate(cases)
        if str(case.get("targetDate", ""))[:10] <= TRAIN_TARGET_END
    ]
    if len(keep) != len(cases):
        cases = [cases[index] for index in keep]
        features = features[keep]
    outcomes = {
        str(outcome_id): outcome
        for outcome_id, outcome in dataset["outcomes"].items()
        if str(outcome.get("targetDate", ""))[:10] <= TRAIN_TARGET_END
    }
    if any(
        str(case.get("targetDate", ""))[:10] > TRAIN_TARGET_END
        for case in cases
    ):
        raise ValueError("training cases exceed the frozen target-date end")
    return {
        "cases": cases,
        "features": features,
        "outcomes": outcomes,
        "manifest": dataset["manifest"],
        "featureColumns": dataset["featureColumns"],
    }


def direct_config() -> tuple[dict, dict]:
    tuning = json.loads(DIRECT_TUNING.read_text(encoding="utf-8"))
    selected = tuning["selectedConfig"]
    fixed = tuning["tuningProtocol"]["fixedSettings"]
    values = {
        "loss": fixed["loss"],
        "learning_rate": fixed["learning_rate"],
        "max_iter": fixed["max_iter"],
        "max_leaf_nodes": selected["maxLeafNodes"],
        "min_samples_leaf": selected["minSamplesLeaf"],
        "l2_regularization": fixed["l2_regularization"],
        "early_stopping": fixed["early_stopping"],
        "random_state": fixed["random_state"],
    }
    return md.normalize_model_config(values), tuning


def fit_direct() -> dict:
    started = time.perf_counter()
    training = load_training_dataset()
    config, tuning = direct_config()
    calibration = json.loads(DIRECT_CALIBRATION.read_text(encoding="utf-8"))
    artifact_dir = OUT_ROOT / "direct"
    candidate = md.DirectQuantileCandidate(
        model_config=config,
        calibration=calibration,
    )
    source_versions = {
        "datasetVersion": mf.DATASET_VERSION,
        "datasetManifestSha256": sha256_file(DATASET / "manifest.json"),
        "trainingCutoff": TRAIN_CUTOFF,
        "trainingTargetDateEnd": TRAIN_TARGET_END,
        "trainingDataset": "v2-diagnostic-full",
        "cliAction": "eval_dec16_29_final_fit.py:direct",
    }
    fit_summary = candidate.fit(
        training["cases"],
        training["outcomes"],
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        feature_columns=mf.FEATURE_COLUMNS,
        training_cutoff=TRAIN_CUTOFF,
        feature_matrix=training["features"],
        source_versions=source_versions,
    )
    manifest = candidate.save(artifact_dir)
    result = {
        "arm": "direct",
        "trainingCutoff": TRAIN_CUTOFF,
        "trainingTargetDateEnd": TRAIN_TARGET_END,
        "artifactDir": str(artifact_dir.relative_to(ROOT)),
        "artifactManifestSha256": manifest.get("manifestSha256"),
        "artifactManifestFileSha256": manifest.get("manifestFileSha256"),
        "config": config,
        "calibrationSource": str(DIRECT_CALIBRATION.relative_to(ROOT)),
        "calibrationSourceSha256": sha256_file(DIRECT_CALIBRATION),
        "calibrationMode": calibration.get("mode"),
        "calibrationInformationCutoff": calibration.get(
            "calibrationInformationCutoff"),
        "tuningSource": str(DIRECT_TUNING.relative_to(ROOT)),
        "tuningSourceSha256": sha256_file(DIRECT_TUNING),
        "fit": fit_summary,
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "finishedAtUtc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUT_ROOT / "direct-fit-summary.json", result)
    return result


def fit_forest() -> dict:
    started = time.perf_counter()
    training = load_training_dataset()
    artifact_dir = OUT_ROOT / "forest"
    candidate = ff.ForestDonorCandidate(
        max_depth=int(FOREST_CONFIG["maxDepth"]),
        min_samples_leaf=int(FOREST_CONFIG["minSamplesLeaf"]),
        n_estimators=int(FOREST_CONFIG["nEstimators"]),
        max_features=float(FOREST_CONFIG["maxFeatures"]),
        random_state=int(FOREST_CONFIG["randomState"]),
        n_jobs=int(FOREST_CONFIG["nJobs"]),
    )
    fit_started = time.perf_counter()
    candidate.fit(
        training["cases"],
        training["outcomes"],
        training_cutoff=TRAIN_CUTOFF,
        enforce_origin_before_cutoff=True,
    )
    fit_seconds = time.perf_counter() - fit_started
    manifest = candidate.save(artifact_dir)
    result = {
        "arm": "forest",
        "trainingCutoff": TRAIN_CUTOFF,
        "trainingTargetDateEnd": TRAIN_TARGET_END,
        "artifactDir": str(artifact_dir.relative_to(ROOT)),
        "artifactManifestSha256": manifest.get("manifestSha256"),
        "artifactManifestFileSha256": manifest.get("manifestFileSha256"),
        "config": FOREST_CONFIG,
        "fitSeconds": round(fit_seconds, 3),
        "fitId": getattr(candidate, "fit_id", None),
        "fitSummary": getattr(candidate, "fit_summary", None),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "finishedAtUtc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUT_ROOT / "forest-fit-summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("direct", "forest"), required=True)
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    result = fit_direct() if args.arm == "direct" else fit_forest()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
