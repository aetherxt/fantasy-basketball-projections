#!/usr/bin/env python3
"""Fit final Dec 16-29 component heads using data through Dec 15.

Only the existing ``pit-ml-features-2`` dataset (target dates through
2026-12-15) and the read-only historical database are used. No December 16-29
outcomes are loaded or inspected.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fantasy_projections import ml_counts as mc  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import ml_minutes as mm  # noqa: E402
from fantasy_projections import ml_minutes_oof as mo  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import ml_shooting as ms  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402

import eval_minutes_oof_v2 as minutes_script  # noqa: E402
import eval_shooting_oof_v2 as shooting_script  # noqa: E402

DATASET = ROOT / "data/eval/20261227/v2-diagnostic-full"
MAIN_DB = ROOT / "data/player-projections.sqlite3"
OUT_ROOT = ROOT / "data/eval/20261229/dec16-29/final-fit"
TRAIN_CUTOFF = "2026-12-16T11:59:59.999999+00:00"
TRAIN_TARGET_END = "2026-12-15"
SHOOTING_CALIBRATION = (
    ROOT / "data/eval/20261227/shooting-oof/diagnostic/payload.json"
)
SHOOTING_CALIBRATION_CUTOFF = "2026-11-24T11:59:59.999999+00:00"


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


def file_info(path: Path) -> dict:
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def load_feature_dataset() -> dict:
    dataset = mf.read_feature_dataset(DATASET)
    cases = list(dataset["cases"])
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
        "outcomes": outcomes,
        "features": dataset["features"],
        "featureColumns": dataset["featureColumns"],
        "manifest": dataset["manifest"],
    }


def fit_minutes() -> dict:
    started = time.perf_counter()
    dataset = load_feature_dataset()
    cases = dataset["cases"]
    outcomes = dataset["outcomes"]
    for case in cases:
        features = case.get("features")
        if isinstance(features, (list, tuple)):
            case["features"] = np.asarray(
                [np.nan if value is None else value for value in features],
                dtype=np.float32,
            )
        case.pop("missingness", None)
    dataset.pop("features", None)
    dataset.pop("featureColumns", None)
    dataset.pop("manifest", None)
    gc.collect()

    scoring = mo._scoring_config("primary")
    targets = mm.extract_regulation_targets(MAIN_DB)
    classification = mo.classify_minutes_training_outcomes(
        outcomes,
        scoring_weights=scoring["weights"],
        require_authoritative=True,
    )
    eligible = mm.attach_targets_to_outcomes(classification["eligible"], targets)
    cases_by_outcome = defaultdict(list)
    for case in cases:
        cases_by_outcome[str(case.get("outcomeId"))].append(case)
    membership = minutes_script._training_membership(
        fold_block={},
        eligible_outcomes=eligible,
        cases_by_outcome=cases_by_outcome,
        conservative_target_date=TRAIN_TARGET_END,
        static_cutoff_dt=replay.parse_timestamp(TRAIN_CUTOFF),
    )
    fit_metadata = {
        "foldLabel": "final_dec16_29",
        "legacyTrainEnd": TRAIN_TARGET_END,
        "staticFitCutoff": TRAIN_CUTOFF,
        "conservativeTrainingTargetDate": TRAIN_TARGET_END,
        "evidenceKind": "retrospective_diagnostic_legacy_fold",
        "requireAuthoritativeLabels": True,
        "inputsNeverUsed": [
            "target_game_actual_minutes",
            "target_game_actual_starter",
            "target_game_margin",
            "future_injury_or_availability",
            "outcome_box_score",
        ],
    }
    candidate, pre = minutes_script._fit_candidate(
        training_cases=membership["trainingCases"],
        training_outcomes=membership["trainingOutcomes"],
        training_weights=membership["trainingWeights"],
        static_cutoff=TRAIN_CUTOFF,
        scoring=scoring,
        fit_metadata=fit_metadata,
    )
    artifact_dir = OUT_ROOT / "minutes"
    saved = mm.save_minutes_artifact(
        artifact_dir, candidate, scoring_version=scoring["scoringVersion"]
    )
    files = {
        name: file_info(artifact_dir / name)
        for name in ("manifest.json", "payload.json", "arrays.npz")
        if (artifact_dir / name).exists()
    }
    result = {
        "arm": "minutes",
        "trainingCutoff": TRAIN_CUTOFF,
        "trainingTargetDateEnd": TRAIN_TARGET_END,
        "artifactDir": str(artifact_dir.relative_to(ROOT)),
        "artifactManifestSha256": saved.get("manifest", {}).get("manifestSha256"),
        "files": files,
        "trainingCases": len(membership["trainingCases"]),
        "trainingOutcomes": len(membership["trainingOutcomes"]),
        "outcomesWithoutCases": len(membership["outcomesWithoutCases"]),
        "casesDroppedForOriginAtOrAfterCutoff":
            membership["casesDroppedForOriginAtOrAfterCutoff"],
        "fitManifestSha256": mr.canonical_sha256(candidate.fit_manifest),
        "eligibleOutcomes": len(classification["eligible"]),
        "eligibleWithTargets": sum(
            1 for outcome in eligible.values()
            if isinstance(outcome.get("minutesTarget"), dict)
        ),
        "targetSummary": pre["summary"],
        "trainingSummary": candidate.training_summary,
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "finishedAtUtc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUT_ROOT / "minutes-fit-summary.json", result)
    return result


def fit_shooting() -> dict:
    started = time.perf_counter()
    dataset = shooting_script.load_dataset(DATASET)
    cases = dataset["cases"]
    outcomes = dataset["outcomes"]
    features = dataset["features"]
    columns = dataset["featureColumns"]
    indices = [
        index
        for index, case in enumerate(cases)
        if str(case.get("targetDate", ""))[:10] <= TRAIN_TARGET_END
    ]
    if len(indices) != len(cases):
        raise ValueError("expected the training dataset to end on Dec 15")
    obs = shooting_script.build_obs(indices, cases, outcomes, features, columns)
    outcome_ids = sorted({str(item) for item in obs["outcome_ids"]})
    dates = sorted({str(item)[:10] for item in obs["dates"] if item})
    execution_timestamp = datetime.now(timezone.utc).isoformat()
    artifact_cutoffs = {
        role: TRAIN_CUTOFF for role in replay.FIT_ARTIFACT_ROLES
    }
    artifact_cutoffs["calibration_transform"] = SHOOTING_CALIBRATION_CUTOFF
    fit_manifest = mr.make_consumer_fit_manifest(
        model_version=ms.CANDIDATE_VERSION,
        training_cutoff=TRAIN_CUTOFF,
        training_outcome_ids=outcome_ids,
        training_outcome_date_range={
            "from": dates[0],
            "to": dates[-1],
        },
        feature_version=mf.FEATURE_VERSION,
        preprocessing_version="shooting_heads_preprocessing_1",
        calibration_version="shooting-earlier-oof-dispersion-1",
        calibration_information_cutoff=SHOOTING_CALIBRATION_CUTOFF,
        artifact_cutoffs=artifact_cutoffs,
        execution_timestamp=execution_timestamp,
    )
    calibration = json.loads(
        SHOOTING_CALIBRATION.read_text(encoding="utf-8")
    )
    candidate = ms.ShootingHeads(
        feature_columns=columns,
        attempt_hgb_params=ms.DEFAULT_HGB_PARAMS,
        conversion_hgb_params=ms.DEFAULT_HGB_PARAMS,
        training_cutoff=TRAIN_CUTOFF,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        gamma_shapes=calibration["gammaShapes"],
        beta_concentrations=calibration["betaConcentrations"],
        gamma_by_role=calibration["gammaShapeByRole"],
        beta_by_role=calibration["betaConcentrationByRole"],
        dispersion_tuning=calibration["dispersionTuning"],
        oof_calibration=calibration["oofCalibration"],
        evidence_kind="retrospective_diagnostic_v2",
        not_real_evidence=True,
    )
    candidate._fit_observations(
        obs,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        training_cutoff=TRAIN_CUTOFF,
        fit_manifest=fit_manifest,
    )
    artifact_dir = OUT_ROOT / "shooting"
    manifest = ms.save_shooting_artifact(candidate, artifact_dir)
    files = {
        name: file_info(artifact_dir / name)
        for name in (
            "artifact_manifest.json",
            "payload.json",
            "models.pkl",
        )
        if (artifact_dir / name).exists()
    }
    result = {
        "arm": "shooting",
        "trainingCutoff": TRAIN_CUTOFF,
        "trainingTargetDateEnd": TRAIN_TARGET_END,
        "artifactDir": str(artifact_dir.relative_to(ROOT)),
        "artifactManifestSha256": (
            (manifest or {}).get("manifestSha256")
            if isinstance(manifest, dict) else None
        ),
        "files": files,
        "trainingObservations": int(len(obs["outcome_ids"])),
        "trainingOutcomes": len(outcome_ids),
        "fitManifestSha256": mr.canonical_sha256(candidate.fit_manifest),
        "calibrationSource": str(SHOOTING_CALIBRATION.relative_to(ROOT)),
        "calibrationSourceSha256": sha256_file(SHOOTING_CALIBRATION),
        "calibrationSourceCutoff": SHOOTING_CALIBRATION_CUTOFF,
        "dispersionTuning": calibration.get("dispersionTuning"),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "finishedAtUtc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUT_ROOT / "shooting-fit-summary.json", result)
    return result


def fit_counts() -> dict:
    started = time.perf_counter()
    dataset = load_feature_dataset()
    cases = dataset["cases"]
    outcomes = dataset["outcomes"]
    model = mc.fit_count_model(
        cases,
        outcomes,
        feature_level="full",
        hgb_params=dict(mc.DEFAULT_HGB_PARAMS),
        seed=int(mc.MODEL_SEED),
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        training_cutoff=TRAIN_CUTOFF,
    )
    artifact_dir = OUT_ROOT / "counts"
    manifest = model.save_artifact(artifact_dir)
    files = {
        name: file_info(artifact_dir / name)
        for name in (
            "artifact_manifest.json",
            "payload.json",
            "arrays.npz",
        )
        if (artifact_dir / name).exists()
    }
    result = {
        "arm": "counts",
        "trainingCutoff": TRAIN_CUTOFF,
        "trainingTargetDateEnd": TRAIN_TARGET_END,
        "artifactDir": str(artifact_dir.relative_to(ROOT)),
        "artifactManifestSha256": (
            (manifest or {}).get("manifestSha256")
            if isinstance(manifest, dict) else None
        ),
        "files": files,
        "trainedRows": model.trained_rows,
        "modes": model.modes,
        "fitManifestSha256": mr.canonical_sha256(model.fit_manifest),
        "trainingMetadata": model.training_metadata,
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "finishedAtUtc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUT_ROOT / "counts-fit-summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("minutes", "shooting", "counts"), required=True
    )
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.arm == "minutes":
        result = fit_minutes()
    elif args.arm == "shooting":
        result = fit_shooting()
    else:
        result = fit_counts()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
