#!/usr/bin/env python3
"""Write the frozen Dec 16-29 model/config manifest before scoring."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET = ROOT / "data/eval/20261227/v2-diagnostic-full"
FINAL = ROOT / "data/eval/20261229/dec16-29/final-fit"
PLAN = ROOT / "implementation/evaluation-run-20261229/dec16-29/evaluation-plan.md"
OUT = ROOT / "implementation/evaluation-run-20261229/dec16-29/freeze.json"
MAIN_DB = ROOT / "data/player-projections.sqlite3"
WEIGHTS = ROOT / "data/eval/20261227/scorecard-oof/weights.json"
TRAIN_CUTOFF = "2026-12-16T11:59:59.999999+00:00"
TRAIN_TARGET_END = "2026-12-15"
SCORING_VERSION = "37f110a6426b573b"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_info(path: Path) -> dict:
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def load_summary(name: str) -> dict:
    return json.loads((FINAL / name).read_text(encoding="utf-8"))


def artifact_files(directory: Path) -> dict:
    return {
        name: file_info(directory / name)
        for name in (
            "artifact_manifest.json",
            "manifest.json",
            "payload.json",
            "arrays.npz",
            "models.pkl",
        )
        if (directory / name).exists()
    }


def main() -> int:
    direct = load_summary("direct-fit-summary.json")
    forest = load_summary("forest-fit-summary.json")
    minutes = load_summary("minutes-fit-summary.json")
    shooting = load_summary("shooting-fit-summary.json")
    counts = load_summary("counts-fit-summary.json")
    composed = load_summary("composed-fit-summary.json")
    weights = json.loads(WEIGHTS.read_text(encoding="utf-8"))["extended"]
    manifest = {
        "schemaVersion": "dec16-29-freeze-1",
        "createdAtUtc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_test_outcomes_opened",
        "testOutcomesOpened": False,
        "trainingCutoff": TRAIN_CUTOFF,
        "trainingTargetDateEnd": TRAIN_TARGET_END,
        "scoringVersion": SCORING_VERSION,
        "testWindow": {
            "targetDateStart": "2026-12-16",
            "targetDateEnd": "2026-12-29",
            "leadOffsetsDays": [1, 3, 7],
            "originTimeOfDayUtc": "12:00:00",
            "originRule": (
                "targetDate minus lead offset days at 12:00 UTC; origin must "
                "be strictly after the training cutoff and before tipoff"
            ),
        },
        "trainingDataset": {
            "datasetVersion": "part2-task1-feature-dataset-2",
            "featureVersion": "pit-ml-features-2",
            "path": str(DATASET.relative_to(ROOT)),
            "files": {
                name: file_info(DATASET / name)
                for name in (
                    "manifest.json",
                    "features.npz",
                    "cases.jsonl.gz",
                    "outcomes.jsonl.gz",
                )
            },
        },
        "mainDatabase": file_info(MAIN_DB),
        "evaluationPlan": file_info(PLAN),
        "arms": {
            "direct": {
                "candidateId": direct.get("fit", {}).get("candidateId"),
                "candidateVersion": direct.get("fit", {}).get("candidateVersion"),
                "artifactDir": direct["artifactDir"],
                "artifactManifestSha256": direct["artifactManifestSha256"],
                "files": artifact_files(FINAL / "direct"),
                "config": direct.get("config"),
                "calibrationSource": direct.get("calibrationSource"),
                "calibrationSourceSha256": direct.get(
                    "calibrationSourceSha256"),
                "calibrationInformationCutoff": direct.get(
                    "calibrationInformationCutoff"),
                "fitManifestSha256": direct.get("fit", {}).get(
                    "fitManifestSha256"),
            },
            "forest": {
                "candidateId": (forest.get("fitSummary") or {}).get(
                    "candidateId"),
                "candidateVersion": (forest.get("fitSummary") or {}).get(
                    "candidateVersion"),
                "artifactDir": forest["artifactDir"],
                "artifactManifestSha256": forest["artifactManifestSha256"],
                "files": artifact_files(FINAL / "forest"),
                "config": forest.get("config"),
                "fitId": forest.get("fitId"),
                "fitManifestSha256": (forest.get("fitSummary") or {}).get(
                    "fitManifestSha256"),
            },
            "composed": {
                "candidateId": composed.get("candidateId"),
                "candidateVersion": composed.get("candidateVersion"),
                "armConfig": composed.get("armConfig"),
                "componentArtifacts": composed.get("componentArtifacts"),
                "donorPool": composed.get("donorPool"),
                "baselineExposureProvider": composed.get(
                    "baselineExposureProvider"),
                "fitManifestSha256": composed.get("fitManifestSha256"),
                "summary": file_info(FINAL / "composed-fit-summary.json"),
            },
            "frozen_blend": {
                "kind": "extended_4arm_score_mixture",
                "components": ["direct", "forest", "recent", "composed"],
                "weights": weights.get("weights"),
                "fitFolds": weights.get("fitFolds"),
                "fitCaseCount": weights.get("fitCaseCount"),
                "fitOutcomeCount": weights.get("fitOutcomeCount"),
                "source": file_info(WEIGHTS),
                "recentComponent": {
                    "class": "RecentEmpiricalBaseline",
                    "fitOutcomeTargetDateEnd": TRAIN_TARGET_END,
                    "source": (
                        "strictly earlier played outcomes per origin, last 20 "
                        "player scores or league-pool fallback"
                    ),
                },
            },
        },
        "roleHmmAblation": {
            "enabledArm": "released production-equivalent path with role-hmm-4",
            "disabledArm": (
                "same released provider with include_role=false; role signal "
                "disabled"
            ),
            "cohortDefinitions": (
                "See evaluation-plan.md; frozen before test outcome inspection"
            ),
        },
        "scripts": {
            name: file_info(ROOT / "implementation/scripts" / name)
            for name in (
                "eval_dec16_29_final_fit.py",
                "eval_dec16_29_component_fit.py",
                "eval_dec16_29_build_composed.py",
                "eval_dec16_29_predict_challengers.py",
                "eval_dec16_29_predict_released.py",
                "eval_dec16_29_grade.py",
                "eval_dec16_29_freeze.py",
            )
        },
        "sourceSummaries": {
            name: file_info(FINAL / name)
            for name in (
                "direct-fit-summary.json",
                "forest-fit-summary.json",
                "minutes-fit-summary.json",
                "shooting-fit-summary.json",
                "counts-fit-summary.json",
                "composed-fit-summary.json",
            )
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "path": str(OUT.relative_to(ROOT)),
                "sha256": sha256_file(OUT),
                "trainingCutoff": TRAIN_CUTOFF,
                "arms": sorted(manifest["arms"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
