#!/usr/bin/env python3
"""Build the deterministic A06a portable-replay fixture bundle.

The generated bundle is a clearly labeled, all-text placeholder fixture used to
test manifest/path resolution and preflight validation.  None of its files are
real datasets, arrays, models or evidence.  The builder uses only the Python
standard library and writes deterministic bytes so the committed bundle and its
SHA256SUMS can be regenerated on any machine.

Usage:
    python implementation/fixtures/a06a_portable_replay/build_fixture_bundle.py
    python .../build_fixture_bundle.py --output /tmp/a06a-fixture
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

RUN_MANIFEST_VERSION = "part2-replay-run-manifest-1"
DATASET_VERSION = "a06a-fixture-dataset-1"
SPLIT_MANIFEST_VERSION = "a06a-fixture-split-manifest-1"
FEATURE_VERSION = "a06a-fixture-features-1"
SCORING_VERSION = "a06a-fixture-scoring-1"
CUTOFF = "2026-12-15"
PREDECL_VERSION = "a06a-fixture-task8-predeclaration-1"
FROZEN_THRESHOLDS = [10.6, 16.5, 19.95, 22.35]
FIXTURE_BANNER = "A06A FIXTURE PLACEHOLDER - NOT REAL"


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def canonical_sha256(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def file_record(path):
    data = Path(path).read_bytes()
    return {"sha256": sha256_bytes(data), "bytes": len(data)}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True,
                      ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return file_record(path)


def write_placeholder(path, label, *, trailing_newline=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        f"{FIXTURE_BANNER}: {label}\n"
        "Deterministic text placeholder for A06a portable replay preflight "
        "tests only.\n"
        "This is not a real dataset, array, model, report or evidence file.\n"
    )
    if not trailing_newline:
        text = text.rstrip("\n")
    path.write_text(text, encoding="utf-8")
    return file_record(path)


def build_internal_fit_artifact(directory, *, candidate_id, candidate_version,
                                training_cutoff, scoring_version, array_file,
                                payload):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload_path = directory / "payload.json"
    payload_record = write_json(payload_path, payload)
    files = {"payload.json": payload_record["sha256"]}
    if array_file is not None:
        write_placeholder(directory / array_file,
                          f"{candidate_id} {array_file}")
        files[array_file] = sha256_file(directory / array_file)
    manifest = {
        "artifactContractVersion": "part2-task1-artifact-1",
        "candidateId": candidate_id,
        "candidateVersion": candidate_version,
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": scoring_version,
        "trainingCutoff": training_cutoff,
        "payloadFile": "payload.json",
        "arrayFile": array_file,
        "sourceVersions": {
            "fixtureSource": f"a06a-fixture-{candidate_id}-1",
        },
        "files": files,
    }
    manifest["manifestSha256"] = canonical_sha256(manifest)
    manifest_record = write_json(directory / "artifact_manifest.json", manifest)
    return manifest, manifest_record, payload_record


def build_fixture(output_root):
    output_root = Path(output_root).resolve()
    if output_root == Path("/") or output_root == Path.home():
        raise ValueError(f"refusing to use unsafe fixture output {output_root}")
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    shared_dir = output_root / "shared" / "dataset" / "full_prepared"
    reports_dir = output_root / "shared" / "reports"
    artifact_root = output_root / "implementation" / "artifacts" / "part2"

    # ------------------------------------------------------------------
    # Shared dataset (all-text placeholders).
    shared_manifest = {
        "datasetVersion": DATASET_VERSION,
        "splitManifestVersion": SPLIT_MANIFEST_VERSION,
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": SCORING_VERSION,
        "source": {
            "requestedEnd": CUTOFF,
            "fixturePlaceholder": True,
            "note": f"{FIXTURE_BANNER}: shared dataset manifest",
        },
        "frozenThresholds": {
            "development": {
                "thresholds": list(FROZEN_THRESHOLDS),
                "source": "a06a fixture placeholder copied shape from frozen contract",
            },
        },
        "fixturePlaceholder": True,
        "note": f"{FIXTURE_BANNER}: no real cases, outcomes or features",
    }
    shared_manifest_record = write_json(
        shared_dir / "manifest.json", shared_manifest)
    for name in ("cases.jsonl.gz", "outcomes.jsonl.gz", "features.npz"):
        write_placeholder(shared_dir / name, f"shared dataset {name}")
    report_payload = {
        "fixturePlaceholder": True,
        "note": f"{FIXTURE_BANNER}: shared reserved diagnostic report",
    }
    report_record = write_json(
        reports_dir / "baseline_replay_reserved_diagnostic.json",
        report_payload)
    shared_expected = {
        "datasetVersion": DATASET_VERSION,
        "splitManifestVersion": SPLIT_MANIFEST_VERSION,
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": SCORING_VERSION,
        "cutoff": CUTOFF,
        "frozenThresholds": list(FROZEN_THRESHOLDS),
        "files": {
            "manifest.json": shared_manifest_record,
            **{name: file_record(shared_dir / name) for name in (
                "cases.jsonl.gz", "outcomes.jsonl.gz", "features.npz")},
        },
        "reports": {
            "baseline_replay_reserved_diagnostic.json": report_record,
        },
    }

    # ------------------------------------------------------------------
    # Compact fitted artifacts under artifactRoot (task 4/5/6/7 candidate).
    fit_expected = {}
    t4_manifest, t4_manifest_record, t4_payload_record = \
        build_internal_fit_artifact(
            artifact_root / "task4-minutes" / "head_artifact",
            candidate_id="fixture-boosted-minutes-head",
            candidate_version="a06a-fixture-task4-minutes-1",
            training_cutoff="2026-09-30",
            scoring_version=SCORING_VERSION,
            array_file="arrays.npz",
            payload={
                "fixturePlaceholder": True,
                "candidateId": "fixture-boosted-minutes-head",
                "candidateVersion": "a06a-fixture-task4-minutes-1",
                "trainingCutoff": "2026-09-30",
                "featureVersion": FEATURE_VERSION,
                "scoringVersion": SCORING_VERSION,
                "note": f"{FIXTURE_BANNER}: task4 head",
            })
    fit_expected["task4Minutes"] = {
        "manifestFileSha256": t4_manifest_record["sha256"],
        "manifestFileBytes": t4_manifest_record["bytes"],
        "manifestSha256": t4_manifest["manifestSha256"],
        "artifactContractVersion": "part2-task1-artifact-1",
        "candidateId": t4_manifest["candidateId"],
        "candidateVersion": t4_manifest["candidateVersion"],
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": SCORING_VERSION,
        "trainingCutoff": "2026-09-30",
        "files": {
            "artifact_manifest.json": t4_manifest_record,
            "arrays.npz": file_record(
                artifact_root / "task4-minutes" / "head_artifact" /
                "arrays.npz"),
            "payload.json": {
                "sha256": t4_manifest["files"]["payload.json"],
                "bytes": t4_payload_record["bytes"],
            },
        },
        "payload": {
            "candidateId": "fixture-boosted-minutes-head",
            "candidateVersion": "a06a-fixture-task4-minutes-1",
            "trainingCutoff": "2026-09-30",
        },
    }
    t5_manifest, t5_manifest_record, t5_payload_record = \
        build_internal_fit_artifact(
            artifact_root / "task5-shooting" / "training_split",
            candidate_id="fixture-boosted-shooting-heads",
            candidate_version="a06a-fixture-task5-shooting-1",
            training_cutoff="2026-04-12",
            scoring_version=SCORING_VERSION,
            array_file="models.pkl",
            payload={
                "fixturePlaceholder": True,
                "candidateId": "fixture-boosted-shooting-heads",
                "candidateVersion": "a06a-fixture-task5-shooting-1",
                "trainingCutoff": "2026-04-12",
                "featureVersion": FEATURE_VERSION,
                "scoringVersion": SCORING_VERSION,
                "note": f"{FIXTURE_BANNER}: task5 head",
            })
    fit_expected["task5Shooting"] = {
        "manifestFileSha256": t5_manifest_record["sha256"],
        "manifestFileBytes": t5_manifest_record["bytes"],
        "manifestSha256": t5_manifest["manifestSha256"],
        "artifactContractVersion": "part2-task1-artifact-1",
        "candidateId": t5_manifest["candidateId"],
        "candidateVersion": t5_manifest["candidateVersion"],
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": SCORING_VERSION,
        "trainingCutoff": "2026-04-12",
        "files": {
            "artifact_manifest.json": t5_manifest_record,
            "models.pkl": file_record(
                artifact_root / "task5-shooting" / "training_split" /
                "models.pkl"),
            "payload.json": {
                "sha256": t5_manifest["files"]["payload.json"],
                "bytes": t5_payload_record["bytes"],
            },
        },
        "payload": {
            "candidateId": "fixture-boosted-shooting-heads",
            "candidateVersion": "a06a-fixture-task5-shooting-1",
            "trainingCutoff": "2026-04-12",
        },
    }
    t6_manifest, t6_manifest_record, t6_payload_record = \
        build_internal_fit_artifact(
            artifact_root / "task6-counts" / "model",
            candidate_id="fixture-boosted-count-heads",
            candidate_version="a06a-fixture-task6-counts-1",
            training_cutoff="2026-04-12",
            scoring_version=SCORING_VERSION,
            array_file="arrays.npz",
            payload={
                "fixturePlaceholder": True,
                "candidateId": "fixture-boosted-count-heads",
                "candidateVersion": "a06a-fixture-task6-counts-1",
                "trainingCutoff": "2026-04-12",
                "featureVersion": FEATURE_VERSION,
                "scoringVersion": SCORING_VERSION,
                "note": f"{FIXTURE_BANNER}: task6 head",
            })
    fit_expected["task6Counts"] = {
        "manifestFileSha256": t6_manifest_record["sha256"],
        "manifestFileBytes": t6_manifest_record["bytes"],
        "manifestSha256": t6_manifest["manifestSha256"],
        "artifactContractVersion": "part2-task1-artifact-1",
        "candidateId": t6_manifest["candidateId"],
        "candidateVersion": t6_manifest["candidateVersion"],
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": SCORING_VERSION,
        "trainingCutoff": "2026-04-12",
        "files": {
            "artifact_manifest.json": t6_manifest_record,
            "arrays.npz": file_record(
                artifact_root / "task6-counts" / "model" / "arrays.npz"),
            "payload.json": {
                "sha256": t6_manifest["files"]["payload.json"],
                "bytes": t6_payload_record["bytes"],
            },
        },
        "payload": {
            "candidateId": "fixture-boosted-count-heads",
            "candidateVersion": "a06a-fixture-task6-counts-1",
            "trainingCutoff": "2026-04-12",
        },
    }
    t7_fit_payload = {
        "fixturePlaceholder": True,
        "candidateId": "fixture-components-composer",
        "candidateVersion": "a06a-fixture-task7-candidate-fit-1",
        "trainingCutoff": "2026-09-30",
        "evidenceKind": "fixture",
        "realHeadsPresent": False,
        "headSourceVersions": {
            "minutes": "a06a-fixture-task4-minutes-1",
            "shooting": "a06a-fixture-task5-shooting-1",
            "counts": "a06a-fixture-task6-counts-1",
            "baselineExposure": "a06a-fixture-baseline-exposure-1",
        },
        "note": f"{FIXTURE_BANNER}: task7 candidate fit (no real heads)",
    }
    t7_fit_manifest, t7_fit_manifest_record, t7_fit_payload_record = \
        build_internal_fit_artifact(
            artifact_root / "task7-real-heads" / "candidate_fit",
            candidate_id="fixture-components-composer",
            candidate_version="a06a-fixture-task7-candidate-fit-1",
            training_cutoff="2026-09-30",
            scoring_version=None,
            array_file=None,
            payload=t7_fit_payload)
    fit_expected["task7CandidateFit"] = {
        "manifestFileSha256": t7_fit_manifest_record["sha256"],
        "manifestFileBytes": t7_fit_manifest_record["bytes"],
        "manifestSha256": t7_fit_manifest["manifestSha256"],
        "artifactContractVersion": "part2-task1-artifact-1",
        "candidateId": t7_fit_manifest["candidateId"],
        "candidateVersion": t7_fit_manifest["candidateVersion"],
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": None,
        "trainingCutoff": "2026-09-30",
        "files": {
            "artifact_manifest.json": t7_fit_manifest_record,
            "payload.json": t7_fit_payload_record,
        },
        "payload": {
            "candidateId": "fixture-components-composer",
            "candidateVersion": "a06a-fixture-task7-candidate-fit-1",
            "trainingCutoff": "2026-09-30",
            "evidenceKind": "fixture",
            "realHeadsPresent": False,
            "headSourceVersions": {
                "minutes": "a06a-fixture-task4-minutes-1",
                "shooting": "a06a-fixture-task5-shooting-1",
                "counts": "a06a-fixture-task6-counts-1",
                "baselineExposure": "a06a-fixture-baseline-exposure-1",
            },
        },
    }

    # ------------------------------------------------------------------
    # Task 2 comparator reference.
    comparator_path = (artifact_root / "task2-direct" / "summaries" /
                       "simulator-comparison.json")
    comparator_payload = {
        "fixturePlaceholder": True,
        "comparisonVersion": "a06a-fixture-task2-comparison-1",
        "candidateId": "fixture-direct-score-quantile",
        "candidateVersion": "a06a-fixture-task2-direct-quantile-1",
        "scoringVersion": SCORING_VERSION,
        "featureVersion": FEATURE_VERSION,
        "drawCount": 1000,
        "thresholds": {
            "thresholds": list(FROZEN_THRESHOLDS),
            "strictRule": "FPTS > threshold (ties do not beat)",
            "source": f"{FIXTURE_BANNER}: comparator thresholds shape",
        },
        "note": f"{FIXTURE_BANNER}: task2 comparator reference",
    }
    comparator_record = write_json(comparator_path, comparator_payload)

    # ------------------------------------------------------------------
    # Task 2 development draws component prediction artifact.
    t2_dir = artifact_root / "task2-direct" / "dev-draws"
    t2_dir.mkdir(parents=True, exist_ok=True)
    t2_payload = {
        "fixturePlaceholder": True,
        "candidateId": "fixture-direct-score-quantile",
        "candidateVersion": "a06a-fixture-task2-direct-quantile-1",
        "exportVersion": "a06a-fixture-task2-dev-draws-1",
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": SCORING_VERSION,
        "drawCount": 320,
        "note": f"{FIXTURE_BANNER}: task2 dev-draws payload",
    }
    t2_payload_record = write_json(t2_dir / "payload.json", t2_payload)
    write_placeholder(t2_dir / "arrays.npz", "task2 dev-draws arrays.npz")
    t2_manifest = {
        "artifactContractVersion": "part2-task1-artifact-1",
        "candidateId": "fixture-direct-score-quantile",
        "candidateVersion": "a06a-fixture-task2-dev-draws-1",
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": SCORING_VERSION,
        "trainingCutoff": "2026-10-28",
        "payloadFile": "payload.json",
        "arrayFile": "arrays.npz",
        "sourceVersions": {
            "fixtureSource": "a06a-fixture-task2-dev-draws-source-1",
        },
        "files": {
            "arrays.npz": sha256_file(t2_dir / "arrays.npz"),
            "payload.json": t2_payload_record["sha256"],
        },
    }
    t2_manifest["manifestSha256"] = canonical_sha256(t2_manifest)
    t2_manifest_record = write_json(t2_dir / "artifact_manifest.json",
                                    t2_manifest)

    # ------------------------------------------------------------------
    # Task 3 task8-export component prediction artifact.
    t3_dir = artifact_root / "task3-forest" / "task8-export"
    t3_dir.mkdir(parents=True, exist_ok=True)
    write_placeholder(t3_dir / "cases.jsonl.gz", "task3 task8-export cases")
    write_placeholder(t3_dir / "development_lines.npz",
                      "task3 task8-export development lines")
    t3_files = {
        "cases.jsonl.gz": file_record(t3_dir / "cases.jsonl.gz"),
        "development_lines.npz": file_record(
            t3_dir / "development_lines.npz"),
    }
    t3_manifest = {
        "artifactContractVersion": "part2-task1-artifact-1",
        "candidateId": "fixture-forest-box-lines",
        "candidateVersion": "a06a-fixture-task3-forest-box-1",
        "exportVersion": "a06a-fixture-task3-export-1",
        "featureVersion": FEATURE_VERSION,
        "caseCount": 1268,
        "drawCount": 320,
        "createdAtUtc": "2026-12-21T00:00:00Z",
        "fixturePlaceholder": True,
        "files": t3_files,
        "folds": [
            {"fold": 5, "trainCutoff": "2026-09-30"},
            {"fold": 6, "trainCutoff": "2026-10-28"},
        ],
        "scoringConfigs": {
            "primary": {"scoringVersion": SCORING_VERSION},
            "alternate": {"scoringVersion": "a06a-fixture-alternate-scoring-1"},
        },
        "seedRule": "fixture placeholder deterministic",
        "note": f"{FIXTURE_BANNER}: task3 task8-export manifest",
    }
    t3_manifest["manifestSha256"] = canonical_sha256(t3_manifest)
    t3_manifest_record = write_json(t3_dir / "manifest.json", t3_manifest)

    # ------------------------------------------------------------------
    # Task 7 real-head predictions artifact (fixture evidence only).
    t7_dir = artifact_root / "task7-real-heads"
    t7_dir.mkdir(parents=True, exist_ok=True)
    write_placeholder(t7_dir / "cases.jsonl.gz", "task7 predictions cases")
    write_placeholder(t7_dir / "predictions.npz", "task7 predictions arrays")
    t7_candidate_fit_dir = t7_dir / "candidate_fit"
    t7_candidate_fit_dir.mkdir(parents=True, exist_ok=True)
    # Copy the exact candidate_fit artifact bytes so predictions manifest
    # candidateFitArtifact hashes agree with artifactRoot candidate_fit.
    for name in ("artifact_manifest.json", "payload.json"):
        (t7_candidate_fit_dir / name).write_bytes(
            (artifact_root / "task7-real-heads" / "candidate_fit" /
             name).read_bytes())
    t7_files = {
        "candidate_fit/artifact_manifest.json": sha256_file(
            t7_candidate_fit_dir / "artifact_manifest.json"),
        "candidate_fit/payload.json": sha256_file(
            t7_candidate_fit_dir / "payload.json"),
        "cases.jsonl.gz": sha256_file(t7_dir / "cases.jsonl.gz"),
        "predictions.npz": sha256_file(t7_dir / "predictions.npz"),
    }
    t7_predictions_manifest = {
        "predictionsContractVersion": "a06a-fixture-task7-predictions-1",
        "candidateId": "fixture-components-composer",
        "candidateVersion": "a06a-fixture-task7-real-heads-1",
        "featureVersion": FEATURE_VERSION,
        "scoringVersion": SCORING_VERSION,
        "drawCount": 320,
        "caseCount": 1268,
        "evidenceKind": "fixture",
        "realHeadsPresent": False,
        "realHeadsPendingIntegration": True,
        "exportedArm": "independent_heads",
        "fixturePlaceholder": True,
        "files": t7_files,
        "candidateFitArtifact": {
            "artifactContractVersion": "part2-task1-artifact-1",
            "directory": "candidate_fit",
            "manifestFileSha256": t7_fit_manifest_record["sha256"],
            "manifestSha256": t7_fit_manifest["manifestSha256"],
        },
        "note": f"{FIXTURE_BANNER}: task7 real-head predictions (no real heads)",
    }
    t7_predictions_record = write_json(
        t7_dir / "predictions_manifest.json", t7_predictions_manifest)

    # ------------------------------------------------------------------
    # Task 8 predeclaration JSON + plain-text raw hash sidecar.
    predecl_path = (output_root / "implementation" /
                    "part-2-task-8-predeclaration-fixture.json")
    predecl_payload = {
        "fixturePlaceholder": True,
        "predeclarationVersion": PREDECL_VERSION,
        "frozenInputs": {
            "datasetVersion": DATASET_VERSION,
            "featureVersion": FEATURE_VERSION,
            "sourceDbCutoff": CUTOFF,
            "scoringConfigurations": {
                "primary_sleeper": {
                    "primary": True,
                    "scoringVersion": SCORING_VERSION,
                },
            },
            "note": f"{FIXTURE_BANNER}: predeclaration frozen inputs",
        },
        "thresholds": {
            "development": {
                "values": list(FROZEN_THRESHOLDS),
                "rule": "FPTS > threshold strict; ties do not beat",
            },
        },
        "blocks": {
            "development": {"start": "2026-10-01", "end": "2026-11-30"},
            "confirmation": {"start": "2026-12-16", "end": "2027-01-31"},
            "untouchedHoldout": {"start": "2027-02-01", "end": "2027-03-31"},
        },
        "note": f"{FIXTURE_BANNER}: task8 predeclaration placeholder",
    }
    predecl_record = write_json(predecl_path, predecl_payload)
    predecl_canonical = canonical_sha256(predecl_payload)
    predecl_sidecar_path = (predecl_path.parent /
                           (predecl_path.name + ".sha256"))
    sidecar_text = (
        f"{predecl_record['sha256']}  {predecl_path.name}\n")
    predecl_sidecar_path.write_text(sidecar_text, encoding="utf-8")
    predecl_sidecar_record = file_record(predecl_sidecar_path)

    # ------------------------------------------------------------------
    # Versioned run manifest with strict expected hashes/versions/cutoffs.
    manifest = {
        "runManifestVersion": RUN_MANIFEST_VERSION,
        "manifestId": "a06a-fixture-portable-replay-1",
        "manifestKind": "fixture-placeholder",
        "evidenceKind": "fixture",
        "description": (
            f"{FIXTURE_BANNER}: portable task7/task8 replay preflight fixture "
            "bundle with all-text placeholder inputs"),
        "createdAtUtc": "2026-12-21T00:00:00Z",
        "pathBase": "projectRoot",
        "projectRoot": ".",
        "supportedRunners": ["task7-real-heads", "task8-real-components"],
        "fixturePlaceholder": True,
        "paths": {
            "sharedDatasetRoot": "shared",
            "artifactRoot": "implementation/artifacts/part2",
            "task2Reference": (
                "implementation/artifacts/part2/task2-direct/summaries/"
                "simulator-comparison.json"),
            "task2DevDraws": (
                "implementation/artifacts/part2/task2-direct/dev-draws"),
            "task3ForestExport": (
                "implementation/artifacts/part2/task3-forest/task8-export"),
            "task7RealHeads": "implementation/artifacts/part2/task7-real-heads",
            "predeclaration": (
                "implementation/part-2-task-8-predeclaration-fixture.json"),
            "predeclarationSidecar": (
                "implementation/part-2-task-8-predeclaration-fixture.json.sha256"),
            "scratchDir": "implementation/artifacts/replay-scratch",
            "outputRoot": "implementation/artifacts/replay-runs",
        },
        "runnerDefaults": {
            "task7-real-heads": {
                "drawCount": 320,
                "bootstrapReplicates": 2000,
                "bootstrapSeed": 20261220,
                "limit": 0,
                "skipExport": False,
            },
            "task8-real-components": {
                "drawCount": 320,
            },
        },
        "expected": {
            "sharedDataset": shared_expected,
            "fitArtifacts": fit_expected,
            "comparator": {
                "task2Reference": {
                    "file": "simulator-comparison.json",
                    "sha256": comparator_record["sha256"],
                    "bytes": comparator_record["bytes"],
                    "comparisonVersion": comparator_payload["comparisonVersion"],
                    "candidateId": comparator_payload["candidateId"],
                    "candidateVersion": comparator_payload["candidateVersion"],
                    "scoringVersion": SCORING_VERSION,
                    "featureVersion": FEATURE_VERSION,
                    "drawCount": 1000,
                    "thresholds": list(FROZEN_THRESHOLDS),
                },
            },
            "componentPredictions": {
                "task2DevDraws": {
                    "files": {
                        "artifact_manifest.json": t2_manifest_record,
                        "payload.json": t2_payload_record,
                        "arrays.npz": file_record(t2_dir / "arrays.npz"),
                    },
                    "artifactContractVersion": "part2-task1-artifact-1",
                    "candidateId": t2_manifest["candidateId"],
                    "candidateVersion": t2_manifest["candidateVersion"],
                    "payloadCandidateVersion": t2_payload["candidateVersion"],
                    "exportVersion": t2_payload["exportVersion"],
                    "featureVersion": FEATURE_VERSION,
                    "scoringVersion": SCORING_VERSION,
                    "trainingCutoff": "2026-10-28",
                    "drawCount": 320,
                    "manifestSha256": t2_manifest["manifestSha256"],
                    "manifestFileSha256": t2_manifest_record["sha256"],
                    "payload": {
                        "candidateId": t2_payload["candidateId"],
                        "candidateVersion": t2_payload["candidateVersion"],
                        "exportVersion": t2_payload["exportVersion"],
                        "drawCount": 320,
                    },
                },
                "task3ForestExport": {
                    "files": {
                        "manifest.json": t3_manifest_record,
                        "cases.jsonl.gz": t3_files["cases.jsonl.gz"],
                        "development_lines.npz": t3_files[
                            "development_lines.npz"],
                    },
                    "artifactContractVersion": "part2-task1-artifact-1",
                    "candidateId": t3_manifest["candidateId"],
                    "candidateVersion": t3_manifest["candidateVersion"],
                    "exportVersion": t3_manifest["exportVersion"],
                    "featureVersion": FEATURE_VERSION,
                    "scoringVersion": SCORING_VERSION,
                    "drawCount": 320,
                    "caseCount": 1268,
                    "foldCutoffs": {"5": "2026-09-30", "6": "2026-10-28"},
                    "trainingCutoff": "2026-10-28",
                    "manifestSha256": t3_manifest["manifestSha256"],
                    "manifestFileSha256": t3_manifest_record["sha256"],
                },
                "task7RealHeads": {
                    "files": {
                        "predictions_manifest.json": t7_predictions_record,
                        "predictions.npz": file_record(
                            t7_dir / "predictions.npz"),
                        "cases.jsonl.gz": file_record(
                            t7_dir / "cases.jsonl.gz"),
                        "candidate_fit/artifact_manifest.json": file_record(
                            t7_candidate_fit_dir / "artifact_manifest.json"),
                        "candidate_fit/payload.json": file_record(
                            t7_candidate_fit_dir / "payload.json"),
                    },
                    "predictionsContractVersion":
                        t7_predictions_manifest["predictionsContractVersion"],
                    "candidateId": t7_predictions_manifest["candidateId"],
                    "candidateVersion":
                        t7_predictions_manifest["candidateVersion"],
                    "featureVersion": FEATURE_VERSION,
                    "scoringVersion": SCORING_VERSION,
                    "drawCount": 320,
                    "caseCount": 1268,
                    "evidenceKind": "fixture",
                    "realHeadsPresent": False,
                    "trainingCutoff": "2026-09-30",
                    "exportedArm": "independent_heads",
                    "manifestFileSha256": t7_predictions_record["sha256"],
                    "predictionsManifestSha256":
                        t7_predictions_record["sha256"],
                    "candidateFitArtifact": {
                        "artifactContractVersion": "part2-task1-artifact-1",
                        "directory": "candidate_fit",
                        "manifestFileSha256": t7_fit_manifest_record["sha256"],
                        "manifestSha256": t7_fit_manifest["manifestSha256"],
                    },
                    "candidateFitPayload": {
                        "candidateId": t7_fit_payload["candidateId"],
                        "candidateVersion": t7_fit_payload["candidateVersion"],
                        "trainingCutoff": t7_fit_payload["trainingCutoff"],
                        "evidenceKind": "fixture",
                        "realHeadsPresent": False,
                    },
                },
            },
            "predeclaration": {
                "sidecarFileName": predecl_sidecar_path.name,
                "sidecarHashMode": "raw",
                "sidecarExpectedHash": predecl_record["sha256"],
                "rawSha256": predecl_record["sha256"],
                "canonicalSha256": predecl_canonical,
                "bytes": predecl_record["bytes"],
                "sidecarFileSha256": predecl_sidecar_record["sha256"],
                "sidecarFileBytes": predecl_sidecar_record["bytes"],
                "predeclarationVersion": PREDECL_VERSION,
                "cutoff": CUTOFF,
                "scoringVersion": SCORING_VERSION,
                "featureVersion": FEATURE_VERSION,
                "frozenThresholds": list(FROZEN_THRESHOLDS),
            },
        },
        "notes": [
            FIXTURE_BANNER,
            "All files are deterministic UTF-8 text placeholders, including "
            "files named .npz/.gz/.pkl.",
            "Fixture manifests are accepted only for --check-inputs/--dry-run; "
            "actual replay runs require a real manifest and real artifacts.",
        ],
        "checksumConvention": (
            "expected entries pin raw file SHA-256/bytes; artifact manifest "
            "manifestSha256 is canonical_sha256(manifest minus manifestSha256)"),
        "checksumSemantics": {
            "raw-file-sha256": [
                "expected.sharedDataset.files.*.sha256",
                "expected.sharedDataset.reports.*.sha256",
                "expected.fitArtifacts.*.files.*.sha256",
                "expected.fitArtifacts.*.manifestFileSha256",
                "expected.comparator.task2Reference.sha256",
                "expected.componentPredictions.*.files.*.sha256",
                "expected.componentPredictions.*.manifestFileSha256",
                "expected.componentPredictions.task7RealHeads."
                "predictionsManifestSha256",
                "expected.componentPredictions.task7RealHeads."
                "candidateFitArtifact.manifestFileSha256",
                "expected.predeclaration.rawSha256",
                "expected.predeclaration.sidecarFileSha256",
                "expected.predeclaration.sidecarExpectedHash when "
                "sidecarHashMode=raw",
                "preflight.manifest.rawFileSha256",
                "preflight.inputs.* raw input-file hashes",
            ],
            "canonical-json-sha256": [
                "expected.fitArtifacts.*.manifestSha256",
                "expected.componentPredictions.*.manifestSha256",
                "expected.componentPredictions.task7RealHeads."
                "candidateFitArtifact.manifestSha256",
                "expected.predeclaration.canonicalSha256",
                "expected.predeclaration.sidecarExpectedHash when "
                "sidecarHashMode=canonical",
                "self-hashed artifact manifest top-level manifestSha256 "
                "(canonical JSON with top-level manifestSha256 removed)",
            ],
            "sidecarModeField": "expected.predeclaration.sidecarHashMode",
            "note": (
                "sidecar expected hash semantics are selected explicitly by "
                "expected.predeclaration.sidecarHashMode (raw|canonical); "
                "raw and canonical pins must each match or preflight fails"),
        },
    }
    manifest_record = write_json(output_root / "run-manifest.json", manifest)

    readme = f"""# A06a portable replay fixture bundle

**{FIXTURE_BANNER}.**

This directory is a deterministic, all-text placeholder fixture used by the
A06a portable replay preflight tests. It contains no real dataset, model,
predictive array, report, or evidence. Files named `.npz`, `.gz` and `.pkl`
contain UTF-8 placeholder text, not binary arrays or archives.

- Manifest: `run-manifest.json` (`{RUN_MANIFEST_VERSION}`)
- Manifest id: `a06a-fixture-portable-replay-1`
- Kind/evidence: `fixture-placeholder` / `fixture`
- Supported runners: `task7-real-heads`, `task8-real-components`
- Checksum labeling: `checksumSemantics` lists `raw-file-sha256` and
  `canonical-json-sha256` fields; the sidecar hash mode is explicit in
  `expected.predeclaration.sidecarHashMode` (`raw` in this fixture).
- Layout: `pathBase: "projectRoot"`, `projectRoot: "."` (manifest root); copy
  or move the whole bundle tree under another absolute root and preflight
  identities stay identical.
- Fixture manifests are accepted for `--check-inputs` / `--dry-run` only.
  Actual runner execution rejects fixture evidence and requires real artifacts.

Regenerate from the committed stdlib builder:

```bash
$PYTHON implementation/fixtures/a06a_portable_replay/build_fixture_bundle.py
```

(the builder writes to `implementation/fixtures/a06a_portable_replay_bundle`
unless `--output` is passed), then verify `SHA256SUMS`:

```bash
(cd implementation/fixtures/a06a_portable_replay_bundle && sha256sum -c SHA256SUMS)
```

## Preflight examples

```bash
$PYTHON -m fantasy_projections ml replay-check-inputs \\
  --runner task7-real-heads \\
  --manifest implementation/fixtures/a06a_portable_replay_bundle/run-manifest.json \\
  --check-inputs --allow-existing-output

$PYTHON implementation/scripts/eval_task7_real_heads.py \\
  --manifest implementation/fixtures/a06a_portable_replay_bundle/run-manifest.json \\
  --check-inputs --allow-existing-output

$PYTHON implementation/scripts/eval_task8_real_components.py \\
  --manifest implementation/fixtures/a06a_portable_replay_bundle/run-manifest.json \\
  --check-inputs --allow-existing-output
```
"""
    (output_root / "README.md").write_text(readme, encoding="utf-8")

    # Bundle-level checksum list over every file except SHA256SUMS itself.
    checksum_lines = []
    for path in sorted(p for p in output_root.rglob("*") if p.is_file()):
        relative = path.relative_to(output_root).as_posix()
        if relative == "SHA256SUMS":
            continue
        checksum_lines.append(f"{sha256_file(path)}  {relative}")
    (output_root / "SHA256SUMS").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8")
    return {
        "outputRoot": str(output_root),
        "manifestPath": str(output_root / "run-manifest.json"),
        "manifestRawSha256": manifest_record["sha256"],
        "manifestId": manifest["manifestId"],
        "runManifestVersion": manifest["runManifestVersion"],
        "files": len(checksum_lines) + 1,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        help="Output bundle directory (default: committed fixture bundle path)")
    args = parser.parse_args(argv)
    default_output = (
        Path(__file__).resolve().parents[1] /
        "a06a_portable_replay_bundle")
    result = build_fixture(args.output or default_output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
