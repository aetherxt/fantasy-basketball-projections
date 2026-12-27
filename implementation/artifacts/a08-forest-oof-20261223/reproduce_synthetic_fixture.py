"""Reproduce the A08 bounded synthetic-fixture correction check artifacts.

SYNTHETIC CONTRACT FIXTURE ONLY - NOT REAL EVIDENCE.  This script builds the
deterministic synthetic corrected dataset from test_ml_forest_oof and runs the
A08 corrected forest OOF runner, synthetic fixture-stub grading and A10 package
builder.  It never touches the database or claims real performance/activation.
"""
from __future__ import annotations

import copy
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_forest as ff
from fantasy_projections import ml_forest_oof as fo
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import replay_origin as replay
from fantasy_projections import test_ml_forest_oof as tf


def main():
    output_root = Path(__file__).resolve().parent / "synthetic_fixture"
    output_root.mkdir(parents=True, exist_ok=True)
    fixture = tf._build_fixture()
    cases = fixture["cases"]
    outcomes = fixture["outcomes"]
    manifest = fixture["manifest"]
    manifest_path = output_root / "corrected-split-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rows_path = output_root / "revision-store-rows.json"
    rows_path.write_text(
        json.dumps({"rows": fixture["rows"]}, sort_keys=True) + "\n",
        encoding="utf-8")
    dataset_dir = output_root / "synthetic_dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    features = np.stack([
        np.asarray(case["features"], dtype=np.float32) for case in cases
    ]).astype(np.float32)
    np.savez_compressed(
        dataset_dir / "features.npz", features=features,
        missingness=np.zeros((len(cases), 24), dtype=np.uint8),
        featureColumns=np.asarray(mf.FEATURE_COLUMNS, dtype=str))
    with gzip.open(dataset_dir / "cases.jsonl.gz", "wt",
                   encoding="utf-8") as handle:
        for case in cases:
            payload = {key: value for key, value in case.items()
                       if key != "features"}
            payload["featureRow"] = None
            handle.write(json.dumps(payload, allow_nan=False) + "\n")
    with gzip.open(dataset_dir / "outcomes.jsonl.gz", "wt",
                   encoding="utf-8") as handle:
        for oid in sorted(outcomes):
            handle.write(json.dumps(outcomes[oid], allow_nan=False) + "\n")
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    run = fo.run_corrected_forest_oof(
        cases, outcomes, corrected_manifest=manifest,
        revision_store=fixture["store"], grid=ff.TUNING_GRID,
        base_config={
            "nEstimators": 2, "maxFeatures": 1.0, "nJobs": 1,
        },
        tuning_draw_count=16, export_draw_count=16,
        artifact_dir=output_root / "artifacts",
        export_dir=output_root / "export",
        run_manifest_path=output_root / "run-manifest.json",
        evidence_kind="synthetic_fixture", synthetic_only=True,
        require_authoritative=True,
        execution_timestamp="2026-12-23T00:00:00+00:00",
        created_at_utc="2026-12-23T00:00:00Z",
        expected_manifest_sha256=None,
        dataset_manifest_sha256=fo._sha256_file(dataset_dir / "manifest.json"),
        verify_samples=True, sample_limit_per_block=0,
    )
    provider = tf._make_released_fixture_provider(
        output_root / "export", cases, 16)
    case_by_id = {str(case["caseId"]): case for case in cases}
    metadata = []
    with gzip.open(output_root / "export" / "cases.jsonl.gz", "rt",
                   encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                metadata.append(json.loads(line))
    released_export = replay.build_comparator_export(
        [case_by_id[str(row["caseId"])] for row in metadata], provider,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS), draw_count=16,
        alternate_scoring_weights=dict(mr.ALTERNATE_WEIGHTS))
    released_export_path = output_root / "synthetic_released_comparator_export.json"
    replay.save_comparator_export(released_export, released_export_path)
    grade = fo.grade_forest_oof_export(
        output_root / "export", cases=cases, outcomes=outcomes,
        released_export=released_export_path,
        evidence_kind="synthetic_fixture", bootstrap_replicates=20)
    (output_root / "grading.json").write_text(
        json.dumps(grade, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    package = fo.build_forest_a10_package(
        output_root / "export", output_dir=output_root / "a10",
        cases=cases, outcomes=outcomes,
        released_export=released_export_path,
        evidence_kind="synthetic_fixture", synthetic_only=True, validate=True)
    summary = {
        "evidenceKind": "synthetic_fixture",
        "syntheticOnly": True,
        "notRealEvidence": True,
        "runManifestSha256": run["runManifest"]["runManifestSha256"],
        "exportManifestSha256": run["export"]["manifestSha256"],
        "blocks": [{
            "blockId": block["blockId"],
            "fitFold": block["fitFold"],
            "fitId": block["fitId"],
            "fitManifestSha256": block["fitManifestSha256"],
            "artifactManifestSha256": block["artifactManifestSha256"],
            "selectionSource": block["tuningSelection"]["selectionSource"],
            "selectedConfig": block["tuningSelection"]["selectedConfig"],
            "validationCohortCaseCount": block["validationCohortCaseCount"],
            "trainingPartition": block["trainingPartition"],
        } for block in run["blocks"]],
        "export": {
            "caseCount": run["export"]["caseCount"],
            "lineCount": run["export"]["lineCount"],
            "drawCount": run["export"]["drawCount"],
            "cohortCoverage": run["export"]["cohortCoverage"],
            "storedSampleValidation":
                run["export"]["storedSampleValidation"],
        },
        "grading": {
            "commonScoredCases": grade["cohort"]["commonScoredCases"],
            "productionComparator": grade["productionComparator"],
            "fixtureStubComparator": grade["fixtureStubComparator"],
            "forestMetrics": grade["metrics"]["forest"],
            "releasedMetrics": grade["metrics"]["released"],
            "paired": grade["pairedComparisons"],
        },
        "a10Package": {
            "blocker": package["blocker"],
            "packageValidation": package["packageValidation"],
            "files": package["files"],
        },
    }
    (output_root / "synthetic-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "syntheticSummary": str(output_root / "synthetic-summary.json"),
        "cases": run["export"]["caseCount"],
        "lines": run["export"]["lineCount"],
        "a10Valid": bool(package["packageValidation"]),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
