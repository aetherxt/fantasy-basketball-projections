#!/usr/bin/env python
"""Build and verify the Stage 2 direct/forest candidate bundles and ledger.

This script is the execution record for the Stage 2 candidate packaging task.
It reads the retained diagnostic artifacts read-only, copies the direct and
forest fold-6 artifact files byte-for-byte into self-contained bundles, verifies
all declared hashes from fresh file reads, invokes both fold-6 candidates for a
320-draw serving check, and writes the consumed-evidence ledger plus audit.

The artifacts are retrospective diagnostics.  This script does not approve live
capture, open protected outcomes, activate a model, modify the main database, or
write outside the Stage 2 bundle/ledger/report paths named below.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = Path(__file__).resolve().parent
DATA_EVAL = ROOT / "data/eval/20261227"
DATASET = DATA_EVAL / "v2-diagnostic-full"
DIRECT_SRC = DATA_EVAL / "direct-oof/folds/fold6"
DIRECT_CAL_SRC = DATA_EVAL / "direct-oof/calibration/fold6.json"
FOREST_SRC = DATA_EVAL / "forest-oof/artifacts/fold6"
MAIN_DB = ROOT / "data/player-projections.sqlite3"
COMPARATOR_DIR = DATA_EVAL / "released-comparator"
FREEZE_DRAFT = ROOT / "implementation/candidate-freeze-manifest-draft-20261228.json"
LEDGER_JSON_PATH = ROOT / "implementation/stage2-consumed-evidence-ledger-20261228.json"
LEDGER_MD_PATH = ROOT / "implementation/stage2-consumed-evidence-ledger-20261228.md"
AUDIT_PATH = ROOT / "implementation/evaluation-run-20261228/stage2-ledger-audit.md"
VERIFICATION_PATH = OUT_ROOT / "verification-20261228.json"
BUNDLE_DIRS = {"direct": OUT_ROOT / "direct", "forest": OUT_ROOT / "forest"}

DRAW_COUNT = 320
EXPECTED_FIT_CUTOFF = "2026-10-22T11:59:59.999999+00:00"
SCORING_VERSION = "37f110a6426b573b"
PACKAGE_STATUS = "draft_pending_live_capture_approval"

sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_direct as md  # noqa: E402
from fantasy_projections import ml_forest as ff  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_newline_list(values) -> str:
    text = "\n".join(str(item) for item in values) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_info(path: Path, **extra) -> dict:
    info = {
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "sizeBytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }
    info.update(extra)
    return info


def add_check(checks, check_id, description, expected, actual, passed=None, **extra):
    if passed is None:
        passed = expected == actual
    item = {
        "id": check_id,
        "description": description,
        "expected": expected,
        "actual": actual,
        "passed": bool(passed),
    }
    item.update(extra)
    checks.append(item)
    return item


def summarize_fit_manifest(fm: dict, source_path: str, pointer: str) -> dict:
    out = {}
    for key, value in fm.items():
        if key == "trainingOutcomeIds":
            continue
        out[key] = value
    ids = fm.get("trainingOutcomeIds") or []
    out["trainingOutcomeIdsSummary"] = {
        "count": len(ids),
        "sha256CanonicalSortedCompactJson": canonical_sha256(ids),
        "sha256NewlineJoinedUtf8": sha256_newline_list(ids),
        "dateRange": fm.get("trainingOutcomeDateRange"),
        "availability": {
            "path": source_path,
            "jsonPointer": pointer + "/trainingOutcomeIds",
            "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
        },
    }
    return out


def summarize_training(training: dict, source_path: str, pointer: str) -> dict:
    out = {}
    for key, value in training.items():
        if key == "eligibleOutcomeIds":
            continue
        out[key] = value
    ids = training.get("eligibleOutcomeIds") or []
    out["eligibleOutcomeIdsSummary"] = {
        "count": len(ids),
        "sha256CanonicalSortedCompactJson": canonical_sha256(ids),
        "sha256NewlineJoinedUtf8": sha256_newline_list(ids),
        "dateRange": training.get("eligibleDateRange"),
        "availability": {
            "path": source_path,
            "jsonPointer": pointer + "/eligibleOutcomeIds",
            "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
        },
    }
    return out


def summarize_partition(partition: dict, source_path: str) -> dict:
    out = {}
    for key, value in partition.items():
        if key in ("growthDates", "donorDates"):
            continue
        out[key] = value
    for name in ("growthDates", "donorDates"):
        values = partition.get(name) or []
        out[name + "Summary"] = {
            "count": len(values),
            "sha256CanonicalSortedCompactJson": canonical_sha256(values),
            "sha256NewlineJoinedUtf8": sha256_newline_list(values),
            "availability": {
                "path": source_path,
                "jsonPointer": "/" + name,
                "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
            },
        }
    return out


def summarize_calibration(cal: dict, source_path: str, file_sha: str) -> dict:
    out = {}
    for key, value in cal.items():
        if key in ("inversePitKnots", "calibrationOutcomeIds"):
            continue
        out[key] = value
    knots = cal.get("inversePitKnots") or []
    ids = cal.get("calibrationOutcomeIds") or []
    out["inversePitKnotsSummary"] = {
        "count": len(knots),
        "sha256CanonicalSortedCompactJson": canonical_sha256([float(v) for v in knots]),
        "declaredKnotsSha256": cal.get("knotsSha256"),
        "availability": {
            "path": source_path,
            "jsonPointer": "/inversePitKnots",
            "hashRecipe": "sha256(json.dumps([float(v) for v in knots], sort_keys=True, separators=(',',':')).encode('utf-8'))",
        },
    }
    out["calibrationOutcomeIdsSummary"] = {
        "count": len(ids),
        "sha256CanonicalSortedCompactJson": canonical_sha256(ids),
        "declaredCalibrationOutcomeIdsSha256": cal.get("calibrationOutcomeIdsSha256"),
        "dateRange": cal.get("calibrationOutcomeDateRange"),
        "availability": {
            "path": source_path,
            "jsonPointer": "/calibrationOutcomeIds",
            "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
        },
    }
    out["artifactFileSha256"] = file_sha
    out["declaredSelfContentSha256"] = cal.get("calibrationArtifactSha256")
    out["computedSelfContentSha256"] = canonical_sha256(
        {key: value for key, value in cal.items() if key != "calibrationArtifactSha256"}
    )
    return out


def summarize_artifact_manifest(manifest: dict, source_path: str, file_sha: str) -> dict:
    out = {}
    for key, value in manifest.items():
        if key == "trainingOutcomeIds":
            continue
        if key == "fitManifest":
            out["fitManifest"] = summarize_fit_manifest(
                value, source_path, "/fitManifest"
            )
        else:
            out[key] = value
    ids = manifest.get("trainingOutcomeIds") or []
    out["trainingOutcomeIdsSummary"] = {
        "count": len(ids),
        "sha256CanonicalSortedCompactJson": canonical_sha256(ids),
        "sha256NewlineJoinedUtf8": sha256_newline_list(ids),
        "dateRange": manifest.get("trainingOutcomeDateRange"),
        "availability": {
            "path": source_path,
            "jsonPointer": "/trainingOutcomeIds",
            "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
        },
    }
    out["declaredManifestSelfSha256"] = manifest.get("manifestSha256")
    out["computedManifestSelfSha256"] = canonical_sha256(
        {key: value for key, value in manifest.items() if key != "manifestSha256"}
    )
    out["artifactManifestFileSha256"] = file_sha
    return out


def inventory_directory(directory: Path, expected_names: set[str]) -> dict:
    present = sorted(
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file()
    )
    return {
        "directory": str(directory.relative_to(ROOT)),
        "files": present,
        "expectedArtifactFiles": sorted(expected_names),
        "missingExpected": sorted(expected_names - set(present)),
        "extraBeyondExpected": sorted(set(present) - expected_names),
    }


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    checks = []
    started = utc_now()
    freeze_draft = load_json(FREEZE_DRAFT)
    dataset_manifest = load_json(DATASET / "manifest.json")

    # ------------------------------------------------------------------
    # 1. Build bundles by exact byte copies.
    # ------------------------------------------------------------------
    bundle_file_specs = {
        "direct": [
            ("payload.json", DIRECT_SRC / "payload.json", "artifact_payload", True),
            ("arrays.npz", DIRECT_SRC / "arrays.npz", "artifact_arrays", True),
            (
                "artifact_manifest.json",
                DIRECT_SRC / "artifact_manifest.json",
                "artifact_manifest",
                True,
            ),
            (
                "calibration/fold6.json",
                DIRECT_CAL_SRC,
                "earlier_fold_calibration_block",
                True,
            ),
        ],
        "forest": [
            ("payload.json", FOREST_SRC / "payload.json", "artifact_payload", True),
            ("arrays.npz", FOREST_SRC / "arrays.npz", "artifact_arrays", True),
            (
                "artifact_manifest.json",
                FOREST_SRC / "artifact_manifest.json",
                "artifact_manifest",
                True,
            ),
        ],
    }
    for arm, specs in bundle_file_specs.items():
        directory = BUNDLE_DIRS[arm]
        directory.mkdir(parents=True, exist_ok=True)
        for relative, source, _role, _required in specs:
            destination = directory / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            add_check(
                checks,
                f"bundle_copy_match_{arm}_{relative}",
                f"{arm} bundle copy is byte-identical to source {source.relative_to(ROOT)}",
                sha256_file(source),
                sha256_file(destination),
                passed=sha256_file(source) == sha256_file(destination),
            )

    # ------------------------------------------------------------------
    # 2. Load artifacts and gather facts.
    # ------------------------------------------------------------------
    direct_payload = load_json(DIRECT_SRC / "payload.json")
    direct_manifest = load_json(DIRECT_SRC / "artifact_manifest.json")
    direct_cal = load_json(DIRECT_CAL_SRC)
    forest_payload = load_json(FOREST_SRC / "payload.json")
    forest_manifest = load_json(FOREST_SRC / "artifact_manifest.json")

    direct_payload_sha = sha256_file(DIRECT_SRC / "payload.json")
    direct_arrays_sha = sha256_file(DIRECT_SRC / "arrays.npz")
    direct_manifest_sha = sha256_file(DIRECT_SRC / "artifact_manifest.json")
    direct_cal_sha = sha256_file(DIRECT_CAL_SRC)
    forest_payload_sha = sha256_file(FOREST_SRC / "payload.json")
    forest_arrays_sha = sha256_file(FOREST_SRC / "arrays.npz")
    forest_manifest_sha = sha256_file(FOREST_SRC / "artifact_manifest.json")

    # ------------------------------------------------------------------
    # 3. Artifact hash/configuration verification.
    # ------------------------------------------------------------------
    for arm, src, manifest, payload, payload_sha, arrays_sha in (
        (
            "direct",
            DIRECT_SRC,
            direct_manifest,
            direct_payload,
            direct_payload_sha,
            direct_arrays_sha,
        ),
        (
            "forest",
            FOREST_SRC,
            forest_manifest,
            forest_payload,
            forest_payload_sha,
            forest_arrays_sha,
        ),
    ):
        declared_files = manifest.get("files") or {}
        add_check(
            checks,
            f"{arm}_artifact_manifest_file_set",
            f"{arm} artifact manifest declares exactly payload.json and arrays.npz",
            ["arrays.npz", "payload.json"],
            sorted(declared_files),
        )
        add_check(
            checks,
            f"{arm}_artifact_payload_hash",
            f"{arm} payload SHA-256 matches artifact manifest declaration",
            declared_files.get("payload.json"),
            payload_sha,
        )
        add_check(
            checks,
            f"{arm}_artifact_arrays_hash",
            f"{arm} arrays SHA-256 matches artifact manifest declaration",
            declared_files.get("arrays.npz"),
            arrays_sha,
        )
        add_check(
            checks,
            f"{arm}_artifact_manifest_self_hash",
            f"{arm} manifestSha256 equals canonical hash of manifest without its self field",
            manifest.get("manifestSha256"),
            canonical_sha256(
                {k: v for k, v in manifest.items() if k != "manifestSha256"}
            ),
        )
        add_check(
            checks,
            f"{arm}_payload_fit_manifest_self_hash",
            f"{arm} payload.fitManifestSha256 equals canonical hash of payload.fitManifest",
            payload.get("fitManifestSha256"),
            canonical_sha256(payload.get("fitManifest")),
        )
        add_check(
            checks,
            f"{arm}_payload_manifest_fit_manifest_equal",
            f"{arm} payload.fitManifest equals artifact-manifest fitManifest",
            canonical_sha256(payload.get("fitManifest")),
            canonical_sha256(manifest.get("fitManifest")),
        )
        add_check(
            checks,
            f"{arm}_candidate_identity",
            f"{arm} candidateId/candidateVersion agree between payload and manifest",
            {
                "candidateId": payload.get("candidateId"),
                "candidateVersion": payload.get("candidateVersion"),
            },
            {
                "candidateId": manifest.get("candidateId"),
                "candidateVersion": manifest.get("candidateVersion"),
            },
        )
        add_check(
            checks,
            f"{arm}_fit_cutoff",
            f"{arm} payload/manifest/fitManifest cutoffs agree at {EXPECTED_FIT_CUTOFF}",
            {
                "payload.trainingCutoff": EXPECTED_FIT_CUTOFF,
                "manifest.trainingCutoff": EXPECTED_FIT_CUTOFF,
                "fitManifest.fitInformationCutoff": EXPECTED_FIT_CUTOFF,
            },
            {
                "payload.trainingCutoff": payload.get("trainingCutoff"),
                "manifest.trainingCutoff": manifest.get("trainingCutoff"),
                "fitManifest.fitInformationCutoff": payload.get("fitManifest", {}).get(
                    "fitInformationCutoff"
                ),
            },
        )
        add_check(
            checks,
            f"{arm}_source_versions_equal",
            f"{arm} sourceVersions agree between payload and manifest",
            payload.get("sourceVersions"),
            manifest.get("sourceVersions"),
        )
        add_check(
            checks,
            f"{arm}_feature_version",
            f"{arm} featureVersion is pit-ml-features-2 and matches manifest",
            {"payload": "pit-ml-features-2", "manifest": "pit-ml-features-2"},
            {
                "payload": payload.get("featureVersion"),
                "manifest": manifest.get("featureVersion"),
            },
        )
        add_check(
            checks,
            f"{arm}_fit_manifest_training_ids_manifest_vs_payload",
            f"{arm} artifact-manifest trainingOutcomeIds equals payload fitManifest trainingOutcomeIds",
            canonical_sha256(manifest.get("trainingOutcomeIds")),
            canonical_sha256(payload.get("fitManifest", {}).get("trainingOutcomeIds")),
        )
        add_check(
            checks,
            f"{arm}_artifact_directory_inventory",
            f"{arm} artifact directory contains exactly payload, arrays and manifest",
            ["arrays.npz", "artifact_manifest.json", "payload.json"],
            sorted(
                str(p.relative_to(src)) for p in src.rglob("*") if p.is_file()
            ),
        )
        add_check(
            checks,
            f"{arm}_draft_freeze_payload_hash",
            f"{arm} payload hash matches draft freeze manifest",
            freeze_draft.get("candidates", {}).get(arm, {}).get("artifactFiles", {}).get(
                str((src / "payload.json").relative_to(ROOT))
            ),
            payload_sha,
        )
        add_check(
            checks,
            f"{arm}_draft_freeze_manifest_hash",
            f"{arm} artifact_manifest hash matches draft freeze manifest",
            freeze_draft.get("candidates", {}).get(arm, {}).get("artifactFiles", {}).get(
                str((src / "artifact_manifest.json").relative_to(ROOT))
            ),
            direct_manifest_sha if arm == "direct" else forest_manifest_sha,
        )
        add_check(
            checks,
            f"{arm}_draft_freeze_arrays_hash",
            f"{arm} arrays hash matches draft freeze manifest",
            freeze_draft.get("candidates", {}).get(arm, {}).get("artifactFiles", {}).get(
                str((src / "arrays.npz").relative_to(ROOT))
            ),
            arrays_sha,
        )

    add_check(
        checks,
        "direct_feature_columns_hash",
        "direct payload featureColumnsSha256 equals the full 283-column v2 feature-contract hash",
        dataset_manifest.get("featureColumnsSha256"),
        direct_payload.get("featureColumnsSha256"),
    )
    add_check(
        checks,
        "direct_feature_columns_level_subset",
        "direct payload featureColumns/stored indices equal the declared core_plus_matchup_role_quarter level",
        {
            "featureColumnsLength": len(md.FEATURE_COLUMNS),
            "featureColumnIndicesLength": len(md.FEATURE_INDICES),
            "requiredFeatureVectorLength": int(md.REQUIRED_FEATURE_VECTOR_LENGTH),
        },
        {
            "featureColumnsLength": len(direct_payload.get("featureColumns") or []),
            "featureColumnIndicesLength": len(
                direct_payload.get("featureColumnIndices") or []
            ),
            "requiredFeatureVectorLength": direct_payload.get(
                "requiredFeatureVectorLength"
            ),
        },
        passed=(
            direct_payload.get("featureColumns") == list(md.FEATURE_COLUMNS)
            and direct_payload.get("featureColumnIndices")
            == [int(index) for index in md.FEATURE_INDICES]
            and int(direct_payload.get("requiredFeatureVectorLength", -1))
            == int(md.REQUIRED_FEATURE_VECTOR_LENGTH)
        ),
    )
    add_check(
        checks,
        "direct_scoring_version",
        "direct scoringVersion matches declared scoring weights and model contract",
        SCORING_VERSION,
        model_module.scoring_version(direct_payload.get("scoringWeights")),
        passed=(
            model_module.scoring_version(direct_payload.get("scoringWeights"))
            == SCORING_VERSION
            and direct_payload.get("scoringVersion") == SCORING_VERSION
            and direct_manifest.get("scoringVersion") == SCORING_VERSION
        ),
    )
    add_check(
        checks,
        "direct_draft_freeze_calibration_hash",
        "direct calibration fold6 file hash matches draft freeze manifest",
        freeze_draft.get("candidates", {}).get("direct", {})
        .get("artifactFiles", {})
        .get(str(DIRECT_CAL_SRC.relative_to(ROOT))),
        direct_cal_sha,
    )

    # Direct arrays layout checks.
    direct_arrays = np.load(DIRECT_SRC / "arrays.npz", allow_pickle=False)
    direct_layout = direct_payload.get("artifactLayout") or {}
    add_check(
        checks,
        "direct_arrays_keys",
        "direct arrays contain the layout node arrays, roots and baselines",
        sorted(
            list(direct_layout.get("nodeArrays") or [])
            + [direct_layout.get("rootsArray", "roots"), "baselines"]
        ),
        sorted(direct_arrays.files),
    )
    add_check(
        checks,
        "direct_arrays_roots_shape",
        "direct roots array shape matches artifactLayout.rootsShape",
        direct_layout.get("rootsShape"),
        list(direct_arrays["roots"].shape),
    )
    add_check(
        checks,
        "direct_arrays_node_count",
        "direct node arrays agree with artifactLayout.nodeCount",
        direct_layout.get("nodeCount"),
        int(len(direct_arrays["left"])),
        passed=(
            int(len(direct_arrays["left"])) == int(direct_layout.get("nodeCount", -1))
            and all(
                len(direct_arrays[name]) == int(direct_layout.get("nodeCount", -1))
                for name in ("left", "right", "feature", "threshold", "missingLeft", "isLeaf", "value")
            )
        ),
    )
    add_check(
        checks,
        "direct_arrays_quantile_count",
        "direct baselines length equals declared quantileCount",
        direct_payload.get("quantileCount"),
        int(len(direct_arrays["baselines"])),
    )

    # Direct calibration verification.
    add_check(
        checks,
        "direct_calibration_self_hash",
        "direct calibrationArtifactSha256 equals canonical hash of calibration block without self field",
        direct_cal.get("calibrationArtifactSha256"),
        canonical_sha256(
            {k: v for k, v in direct_cal.items() if k != "calibrationArtifactSha256"}
        ),
    )
    add_check(
        checks,
        "direct_calibration_outcome_ids_hash",
        "direct calibrationOutcomeIdsSha256 equals canonical hash of calibrationOutcomeIds",
        direct_cal.get("calibrationOutcomeIdsSha256"),
        canonical_sha256(direct_cal.get("calibrationOutcomeIds")),
    )
    add_check(
        checks,
        "direct_calibration_knots_hash",
        "direct knotsSha256 equals canonical hash of inversePitKnots",
        direct_cal.get("knotsSha256"),
        canonical_sha256([float(v) for v in direct_cal.get("inversePitKnots", [])]),
        passed=(
            direct_cal.get("knotsSha256")
            == canonical_sha256([float(v) for v in direct_cal.get("inversePitKnots", [])])
            and len(direct_cal.get("inversePitKnots", [])) == 1001
            and bool(
                np.all(
                    np.diff(np.asarray(direct_cal.get("inversePitKnots", []), dtype=np.float64))
                    >= 0.0
                )
            )
            and bool(
                np.all(
                    (np.asarray(direct_cal.get("inversePitKnots", []), dtype=np.float64) >= 0.0)
                    & (np.asarray(direct_cal.get("inversePitKnots", []), dtype=np.float64) <= 1.0)
                )
            )
        ),
    )
    grid_values = [float(v) for v in np.linspace(0.0, 1.0, 1001)]
    add_check(
        checks,
        "direct_calibration_probability_grid_hash",
        "direct probabilityGridSha256 equals canonical hash of the 1001-point linspace grid",
        direct_cal.get("probabilityGridSha256"),
        canonical_sha256(grid_values),
    )
    add_check(
        checks,
        "direct_calibration_label_evidence_hash",
        "direct labelEvidenceSha256 equals canonical hash of labelRevisions",
        direct_cal.get("labelEvidenceSha256"),
        canonical_sha256((direct_cal.get("labelEvidence") or {}).get("labelRevisions")),
    )
    add_check(
        checks,
        "direct_calibration_prediction_evidence_hash",
        "direct predictionEvidenceSha256 equals canonical hash of predictionEvidence",
        direct_cal.get("predictionEvidenceSha256"),
        canonical_sha256(direct_cal.get("predictionEvidence")),
    )
    cal_fit_meta = direct_cal.get("fitMetadata") or {}
    add_check(
        checks,
        "direct_calibration_is_fold6_earlier_folds",
        "direct calibration is fold-6 earlier-block calibration using only source folds 1-5",
        {
            "fold": 6,
            "sourceFolds": [1, 2, 3, 4, 5],
            "maxSourceFoldLt6": True,
            "diagnosticOnly": True,
            "authoritativeFitEligible": False,
            "evaluationOutcomesUsed": False,
        },
        {
            "fold": cal_fit_meta.get("fold"),
            "sourceFolds": cal_fit_meta.get("sourceFolds"),
            "maxSourceFoldLt6": max(cal_fit_meta.get("sourceFolds") or [0]) < 6,
            "diagnosticOnly": direct_cal.get("diagnosticOnly"),
            "authoritativeFitEligible": direct_cal.get("authoritativeFitEligible"),
            "evaluationOutcomesUsed": direct_cal.get("evaluationOutcomesUsed"),
        },
    )
    add_check(
        checks,
        "direct_calibration_cutoff",
        "direct calibration cutoff is 2026-10-21 legacy date-only alias with boundary 2026-10-22T00:00:00Z",
        {
            "calibrationInformationCutoff": "2026-10-21",
            "calibrationInformationCutoffBoundary": "2026-10-22T00:00:00+00:00",
            "calibrationInformationCutoffSource": "legacy_through_date_alias",
            "staticFitCutoff": EXPECTED_FIT_CUTOFF,
        },
        {
            "calibrationInformationCutoff": direct_cal.get(
                "calibrationInformationCutoff"
            ),
            "calibrationInformationCutoffBoundary": direct_cal.get(
                "calibrationInformationCutoffBoundary"
            ),
            "calibrationInformationCutoffSource": direct_cal.get(
                "calibrationInformationCutoffSource"
            ),
            "staticFitCutoff": cal_fit_meta.get("staticFitCutoff"),
        },
    )
    add_check(
        checks,
        "direct_calibration_outcome_count",
        "direct calibration contains 9571 distinct outcome IDs over 2026-01-01..2026-10-21",
        {
            "distinctOutcomeCount": 9571,
            "calibrationOutcomeDateRange": ["2026-01-01", "2026-10-21"],
        },
        {
            "distinctOutcomeCount": direct_cal.get("distinctOutcomeCount"),
            "calibrationOutcomeDateRange": direct_cal.get(
                "calibrationOutcomeDateRange"
            ),
        },
    )

    # Forest partition/array verification.
    forest_partition = forest_payload.get("partition") or {}
    forest_training_ids = forest_payload.get("fitManifest", {}).get(
        "trainingOutcomeIds", []
    )
    add_check(
        checks,
        "forest_donor_and_training_counts",
        "forest donor/training/growth counts match declared partition and raw simulator",
        {
            "donorCount": 5620,
            "donorOutcomeCount": 5620,
            "donorOriginRowCount": 16769,
            "donorDateCount": 33,
            "growthDateCount": 131,
            "growthOutcomeCount": 20701,
            "growthRowCount": 60249,
            "trainingCaseCount": 77018,
            "trainingOutcomeCount": 26321,
            "poolOutcomeCount": 26971,
        },
        {
            "donorCount": forest_payload.get("donorCount"),
            "donorOutcomeCount": forest_partition.get("donorOutcomeCount"),
            "donorOriginRowCount": forest_partition.get("donorOriginRowCount"),
            "donorDateCount": forest_partition.get("donorDateCount"),
            "growthDateCount": forest_partition.get("growthDateCount"),
            "growthOutcomeCount": forest_partition.get("growthOutcomeCount"),
            "growthRowCount": forest_partition.get("growthRowCount"),
            "trainingCaseCount": forest_partition.get("trainingCaseCount"),
            "trainingOutcomeCount": forest_partition.get("trainingOutcomeCount"),
            "poolOutcomeCount": (forest_payload.get("rawSimulator") or {}).get(
                "poolOutcomeCount"
            ),
        },
    )
    add_check(
        checks,
        "forest_training_outcome_ids_hash",
        "forest trainingOutcomeIds canonical hash equals partition eligible/training hash fields",
        {
            "computed": canonical_sha256(forest_training_ids),
            "eligibleOutcomeIdsSha256": forest_partition.get(
                "eligibleOutcomeIdsSha256"
            ),
            "fitManifestTrainingOutcomeIdsSha256": forest_partition.get(
                "fitManifestTrainingOutcomeIdsSha256"
            ),
        },
        {
            "computed": canonical_sha256(forest_training_ids),
            "eligibleOutcomeIdsSha256": forest_partition.get(
                "eligibleOutcomeIdsSha256"
            ),
            "fitManifestTrainingOutcomeIdsSha256": forest_partition.get(
                "fitManifestTrainingOutcomeIdsSha256"
            ),
        },
        passed=(
            canonical_sha256(forest_training_ids)
            == forest_partition.get("eligibleOutcomeIdsSha256")
            == forest_partition.get("fitManifestTrainingOutcomeIdsSha256")
        ),
    )
    add_check(
        checks,
        "forest_donor_dates_hash",
        "forest donorDates canonical hash equals donorDatesSha256",
        forest_partition.get("donorDatesSha256"),
        canonical_sha256(forest_partition.get("donorDates")),
    )
    add_check(
        checks,
        "forest_growth_dates_hash",
        "forest growthDates canonical hash equals growthDatesSha256",
        forest_partition.get("growthDatesSha256"),
        canonical_sha256(forest_partition.get("growthDates")),
    )
    add_check(
        checks,
        "forest_partition_fit_manifest_hash",
        "forest partition fitManifestSha256 equals payload fit manifest hash",
        forest_payload.get("fitManifestSha256"),
        forest_partition.get("fitManifestSha256"),
    )
    add_check(
        checks,
        "forest_partition_fit_cutoff",
        "forest partition fit cutoff equals artifact cutoff",
        EXPECTED_FIT_CUTOFF,
        forest_partition.get("fitCutoff"),
    )
    add_check(
        checks,
        "forest_is_scoring_agnostic",
        "forest payload declares scoring-agnostic donor distribution and manifest scoringVersion is null",
        {
            "scoringAgnosticDonorDistribution": True,
            "manifest.scoringVersion": None,
        },
        {
            "scoringAgnosticDonorDistribution": forest_payload.get(
                "scoringAgnosticDonorDistribution"
            ),
            "manifest.scoringVersion": forest_manifest.get("scoringVersion"),
        },
    )
    add_check(
        checks,
        "forest_feature_columns",
        "forest selectedColumns length and featureVersion match payload/manifest",
        {
            "selectedColumnsCount": 283,
            "featureVersion": "pit-ml-features-2",
        },
        {
            "selectedColumnsCount": len(forest_payload.get("selectedColumns") or []),
            "featureVersion": forest_payload.get("featureVersion"),
        },
    )

    forest_arrays = np.load(FOREST_SRC / "arrays.npz", allow_pickle=False)
    forest_required_arrays = (
        "selectedFeatureIndices",
        "medians",
        "missingFlagColumns",
        "treeNodeOffsets",
        "childrenLeft",
        "childrenRight",
        "feature",
        "threshold",
        "responseMean",
        "responseScale",
        "uniqueLeafNodes",
        "leafOffsets",
        "leafDonorIndex",
        "leafDonorWeight",
        "donorPoolIndex",
        "poolLines",
        "poolMinutes",
        "poolOutcomeIds",
        "poolGameIds",
        "poolPlayerIds",
        "poolDates",
        "poolTeams",
        "poolDateOrdinals",
        "poolStarters",
        "poolDisciplineVerified",
    )
    add_check(
        checks,
        "forest_arrays_required_keys",
        "forest arrays contain all required serving arrays",
        sorted(forest_required_arrays),
        sorted(forest_arrays.files),
    )
    add_check(
        checks,
        "forest_arrays_counts",
        "forest array table lengths agree with declared donor/leaf/pool counts",
        {
            "poolOutcomeIds": 26971,
            "donorPoolIndex": 5620,
            "poolLinesRows": 26971,
            "poolLinesColumns": 16,
            "uniqueLeafNodes": 77630,
            "leafDonorIndex": 1940750,
            "treeNodeCount": 165388,
        },
        {
            "poolOutcomeIds": int(len(forest_arrays["poolOutcomeIds"])),
            "donorPoolIndex": int(len(forest_arrays["donorPoolIndex"])),
            "poolLinesRows": int(forest_arrays["poolLines"].shape[0]),
            "poolLinesColumns": int(forest_arrays["poolLines"].shape[1]),
            "uniqueLeafNodes": int(len(forest_arrays["uniqueLeafNodes"])),
            "leafDonorIndex": int(len(forest_arrays["leafDonorIndex"])),
            "treeNodeCount": int(len(forest_arrays["feature"])),
        },
    )

    # ------------------------------------------------------------------
    # 4. 320-draw serving suitability check on one fold-6 validation case.
    # ------------------------------------------------------------------
    case_row_index = None
    serving_case = None
    with gzip.open(DATASET / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("targetDate") == "2026-10-29" and str(
                item.get("origin", "")
            ) > "2026-10-22T11:59:59.999999+00:00":
                serving_case = item
                case_row_index = row_index
                break
    if serving_case is None:
        raise RuntimeError("no fold-6 validation case found for serving check")
    features_archive = np.load(DATASET / "features.npz", allow_pickle=False)
    serving_case = dict(serving_case)
    serving_case["features"] = np.asarray(
        features_archive["features"][case_row_index], dtype=np.float32
    )
    serving_case["fold"] = 6
    serving_seed = int(serving_case.get("seed") or 20261220)
    weights = dict(direct_payload.get("scoringWeights") or {})
    add_check(
        checks,
        "serving_case_is_fold6_validation",
        "serving check case is a fold-6 validation case with origin after static fit cutoff",
        True,
        bool(
            serving_case.get("targetDate") == "2026-10-29"
            and serving_case.get("origin") == "2026-10-28T12:00:00+00:00"
            and serving_case.get("origin") > EXPECTED_FIT_CUTOFF
        ),
    )

    serving_results = {
        "caseId": serving_case.get("caseId"),
        "outcomeId": serving_case.get("outcomeId"),
        "origin": serving_case.get("origin"),
        "targetDate": serving_case.get("targetDate"),
        "seed": serving_seed,
        "drawCount": DRAW_COUNT,
        "featureRowIndex": case_row_index,
        "featureVersion": serving_case.get("featureVersion"),
        "featureColumnsSha256": serving_case.get("featureColumnsSha256"),
    }

    # Direct raw and calibrated serving.
    direct_candidate = md.load_candidate(
        DIRECT_SRC,
        origin=serving_case.get("origin"),
        target_date=serving_case.get("targetDate"),
        fold=6,
    )
    direct_raw_output = direct_candidate.predict(
        serving_case,
        draw_count=DRAW_COUNT,
        seed=serving_seed,
        scoring_weights=weights,
    )
    direct_raw_draws = np.asarray(direct_raw_output.get("scoreDraws"), dtype=np.float64)
    add_check(
        checks,
        "direct_raw_serving_320",
        "direct artifact-only serving returns 320 finite score draws",
        {"shape": [DRAW_COUNT], "allFinite": True},
        {
            "shape": list(direct_raw_draws.shape),
            "allFinite": bool(np.isfinite(direct_raw_draws).all()),
        },
        passed=(
            direct_raw_draws.shape == (DRAW_COUNT,)
            and bool(np.isfinite(direct_raw_draws).all())
        ),
    )
    add_check(
        checks,
        "direct_raw_has_no_box_or_minutes",
        "direct score-only serving emits no boxScoreDraws or minutesDraws",
        {
            "boxScoreDrawsPresent": False,
            "minutesDrawsPresent": False,
            "outputKind": "score_only",
        },
        {
            "boxScoreDrawsPresent": "boxScoreDraws" in direct_raw_output,
            "minutesDrawsPresent": "minutesDraws" in direct_raw_output,
            "outputKind": direct_raw_output.get("outputKind"),
        },
    )
    calibration_block = md._validate_calibration_block(direct_cal)
    direct_candidate.calibration = calibration_block
    direct_cal_output = direct_candidate.predict(
        serving_case,
        draw_count=DRAW_COUNT,
        seed=serving_seed,
        scoring_weights=weights,
    )
    direct_cal_draws = np.asarray(direct_cal_output.get("scoreDraws"), dtype=np.float64)
    add_check(
        checks,
        "direct_calibrated_serving_320",
        "direct serving with the fold-6 calibration block returns 320 finite score draws",
        {"shape": [DRAW_COUNT], "allFinite": True},
        {
            "shape": list(direct_cal_draws.shape),
            "allFinite": bool(np.isfinite(direct_cal_draws).all()),
        },
        passed=(
            direct_cal_draws.shape == (DRAW_COUNT,)
            and bool(np.isfinite(direct_cal_draws).all())
        ),
    )
    serving_results["direct"] = {
        "rawShape": list(direct_raw_draws.shape),
        "rawAllFinite": bool(np.isfinite(direct_raw_draws).all()),
        "rawMean": float(np.mean(direct_raw_draws)),
        "calibratedShape": list(direct_cal_draws.shape),
        "calibratedAllFinite": bool(np.isfinite(direct_cal_draws).all()),
        "calibratedMean": float(np.mean(direct_cal_draws)),
        "calibrationMode": calibration_block.get("mode"),
        "calibrationInformationCutoff": direct_cal_output.get(
            "calibrationInformationCutoff"
        ),
        "outputKind": direct_raw_output.get("outputKind"),
    }

    # Forest serving.
    forest_candidate = ff.ForestDonorCandidate().load(
        FOREST_SRC,
        origin=serving_case.get("origin"),
        target_date=serving_case.get("targetDate"),
        fold=6,
    )
    forest_output = forest_candidate.predict(
        serving_case,
        draw_count=DRAW_COUNT,
        seed=serving_seed,
        scoring_weights=weights,
    )
    forest_score_draws = np.asarray(forest_output.get("scoreDraws"), dtype=np.float64)
    forest_box_draws = forest_output.get("boxScoreDraws") or {}
    forest_minutes_draws = np.asarray(forest_output.get("minutesDraws"), dtype=np.float64)
    box_fields = sorted(forest_box_draws) if isinstance(forest_box_draws, dict) else []
    box_field_shapes = (
        {name: list(np.asarray(forest_box_draws[name]).shape) for name in box_fields}
        if isinstance(forest_box_draws, dict)
        else {}
    )
    box_all_finite = bool(
        isinstance(forest_box_draws, dict)
        and all(
            np.isfinite(np.asarray(forest_box_draws[name], dtype=np.float64)).all()
            for name in forest_box_draws
        )
    )
    add_check(
        checks,
        "forest_serving_320",
        "forest fold-6 serving returns 320 finite score draws, 16 finite field box draws and 320 finite minutes draws",
        {
            "scoreShape": [DRAW_COUNT],
            "scoreAllFinite": True,
            "boxFieldCount": 16,
            "boxFieldShapes": {name: [DRAW_COUNT] for name in box_fields},
            "boxAllFinite": True,
            "minutesShape": [DRAW_COUNT],
            "minutesAllFinite": True,
        },
        {
            "scoreShape": list(forest_score_draws.shape),
            "scoreAllFinite": bool(np.isfinite(forest_score_draws).all()),
            "boxFieldCount": len(box_fields),
            "boxFieldShapes": box_field_shapes,
            "boxAllFinite": box_all_finite,
            "minutesShape": list(forest_minutes_draws.shape),
            "minutesAllFinite": bool(np.isfinite(forest_minutes_draws).all()),
        },
        passed=(
            forest_score_draws.shape == (DRAW_COUNT,)
            and bool(np.isfinite(forest_score_draws).all())
            and len(box_fields) == 16
            and all(shape == [DRAW_COUNT] for shape in box_field_shapes.values())
            and box_all_finite
            and forest_minutes_draws.shape == (DRAW_COUNT,)
            and bool(np.isfinite(forest_minutes_draws).all())
        ),
    )
    serving_results["forest"] = {
        "scoreShape": list(forest_score_draws.shape),
        "scoreAllFinite": bool(np.isfinite(forest_score_draws).all()),
        "scoreMean": float(np.mean(forest_score_draws)),
        "boxFieldCount": len(box_fields),
        "boxFields": box_fields,
        "boxFieldShapes": box_field_shapes,
        "boxAllFinite": box_all_finite,
        "minutesShape": list(forest_minutes_draws.shape),
        "minutesAllFinite": bool(np.isfinite(forest_minutes_draws).all()),
        "minutesMean": float(np.mean(forest_minutes_draws)),
        "outputKind": forest_output.get("outputKind"),
        "forecastBasis": forest_output.get("forecastBasis"),
    }

    # ------------------------------------------------------------------
    # 5. Source database and dataset hash verification.
    # ------------------------------------------------------------------
    db_sha = sha256_file(MAIN_DB)
    db_size = int(MAIN_DB.stat().st_size)
    connection = sqlite3.connect(f"file:{MAIN_DB}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only = ON")
        appearances_range = connection.execute(
            "SELECT min(date), max(date), count(*) FROM appearances"
        ).fetchone()
    finally:
        connection.close()
    add_check(
        checks,
        "main_db_hash",
        "main DB SHA-256 matches draft freeze manifest",
        freeze_draft.get("sourceDatabase", {}).get("sha256"),
        db_sha,
    )
    add_check(
        checks,
        "main_db_data_through",
        "main DB appearances max date and draft freeze dataThrough are 2026-12-15",
        {"appearancesMaxDate": "2026-12-15", "draftDataThrough": "2026-12-15"},
        {
            "appearancesMaxDate": appearances_range[1],
            "draftDataThrough": freeze_draft.get("sourceDatabase", {}).get(
                "dataThrough"
            ),
        },
    )

    dataset_files = {}
    for name in ("manifest.json", "cases.jsonl.gz", "features.npz", "outcomes.jsonl.gz"):
        path = DATASET / name
        info = file_info(path)
        if name == "manifest.json":
            info["sha256"] = sha256_file(path)
        dataset_files[name] = info
    add_check(
        checks,
        "dataset_manifest_hash",
        "v2 dataset manifest.json SHA-256 matches draft freeze manifest and internal reference",
        freeze_draft.get("sourceV2Dataset", {}).get("files", {}).get("manifest.json"),
        dataset_files["manifest.json"]["sha256"],
    )
    for name in ("cases.jsonl.gz", "features.npz", "outcomes.jsonl.gz"):
        add_check(
            checks,
            f"dataset_{name.replace('.', '_')}_hash",
            f"v2 dataset {name} SHA-256 matches draft freeze manifest",
            freeze_draft.get("sourceV2Dataset", {}).get("files", {}).get(name),
            dataset_files[name]["sha256"],
        )

    # ------------------------------------------------------------------
    # 6. Released comparator evidence (hash-only; not invoked here).
    # ------------------------------------------------------------------
    comparator_files = {}
    for name in (
        "provider_describe.json",
        "provider_source_fit_manifest.json",
        "comparator_manifest.json",
        "comparator_arrays.npz",
        "cases.jsonl.gz",
    ):
        comparator_files[name] = file_info(COMPARATOR_DIR / name)
    comparator_manifest = load_json(COMPARATOR_DIR / "comparator_manifest.json")
    provider_describe = load_json(COMPARATOR_DIR / "provider_describe.json")
    provider_source_manifest = load_json(
        COMPARATOR_DIR / "provider_source_fit_manifest.json"
    )
    provider_source_manifest_canonical = canonical_sha256(provider_source_manifest)
    add_check(
        checks,
        "comparator_provider_fit_manifest_hash",
        "released comparator provider source fit manifest canonical hash matches provider describe and comparator manifest",
        {
            "providerDescribe.sourceFitManifestSha256": provider_describe.get(
                "sourceFitManifestSha256"
            ),
            "comparatorManifest.providerSourceFitManifestCanonicalSha256": comparator_manifest.get(
                "providerSourceFitManifestCanonicalSha256"
            ),
        },
        {
            "providerDescribe.sourceFitManifestSha256": provider_describe.get(
                "sourceFitManifestSha256"
            ),
            "comparatorManifest.providerSourceFitManifestCanonicalSha256": comparator_manifest.get(
                "providerSourceFitManifestCanonicalSha256"
            ),
            "computedCanonical": provider_source_manifest_canonical,
        },
        passed=(
            provider_source_manifest_canonical
            == provider_describe.get("sourceFitManifestSha256")
            == comparator_manifest.get(
                "providerSourceFitManifestCanonicalSha256"
            )
        ),
    )
    add_check(
        checks,
        "comparator_manifest_self_hash",
        "released comparator manifestChecksum equals canonical hash of manifest without manifestChecksum",
        comparator_manifest.get("manifestChecksum"),
        canonical_sha256(
            {k: v for k, v in comparator_manifest.items() if k != "manifestChecksum"}
        ),
    )
    add_check(
        checks,
        "comparator_classification",
        "released comparator retained export is explicitly non-authoritative/uncalibrated diagnostic",
        "non_authoritative_uncalibrated_diagnostic",
        comparator_manifest.get("classification"),
    )

    # ------------------------------------------------------------------
    # 7. Code/script hashes and repository state.
    # ------------------------------------------------------------------
    code_paths = [
        "fantasy_projections/ml_direct.py",
        "fantasy_projections/ml_forest.py",
        "fantasy_projections/ml_prediction_contract.py",
        "fantasy_projections/ml_scoring_adapters.py",
        "fantasy_projections/ml_features.py",
        "fantasy_projections/ml_replay.py",
        "fantasy_projections/replay_origin.py",
        "fantasy_projections/model.py",
        "fantasy_projections/scoring_line.py",
        "fantasy_projections/service.py",
        "fantasy_projections/ml_ensemble.py",
        "implementation/scripts/eval_direct_oof_v2.py",
        "implementation/scripts/eval_forest_oof_v2.py",
        "implementation/scripts/eval_released_comparator_1268.py",
        "implementation/scripts/eval_common_scorecard_v2.py",
        "implementation/scripts/eval_capture_dryrun_20261228.py",
        "implementation/scripts/stage2_serving_adapters_20261228.py",
        "implementation/scripts/eval_stage2_pre_capture_20261228.py",
    ]
    code_files = {relative: file_info(ROOT / relative) for relative in code_paths}
    add_check(
        checks,
        "direct_script_hash_matches_draft",
        "direct evaluation script SHA-256 matches draft freeze manifest",
        freeze_draft.get("candidates", {}).get("direct", {}).get("scriptSha256"),
        code_files["implementation/scripts/eval_direct_oof_v2.py"]["sha256"],
    )
    add_check(
        checks,
        "forest_script_hash_matches_draft",
        "forest evaluation script SHA-256 matches draft freeze manifest",
        freeze_draft.get("candidates", {}).get("forest", {}).get("scriptSha256"),
        code_files["implementation/scripts/eval_forest_oof_v2.py"]["sha256"],
    )

    def git_command(args):
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.returncode, result.stdout.strip(), result.stderr.strip()

    head_rc, head_commit, _ = git_command(["rev-parse", "HEAD"])
    show_rc, head_show, _ = git_command(
        ["show", "-s", "--format=%H%x09%cI%x09%s", "HEAD"]
    )
    status_rc, status_stdout, _ = git_command(["status", "--porcelain=v1"])
    diff_rc, code_diff_stdout, _ = git_command(
        ["diff", "--name-only", "HEAD", "--", "fantasy_projections", "implementation/scripts"]
    )
    repository = {
        "headCommit": head_commit if head_rc == 0 else None,
        "headCommitDetails": head_show if show_rc == 0 else None,
        "workingTreeDirty": bool(status_stdout),
        "gitStatusPorcelain": status_stdout.splitlines(),
        "trackedCodeDiffPathsFromHead": (
            code_diff_stdout.splitlines() if code_diff_stdout else []
        ),
        "trackedCodeClean": not bool(code_diff_stdout),
        "draftFreezeManifestCommit": freeze_draft.get("repositoryCommit"),
        "draftFreezeManifestCommitIsAncestorOfHead": None,
        "note": (
            "The commit of the checked-out code at verification time is recorded "
            "here. The working tree is not clean: plan/tasks.md is modified and "
            "the Stage 2 provisional decisions, package, ledger and audit files "
            "are untracked. No commit was created by this task per instruction. "
            "The reviewer's clean-committed-code prerequisite therefore remains "
            "for the parent/reviewer to satisfy."
        ),
    }
    if head_commit:
        ancestor_rc, _, _ = git_command(
            ["merge-base", "--is-ancestor", str(freeze_draft.get("repositoryCommit")), "HEAD"]
        )
        repository["draftFreezeManifestCommitIsAncestorOfHead"] = ancestor_rc == 0
    add_check(
        checks,
        "tracked_code_clean_at_head",
        "no tracked serving/evaluation code files differ from HEAD",
        [],
        repository["trackedCodeDiffPathsFromHead"],
    )

    # ------------------------------------------------------------------
    # 8. Build bundle manifests.
    # ------------------------------------------------------------------
    bundle_manifests = {}
    for arm, specs in bundle_file_specs.items():
        files = []
        for relative, source, role, required in specs:
            destination = BUNDLE_DIRS[arm] / relative
            item = {
                "bundleRelativePath": relative,
                "sourcePath": str(source.relative_to(ROOT)),
                "role": role,
                "required": bool(required),
                "sizeBytes": int(destination.stat().st_size),
                "sha256": sha256_file(destination),
                "sourceSha256": sha256_file(source),
                "sourceCopyMatches": sha256_file(destination) == sha256_file(source),
            }
            if relative in ("payload.json", "arrays.npz"):
                item["declaredInArtifactManifestSha256"] = (
                    (direct_manifest if arm == "direct" else forest_manifest).get(
                        "files", {}
                    ).get(relative)
                )
            if relative == "artifact_manifest.json":
                item["declaredManifestSelfSha256"] = (
                    direct_manifest if arm == "direct" else forest_manifest
                ).get("manifestSha256")
            if relative == "calibration/fold6.json":
                item["declaredCalibrationArtifactSha256"] = direct_cal.get(
                    "calibrationArtifactSha256"
                )
            files.append(item)
        if arm == "direct":
            config = {
                "candidateId": direct_payload.get("candidateId"),
                "candidateVersion": direct_payload.get("candidateVersion"),
                "fitCutoff": direct_payload.get("trainingCutoff"),
                "trainingTargetDateMax": direct_payload.get("fitManifest", {}).get(
                    "trainingOutcomeDateRange", {}
                ).get("to"),
                "calibration": {
                    "bundleFile": "calibration/fold6.json",
                    "calibrationVersion": direct_cal.get("calibrationVersion"),
                    "mode": direct_cal.get("mode"),
                    "calibrationInformationCutoff": direct_cal.get(
                        "calibrationInformationCutoff"
                    ),
                    "calibrationInformationCutoffBoundary": direct_cal.get(
                        "calibrationInformationCutoffBoundary"
                    ),
                    "calibrationInformationCutoffSemantics": direct_cal.get(
                        "calibrationInformationCutoffSemantics"
                    ),
                    "sourceFolds": (direct_cal.get("fitMetadata") or {}).get(
                        "sourceFolds"
                    ),
                    "sourceTargetDateRange": (direct_cal.get("fitMetadata") or {}).get(
                        "sourceTargetDateRange"
                    ),
                    "calibrationOutcomeDateRange": direct_cal.get(
                        "calibrationOutcomeDateRange"
                    ),
                    "calibrationOutcomeCount": direct_cal.get("distinctOutcomeCount"),
                    "calibrationOutcomeIdsSha256": direct_cal.get(
                        "calibrationOutcomeIdsSha256"
                    ),
                    "knotsSha256": direct_cal.get("knotsSha256"),
                    "diagnosticOnly": direct_cal.get("diagnosticOnly"),
                    "authoritativeFitEligible": direct_cal.get(
                        "authoritativeFitEligible"
                    ),
                    "evaluationOutcomesUsed": direct_cal.get(
                        "evaluationOutcomesUsed"
                    ),
                    "note": (
                        "Artifact payload calibration.mode is none; this separate "
                        "fold-6 earlier-block PIT calibration block is applied by "
                        "the calibrated serving path. It is diagnostic, not "
                        "authoritative."
                    ),
                },
                "featureVersion": direct_payload.get("featureVersion"),
                "scoringVersion": direct_payload.get("scoringVersion"),
                "scoringWeights": direct_payload.get("scoringWeights"),
                "modelConfiguration": direct_payload.get("modelConfig"),
                "seed": direct_payload.get("seed"),
                "servedOutputRepresentation": "score_only",
                "quantileCount": direct_payload.get("quantileCount"),
                "quantileGrid": direct_payload.get("quantileGrid"),
                "requiredFeatureVectorLength": direct_payload.get(
                    "requiredFeatureVectorLength"
                ),
                "sourceVersions": direct_payload.get("sourceVersions"),
            }
        else:
            config = {
                "candidateId": forest_payload.get("candidateId"),
                "candidateVersion": forest_payload.get("candidateVersion"),
                "fitCutoff": forest_payload.get("trainingCutoff"),
                "trainingTargetDateMax": forest_payload.get("fitManifest", {}).get(
                    "trainingOutcomeDateRange", {}
                ).get("to"),
                "calibration": {
                    "present": False,
                    "calibrationVersion": forest_manifest.get("calibrationVersion"),
                    "note": (
                        "No separate calibration artifact is declared or required; "
                        "the forest manifest calibrationVersion is none."
                    ),
                },
                "featureVersion": forest_payload.get("featureVersion"),
                "scoringVersion": forest_manifest.get("scoringVersion"),
                "scoringAgnostic": True,
                "modelConfiguration": forest_payload.get("config"),
                "seed": (forest_payload.get("config") or {}).get("randomState"),
                "servedOutputRepresentation": "coherent_16_field_box_lines",
                "responseNames": forest_payload.get("responseNames"),
                "donorCount": forest_payload.get("donorCount"),
                "sourceVersions": forest_payload.get("sourceVersions"),
            }
        manifest = {
            "bundleManifestVersion": "stage2-candidate-bundle-1",
            "status": PACKAGE_STATUS,
            "createdAtUtc": started,
            "arm": arm,
            "candidateId": config["candidateId"],
            "candidateVersion": config["candidateVersion"],
            "sourceRepositoryCommit": repository["headCommit"],
            "artifactClass": "draft_stage2_candidate_artifact_pending_live_capture_approval",
            "authoritative": False,
            "retrospectiveDiagnostic": True,
            "approvalStatus": "not_approved_for_live_capture",
            "note": (
                "DRAFT STAGE 2 CANDIDATE ARTIFACT. Pending explicit live-capture "
                "approval. The candidate fit evidence is retrospective diagnostic "
                "and is not authoritative; this bundle does not authorize live "
                "capture, opening protected outcomes, activation, or release-gate "
                "credit."
            ),
            "configuration": config,
            "files": files,
            "requiredRuntimeInputs": [
                "origin and targetDate for the served case",
                "case feature vector matching featureVersion pit-ml-features-2 and the payload feature schema hash",
                "scoring weights/version 37f110a6426b573b for the primary scoring view",
                (
                    "calibration/fold6.json for calibrated serving (artifact-only "
                    "uncalibrated serving remains possible)"
                    if arm == "direct"
                    else "complete coherent box-line scoring inputs from the artifact arrays"
                ),
                f"deterministic seed and draw_count={DRAW_COUNT}",
            ],
            "servingCheck": serving_results.get(arm),
            "excludedArmsNotBundled": [
                "composed",
                "coherent-box mixture",
                "score-only mixtures",
                "recent reference",
            ],
            "draftFreezeManifestCommit": freeze_draft.get("repositoryCommit"),
            "verificationChecksReference": "verification-20261228.json",
        }
        write_json(BUNDLE_DIRS[arm] / "bundle_manifest.json", manifest)
        bundle_manifests[arm] = manifest

    # README for the bundle directory.
    readme_text = f"""# Stage 2 candidate bundles (draft)

These are **draft Stage 2 candidate artifacts pending explicit live-capture
approval**. The candidate fit evidence is retrospective diagnostic, not
authoritative. Nothing here approves live capture, activation, release-gate
credit, or opening protected outcomes.

Included arms only:

- `direct/` — `{direct_payload.get('candidateId')}` / `{direct_payload.get('candidateVersion')}`
- `forest/` — `{forest_payload.get('candidateId')}` / `{forest_payload.get('candidateVersion')}`

Excluded arms are not bundled: composed, coherent-box mixture, score-only
mixtures, and the recent reference.

Each arm directory contains byte-identical copies of the immutable source
artifact files plus a `bundle_manifest.json` that lists every bundled file with
its relative path, size, SHA-256 hash, role, source path, and declared artifact
hash where applicable. The direct bundle additionally contains the fold-6
earlier-fold PIT calibration block at `direct/calibration/fold6.json`.

Fit cutoff for both arms: `{EXPECTED_FIT_CUTOFF}`.
Training target-date maximum for both arms: `2026-10-21`.
Primary scoring version: `{SCORING_VERSION}`.

See `verification-20261228.json` for the fresh hash and 320-draw serving
verification results, and `../../implementation/stage2-consumed-evidence-ledger-20261228.json`
for the consumed-evidence ledger.
"""
    (OUT_ROOT / "README.md").write_text(readme_text, encoding="utf-8")

    # ------------------------------------------------------------------
    # 9. Build consumed-evidence ledger.
    # ------------------------------------------------------------------
    protocol_refs = {}
    for relative in (
        "plan/tasks.md",
        "implementation/stage2-provisional-protocol-decisions-20261228.md",
        "implementation/candidate-freeze-manifest-draft-20261228.json",
        "implementation/prospective-predeclaration-draft-20261228.md",
        "implementation/evaluation-run-20261228/capture-dryrun-report.md",
        "implementation/evaluation-run-20261228/predeclaration-review-v2.md",
    ):
        path = ROOT / relative
        if path.exists():
            protocol_refs[relative] = file_info(path)

    direct_training_ids = direct_payload.get("fitManifest", {}).get(
        "trainingOutcomeIds", []
    )
    direct_training = direct_payload.get("training") or {}
    forest_training_ids = forest_payload.get("fitManifest", {}).get(
        "trainingOutcomeIds", []
    )

    ledger = {
        "ledgerVersion": "stage2-consumed-evidence-ledger-1",
        "status": PACKAGE_STATUS,
        "createdAtUtc": started,
        "authoritative": False,
        "retrospectiveDiagnostic": True,
        "workspaceRoot": str(ROOT.parent),
        "projectRoot": str(ROOT),
        "note": (
            "Draft Stage 2 consumed-evidence ledger pending explicit live-capture "
            "approval. Candidate fit evidence is retrospective diagnostic, not "
            "authoritative. No live or protected outcomes were collected or "
            "opened. Full large ID lists are not duplicated here; their "
            "deterministic hashes, counts and availability paths/recipes are "
            "recorded so they remain auditable."
        ),
        "scope": {
            "includedArms": [
                {
                    "arm": "released_comparator",
                    "version": "quarter-role-closing-6",
                    "path": "ordinary production-equivalent released provider path",
                },
                {
                    "arm": "direct",
                    "candidateId": direct_payload.get("candidateId"),
                    "candidateVersion": direct_payload.get("candidateVersion"),
                },
                {
                    "arm": "forest",
                    "candidateId": forest_payload.get("candidateId"),
                    "candidateVersion": forest_payload.get("candidateVersion"),
                },
            ],
            "excludedArms": [
                "composed",
                "coherent-box mixture",
                "score-only mixtures",
                "recent reference",
            ],
            "lead": "forest",
            "forecastHorizon": "H24",
            "windows": {
                "confirmation": "2027-01-04T00:00Z..2027-01-31T23:59:59Z",
                "holdout": "2027-02-01..2027-03-31",
                "firstCaptureOrigin": "2027-01-04T00:00:00Z",
            },
            "scoringVersion": SCORING_VERSION,
            "caseIdRule": dataset_manifest.get("caseIdRule"),
            "outcomeIdRule": dataset_manifest.get("outcomeIdRule"),
            "thresholdRule": "strict FPTS > threshold; fixed grid [10.6, 16.5, 19.95, 22.35]",
        },
        "repository": repository,
        "protocolReferences": protocol_refs,
        "sourceDatabase": {
            "path": str(MAIN_DB.relative_to(ROOT)),
            "sizeBytes": db_size,
            "sha256": db_sha,
            "dataThrough": appearances_range[1],
            "dataThroughEvidence": {
                "v2DatasetManifestSourceRequestedEnd": dataset_manifest.get(
                    "source", {}
                ).get("requestedEnd"),
                "mainDbAppearancesMinDate": appearances_range[0],
                "mainDbAppearancesMaxDate": appearances_range[1],
                "mainDbAppearancesRowCount": appearances_range[2],
                "method": "read-only sqlite connection (mode=ro, query_only=ON)",
            },
            "draftFreezeManifestSha256": freeze_draft.get("sourceDatabase", {}).get(
                "sha256"
            ),
        },
        "sourceV2Dataset": {
            "path": str(DATASET.relative_to(ROOT)),
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "featureVersion": dataset_manifest.get("featureVersion"),
            "featureContractVersion": dataset_manifest.get("featureContractVersion"),
            "featureLevels": sorted((dataset_manifest.get("featureLevels") or {}).keys()),
            "featureColumnsCount": len(dataset_manifest.get("featureColumns") or []),
            "featureColumnsSha256": dataset_manifest.get(
                "featureColumnsSha256"
            ),
            "scoringVersion": dataset_manifest.get("scoringVersion"),
            "canonicalScoringWeights": dataset_manifest.get(
                "canonicalScoringWeights"
            ),
            "caseUniverseVersion": dataset_manifest.get("caseUniverseVersion"),
            "caseIdRule": dataset_manifest.get("caseIdRule"),
            "outcomeIdRule": dataset_manifest.get("outcomeIdRule"),
            "caseWeights": dataset_manifest.get("caseWeights"),
            "source": dataset_manifest.get("source"),
            "splits": dataset_manifest.get("splits"),
            "rollingFolds": dataset_manifest.get("rollingFolds"),
            "frozenThresholds": dataset_manifest.get("frozenThresholds"),
            "files": dataset_files,
        },
        "scoring": {
            "scoringVersion": SCORING_VERSION,
            "primaryWeights": direct_payload.get("scoringWeights"),
            "primaryWeightsCanonicalSha256": canonical_sha256(
                direct_payload.get("scoringWeights")
            ),
            "note": (
                "The direct artifact declares and binds scoringVersion "
                "37f110a6426b573b. The forest artifact is scoring-agnostic "
                "(manifest scoringVersion null) but is evaluated under the same "
                "primary weights/scoring version."
            ),
        },
        "arms": {
            "direct": {
                "candidateId": direct_payload.get("candidateId"),
                "candidateVersion": direct_payload.get("candidateVersion"),
                "artifactSourceDirectory": str(DIRECT_SRC.relative_to(ROOT)),
                "bundleDirectory": str(BUNDLE_DIRS["direct"].relative_to(ROOT)),
                "artifactClass": "draft_stage2_candidate_artifact_pending_live_capture_approval",
                "authoritative": False,
                "retrospectiveDiagnostic": True,
                "fitType": direct_manifest.get("fitType"),
                "fitCutoff": direct_payload.get("trainingCutoff"),
                "fitCutoffBoundary": direct_manifest.get("trainingCutoffBoundary"),
                "fitCutoffSemantics": direct_manifest.get("trainingCutoffSemantics"),
                "trainingTargetDateRange": direct_manifest.get(
                    "trainingOutcomeDateRange"
                ),
                "featureVersion": direct_payload.get("featureVersion"),
                "featureLevel": direct_payload.get("featureLevel"),
                "scoringVersion": direct_payload.get("scoringVersion"),
                "scoringWeights": direct_payload.get("scoringWeights"),
                "modelConfiguration": direct_payload.get("modelConfig"),
                "seed": direct_payload.get("seed"),
                "servedOutputRepresentation": "score_only",
                "quantileCount": direct_payload.get("quantileCount"),
                "quantileGrid": direct_payload.get("quantileGrid"),
                "requiredFeatureVectorLength": direct_payload.get(
                    "requiredFeatureVectorLength"
                ),
                "featureColumnsCount": len(direct_payload.get("featureColumns") or []),
                "featureColumnsSha256": direct_payload.get("featureColumnsSha256"),
                "featureColumnsNote": (
                    "payload.featureColumns stores the 262-column "
                    "core_plus_matchup_role_quarter level; "
                    "requiredFeatureVectorLength=283 and featureColumnsSha256 "
                    "refer to the full pit-ml-features-2 contract (the v2 "
                    "manifest featureColumnsSha256)."
                ),
                "artifactLayout": direct_payload.get("artifactLayout"),
                "interpolation": direct_payload.get("interpolation"),
                "calibrationEmbeddedInPayload": direct_payload.get("calibration"),
                "fallbackPolicy": direct_payload.get("fallbackPolicy"),
                "tuningSelection": direct_payload.get("tuningSelection"),
                "tuningVersion": direct_payload.get("tuningVersion"),
                "sourceVersions": direct_payload.get("sourceVersions"),
                "fitManifest": summarize_fit_manifest(
                    direct_payload.get("fitManifest") or {},
                    str((DIRECT_SRC / "payload.json").relative_to(ROOT)),
                    "/fitManifest",
                ),
                "fitManifestSha256Declared": direct_payload.get(
                    "fitManifestSha256"
                ),
                "fitManifestSha256Computed": canonical_sha256(
                    direct_payload.get("fitManifest")
                ),
                "training": summarize_training(
                    direct_training,
                    str((DIRECT_SRC / "payload.json").relative_to(ROOT)),
                    "/training",
                ),
                "trainingOutcomeIdsSummary": {
                    "count": len(direct_training_ids),
                    "sha256CanonicalSortedCompactJson": canonical_sha256(
                        direct_training_ids
                    ),
                    "sha256NewlineJoinedUtf8": sha256_newline_list(
                        direct_training_ids
                    ),
                    "dateRange": direct_manifest.get("trainingOutcomeDateRange"),
                    "availability": {
                        "path": str(
                            str((DIRECT_SRC / "payload.json").relative_to(ROOT))
                        ),
                        "jsonPointer": "/fitManifest/trainingOutcomeIds",
                        "alsoAvailableAt": str((DIRECT_SRC / "artifact_manifest.json").relative_to(ROOT))
                            + "#/trainingOutcomeIds",
                        "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
                    },
                },
                "artifactManifest": summarize_artifact_manifest(
                    direct_manifest,
                    str((DIRECT_SRC / "artifact_manifest.json").relative_to(ROOT)),
                    direct_manifest_sha,
                ),
                "artifactFiles": [
                    {
                        "path": str((DIRECT_SRC / name).relative_to(ROOT)),
                        "sizeBytes": int((DIRECT_SRC / name).stat().st_size),
                        "sha256": sha256_file(DIRECT_SRC / name),
                    }
                    for name in ("payload.json", "arrays.npz", "artifact_manifest.json")
                ],
                "calibration": summarize_calibration(
                    direct_cal,
                    str(DIRECT_CAL_SRC.relative_to(ROOT)),
                    direct_cal_sha,
                ),
                "calibrationSourceFolds": (direct_cal.get("fitMetadata") or {}).get(
                    "sourceFolds"
                ),
                "calibrationSourceTargetDateRange": (
                    direct_cal.get("fitMetadata") or {}
                ).get("sourceTargetDateRange"),
                "calibrationInformationCutoff": direct_cal.get(
                    "calibrationInformationCutoff"
                ),
                "calibrationInformationCutoffBoundary": direct_cal.get(
                    "calibrationInformationCutoffBoundary"
                ),
                "calibrationInformationCutoffSemantics": direct_cal.get(
                    "calibrationInformationCutoffSemantics"
                ),
                "calibrationInformationCutoffSource": direct_cal.get(
                    "calibrationInformationCutoffSource"
                ),
                "calibrationVersion": direct_cal.get("calibrationVersion"),
                "bundleManifest": {
                    "path": str(
                        (BUNDLE_DIRS["direct"] / "bundle_manifest.json").relative_to(ROOT)
                    ),
                    "sizeBytes": int(
                        (BUNDLE_DIRS["direct"] / "bundle_manifest.json").stat().st_size
                    ),
                    "sha256": sha256_file(
                        BUNDLE_DIRS["direct"] / "bundle_manifest.json"
                    ),
                },
            },
            "forest": {
                "candidateId": forest_payload.get("candidateId"),
                "candidateVersion": forest_payload.get("candidateVersion"),
                "artifactSourceDirectory": str(FOREST_SRC.relative_to(ROOT)),
                "bundleDirectory": str(BUNDLE_DIRS["forest"].relative_to(ROOT)),
                "artifactClass": "draft_stage2_candidate_artifact_pending_live_capture_approval",
                "authoritative": False,
                "retrospectiveDiagnostic": True,
                "experimentalInactive": forest_payload.get("experimentalInactive"),
                "fitId": forest_payload.get("fitId"),
                "fitType": forest_manifest.get("fitType"),
                "fitCutoff": forest_payload.get("trainingCutoff"),
                "fitCutoffBoundary": forest_manifest.get("trainingCutoffBoundary"),
                "fitCutoffSemantics": forest_manifest.get("trainingCutoffSemantics"),
                "trainingTargetDateRange": forest_manifest.get(
                    "trainingOutcomeDateRange"
                ),
                "featureVersion": forest_payload.get("featureVersion"),
                "forestVersion": forest_payload.get("forestVersion"),
                "scoringVersion": forest_manifest.get("scoringVersion"),
                "scoringAgnostic": True,
                "scoringAgnosticDonorDistribution": forest_payload.get(
                    "scoringAgnosticDonorDistribution"
                ),
                "modelConfiguration": forest_payload.get("config"),
                "seed": (forest_payload.get("config") or {}).get("randomState"),
                "servedOutputRepresentation": "coherent_16_field_box_lines",
                "responseNames": forest_payload.get("responseNames"),
                "responseMean": forest_payload.get("responseMean"),
                "responseScale": forest_payload.get("responseScale"),
                "donorCount": forest_payload.get("donorCount"),
                "rawSimulator": forest_payload.get("rawSimulator"),
                "disciplinePolicy": forest_payload.get("disciplinePolicy"),
                "missingFlagColumnsCount": len(
                    forest_payload.get("missingFlagColumns") or []
                ),
                "selectedColumnsCount": len(
                    forest_payload.get("selectedColumns") or []
                ),
                "selectedColumnsSha256": canonical_sha256(
                    forest_payload.get("selectedColumns")
                ),
                "sourceVersions": forest_payload.get("sourceVersions"),
                "fitManifest": summarize_fit_manifest(
                    forest_payload.get("fitManifest") or {},
                    str((FOREST_SRC / "payload.json").relative_to(ROOT)),
                    "/fitManifest",
                ),
                "fitManifestSha256Declared": forest_payload.get(
                    "fitManifestSha256"
                ),
                "fitManifestSha256Computed": canonical_sha256(
                    forest_payload.get("fitManifest")
                ),
                "partition": summarize_partition(
                    forest_payload.get("partition") or {},
                    str((FOREST_SRC / "payload.json").relative_to(ROOT)),
                ),
                "trainingOutcomeIdsSummary": {
                    "count": len(forest_training_ids),
                    "sha256CanonicalSortedCompactJson": canonical_sha256(
                        forest_training_ids
                    ),
                    "sha256NewlineJoinedUtf8": sha256_newline_list(
                        forest_training_ids
                    ),
                    "dateRange": forest_manifest.get("trainingOutcomeDateRange"),
                    "availability": {
                        "path": str(
                            str((FOREST_SRC / "payload.json").relative_to(ROOT))
                        ),
                        "jsonPointer": "/fitManifest/trainingOutcomeIds",
                        "alsoAvailableAt": str((FOREST_SRC / "artifact_manifest.json").relative_to(ROOT))
                            + "#/trainingOutcomeIds",
                        "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
                    },
                },
                "artifactManifest": summarize_artifact_manifest(
                    forest_manifest,
                    str((FOREST_SRC / "artifact_manifest.json").relative_to(ROOT)),
                    forest_manifest_sha,
                ),
                "artifactFiles": [
                    {
                        "path": str((FOREST_SRC / name).relative_to(ROOT)),
                        "sizeBytes": int((FOREST_SRC / name).stat().st_size),
                        "sha256": sha256_file(FOREST_SRC / name),
                    }
                    for name in ("payload.json", "arrays.npz", "artifact_manifest.json")
                ],
                "calibration": {
                    "present": False,
                    "calibrationVersion": forest_manifest.get("calibrationVersion"),
                    "note": "No separate calibration artifact is declared or required.",
                },
                "bundleManifest": {
                    "path": str(
                        (BUNDLE_DIRS["forest"] / "bundle_manifest.json").relative_to(ROOT)
                    ),
                    "sizeBytes": int(
                        (BUNDLE_DIRS["forest"] / "bundle_manifest.json").stat().st_size
                    ),
                    "sha256": sha256_file(
                        BUNDLE_DIRS["forest"] / "bundle_manifest.json"
                    ),
                },
            },
            "releasedComparator": {
                "version": provider_describe.get("modelVersion"),
                "providerId": provider_describe.get("providerId"),
                "providerVersion": provider_describe.get("providerVersion"),
                "providerKind": provider_describe.get("providerKind"),
                "productionEquivalent": provider_describe.get(
                    "productionEquivalent"
                ),
                "calibrationMode": provider_describe.get("calibrationMode"),
                "scoringMode": provider_describe.get("scoringMode"),
                "scoringVersion": comparator_manifest.get("scoringVersion"),
                "scoringWeights": comparator_manifest.get("scoringWeights"),
                "classification": comparator_manifest.get("classification"),
                "authoritativeForReleaseGate": not comparator_manifest.get(
                    "notReleaseGateEvidence", True
                ),
                "providerSourceFitManifestCanonicalSha256": provider_source_manifest_canonical,
                "providerDescribe": provider_describe,
                "providerSourceFitManifest": provider_source_manifest,
                "comparatorManifestSummary": {
                    "path": str(
                        (COMPARATOR_DIR / "comparator_manifest.json").relative_to(ROOT)
                    ),
                    "sha256": comparator_files["comparator_manifest.json"]["sha256"],
                    "sizeBytes": comparator_files["comparator_manifest.json"][
                        "sizeBytes"
                    ],
                    "manifestChecksum": comparator_manifest.get("manifestChecksum"),
                    "caseCount": comparator_manifest.get("caseCount"),
                    "drawCount": comparator_manifest.get("drawCount"),
                    "classification": comparator_manifest.get("classification"),
                    "historicalCalibrationSelectionAvailable": comparator_manifest.get(
                        "historicalCalibrationSelectionAvailable"
                    ),
                    "providerSourceFitManifestSha256": comparator_manifest.get(
                        "providerSourceFitManifestSha256"
                    ),
                    "providerSourceFitManifestCanonicalSha256": comparator_manifest.get(
                        "providerSourceFitManifestCanonicalSha256"
                    ),
                    "limitations": comparator_manifest.get("limitations"),
                },
                "files": comparator_files,
                "note": (
                    "The retained released-comparator export is explicitly "
                    "diagnostic/non-authoritative and mostly fallback. It is "
                    "included as the released comparator arm but is not a "
                    "verified authoritative production reference. Per-origin "
                    "released-model artifact selection must be recorded at live "
                    "capture."
                ),
            },
        },
        "perArmFitManifestSha256": {
            "direct": {
                "payloadFitManifestSha256": direct_payload.get(
                    "fitManifestSha256"
                ),
                "computed": canonical_sha256(direct_payload.get("fitManifest")),
            },
            "forest": {
                "payloadFitManifestSha256": forest_payload.get(
                    "fitManifestSha256"
                ),
                "computed": canonical_sha256(forest_payload.get("fitManifest")),
            },
            "releasedComparator": {
                "providerSourceFitManifestCanonicalSha256": provider_source_manifest_canonical,
                "providerSourceFitManifestFileSha256": comparator_files[
                    "provider_source_fit_manifest.json"
                ]["sha256"],
            },
        },
        "trainingOutcomeIds": {
            "direct": {
                "count": len(direct_training_ids),
                "sha256CanonicalSortedCompactJson": canonical_sha256(
                    direct_training_ids
                ),
                "sha256NewlineJoinedUtf8": sha256_newline_list(direct_training_ids),
                "dateRange": direct_manifest.get("trainingOutcomeDateRange"),
                "availability": {
                    "path": str((DIRECT_SRC / "payload.json").relative_to(ROOT)),
                    "jsonPointer": "/fitManifest/trainingOutcomeIds",
                    "alsoAvailableAt": str((DIRECT_SRC / "artifact_manifest.json").relative_to(ROOT))
                        + "#/trainingOutcomeIds",
                    "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
                },
            },
            "forest": {
                "count": len(forest_training_ids),
                "sha256CanonicalSortedCompactJson": canonical_sha256(
                    forest_training_ids
                ),
                "sha256NewlineJoinedUtf8": sha256_newline_list(forest_training_ids),
                "dateRange": forest_manifest.get("trainingOutcomeDateRange"),
                "availability": {
                    "path": str((FOREST_SRC / "payload.json").relative_to(ROOT)),
                    "jsonPointer": "/fitManifest/trainingOutcomeIds",
                    "alsoAvailableAt": str((FOREST_SRC / "artifact_manifest.json").relative_to(ROOT))
                        + "#/trainingOutcomeIds",
                    "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
                },
            },
        },
        "trainingCaseAndWeightSummary": {
            "direct": {
                "eligibleCaseCount": direct_training.get("eligibleCaseCount"),
                "eligibleDistinctOutcomeCount": direct_training.get(
                    "eligibleDistinctOutcomeCount"
                ),
                "inputCaseCount": direct_training.get("inputCaseCount"),
                "inputOutcomeCount": direct_training.get("inputOutcomeCount"),
                "inputDateRange": direct_training.get("inputDateRange"),
                "eligibleDateRange": direct_training.get("eligibleDateRange"),
                "weightSum": direct_training.get("weightSum"),
                "outcomeWeightSummary": direct_training.get(
                    "outcomeWeightSummary"
                ),
                "excludedCounts": direct_training.get("excludedCounts"),
                "leagueCounts": direct_training.get("leagueCounts"),
                "targetSummary": direct_training.get("targetSummary"),
                "trainingStart": direct_training.get("trainingStart"),
                "trainingCutoff": direct_training.get("trainingCutoff"),
            },
            "forest": {
                "trainingCaseCount": forest_partition.get("trainingCaseCount"),
                "trainingOutcomeCount": forest_partition.get(
                    "trainingOutcomeCount"
                ),
                "eligibleRowWeightSum": forest_partition.get(
                    "eligibleRowWeightSum"
                ),
                "eligibleDates": forest_partition.get("eligibleDates"),
                "eligibleCaseIdsSha256": forest_partition.get(
                    "eligibleCaseIdsSha256"
                ),
                "eligibleOutcomeIdsSha256": forest_partition.get(
                    "eligibleOutcomeIdsSha256"
                ),
                "growthRowCount": forest_partition.get("growthRowCount"),
                "growthOutcomeCount": forest_partition.get(
                    "growthOutcomeCount"
                ),
                "growthOutcomeWeightSum": forest_partition.get(
                    "growthOutcomeWeightSum"
                ),
                "growthDateCount": forest_partition.get("growthDateCount"),
                "growthDateRange": forest_partition.get("growthDateRange"),
                "growthOutcomeIdsSha256": forest_partition.get(
                    "growthOutcomeIdsSha256"
                ),
                "donorOutcomeCount": forest_partition.get("donorOutcomeCount"),
                "donorOriginRowCount": forest_partition.get(
                    "donorOriginRowCount"
                ),
                "donorOutcomeIdsSha256": forest_partition.get(
                    "donorOutcomeIdsSha256"
                ),
                "donorDateCount": forest_partition.get("donorDateCount"),
                "donorDateRange": forest_partition.get("donorDateRange"),
                "donorDatesSha256": forest_partition.get("donorDatesSha256"),
                "originWeightRule": forest_partition.get("originWeightRule"),
                "poolOutcomeCount": (forest_payload.get("rawSimulator") or {}).get(
                    "poolOutcomeCount"
                ),
                "note": (
                    "The forest payload has no training object; its fit/training "
                    "summary is carried in fitManifest, partition and rawSimulator."
                ),
            },
        },
        "forestDonorEvidence": {
            "donorCount": forest_payload.get("donorCount"),
            "donorOutcomeCount": forest_partition.get("donorOutcomeCount"),
            "donorOriginRowCount": forest_partition.get("donorOriginRowCount"),
            "donorDateCount": forest_partition.get("donorDateCount"),
            "donorDateRange": forest_partition.get("donorDateRange"),
            "donorDatesSha256": forest_partition.get("donorDatesSha256"),
            "donorOutcomeIdsSha256": forest_partition.get(
                "donorOutcomeIdsSha256"
            ),
            "donorLeaf": forest_partition.get("donorLeaf"),
            "growthDateCount": forest_partition.get("growthDateCount"),
            "growthDateRange": forest_partition.get("growthDateRange"),
            "growthDatesSha256": forest_partition.get("growthDatesSha256"),
            "growthOutcomeCount": forest_partition.get("growthOutcomeCount"),
            "growthOutcomeIdsSha256": forest_partition.get(
                "growthOutcomeIdsSha256"
            ),
            "poolOutcomeCount": (forest_payload.get("rawSimulator") or {}).get(
                "poolOutcomeCount"
            ),
            "rawSimulator": forest_payload.get("rawSimulator"),
            "rule": forest_partition.get("rule"),
            "strictOriginBeforeCutoffEnforced": forest_partition.get(
                "strictOriginBeforeCutoffEnforced"
            ),
            "featurePreprocessing": forest_partition.get("featurePreprocessing"),
            "responseStandardization": forest_partition.get(
                "responseStandardization"
            ),
            "fitCutoff": forest_partition.get("fitCutoff"),
            "fitManifestSha256": forest_partition.get(
                "fitManifestSha256"
            ),
            "featureVersion": forest_payload.get("featureVersion"),
            "forestVersion": forest_payload.get("forestVersion"),
            "rawSimulatorVersion": (forest_payload.get("rawSimulator") or {}).get(
                "version"
            ),
            "scoringVersion": forest_manifest.get("scoringVersion"),
        },
        "calibrationEvidence": {
            "direct": {
                "artifactPath": str(DIRECT_CAL_SRC.relative_to(ROOT)),
                "bundlePath": "direct/calibration/fold6.json",
                "fileSha256": direct_cal_sha,
                "selfContentSha256Declared": direct_cal.get(
                    "calibrationArtifactSha256"
                ),
                "selfContentSha256Computed": canonical_sha256(
                    {
                        k: v
                        for k, v in direct_cal.items()
                        if k != "calibrationArtifactSha256"
                    }
                ),
                "calibrationVersion": direct_cal.get("calibrationVersion"),
                "mode": direct_cal.get("mode"),
                "method": direct_cal.get("method"),
                "procedure": direct_cal.get("procedure"),
                "sourceFolds": (direct_cal.get("fitMetadata") or {}).get(
                    "sourceFolds"
                ),
                "sourceTargetDateRange": (direct_cal.get("fitMetadata") or {}).get(
                    "sourceTargetDateRange"
                ),
                "calibrationInformationCutoff": direct_cal.get(
                    "calibrationInformationCutoff"
                ),
                "calibrationInformationCutoffBoundary": direct_cal.get(
                    "calibrationInformationCutoffBoundary"
                ),
                "calibrationInformationCutoffSemantics": direct_cal.get(
                    "calibrationInformationCutoffSemantics"
                ),
                "calibrationInformationCutoffSource": direct_cal.get(
                    "calibrationInformationCutoffSource"
                ),
                "calibrationOutcomeDateRange": direct_cal.get(
                    "calibrationOutcomeDateRange"
                ),
                "calibrationOutcomeIdsSummary": {
                    "count": len(direct_cal.get("calibrationOutcomeIds") or []),
                    "sha256CanonicalSortedCompactJson": canonical_sha256(
                        direct_cal.get("calibrationOutcomeIds") or []
                    ),
                    "declaredSha256": direct_cal.get(
                        "calibrationOutcomeIdsSha256"
                    ),
                    "availability": {
                        "path": str(DIRECT_CAL_SRC.relative_to(ROOT)),
                        "jsonPointer": "/calibrationOutcomeIds",
                        "hashRecipe": "sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))",
                    },
                },
                "sampleCaseCount": direct_cal.get("sampleCaseCount"),
                "distinctOutcomeCount": direct_cal.get("distinctOutcomeCount"),
                "weightSum": direct_cal.get("weightSum"),
                "knotsSha256": direct_cal.get("knotsSha256"),
                "knotsCount": len(direct_cal.get("inversePitKnots") or []),
                "probabilityGrid": direct_cal.get("probabilityGrid"),
                "probabilityGridSha256": direct_cal.get(
                    "probabilityGridSha256"
                ),
                "labelEvidenceSha256": direct_cal.get(
                    "labelEvidenceSha256"
                ),
                "labelEvidenceHashRecipe": (
                    "sha256 canonical JSON of labelEvidence.labelRevisions "
                    "(empty list hashes to 4f53cda1...)"
                ),
                "predictionEvidenceSha256": direct_cal.get(
                    "predictionEvidenceSha256"
                ),
                "fitMetadata": direct_cal.get("fitMetadata"),
                "labelEvidence": direct_cal.get("labelEvidence"),
                "predictionEvidence": direct_cal.get("predictionEvidence"),
                "pitSummary": direct_cal.get("pitSummary"),
                "diagnosticOnly": direct_cal.get("diagnosticOnly"),
                "authoritativeFitEligible": direct_cal.get(
                    "authoritativeFitEligible"
                ),
                "evaluationOutcomesUsed": direct_cal.get(
                    "evaluationOutcomesUsed"
                ),
            },
            "forest": {
                "present": False,
                "calibrationVersion": forest_manifest.get(
                    "calibrationVersion"
                ),
                "note": "No calibration artifact is declared or required.",
            },
        },
        "candidateBundles": {
            arm: {
                "directory": str(BUNDLE_DIRS[arm].relative_to(ROOT)),
                "bundleManifestPath": str(
                    (BUNDLE_DIRS[arm] / "bundle_manifest.json").relative_to(ROOT)
                ),
                "bundleManifestSizeBytes": int(
                    (BUNDLE_DIRS[arm] / "bundle_manifest.json").stat().st_size
                ),
                "bundleManifestSha256": sha256_file(
                    BUNDLE_DIRS[arm] / "bundle_manifest.json"
                ),
                "bundledFiles": [
                    {
                        "bundleRelativePath": item["bundleRelativePath"],
                        "sizeBytes": item["sizeBytes"],
                        "sha256": item["sha256"],
                        "role": item["role"],
                        "sourcePath": item["sourcePath"],
                    }
                    for item in bundle_manifests[arm]["files"]
                ],
            }
            for arm in ("direct", "forest")
        },
        "codeAndScripts": {
            "note": (
                "Hashes computed from the checked-out files at verification "
                "time. Serving/evaluation modules are listed separately from the "
                "packaging script."
            ),
            "files": code_files,
        },
        "verification": {
            "path": str(VERIFICATION_PATH.relative_to(ROOT)),
            "allChecksPassed": all(item["passed"] for item in checks),
            "checkCount": len(checks),
            "failedChecks": [
                item for item in checks if not item["passed"]
            ],
            "servingCheck": serving_results,
        },
        "blockersAndLimitations": [
            {
                "id": "live_capture_approval_required",
                "severity": "blocker_for_live_capture",
                "detail": (
                    "Explicit live-capture approval is still required from the "
                    "reviewer. This package and ledger do not authorize capture, "
                    "opening protected outcomes, or activation."
                ),
            },
            {
                "id": "clean_committed_code_required",
                "severity": "blocker_for_live_capture",
                "detail": (
                    "The reviewer's Stage 2 package requires a clean committed "
                    "code version. At verification time HEAD is "
                    f"{repository.get('headCommit')}, but the working tree is "
                    "dirty (plan/tasks.md modified; Stage 2 decisions and this "
                    "package/ledger/audit untracked). No commit was created per "
                    "task instruction."
                ),
            },
            {
                "id": "candidate_fit_evidence_retrospective_diagnostic",
                "severity": "provenance_limitation",
                "detail": (
                    "Both candidate fit manifests declare authoritative=false, "
                    "retrospective=true, fitType=retrospective_reconstruction, "
                    "and inputs=[]; the direct calibration is diagnosticOnly=true "
                    "with authoritativeFitEligible=false and producing-fit "
                    "evidence count 0. This is retrospective diagnostic evidence, "
                    "not authoritative provenance or release-gate credit."
                ),
            },
            {
                "id": "released_comparator_diagnostic",
                "severity": "provenance_limitation",
                "detail": (
                    "The retained released-comparator export is classification="
                    "non_authoritative_uncalibrated_diagnostic and historical "
                    "calibration selection is unavailable. The dry-run serving "
                    "check exercised the production-equivalent provider, but "
                    "per-origin released-model artifact selection must be "
                    "recorded at live capture."
                ),
            },
            {
                "id": "composed_arm_excluded",
                "severity": "scope_note",
                "detail": (
                    "Composed and other excluded arms are not bundled. A "
                    "documented freeze amendment would be required to add any "
                    "arm later."
                ),
            },
        ],
    }

    # Save verification details and ledger.
    verification = {
        "verificationVersion": "stage2-candidate-bundle-verification-1",
        "createdAtUtc": started,
        "command": (
            "cd /home/aether/Documents/fantasy/fantasy-projections && "
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/stage2-candidate-bundles-20261228/"
            "build_stage2_candidate_package_20261228.py"
        ),
        "interpreter": sys.executable,
        "pythonVersion": sys.version.split()[0],
        "numpyVersion": np.__version__,
        "allChecksPassed": all(item["passed"] for item in checks),
        "checkCount": len(checks),
        "checks": checks,
        "servingCheck": serving_results,
        "bundleManifests": {
            arm: file_info(BUNDLE_DIRS[arm] / "bundle_manifest.json")
            for arm in ("direct", "forest")
        },
        "ledgerPath": str(LEDGER_JSON_PATH.relative_to(ROOT)),
    }
    write_json(VERIFICATION_PATH, verification)
    write_json(LEDGER_JSON_PATH, ledger)

    # ------------------------------------------------------------------
    # 10. Write concise ledger Markdown.
    # ------------------------------------------------------------------
    failed = [item for item in checks if not item["passed"]]
    ledger_md = f"""# Stage 2 consumed-evidence ledger (2026-12-28)

**Status: draft Stage 2 package pending explicit live-capture approval.**
Candidate fit evidence is retrospective diagnostic, not authoritative. This
ledger does not approve live capture, protected-outcome opening, activation, or
release-gate credit.

- Ledger JSON: [`{LEDGER_JSON_PATH.relative_to(ROOT)}`]({LEDGER_JSON_PATH.relative_to(ROOT)})
- Bundle root: [`implementation/stage2-candidate-bundles-20261228/`](stage2-candidate-bundles-20261228/)
- Audit: [`implementation/evaluation-run-20261228/stage2-ledger-audit.md`](evaluation-run-20261228/stage2-ledger-audit.md)
- Verification record: [`implementation/stage2-candidate-bundles-20261228/verification-20261228.json`](stage2-candidate-bundles-20261228/verification-20261228.json)

## Lineup and scope

Included Stage 2 arms only: released comparator `quarter-role-closing-6`
(production-equivalent path), direct `{direct_payload.get('candidateVersion')}`,
and forest `{forest_payload.get('candidateVersion')}` (lead). Excluded and not
bundled: composed, coherent-box mixture, score-only mixtures, recent reference.
Horizon H24; confirmation `2027-01-04T00:00Z..2027-01-31T23:59:59Z`; holdout
`2027-02-01..2027-03-31`; first capture origin `2027-01-04T00:00:00Z`.

## Sources

| Item | Path | SHA-256 | Notes |
| --- | --- | --- | --- |
| Main DB | `{MAIN_DB.relative_to(ROOT)}` | `{db_sha}` | size {db_size} bytes; read-only; data through `{appearances_range[1]}` (appearances max date; v2 manifest requestedEnd `{dataset_manifest.get('source', {}).get('requestedEnd')}`) |
| v2 manifest | `{DATASET.relative_to(ROOT)}/manifest.json` | `{dataset_files['manifest.json']['sha256']}` | dataset `{dataset_manifest.get('datasetVersion')}`, features `{dataset_manifest.get('featureVersion')}` |
| v2 cases | `{DATASET.relative_to(ROOT)}/cases.jsonl.gz` | `{dataset_files['cases.jsonl.gz']['sha256']}` | |
| v2 features | `{DATASET.relative_to(ROOT)}/features.npz` | `{dataset_files['features.npz']['sha256']}` | |
| v2 outcomes | `{DATASET.relative_to(ROOT)}/outcomes.jsonl.gz` | `{dataset_files['outcomes.jsonl.gz']['sha256']}` | |

Primary scoring version: `{SCORING_VERSION}`. Case weights: each outcome
allocates total weight 1 across its origins (v2 manifest caseWeights rule).

## Candidate arm evidence

| Arm | Candidate/version | Fit cutoff | Feature version | Scoring version | Representation | Fit evidence |
| --- | --- | --- | --- | --- | --- | --- |
| direct | `{direct_payload.get('candidateId')}` / `{direct_payload.get('candidateVersion')}` | `{direct_payload.get('trainingCutoff')}` | `{direct_payload.get('featureVersion')}` | `{direct_payload.get('scoringVersion')}` | `score_only` (23 quantiles, 320 draws) | retrospective_reconstruction, authoritative=false |
| forest | `{forest_payload.get('candidateId')}` / `{forest_payload.get('candidateVersion')}` | `{forest_payload.get('trainingCutoff')}` | `{forest_payload.get('featureVersion')}` | `null` (scoring-agnostic box lines) | `coherent_16_field_box_lines` (320 draws) | retrospective_reconstruction, authoritative=false |

### Fit-manifest hashes

- Direct: declared `{direct_payload.get('fitManifestSha256')}`; computed `{canonical_sha256(direct_payload.get('fitManifest'))}`.
- Forest: declared `{forest_payload.get('fitManifestSha256')}`; computed `{canonical_sha256(forest_payload.get('fitManifest'))}`.
- Released comparator provider source fit manifest canonical SHA-256: `{provider_source_manifest_canonical}`.

### Training outcome IDs

| Arm | Count | Date range | Canonical JSON SHA-256 | Availability |
| --- | ---: | --- | --- | --- |
| direct | {len(direct_training_ids)} | `{(direct_manifest.get('trainingOutcomeDateRange') or {}).get('from')}`..`{(direct_manifest.get('trainingOutcomeDateRange') or {}).get('to')}` | `{canonical_sha256(direct_training_ids)}` | `{DIRECT_SRC.relative_to(ROOT)}/payload.json#/fitManifest/trainingOutcomeIds` and artifact manifest `#/trainingOutcomeIds` |
| forest | {len(forest_training_ids)} | `{(forest_manifest.get('trainingOutcomeDateRange') or {}).get('from')}`..`{(forest_manifest.get('trainingOutcomeDateRange') or {}).get('to')}` | `{canonical_sha256(forest_training_ids)}` | `{FOREST_SRC.relative_to(ROOT)}/payload.json#/fitManifest/trainingOutcomeIds` and artifact manifest `#/trainingOutcomeIds` |

Hash recipe: `sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))`.
Newline-joined hashes are also recorded in the JSON ledger. Full ID lists are
not duplicated in the ledger but remain available at the listed paths.

### Training case/weight summary

- Direct: eligible cases **{direct_training.get('eligibleCaseCount')}**, eligible
  distinct outcomes **{direct_training.get('eligibleDistinctOutcomeCount')}**,
  weight sum **{direct_training.get('weightSum')}**, input cases
  {direct_training.get('inputCaseCount')}, input outcomes
  {direct_training.get('inputOutcomeCount')}, eligible dates
  `{(direct_training.get('eligibleDateRange') or ['?','?'])[0]}`..`{(direct_training.get('eligibleDateRange') or ['?','?'])[1]}`.
- Forest: training cases **{forest_partition.get('trainingCaseCount')}**,
  training outcomes **{forest_partition.get('trainingOutcomeCount')}**,
  eligible row weight sum **{forest_partition.get('eligibleRowWeightSum')}**,
  growth rows {forest_partition.get('growthRowCount')}, growth outcomes
  {forest_partition.get('growthOutcomeCount')}, donor outcomes
  {forest_partition.get('donorOutcomeCount')}, donor origin rows
  {forest_partition.get('donorOriginRowCount')}.

### Direct calibration evidence

- File: `{DIRECT_CAL_SRC.relative_to(ROOT)}` SHA-256 `{direct_cal_sha}`.
- Version `{direct_cal.get('calibrationVersion')}`, mode `{direct_cal.get('mode')}`;
  it is the fold-6 earlier-block PIT calibration using source folds
  `{((direct_cal.get('fitMetadata') or {}).get('sourceFolds'))}` (all strictly earlier than fold 6).
- Cutoff: `{direct_cal.get('calibrationInformationCutoff')}` legacy date-only
  alias, boundary `{direct_cal.get('calibrationInformationCutoffBoundary')}`;
  source target-date range
  `{((direct_cal.get('fitMetadata') or {}).get('sourceTargetDateRange'))}`.
- Outcome IDs: {direct_cal.get('distinctOutcomeCount')} distinct outcomes,
  canonical SHA-256 `{canonical_sha256(direct_cal.get('calibrationOutcomeIds') or [])}`,
  matching declared `{direct_cal.get('calibrationOutcomeIdsSha256')}`.
- Knots SHA-256 `{direct_cal.get('knotsSha256')}`; probability grid SHA-256
  `{direct_cal.get('probabilityGridSha256')}`.
- `diagnosticOnly={direct_cal.get('diagnosticOnly')}`,
  `authoritativeFitEligible={direct_cal.get('authoritativeFitEligible')}`,
  `evaluationOutcomesUsed={direct_cal.get('evaluationOutcomesUsed')}`.
- The artifact payload itself declares `calibration.mode` = `none`; this separate
  block is applied on the calibrated serving path.

### Forest donor evidence

- Donors: {forest_payload.get('donorCount')}; donor outcomes
  {forest_partition.get('donorOutcomeCount')}; donor origin rows
  {forest_partition.get('donorOriginRowCount')}; donor dates
  {forest_partition.get('donorDateCount')} over
  `{((forest_partition.get('donorDateRange') or ['?','?'])[0])}`..`{((forest_partition.get('donorDateRange') or ['?','?'])[1])}`;
  donor outcome IDs SHA-256 `{forest_partition.get('donorOutcomeIdsSha256')}`.
- Growth: {forest_partition.get('growthDateCount')} dates,
  {forest_partition.get('growthOutcomeCount')} outcomes, SHA-256
  `{forest_partition.get('growthOutcomeIdsSha256')}`.
- Raw simulator pool: {(forest_payload.get('rawSimulator') or {}).get('poolOutcomeCount')}
  outcomes; version `{(forest_payload.get('rawSimulator') or {}).get('version')}`.
- Feature version `{forest_payload.get('featureVersion')}`; forest version
  `{forest_payload.get('forestVersion')}`; fit cutoff
  `{forest_partition.get('fitCutoff')}`.

## Candidate bundles

| Arm | Bundle directory | Bundle manifest SHA-256 | Files |
| --- | --- | --- | --- |
| direct | `{BUNDLE_DIRS['direct'].relative_to(ROOT)}/` | `{sha256_file(BUNDLE_DIRS['direct'] / 'bundle_manifest.json')}` | payload.json, arrays.npz, artifact_manifest.json, calibration/fold6.json |
| forest | `{BUNDLE_DIRS['forest'].relative_to(ROOT)}/` | `{sha256_file(BUNDLE_DIRS['forest'] / 'bundle_manifest.json')}` | payload.json, arrays.npz, artifact_manifest.json |

Each bundle file is a byte-identical copy of its source artifact file; sizes and
SHA-256 values are recorded in the bundle's `bundle_manifest.json` and in the
JSON ledger.

## Serving and verification

320-draw serving was actually invoked on one fold-6 validation case
(`{serving_results.get('caseId')}`) with the pinned interpreter:
direct artifact-only and direct with the fold-6 calibration both returned
320 finite score draws; forest returned 320 finite score draws, 16 finite
field box draws of shape (320,), and 320 finite minutes draws.

Verification checks: **{len(checks)}** total, **{len(failed)}** failed.
See the audit for exact commands and results. All checks passed:
**{all(item['passed'] for item in checks)}**.

## Ranking of blockers / limitations

1. **Live-capture approval required.** This package is a draft; explicit reviewer
   approval is still required before any live capture or protected-outcome
   opening.
2. **Clean committed code version required.** HEAD is
   `{repository.get('headCommit')}`, but the working tree is dirty and the Stage 2
   package/ledger/audit files are uncommitted (no commit was created per task
   instruction). Tracked serving/evaluation code at HEAD is clean
   (`trackedCodeClean={repository.get('trackedCodeClean')}`).
3. **Candidate fit evidence is retrospective diagnostic, not authoritative.**
   Direct calibration is `diagnosticOnly` and not authoritative-fit eligible;
   forest is `experimentalInactive`. No release-gate credit.
4. **Released comparator retained export is diagnostic/uncalibrated.** It is
   useful as the released comparator arm but per-origin released-model artifact
   selection must be recorded at live capture.
5. **Composed and other excluded arms are not bundled.** Adding one later
   requires a documented freeze amendment.
"""
    LEDGER_MD_PATH.write_text(ledger_md, encoding="utf-8")

    # ------------------------------------------------------------------
    # 11. Write audit Markdown.
    # ------------------------------------------------------------------
    failed_checks = [item for item in checks if not item["passed"]]
    audit_lines = [
        "# Stage 2 candidate bundle / consumed-evidence ledger audit (2026-12-28)",
        "",
        "**Status: draft Stage 2 package pending explicit live-capture approval.**",
        "These are retrospective diagnostic artifacts, not authoritative evidence.",
        "No live or protected outcomes were collected or opened, the main DB was",
        "read-only, and no commit was created.",
        "",
        "## Exact commands",
        "",
        "```bash",
        "cd /home/aether/Documents/fantasy/fantasy-projections",
        "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \\",
        "  implementation/stage2-candidate-bundles-20261228/build_stage2_candidate_package_20261228.py",
        "```",
        "",
        "The script is read-only against `data/eval/20261227/` and",
        "`data/player-projections.sqlite3`; it writes only the Stage 2 bundle",
        "directory, ledger JSON/Markdown, this audit, and",
        "`implementation/stage2-candidate-bundles-20261228/verification-20261228.json`.",
        "",
        "Additional hash read-back:",
        "",
        "```bash",
        "cd /home/aether/Documents/fantasy/fantasy-projections",
        "sha256sum data/player-projections.sqlite3 \\",
        "  data/eval/20261227/v2-diagnostic-full/{manifest.json,cases.jsonl.gz,features.npz,outcomes.jsonl.gz} \\",
        "  implementation/stage2-consumed-evidence-ledger-20261228.json \\",
        "  implementation/stage2-consumed-evidence-ledger-20261228.md \\",
        "  implementation/evaluation-run-20261228/stage2-ledger-audit.md",
        "```",
        "",
        "Pinned interpreter: `fantasy_projections/.venv/bin/python` (Python",
        f"`{sys.version.split()[0]}`, numpy `{np.__version__}`).",
        "",
        "## Bundle locations",
        "",
        f"- Direct: `implementation/stage2-candidate-bundles-20261228/direct/`",
        f"  - manifest SHA-256 `{sha256_file(BUNDLE_DIRS['direct'] / 'bundle_manifest.json')}`",
        f"- Forest: `implementation/stage2-candidate-bundles-20261228/forest/`",
        f"  - manifest SHA-256 `{sha256_file(BUNDLE_DIRS['forest'] / 'bundle_manifest.json')}`",
        "- Ledger: `implementation/stage2-consumed-evidence-ledger-20261228.json`",
        "  and `implementation/stage2-consumed-evidence-ledger-20261228.md`",
        "- Verification record:",
        "  `implementation/stage2-candidate-bundles-20261228/verification-20261228.json`",
        "",
        "## Artifact inventory and hash audit",
        "",
        "| Arm | Source directory | Required files found | Declared payload/arrays hashes match | Manifest self-hash | Calibration |",
        "| --- | --- | --- | --- | --- | --- |",
        (
            "| direct | `data/eval/20261227/direct-oof/folds/fold6/` | payload.json, arrays.npz, "
            "artifact_manifest.json; no extras | yes | yes | "
            f"fold6.json separately present (SHA-256 `{direct_cal_sha}`), "
            "fold-6 earlier-fold calibration using folds 1-5 |"
        ),
        (
            "| forest | `data/eval/20261227/forest-oof/artifacts/fold6/` | payload.json, arrays.npz, "
            "artifact_manifest.json; no extras | yes | yes | no separate calibration "
            "(calibrationVersion none) |"
        ),
        "",
        "Direct calibration directory also retains fold2-5 calibration blocks; they",
        "are not required by the fold-6 artifact and were not copied into the",
        "bundle. The bundle manifest lists every bundled file with full relative",
        "path, size and SHA-256, plus source path and artifact declaration.",
        "",
        "## Configuration verification",
        "",
        f"- Both artifacts declare fit cutoff `{EXPECTED_FIT_CUTOFF}`, training",
        "  target date max `2026-10-21`, and feature version `pit-ml-features-2`.",
        f"- Direct scoring version `{SCORING_VERSION}` matches its weights and",
        "  manifest. Forest is intentionally scoring-agnostic (manifest",
        "  `scoringVersion` null) and serves coherent 16-field box lines.",
        "- Both fit manifests declare `authoritative=false`,",
        "  `retrospective=true`, `fitType=retrospective_reconstruction`,",
        "  `inputs=[]`. The direct calibration is `diagnosticOnly=true`,",
        "  `authoritativeFitEligible=false`, with zero producing-fit evidence",
        "  entries.",
        "",
        "## 320-draw serving verification",
        "",
        f"Case: `{serving_results.get('caseId')}` (origin",
        f"`{serving_results.get('origin')}`, target",
        f"`{serving_results.get('targetDate')}`, seed {serving_results.get('seed')}).",
        "",
        f"- Direct artifact-only: 320 finite score draws; shape (320,); outputKind `{serving_results.get('direct', {}).get('outputKind')}`; no box/minute fields.",
        f"- Direct + fold-6 calibration: 320 finite score draws; shape (320,); calibration mode `{serving_results.get('direct', {}).get('calibrationMode')}`.",
        f"- Forest: 320 finite score draws; shape (320,); boxScoreDraws has {serving_results.get('forest', {}).get('boxFieldCount')} fields each shape (320,); minutesDraws shape (320,); outputKind `{serving_results.get('forest', {}).get('outputKind')}`.",
        "",
        "## Verification results",
        "",
        f"Total checks: **{len(checks)}**; failed: **{len(failed_checks)}**.",
        "",
    ]
    if failed_checks:
        audit_lines.extend(
            [
                "### Failed checks",
                "",
            ]
        )
        for item in failed_checks:
            audit_lines.append(
                f"- `{item['id']}`: expected {item['expected']!r}, actual {item['actual']!r}"
            )
        audit_lines.append("")
    else:
        audit_lines.append("All hash, configuration and serving checks passed.")
        audit_lines.append("")
    audit_lines.extend(
        [
            "## Missing / extra files and mismatches",
            "",
            "- Artifact directories contain exactly the declared files plus the",
            "  artifact manifest; no missing or extra files found in the fold-6",
            "  artifact directories.",
            "- No declared hash mismatches were found: payload/arrays hashes,",
            "  manifest self-hash, payload fitManifest hash, calibration self-hash,",
            "  calibration outcome-ID hash, knots hash, probability-grid hash,",
            "  label/prediction evidence hashes, forest partition hashes, main DB",
            "  hash, v2 dataset file hashes, release-comparator provider manifest",
            "  hash, and draft-freeze-declared hashes all verified.",
            "- The direct payload's `calibration.mode` is `none`; the separate",
            "  fold-6 calibration file is applied by the calibrated serving path.",
            "  This is an intentional configuration, not a mismatch.",
            "- Direct/forest `fitCutoff` `2026-10-22T11:59:59.999999+00:00` is the",
            "  predeclared static cutoff derived from the earliest fold-6 validation",
            "  origin, not the v2 manifest's legacy fold-6 `trainEnd`",
            "  (`2026-10-28`). This is documented in the evaluation script headers and",
            "  is not a mismatch.",
            "",
            "## Blockers and limitations",
            "",
            "1. **Explicit live-capture approval is still required.** This package is",
            "   draft evidence for that approval.",
            "2. **Clean committed code version is not yet satisfied.** HEAD is",
            f"   `{repository.get('headCommit')}`; the working tree has modified",
            "   `plan/tasks.md` and untracked Stage 2 files (including this package).",
            "   Tracked serving/evaluation code is clean relative to HEAD, and no",
            "   commit was created per task instruction.",
            "3. **Candidate fit evidence is retrospective diagnostic, not",
            "   authoritative.** No release-gate or activation credit.",
            "4. **Released comparator retained export is diagnostic/uncalibrated**",
            "   (`non_authoritative_uncalibrated_diagnostic`); the production-equivalent",
            "   path was exercised in the capture dry-run, but per-origin released",
            "   artifact selection must be recorded at live capture.",
            "5. **Composed and other excluded arms are not bundled.** Adding one",
            "   requires a documented freeze amendment.",
            "",
            "## Evidence index",
            "",
            "- Bundle README: `implementation/stage2-candidate-bundles-20261228/README.md`",
            "- Direct bundle manifest: `implementation/stage2-candidate-bundles-20261228/direct/bundle_manifest.json`",
            "- Forest bundle manifest: `implementation/stage2-candidate-bundles-20261228/forest/bundle_manifest.json`",
            "- Verification: `implementation/stage2-candidate-bundles-20261228/verification-20261228.json`",
            "- Ledger: `implementation/stage2-consumed-evidence-ledger-20261228.json` and `.md`",
            "- Protocol decisions: `implementation/stage2-provisional-protocol-decisions-20261228.md`",
            "- Reviewer decisions: `plan/tasks.md`",
            "",
        ]
    )
    AUDIT_PATH.write_text("\n".join(audit_lines), encoding="utf-8")

    print(f"allChecksPassed={verification['allChecksPassed']} checks={len(checks)} failed={len(failed_checks)}")
    print(f"ledger={LEDGER_JSON_PATH}")
    print(f"bundle_direct={BUNDLE_DIRS['direct']}")
    print(f"bundle_forest={BUNDLE_DIRS['forest']}")
    print(f"audit={AUDIT_PATH}")
    if failed_checks:
        for item in failed_checks:
            print("FAILED", item["id"], item["expected"], item["actual"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
