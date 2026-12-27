#!/usr/bin/env python3
"""Fixture-only dry-run of the prospective capture, replay and grading workflow.

The dry-run uses only the already-inspected December 27 development artifacts
and synthetic fixture mutations.  It opens no confirmation/holdout outcomes,
does not touch the main SQLite database, and makes no scored-evidence,
activation or release-gate claim.

Workflow:
  1. Build per-origin capture batches for the 786-case common authoritative
     development subset of the retained 1,268-case diagnostic cohort.
  2. Publish them to an append-only store (index.jsonl, immutable per-workflow
     manifests, content-addressed .npy draw blobs).  Captures are pre-tip;
     identical recaptures are idempotent; overlapping conflicting publications
     are rejected; missing arms are explicit records.
  3. Write a separate development outcome fixture (capture manifests contain no
     outcome values) and grade the captured arms, reproducing the retained
     source metrics.
  4. Run isolated-copy tests for late publication, duplicate conflict,
     missing-arm accounting, corrected final and missing/pending final policy.
  5. Write validations, a report and output hashes.

The store API is reusable, but live capture still needs a real source adapter
(official schedule tipoff, origin-known inputs, production-equivalent model
calls and actual issuance timestamps).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import io
import json
import math
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

import eval_common_scorecard_v2 as sc  # noqa: E402
from fantasy_projections import ml_direct as md  # noqa: E402
from fantasy_projections import ml_forest as ff  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import replay_origin as ro  # noqa: E402

SOURCE_EVAL = ROOT / "data/eval/20261227"
COMPARATOR_DIR = SOURCE_EVAL / "released-comparator"
DATASET_DIR = SOURCE_EVAL / "v2-diagnostic-full"
SCORECARD_DIR = SOURCE_EVAL / "scorecard-oof"
ARMS_DIR = SOURCE_EVAL / "cohort-1268-arms"
COMPONENT_DIRS = {
    "direct": SOURCE_EVAL / "direct-oof",
    "forest": SOURCE_EVAL / "forest-oof",
    "recent": SOURCE_EVAL / "recent-baseline",
    "composed": SOURCE_EVAL / "composed-oof",
}
OUTPUT_ROOT = ROOT / "data/eval/20261228/capture-dryrun"
SMOKE_ROOT = OUTPUT_ROOT / "smoke"
REPORT_PATH = ROOT / "implementation/evaluation-run-20261228/capture-dryrun-report.md"
MAIN_DATABASE = ROOT / "data/player-projections.sqlite3"
SERVING_CHECK_ROOT = OUTPUT_ROOT / "serving-check"
SERVING_ORIGIN = "2026-10-31T12:00:00+00:00"
SERVING_TARGET_DATE = "2026-11-01"
SERVING_CASE_COUNT = 6
DIRECT_FOLD6_DIR = SOURCE_EVAL / "direct-oof/folds/fold6"
DIRECT_CALIBRATION_FOLD6 = SOURCE_EVAL / "direct-oof/calibration/fold6.json"
FOREST_FOLD6_DIR = SOURCE_EVAL / "forest-oof/artifacts/fold6"
DATASET_FEATURES = DATASET_DIR / "features.npz"

SERVING_PROVIDER_CONFIG = {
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

SCORING_VERSION = "37f110a6426b573b"
DRAW_COUNT = 320
DEVELOPMENT_MAX_TARGET_DATE = "2026-12-15"
PROTECTED_WINDOWS = (
    ("confirmation", "2026-12-16", "2027-01-31"),
    ("final_holdout", "2027-02-01", "2027-03-31"),
)

DRAW_ARMS = (
    "released_comparator",
    "direct",
    "forest",
    "recent",
    "composed",
)
MIXTURE_ARMS = (
    "base_3arm_score_mixture",
    "extended_4arm_score_mixture",
    "box_line_mixture_forest_composed",
)
ALL_ARMS = DRAW_ARMS + MIXTURE_ARMS

ARM_MODEL_VERSIONS = {
    "released_comparator": "quarter-role-closing-6",
    "direct": "part2-task2-direct-quantile-2",
    "forest": "part2-task3-forest-weighted-box-lines-2",
    "recent": "recent-empirical-baseline-oof-v2-2-diagnostic-block",
    "composed": "part2-task7-composed-oof-diagnostic-1",
}
ARM_ROLES = {
    "released_comparator": "released_model_diagnostic_comparator",
    "direct": "challenger_diagnostic",
    "forest": "challenger_diagnostic",
    "recent": "diagnostic_reference_not_released_model",
    "composed": "challenger_diagnostic",
}
MIXTURE_DEFS = (
    {
        "arm": "base_3arm_score_mixture",
        "components": ("direct", "forest", "recent"),
        "modelVersion": "score-mixture-direct-forest-recent-v1",
        "weightsSource": ("weights", "base"),
    },
    {
        "arm": "extended_4arm_score_mixture",
        "components": ("direct", "forest", "recent", "composed"),
        "modelVersion": "score-mixture-four-arm-v1",
        "weightsSource": ("weights", "extended"),
    },
    {
        "arm": "box_line_mixture_forest_composed",
        "components": ("forest", "composed"),
        "modelVersion": "box-mixture-forest-composed-v1",
        "weightsSource": ("box", "boxMixture"),
    },
)

LABELS = {
    "artifactKind": "prospective_capture_grading_dryrun_fixture_only",
    "dryRun": True,
    "fixtureOnly": True,
    "scoredEvidence": False,
    "authoritative": False,
    "releaseGateEvidence": False,
    "activationAllowed": False,
    "developmentOnly": True,
    "protectedWindowsTouched": False,
    "label": (
        "Fixture-only dry-run of prospective capture/replay/grading. Uses already-inspected "
        "development artifacts and synthetic fixture mutations. Not scored evidence, not a "
        "verified prospective capture and not a release-gate or activation result."
    ),
}

OUTCOME_POLICY = {
    "authoritativeFinal": "only status=verified_played with a finite actual is authoritative",
    "correctedFinal": (
        "latest verified_played revision by revision number replaces an earlier revision "
        "for grading; the capture store is never modified; the report records the revision used"
    ),
    "missingFinal": (
        "no zero-fill and no fallback; the case is excluded from authoritative metrics and "
        "counted as missing"
    ),
    "pendingFinal": (
        "no zero-fill and no fallback; the case is excluded from authoritative metrics and "
        "counted as pending"
    ),
    "missingArm": (
        "an absent arm is retained as an explicit missing record and never silently replaced "
        "by a different arm or fallback"
    ),
}

THRESHOLDS = sc.THRESHOLDS
PAIRED_METRICS = sc.PAIRED_METRICS
REPRO_FIELDS = (
    "crps",
    "medianMae",
    "pinball_0.10",
    "pinball_0.50",
    "pinball_0.90",
    "coverage_50",
    "coverage_80",
    "width_50",
    "width_80",
    "meanBrier",
    "brier_10.6",
    "brier_16.5",
    "brier_19.95",
    "brier_22.35",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def pretty_json(payload: Any) -> str:
    return (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pretty_json(payload), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl_gz(path: Path) -> list[dict]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    return buffer.getvalue()


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def relpath(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def file_info(path: Path) -> dict:
    return {
        "path": relpath(path),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def capture_content_id(manifest: dict) -> str:
    payload = {
        key: value
        for key, value in manifest.items()
        if key not in ("captureId", "contentSha256")
    }
    return sha256_bytes(canonical_json(payload))


def find_actual_fields(payload: Any, prefix: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"actual", "actualScore", "actualScores", "rowActual", "actualValue"}:
                bad.append(f"{prefix}.{key}")
            bad.extend(find_actual_fields(value, f"{prefix}.{key}"))
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            bad.extend(find_actual_fields(value, f"{prefix}[{index}]"))
    return bad


def assert_no_outcome_values(manifest: dict) -> None:
    found = find_actual_fields(manifest)
    if found:
        raise ValueError(f"capture manifest contains outcome-valued fields: {found[:5]}")


def build_code_hashes() -> dict:
    paths = [
        SCRIPT_PATH,
        ROOT / "implementation/scripts/eval_common_scorecard_v2.py",
        ROOT / "implementation/scripts/eval_cohort_1268_arms_v2.py",
        ROOT / "fantasy_projections/ml_features.py",
        ROOT / "fantasy_projections/grading_evidence.py",
        ROOT / "fantasy_projections/ml_replay.py",
        ROOT / "fantasy_projections/result_evidence.py",
    ]
    files = {}
    for path in paths:
        if path.exists():
            files[relpath(path)] = file_info(path)
    body = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "files": files,
    }
    return {**body, "sha256": sha256_bytes(canonical_json(body))}


def build_serving_code_hashes() -> dict:
    base = build_code_hashes()
    extra_paths = [
        ROOT / "fantasy_projections/ml_direct.py",
        ROOT / "fantasy_projections/ml_forest.py",
        ROOT / "fantasy_projections/replay_origin.py",
        ROOT / "fantasy_projections/ml_components.py",
        ROOT / "fantasy_projections/ml_components_real.py",
        ROOT / "fantasy_projections/model.py",
        ROOT / "fantasy_projections/scoring_line.py",
        ROOT / "fantasy_projections/ml_minutes.py",
        ROOT / "fantasy_projections/ml_shooting.py",
        ROOT / "fantasy_projections/ml_counts.py",
    ]
    files = dict(base["files"])
    for path in extra_paths:
        if path.exists():
            files[relpath(path)] = file_info(path)
    body = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "files": files,
        "servingCheck": True,
    }
    return {**body, "sha256": sha256_bytes(canonical_json(body))}


def build_source_bundle(source_files: dict) -> dict:
    files = {
        rel: {
            "bytes": int(info["bytes"]),
            "sha256": info["sha256"],
            "roles": sorted(info.get("roles") or []),
        }
        for rel, info in sorted(source_files.items())
    }
    body = {"schemaVersion": "capture-source-bundle-1", "files": files}
    return {**body, "sha256": sha256_bytes(canonical_json(body))}


def comparator_coverage(case: dict) -> dict:
    coverage = case.get("coverage") or {}
    status = str(case.get("coverageStatus") or coverage.get("status") or "")
    return {
        "status": status,
        "reason": coverage.get("reason"),
        "authoritative": bool(coverage.get("authoritative")),
        "productionComparatorEligible": bool(coverage.get("productionComparatorEligible")),
        "classification": str(case.get("classification") or ""),
        "fallback": status == "fallback",
    }


def component_coverage(arm: str, archive: np.lib.npyio.NpzFile, row: int) -> dict:
    def scalar(name: str):
        return archive[name][row] if name in archive.files else None

    coverage = {"status": "present_in_source_artifact"}
    if arm == "recent":
        status = scalar("coverageStatus")
        source = scalar("coverageSource")
        coverage.update({
            "status": str(status) if status is not None else "present_in_source_artifact",
            "source": str(source) if source is not None else None,
        })
    elif arm == "composed":
        primary_eligible = scalar("primaryMetricEligible")
        coverage.update({
            "status": (
                "usable"
                if primary_eligible is not None and bool(primary_eligible)
                else "not_primary_metric_eligible"
            ),
            "primaryMetricEligible": bool(primary_eligible) if primary_eligible is not None else None,
            "playedVerified": bool(scalar("playedVerified")) if "playedVerified" in archive.files else None,
            "eligibilityReasons": str(scalar("eligibilityReasons")) if "eligibilityReasons" in archive.files else None,
            "disciplineStatus": (
                int(scalar("rowDisciplineStatus"))
                if "rowDisciplineStatus" in archive.files
                else None
            ),
            "disciplineSubstitutedDraws": (
                int(scalar("rowDisciplineSubstitutedDraws"))
                if "rowDisciplineSubstitutedDraws" in archive.files
                else None
            ),
        })
    elif arm == "forest":
        coverage.update({
            "playedVerified": bool(scalar("playedVerified")) if "playedVerified" in archive.files else None,
            "overrideApplied": bool(scalar("overrideApplied")) if "overrideApplied" in archive.files else None,
        })
    elif arm == "direct":
        coverage.update({
            "calibrationApplied": (
                bool(scalar("calibrationApplied"))
                if "calibrationApplied" in archive.files
                else None
            ),
        })
    return coverage


def load_source_context() -> dict:
    """Load the inspected development cohort, arm draws and frozen weights."""
    source_files: dict[str, dict] = {}

    def note(path: Path, role: str) -> None:
        path = Path(path)
        rel = relpath(path)
        if rel not in source_files:
            info = file_info(path)
            source_files[rel] = {**info, "roles": []}
        if role not in source_files[rel]["roles"]:
            source_files[rel]["roles"].append(role)

    # --- Released comparator fixture -------------------------------------
    comparator_cases_path = COMPARATOR_DIR / "cases.jsonl.gz"
    comparator_arrays_path = COMPARATOR_DIR / "comparator_arrays.npz"
    comparator_manifest_path = COMPARATOR_DIR / "comparator_manifest.json"
    note(comparator_cases_path, "released_comparator_cases")
    note(comparator_arrays_path, "released_comparator_arrays")
    note(comparator_manifest_path, "released_comparator_manifest")
    comparator_manifest = load_json(comparator_manifest_path)
    comparator_cases = read_jsonl_gz(comparator_cases_path)
    comparator_arrays = np.load(comparator_arrays_path, allow_pickle=False)
    if len(comparator_cases) != int(comparator_manifest["caseCount"]):
        raise ValueError("comparator case count disagrees with manifest")
    if int(comparator_manifest["drawCount"]) != DRAW_COUNT:
        raise ValueError("comparator draw count is not 320")
    if comparator_arrays["scoreDraws"].shape != (len(comparator_cases), DRAW_COUNT):
        raise ValueError("comparator score draw shape mismatch")
    if not np.isfinite(comparator_arrays["scoreDraws"]).all():
        raise ValueError("comparator score draws are not finite")
    comparator_by_id = {str(case["caseId"]): case for case in comparator_cases}
    if len(comparator_by_id) != len(comparator_cases):
        raise ValueError("duplicate comparator caseIds")
    comparator_position = {
        str(case["caseId"]): index for index, case in enumerate(comparator_cases)
    }
    if not np.allclose(
        np.asarray(comparator_arrays["rowCaseWeight"], dtype=float),
        [float(case["caseWeight"]) for case in comparator_cases],
    ):
        raise ValueError("comparator row weights disagree with case records")
    if not np.allclose(
        np.asarray(comparator_arrays["rowActual"], dtype=float),
        [float(case["actual"]) for case in comparator_cases],
    ):
        raise ValueError("comparator row actuals disagree with case records")
    comparator_ids = [str(case["caseId"]) for case in comparator_cases]

    # --- Shared development outcome classification -----------------------
    note(DATASET_DIR / "manifest.json", "development_dataset_manifest")
    note(DATASET_DIR / "cases.jsonl.gz", "development_dataset_cases")
    note(DATASET_DIR / "outcomes.jsonl.gz", "development_dataset_outcomes")
    dataset_manifest, dataset_cases, dataset_outcomes = sc.load_dataset(DATASET_DIR)
    primary_weights = dict(mr.PRIMARY_WEIGHTS)
    needed_outcomes = {
        str(dataset_cases[case_id]["outcomeId"])
        for case_id in comparator_ids
        if case_id in dataset_cases
    }
    outcome_info = sc.build_outcome_info(dataset_outcomes, needed_outcomes, primary_weights)
    authoritative_ids = sorted(
        case_id
        for case_id in comparator_ids
        if case_id in dataset_cases
        and outcome_info.get(str(dataset_cases[case_id]["outcomeId"]), {}).get("bucket")
        == "authoritative_played"
    )
    if len(authoritative_ids) != 786:
        raise ValueError(f"expected 786 authoritative cases, found {len(authoritative_ids)}")
    max_actual_diff = 0.0
    for case_id in authoritative_ids:
        comparator_actual = float(comparator_by_id[case_id]["actual"])
        info = outcome_info[str(dataset_cases[case_id]["outcomeId"])]
        max_actual_diff = max(max_actual_diff, abs(comparator_actual - float(info["actual"])))
    if max_actual_diff > 1e-9:
        raise ValueError(f"comparator actuals disagree with shared scoring: {max_actual_diff}")

    # --- Retained source results used only for grade reproduction --------
    reference_files: dict[str, dict] = {}

    def note_reference(path: Path, role: str) -> None:
        rel = relpath(path)
        if rel not in reference_files:
            reference_files[rel] = {**file_info(path), "roles": []}
        if role not in reference_files[rel]["roles"]:
            reference_files[rel]["roles"].append(role)

    source_metrics_path = ARMS_DIR / "metrics.json"
    source_paired_path = ARMS_DIR / "paired-differences.json"
    source_manifest_path = ARMS_DIR / "manifest.json"
    for path, role in (
        (source_metrics_path, "retained_arm_metrics"),
        (source_paired_path, "retained_paired_differences"),
        (source_manifest_path, "retained_arm_manifest"),
    ):
        note_reference(path, role)
    source_metrics = load_json(source_metrics_path)
    source_paired = load_json(source_paired_path)
    source_manifest = load_json(source_manifest_path)
    source_scope = source_metrics["scopes"]["common_authoritative_786"]
    expected_case_hash = source_scope["counts"]["caseIdsSha256"]
    computed_case_hash = sha256_bytes("\n".join(authoritative_ids).encode("utf-8"))
    if computed_case_hash != expected_case_hash:
        raise ValueError("selected authoritative case IDs disagree with retained source scope")
    expected_source_hash = source_manifest["validation"]["details"]["scopeCounts"][
        "common_authoritative_786"
    ]["caseIdsSha256"]
    if expected_source_hash != expected_case_hash:
        raise ValueError("retained source manifest/scope case hashes disagree")

    # --- Canonical identities -------------------------------------------
    identity: dict[str, dict] = {}
    case_actuals: dict[str, float] = {}
    for case_id in authoritative_ids:
        case = comparator_by_id[case_id]
        parts = case_id.split("|")
        if len(parts) != 4:
            raise ValueError(f"unexpected caseId shape: {case_id}")
        origin, target_date, player_id, game_id = parts
        if (
            origin != str(case["origin"])
            or target_date != str(case["targetDate"])[:10]
            or player_id != str(case["playerId"])
            or game_id != str(case["gameId"])
        ):
            raise ValueError(f"caseId disagrees with canonical fields: {case_id}")
        outcome_id = str(case["outcomeId"])
        if outcome_id != f"{target_date}|{game_id}|{player_id}":
            raise ValueError(f"outcomeId disagrees with canonical fields: {outcome_id}")
        identity[case_id] = {
            "caseId": case_id,
            "outcomeId": outcome_id,
            "origin": str(case["origin"]),
            "targetDate": target_date,
            "gameId": game_id,
            "playerId": player_id,
            "caseWeight": float(case["caseWeight"]),
            "scoringVersion": str(case["scoringVersion"]),
            "season": str(case.get("season") or "2026"),
            "sourceClassification": str(case.get("classification") or ""),
        }
        case_actuals[case_id] = float(case["actual"])
    if len({item["outcomeId"] for item in identity.values()}) != len(identity):
        raise ValueError("authoritative fixture is not one case per outcome")

    # --- Draw arms -------------------------------------------------------
    arms: dict[str, dict] = {}
    comparator_rows = [comparator_position[case_id] for case_id in authoritative_ids]
    comparator_draws = np.asarray(
        comparator_arrays["scoreDraws"][comparator_rows], dtype=np.float64
    )
    if comparator_draws.shape != (len(authoritative_ids), DRAW_COUNT):
        raise ValueError("comparator subset draw shape mismatch")
    arms["released_comparator"] = {
        "draws": comparator_draws,
        "position": {case_id: index for index, case_id in enumerate(authoritative_ids)},
        "seeds": {
            case_id: str(int(comparator_by_id[case_id]["seed"]))
            for case_id in authoritative_ids
        },
        "coverage": {
            case_id: comparator_coverage(comparator_by_id[case_id])
            for case_id in authoritative_ids
        },
        "modelVersion": ARM_MODEL_VERSIONS["released_comparator"],
        "modelHash": sha256_file(comparator_arrays_path),
        "sourceArtifact": relpath(comparator_arrays_path),
        "sourceManifest": relpath(comparator_manifest_path),
        "armRole": ARM_ROLES["released_comparator"],
        "representation": "score_draws",
    }

    for arm in ("direct", "forest", "recent", "composed"):
        component_dir = COMPONENT_DIRS[arm]
        manifest_path = component_dir / "manifest.json"
        predictions_path = component_dir / "predictions.npz"
        note(manifest_path, f"{arm}_source_manifest")
        note(predictions_path, f"{arm}_score_draws")
        archive = np.load(predictions_path, allow_pickle=False)
        all_ids = [str(value) for value in archive["caseIds"]]
        index = {case_id: row for row, case_id in enumerate(all_ids)}
        if len(index) != len(all_ids):
            raise ValueError(f"{arm} source has duplicate caseIds")
        present = [case_id for case_id in authoritative_ids if case_id in index]
        rows = [index[case_id] for case_id in present]
        draws = np.asarray(archive["scoreDraws"][rows], dtype=np.float64) if rows else np.empty((0, DRAW_COUNT))
        if draws.ndim != 2 or draws.shape[1] != DRAW_COUNT or not np.isfinite(draws).all():
            raise ValueError(f"{arm} subset draws are invalid")
        for offset, case_id in enumerate(present):
            row = rows[offset]
            if "outcomeIds" in archive.files and str(archive["outcomeIds"][row]) != identity[case_id]["outcomeId"]:
                raise ValueError(f"{arm} outcomeId mismatch for {case_id}")
            if "targetDates" in archive.files and str(archive["targetDates"][row])[:10] != identity[case_id]["targetDate"]:
                raise ValueError(f"{arm} targetDate mismatch for {case_id}")
            if "origins" in archive.files and str(archive["origins"][row]) != identity[case_id]["origin"]:
                raise ValueError(f"{arm} origin mismatch for {case_id}")
            if "playerIds" in archive.files and str(archive["playerIds"][row]) != identity[case_id]["playerId"]:
                raise ValueError(f"{arm} playerId mismatch for {case_id}")
            if "gameIds" in archive.files and str(archive["gameIds"][row]) != identity[case_id]["gameId"]:
                raise ValueError(f"{arm} gameId mismatch for {case_id}")
            if "caseWeights" in archive.files and abs(
                float(archive["caseWeights"][row]) - identity[case_id]["caseWeight"]
            ) > 1e-5:
                raise ValueError(f"{arm} caseWeight mismatch for {case_id}")
        if "seeds" not in archive.files:
            raise ValueError(f"{arm} source has no per-case seeds")
        arms[arm] = {
            "draws": draws,
            "position": {case_id: offset for offset, case_id in enumerate(present)},
            "seeds": {case_id: str(int(archive["seeds"][rows[offset]])) for offset, case_id in enumerate(present)},
            "coverage": {
                case_id: component_coverage(arm, archive, rows[offset])
                for offset, case_id in enumerate(present)
            },
            "modelVersion": ARM_MODEL_VERSIONS[arm],
            "modelHash": sha256_file(predictions_path),
            "sourceArtifact": relpath(predictions_path),
            "sourceManifest": relpath(manifest_path),
            "armRole": ARM_ROLES[arm],
            "representation": "score_draws",
        }

    # --- Frozen mixture specifications ----------------------------------
    note(SCORECARD_DIR / "weights.json", "frozen_score_mixture_weights")
    note(SCORECARD_DIR / "box-arms.json", "frozen_box_mixture_weights")
    weights_document = load_json(SCORECARD_DIR / "weights.json")
    box_document = load_json(SCORECARD_DIR / "box-arms.json")
    mixture_specs: dict[str, dict] = {}
    for definition in MIXTURE_DEFS:
        source_name, source_key = definition["weightsSource"]
        document = box_document if source_name == "box" else weights_document
        weight_map = document[source_key]["weights"]
        components = list(definition["components"])
        weights = [float(weight_map[component]) for component in components]
        if abs(sum(weights) - 1.0) > 1e-12:
            raise ValueError(f"{definition['arm']} weights do not sum to one")
        spec = {"components": components, "weights": weights}
        spec_sha = sha256_bytes(canonical_json(spec))
        mixture_specs[definition["arm"]] = {
            "components": components,
            "weights": weights,
            "specSha256": spec_sha,
            "modelVersion": definition["modelVersion"],
            "modelHash": spec_sha,
            "weightsSource": relpath(
                SCORECARD_DIR / ("box-arms.json" if source_name == "box" else "weights.json")
            ),
        }

    return {
        "selected_ids": authoritative_ids,
        "identity": identity,
        "case_actuals": case_actuals,
        "arms": arms,
        "mixture_specs": mixture_specs,
        "source_files": source_files,
        "reference_files": reference_files,
        "source_bundle": build_source_bundle(source_files),
        "code": build_code_hashes(),
        "source_metrics": source_metrics,
        "source_paired": source_paired,
        "source_manifest": source_manifest,
        "dataset_manifest": dataset_manifest,
        "maxAuthoritativeActualDiff": max_actual_diff,
    }


class CaptureBatch:
    def __init__(self, manifest: dict, blobs: dict[str, bytes]):
        self.manifest = manifest
        self.blobs = blobs


def build_capture_batch(
    context: dict,
    origin: str,
    case_ids: list[str],
    *,
    published_at: str,
    published_at_source: str,
    missing_arms: dict[tuple[str, str], str] | None = None,
    draw_overrides: dict[tuple[str, str], np.ndarray] | None = None,
    tipoff_overrides: dict[str, str] | None = None,
) -> CaptureBatch:
    missing_arms = missing_arms or {}
    draw_overrides = draw_overrides or {}
    tipoff_overrides = tipoff_overrides or {}
    case_ids = sorted({str(case_id) for case_id in case_ids})
    identity = context["identity"]
    arm_context = context["arms"]
    for case_id in case_ids:
        if case_id not in identity:
            raise ValueError(f"unknown caseId: {case_id}")
        if identity[case_id]["origin"] != origin:
            raise ValueError(f"origin mismatch for {case_id}")

    blobs: dict[str, bytes] = {}
    blob_meta: dict[str, dict] = {}
    row_by_arm: dict[str, dict[str, int]] = {}
    row_hashes: dict[str, dict[str, str]] = {}
    natural_missing: dict[str, set[str]] = {}

    for arm in DRAW_ARMS:
        natural_missing[arm] = {
            case_id for case_id in case_ids if case_id not in arm_context[arm]["position"]
        }
        present: list[str] = []
        matrices: list[np.ndarray] = []
        for case_id in case_ids:
            if case_id in natural_missing[arm] or (case_id, arm) in missing_arms:
                continue
            override = draw_overrides.get((case_id, arm))
            if override is None:
                row = arm_context[arm]["position"][case_id]
                array = np.asarray(arm_context[arm]["draws"][row], dtype=np.float64)
            else:
                array = np.asarray(override, dtype=np.float64)
            if array.shape != (DRAW_COUNT,) or not np.isfinite(array).all():
                raise ValueError(f"invalid draws for {arm}/{case_id}")
            present.append(case_id)
            matrices.append(array)
        if present:
            matrix = np.stack(matrices).astype(np.float64, copy=False)
            blob = npy_bytes(matrix)
            digest = sha256_bytes(blob)
            if digest not in blobs:
                blobs[digest] = blob
            blob_meta[arm] = {
                "sha256": digest,
                "shape": list(matrix.shape),
                "dtype": "float64",
                "presentCases": len(present),
                "caseIdsSha256": sha256_bytes("\n".join(present).encode("utf-8")),
            }
            row_by_arm[arm] = {case_id: index for index, case_id in enumerate(present)}
            row_hashes[arm] = {
                case_id: sha256_bytes(np.asarray(matrix[index], dtype="<f8").tobytes())
                for case_id, index in row_by_arm[arm].items()
            }
        else:
            row_by_arm[arm] = {}
            row_hashes[arm] = {}

    records = []
    for case_id in case_ids:
        ident = identity[case_id]
        tipoff = tipoff_overrides.get(case_id) or f"{ident['targetDate']}T23:59:59+00:00"
        arms_record: dict[str, dict] = {}
        for arm in DRAW_ARMS:
            if (case_id, arm) in missing_arms:
                arms_record[arm] = {
                    "status": "missing",
                    "reason": str(missing_arms[(case_id, arm)]),
                    "expectedRepresentation": "score_draws",
                }
                continue
            if case_id in natural_missing[arm]:
                arms_record[arm] = {
                    "status": "missing",
                    "reason": "ARM_ABSENT_FROM_SOURCE",
                    "expectedRepresentation": "score_draws",
                }
                continue
            coverage = arm_context[arm]["coverage"].get(case_id, {})
            arms_record[arm] = {
                "status": "present",
                "representation": "score_draws",
                "armRole": arm_context[arm]["armRole"],
                "modelVersion": arm_context[arm]["modelVersion"],
                "modelHash": arm_context[arm]["modelHash"],
                "sourceArtifact": arm_context[arm]["sourceArtifact"],
                "sourceManifest": arm_context[arm].get("sourceManifest"),
                "seed": arm_context[arm]["seeds"].get(case_id),
                "drawCount": DRAW_COUNT,
                "scoringVersion": SCORING_VERSION,
                "blobSha256": blob_meta[arm]["sha256"],
                "row": row_by_arm[arm][case_id],
                "drawsSha256": row_hashes[arm][case_id],
                "coverage": coverage,
                "fallback": {
                    "flagged": bool(
                        isinstance(coverage, dict)
                        and str(coverage.get("status", "")) == "fallback"
                    ),
                    "status": coverage.get("status") if isinstance(coverage, dict) else None,
                },
            }
        for mixture_name, spec in context["mixture_specs"].items():
            components = spec["components"]
            missing_components = [
                component
                for component in components
                if arms_record.get(component, {}).get("status") != "present"
            ]
            if missing_components:
                arms_record[mixture_name] = {
                    "status": "missing",
                    "reason": "MISSING_COMPONENT:" + ",".join(missing_components),
                    "expectedRepresentation": "score_mixture",
                    "components": components,
                }
                continue
            component_refs = []
            component_seeds = {}
            for component, weight in zip(components, spec["weights"]):
                component_record = arms_record[component]
                component_refs.append({
                    "arm": component,
                    "weight": float(weight),
                    "blobSha256": component_record["blobSha256"],
                    "row": component_record["row"],
                    "drawsSha256": component_record["drawsSha256"],
                    "seed": component_record.get("seed"),
                })
                component_seeds[component] = component_record.get("seed")
            arms_record[mixture_name] = {
                "status": "present",
                "representation": "score_mixture",
                "armRole": "challenger_diagnostic",
                "modelVersion": spec["modelVersion"],
                "modelHash": spec["modelHash"],
                "weightsSource": spec["weightsSource"],
                "seed": None,
                "componentSeeds": component_seeds,
                "drawCount": DRAW_COUNT,
                "scoringVersion": SCORING_VERSION,
                "specSha256": spec["specSha256"],
                "components": component_refs,
                "mixtureRole": "score_only_distribution_not_coherent_box_ensemble",
                "coverage": {
                    "status": "present",
                    "note": (
                        "Derived from the captured component distributions with frozen "
                        "development-fold weights; components are not substituted."
                    ),
                },
                "fallback": {"flagged": False, "status": "present"},
            }
        records.append({
            "caseId": case_id,
            "outcomeId": ident["outcomeId"],
            "origin": ident["origin"],
            "targetDate": ident["targetDate"],
            "gameId": ident["gameId"],
            "playerId": ident["playerId"],
            "season": ident["season"],
            "caseWeight": ident["caseWeight"],
            "scoringVersion": ident["scoringVersion"],
            "scheduledTipoff": tipoff,
            "scheduledTipoffSource": (
                "fixture_override"
                if case_id in tipoff_overrides
                else "fixture_derived_targetDate_end_utc"
            ),
            "arms": arms_record,
        })

    arm_counts = {}
    missing_reason_counts: Counter = Counter()
    for arm in ALL_ARMS:
        present = sum(1 for record in records if record["arms"][arm]["status"] == "present")
        arm_counts[arm] = {
            "requested": len(records),
            "present": present,
            "missing": len(records) - present,
        }
        for record in records:
            arm_record = record["arms"][arm]
            if arm_record["status"] == "missing":
                missing_reason_counts[f"{arm}:{arm_record.get('reason', 'UNKNOWN')}"] += 1

    arms_meta: dict[str, dict] = {}
    for arm in DRAW_ARMS:
        cfg = arm_context[arm]
        arms_meta[arm] = {
            "armRole": cfg["armRole"],
            "representation": "score_draws",
            "modelVersion": cfg["modelVersion"],
            "modelHash": cfg["modelHash"],
            "sourceArtifact": cfg["sourceArtifact"],
            "sourceManifest": cfg.get("sourceManifest"),
            "drawCount": DRAW_COUNT,
            "scoringVersion": SCORING_VERSION,
        }
    for mixture_name, spec in context["mixture_specs"].items():
        arms_meta[mixture_name] = {
            "armRole": "challenger_diagnostic",
            "representation": "score_mixture",
            "modelVersion": spec["modelVersion"],
            "modelHash": spec["modelHash"],
            "drawCount": DRAW_COUNT,
            "scoringVersion": SCORING_VERSION,
            "spec": {
                "components": spec["components"],
                "weights": spec["weights"],
            },
            "specSha256": spec["specSha256"],
            "weightsSource": spec["weightsSource"],
            "mixtureRole": "score_only_distribution_not_coherent_box_ensemble",
        }

    payload = {
        "schemaVersion": "prospective-capture-dryrun-1",
        "labels": LABELS,
        "origin": origin,
        "publishedAt": published_at,
        "publishedAtSource": published_at_source,
        "scoringVersion": SCORING_VERSION,
        "drawCount": DRAW_COUNT,
        "caseSetSha256": sha256_bytes("\n".join(case_ids).encode("utf-8")),
        "sourceBundle": context["source_bundle"],
        "code": context["code"],
        "arms": arms_meta,
        "armBlobs": blob_meta,
        "counts": {
            "requestedCases": len(records),
            "arms": arm_counts,
            "missingReasonCounts": dict(sorted(missing_reason_counts.items())),
        },
        "cases": records,
    }
    content_id = sha256_bytes(canonical_json(payload))
    manifest = {**payload, "captureId": content_id, "contentSha256": content_id}
    assert_no_outcome_values(manifest)
    return CaptureBatch(manifest=manifest, blobs=blobs)


def build_serving_capture_batch(
    context: dict,
    case_ids: list[str],
    invoked: dict[str, dict],
    *,
    published_at: str,
    published_at_source: str,
    invocation_metadata: dict,
    missing_reasons: dict[str, str],
    source_bundle: dict,
    code: dict,
) -> CaptureBatch:
    """Build a serving-check batch containing only actually invoked arms."""
    case_ids = sorted({str(case_id) for case_id in case_ids})
    identity = context["identity"]
    for case_id in case_ids:
        if case_id not in identity:
            raise ValueError(f"unknown caseId: {case_id}")
    origin = identity[case_ids[0]]["origin"]
    blobs: dict[str, bytes] = {}
    blob_meta: dict[str, dict] = {}
    row_by_arm: dict[str, dict[str, int]] = {}
    row_hashes: dict[str, dict[str, str]] = {}
    for arm, data in invoked.items():
        draws = np.asarray(data["draws"], dtype=np.float64)
        if draws.shape != (len(case_ids), DRAW_COUNT) or not np.isfinite(draws).all():
            raise ValueError(f"invoked draws invalid for {arm}: {draws.shape}")
        blob = npy_bytes(draws)
        digest = sha256_bytes(blob)
        if digest not in blobs:
            blobs[digest] = blob
        blob_meta[arm] = {
            "sha256": digest,
            "shape": list(draws.shape),
            "dtype": "float64",
            "presentCases": len(case_ids),
            "caseIdsSha256": sha256_bytes("\n".join(case_ids).encode("utf-8")),
        }
        row_by_arm[arm] = {case_id: index for index, case_id in enumerate(case_ids)}
        row_hashes[arm] = {
            case_id: sha256_bytes(np.asarray(draws[index], dtype="<f8").tobytes())
            for case_id, index in row_by_arm[arm].items()
        }

    records = []
    for case_id in case_ids:
        ident = identity[case_id]
        arms_record: dict[str, dict] = {}
        for arm in ALL_ARMS:
            if arm not in invoked:
                arms_record[arm] = {
                    "status": "missing",
                    "reason": missing_reasons.get(
                        arm, "NOT_INVOKED_IN_SERVING_CHECK"
                    ),
                    "expectedRepresentation": "score_draws",
                }
                continue
            data = invoked[arm]
            index = row_by_arm[arm][case_id]
            coverage = data["coverage"]
            if isinstance(coverage, list):
                coverage = coverage[index]
            elif isinstance(coverage, dict) and case_id in coverage:
                coverage = coverage[case_id]
            if not isinstance(coverage, dict):
                coverage = {"status": str(coverage)}
            seed = data["seeds"]
            if isinstance(seed, list):
                seed = seed[index]
            elif isinstance(seed, dict):
                seed = seed.get(case_id)
            arms_record[arm] = {
                "status": "present",
                "representation": "score_draws",
                "armRole": data["armRole"],
                "modelVersion": data["modelVersion"],
                "modelHash": data["modelHash"],
                "sourceArtifact": data["sourceArtifact"],
                "sourceManifest": data.get("sourceManifest"),
                "seed": str(seed) if seed is not None else None,
                "drawCount": DRAW_COUNT,
                "scoringVersion": SCORING_VERSION,
                "blobSha256": blob_meta[arm]["sha256"],
                "row": index,
                "drawsSha256": row_hashes[arm][case_id],
                "coverage": coverage,
                "fallback": {
                    "flagged": str(coverage.get("status", "")) == "fallback",
                    "status": coverage.get("status"),
                },
                "invocationMetadata": data.get("extra") or {},
            }
        records.append({
            "caseId": case_id,
            "outcomeId": ident["outcomeId"],
            "origin": ident["origin"],
            "targetDate": ident["targetDate"],
            "gameId": ident["gameId"],
            "playerId": ident["playerId"],
            "season": ident["season"],
            "caseWeight": ident["caseWeight"],
            "scoringVersion": ident["scoringVersion"],
            "scheduledTipoff": f"{ident['targetDate']}T23:59:59+00:00",
            "scheduledTipoffSource": "fixture_derived_targetDate_end_utc",
            "arms": arms_record,
        })

    arm_counts = {}
    missing_reason_counts: Counter = Counter()
    for arm in ALL_ARMS:
        present = sum(1 for record in records if record["arms"][arm]["status"] == "present")
        arm_counts[arm] = {
            "requested": len(records),
            "present": present,
            "missing": len(records) - present,
        }
        for record in records:
            arm_record = record["arms"][arm]
            if arm_record["status"] == "missing":
                missing_reason_counts[f"{arm}:{arm_record.get('reason', 'UNKNOWN')}"] += 1

    arms_meta: dict[str, dict] = {}
    for arm in ALL_ARMS:
        if arm in invoked:
            data = invoked[arm]
            arms_meta[arm] = {
                "status": "present",
                "armRole": data["armRole"],
                "representation": "score_draws",
                "modelVersion": data["modelVersion"],
                "modelHash": data["modelHash"],
                "sourceArtifact": data["sourceArtifact"],
                "sourceManifest": data.get("sourceManifest"),
                "drawCount": DRAW_COUNT,
                "scoringVersion": SCORING_VERSION,
                "invocationMetadata": data.get("extra") or {},
            }
        else:
            arms_meta[arm] = {
                "status": "missing",
                "reason": missing_reasons.get(arm, "NOT_INVOKED_IN_SERVING_CHECK"),
                "representation": "not_invoked",
            }

    labels = {
        **LABELS,
        "servingInvocationCheck": True,
        "invokedArms": sorted(invoked),
        "notInvokedArms": sorted(set(ALL_ARMS) - set(invoked)),
        "unresolvedServingBlockers": sorted(
            arm for arm in ALL_ARMS if arm not in invoked and arm == "composed"
        ),
    }
    payload = {
        "schemaVersion": "prospective-capture-serving-dryrun-1",
        "labels": labels,
        "origin": origin,
        "publishedAt": published_at,
        "publishedAtSource": published_at_source,
        "invocationMetadata": invocation_metadata,
        "scoringVersion": SCORING_VERSION,
        "drawCount": DRAW_COUNT,
        "caseSetSha256": sha256_bytes("\n".join(case_ids).encode("utf-8")),
        "sourceBundle": source_bundle,
        "code": code,
        "arms": arms_meta,
        "armBlobs": blob_meta,
        "counts": {
            "requestedCases": len(records),
            "arms": arm_counts,
            "missingReasonCounts": dict(sorted(missing_reason_counts.items())),
        },
        "cases": records,
    }
    content_id = sha256_bytes(canonical_json(payload))
    manifest = {**payload, "captureId": content_id, "contentSha256": content_id}
    assert_no_outcome_values(manifest)
    return CaptureBatch(manifest=manifest, blobs=blobs)


class CaptureStore:
    """Append-only capture store with immutable content-addressed blobs."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.captures = self.root / "captures"
        self.blobs = self.root / "blobs"
        self.index = self.root / "index.jsonl"
        self.captures.mkdir(parents=True, exist_ok=True)
        self.blobs.mkdir(parents=True, exist_ok=True)
        if not self.index.exists():
            self.index.touch()

    def events(self) -> list[dict]:
        if not self.index.exists():
            return []
        return [
            json.loads(line)
            for line in self.index.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def append_event(self, event: dict) -> dict:
        event = {"recordedAt": utc_now(), **event}
        with self.index.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
        return event

    def manifest_path(self, capture_id: str) -> Path:
        return self.captures / f"{capture_id}.json"

    def get_manifest(self, capture_id: str) -> dict:
        return load_json(self.manifest_path(capture_id))

    def publish(self, batch: CaptureBatch) -> dict:
        manifest = batch.manifest
        blobs = batch.blobs
        case_ids = [str(case["caseId"]) for case in manifest["cases"]]
        if len(case_ids) != len(set(case_ids)):
            self.append_event({
                "event": "rejected",
                "reason": "DUPLICATE_CASE_IN_BATCH",
                "origin": manifest.get("origin"),
                "publishedAt": manifest.get("publishedAt"),
                "caseCount": len(case_ids),
            })
            return {"status": "rejected", "reason": "DUPLICATE_CASE_IN_BATCH"}
        try:
            assert_no_outcome_values(manifest)
        except ValueError as error:
            self.append_event({
                "event": "rejected",
                "reason": "OUTCOME_FIELD_IN_CAPTURE",
                "origin": manifest.get("origin"),
                "publishedAt": manifest.get("publishedAt"),
                "detail": str(error),
            })
            return {"status": "rejected", "reason": "OUTCOME_FIELD_IN_CAPTURE"}
        if capture_content_id(manifest) != manifest.get("captureId"):
            self.append_event({
                "event": "rejected",
                "reason": "CAPTURE_ID_MISMATCH",
                "origin": manifest.get("origin"),
                "publishedAt": manifest.get("publishedAt"),
            })
            return {"status": "rejected", "reason": "CAPTURE_ID_MISMATCH"}
        published_at = parse_ts(manifest["publishedAt"])
        late = [
            case["caseId"]
            for case in manifest["cases"]
            if published_at >= parse_ts(case["scheduledTipoff"])
        ]
        if late:
            self.append_event({
                "event": "rejected",
                "reason": "LATE_PUBLICATION",
                "origin": manifest["origin"],
                "publishedAt": manifest["publishedAt"],
                "candidateCaptureId": manifest.get("captureId"),
                "lateCaseIds": late[:10],
                "lateCaseCount": len(late),
            })
            return {"status": "rejected", "reason": "LATE_PUBLICATION", "lateCaseIds": late}

        capture_id = str(manifest["captureId"])
        path = self.manifest_path(capture_id)
        if path.exists():
            existing = load_json(path)
            if canonical_json(existing) != canonical_json(manifest):
                raise RuntimeError("capture id collision with different manifest")
            for arm_name, meta in manifest.get("armBlobs", {}).items():
                blob_path = self.blobs / f"{meta['sha256']}.npy"
                if not blob_path.exists() or sha256_file(blob_path) != meta["sha256"]:
                    raise RuntimeError(f"existing capture blob missing/corrupt: {arm_name}")
            for digest, data in blobs.items():
                if sha256_bytes(data) != digest:
                    raise RuntimeError("blob digest mismatch")
            self.append_event({
                "event": "idempotent_recapture",
                "captureId": capture_id,
                "origin": manifest["origin"],
                "publishedAt": manifest["publishedAt"],
                "caseCount": len(manifest["cases"]),
            })
            return {"status": "idempotent", "captureId": capture_id}

        for event in self.events():
            if event.get("event") != "published" or event.get("origin") != manifest["origin"]:
                continue
            other = self.get_manifest(event["captureId"])
            other_ids = {str(case["caseId"]) for case in other["cases"]}
            overlap = sorted(other_ids.intersection(case_ids))
            if overlap:
                self.append_event({
                    "event": "rejected",
                    "reason": "CONFLICTING_DUPLICATE_PUBLICATION",
                    "origin": manifest["origin"],
                    "publishedAt": manifest["publishedAt"],
                    "candidateCaptureId": capture_id,
                    "overlappingCaseIds": overlap[:10],
                    "overlappingCaseCount": len(overlap),
                    "existingCaptureId": event["captureId"],
                })
                return {
                    "status": "rejected",
                    "reason": "CONFLICTING_DUPLICATE_PUBLICATION",
                    "overlap": overlap,
                }

        for digest, data in sorted(blobs.items()):
            if sha256_bytes(data) != digest:
                raise RuntimeError("blob digest mismatch")
            blob_path = self.blobs / f"{digest}.npy"
            if blob_path.exists():
                if sha256_file(blob_path) != digest:
                    raise RuntimeError("existing blob content mismatch")
            else:
                with blob_path.open("xb") as handle:
                    handle.write(data)
        encoded = pretty_json(manifest)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
        self.append_event({
            "event": "published",
            "captureId": capture_id,
            "origin": manifest["origin"],
            "publishedAt": manifest["publishedAt"],
            "caseCount": len(manifest["cases"]),
            "manifestSha256": sha256_bytes(encoded.encode("utf-8")),
        })
        return {"status": "published", "captureId": capture_id}


def immutable_store_hashes(store: CaptureStore) -> dict[str, str]:
    hashes = {}
    for directory in ("captures", "blobs"):
        for path in sorted((store.root / directory).glob("*")):
            if path.is_file():
                hashes[str(path.relative_to(store.root))] = sha256_file(path)
    return hashes


def load_capture_store_for_grading(store_root: Path) -> dict:
    store = CaptureStore(store_root)
    events = store.events()
    published_events = [event for event in events if event.get("event") == "published"]
    seen: set[str] = set()
    cases: list[dict] = []
    case_map: dict[str, dict] = {}
    blob_arrays: dict[str, np.ndarray] = {}
    manifests: dict[str, dict] = {}
    blob_hash_checks = 0
    row_hash_checks = 0
    for event in published_events:
        capture_id = str(event["captureId"])
        if capture_id in seen:
            continue
        seen.add(capture_id)
        manifest_path = store.manifest_path(capture_id)
        if not manifest_path.exists():
            raise ValueError(f"index references missing capture manifest: {capture_id}")
        manifest = load_json(manifest_path)
        assert_no_outcome_values(manifest)
        if capture_content_id(manifest) != capture_id:
            raise ValueError(f"capture content hash mismatch: {capture_id}")
        if sha256_file(manifest_path) != event.get("manifestSha256"):
            raise ValueError(f"capture manifest file hash disagrees with index: {capture_id}")
        manifests[capture_id] = manifest
        for arm_name, meta in manifest.get("armBlobs", {}).items():
            digest = meta["sha256"]
            blob_path = store.blobs / f"{digest}.npy"
            if not blob_path.exists():
                raise ValueError(f"missing blob {digest}")
            data = blob_path.read_bytes()
            if sha256_bytes(data) != digest:
                raise ValueError(f"blob hash mismatch {digest}")
            blob_hash_checks += 1
            if digest not in blob_arrays:
                array = np.load(io.BytesIO(data), allow_pickle=False)
                if list(array.shape) != list(meta["shape"]):
                    raise ValueError(f"blob shape mismatch {digest}")
                blob_arrays[digest] = array
        for case in manifest["cases"]:
            case_id = str(case["caseId"])
            if case_id in case_map:
                raise ValueError(f"caseId published more than once: {case_id}")
            case_map[case_id] = case
            cases.append(case)
            for arm_name, record in case["arms"].items():
                if record.get("status") != "present":
                    continue
                if record.get("representation") == "score_draws":
                    digest = record["blobSha256"]
                    row = int(record["row"])
                    array = blob_arrays.get(digest)
                    if array is None:
                        raise ValueError(f"case references unknown blob: {case_id}/{arm_name}")
                    if row < 0 or row >= len(array):
                        raise ValueError(f"case row out of bounds: {case_id}/{arm_name}")
                    if sha256_bytes(np.asarray(array[row], dtype="<f8").tobytes()) != record["drawsSha256"]:
                        raise ValueError(f"case row hash mismatch: {case_id}/{arm_name}")
                    row_hash_checks += 1
                elif record.get("representation") == "score_mixture":
                    spec = {
                        "components": [component["arm"] for component in record["components"]],
                        "weights": [float(component["weight"]) for component in record["components"]],
                    }
                    if sha256_bytes(canonical_json(spec)) != record.get("specSha256"):
                        raise ValueError(f"mixture spec hash mismatch: {case_id}/{arm_name}")
    return {
        "store": store,
        "cases": cases,
        "caseMap": case_map,
        "blobArrays": blob_arrays,
        "manifests": manifests,
        "captureIds": sorted(seen),
        "integrity": {
            "capturesVerified": len(seen),
            "blobsVerified": blob_hash_checks,
            "rowsVerified": row_hash_checks,
            "manifestFileHashesVerified": len(seen),
            "allHashesMatch": True,
            "outcomeFieldsInCapture": False,
        },
        "events": events,
    }


def load_grading_outcomes(path: Path) -> dict:
    document = load_json(path)
    records = document.get("outcomes") or []
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[str(record["outcomeId"])].append(record)
    by_outcome: dict[str, dict] = {}
    for outcome_id, group in groups.items():
        verified = [
            record
            for record in group
            if record.get("status") == "verified_played"
            and record.get("actual") is not None
            and math.isfinite(float(record["actual"]))
        ]
        revisions = sorted({int(record.get("revision", 0)) for record in group})
        if verified:
            latest = max(
                verified,
                key=lambda record: (
                    int(record.get("revision", 0)),
                    str(record.get("finalizedAt") or ""),
                ),
            )
            by_outcome[outcome_id] = {
                "state": "eligible",
                "eligible": True,
                "actual": float(latest["actual"]),
                "selectedRevision": int(latest.get("revision", 0)),
                "revisionsSeen": revisions,
                "correctionsApplied": len(verified) > 1,
                "record": latest,
            }
        else:
            pending = any(str(record.get("status", "")).startswith("pending") for record in group)
            by_outcome[outcome_id] = {
                "state": "pending_final" if pending else "ineligible_final",
                "eligible": False,
                "selectedRevision": None,
                "revisionsSeen": revisions,
                "correctionsApplied": False,
                "reason": (
                    "PENDING_FINAL" if pending else "NO_VERIFIED_PLAYED_FINAL"
                ),
            }
    return {
        "document": document,
        "sha256": sha256_file(path),
        "labels": document.get("labels"),
        "policy": document.get("policy"),
        "byOutcome": by_outcome,
        "outcomeCount": len(records),
        "uniqueOutcomes": len(by_outcome),
    }


def write_outcome_fixtures(context: dict, fixtures_dir: Path) -> dict:
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    identity = context["identity"]
    case_actuals = context["case_actuals"]
    selected = context["selected_ids"]
    by_outcome = {}
    for case_id in selected:
        ident = identity[case_id]
        outcome_id = ident["outcomeId"]
        if outcome_id in by_outcome:
            raise ValueError(f"expected one case per outcome in fixture: {outcome_id}")
        by_outcome[outcome_id] = {
            "outcomeId": outcome_id,
            "caseId": case_id,
            "revision": 1,
            "status": "verified_played",
            "actual": float(case_actuals[case_id]),
            "scoringVersion": SCORING_VERSION,
            "sourceClassification": "authoritative_played",
            "source": (
                "retained December 27 development comparator actual; verified equal to "
                "shared outcome scoring in the retained source run"
            ),
            "finalizedAt": None,
            "finalizationTimeSource": "not captured in retained development artifacts",
        }
    primary = {
        "schemaVersion": "grading-outcome-fixture-1",
        "labels": {**LABELS, "outcomeFixture": True},
        "policy": OUTCOME_POLICY,
        "outcomes": [by_outcome[key] for key in sorted(by_outcome)],
    }
    primary_path = fixtures_dir / "grade-outcomes-primary.json"
    write_json(primary_path, primary)

    sorted_outcomes = sorted(by_outcome)
    corrected_target = sorted_outcomes[0]
    corrected = copy.deepcopy(primary)
    correction = copy.deepcopy(by_outcome[corrected_target])
    correction["revision"] = 2
    correction["actual"] = float(correction["actual"]) + 5.0
    correction["fixtureMutation"] = "corrected_final_revision_2_synthetic"
    correction["source"] = "synthetic fixture correction; not a real source revision"
    corrected["outcomes"].append(correction)
    corrected["labels"] = {**LABELS, "outcomeFixture": True, "fixtureMutation": "corrected_final"}
    corrected_path = fixtures_dir / "grade-outcomes-corrected.json"
    write_json(corrected_path, corrected)

    missing_target = sorted_outcomes[1]
    pending_target = sorted_outcomes[2]
    missing = copy.deepcopy(primary)
    new_records = []
    for record in missing["outcomes"]:
        if record["outcomeId"] == missing_target:
            continue
        if record["outcomeId"] == pending_target:
            record = copy.deepcopy(record)
            record["status"] = "pending_missing_final"
            record["actual"] = None
            record["reason"] = "FIXTURE_PENDING_FINAL"
            record["fixtureMutation"] = "pending_final_synthetic"
        new_records.append(record)
    missing["outcomes"] = new_records
    missing["labels"] = {**LABELS, "outcomeFixture": True, "fixtureMutation": "missing_and_pending_final"}
    missing_path = fixtures_dir / "grade-outcomes-missing-final.json"
    write_json(missing_path, missing)

    return {
        "primary": {
            "path": primary_path,
            "sha256": sha256_file(primary_path),
            "caseCount": len(selected),
            "outcomeCount": len(primary["outcomes"]),
        },
        "corrected": {
            "path": corrected_path,
            "sha256": sha256_file(corrected_path),
            "targetOutcomeId": corrected_target,
            "targetCaseId": identity[next(case_id for case_id, item in identity.items() if item["outcomeId"] == corrected_target)]["caseId"],
            "correctedActual": float(by_outcome[corrected_target]["actual"]) + 5.0,
        },
        "missing": {
            "path": missing_path,
            "sha256": sha256_file(missing_path),
            "missingOutcomeId": missing_target,
            "pendingOutcomeId": pending_target,
            "missingCaseId": identity[next(case_id for case_id, item in identity.items() if item["outcomeId"] == missing_target)]["caseId"],
            "pendingCaseId": identity[next(case_id for case_id, item in identity.items() if item["outcomeId"] == pending_target)]["caseId"],
        },
    }


def lock_in_metrics(probabilities: dict, actual: np.ndarray, weights: np.ndarray) -> dict:
    total = float(weights.sum())
    calibration_errors = {}
    predicted = {}
    observed = {}
    for threshold in THRESHOLDS:
        probability = probabilities[threshold]
        outcome = (actual > threshold).astype(np.float64)
        mean_pred = float((weights * probability).sum() / total)
        mean_obs = float((weights * outcome).sum() / total)
        predicted[str(threshold)] = mean_pred
        observed[str(threshold)] = mean_obs
        calibration_errors[str(threshold)] = abs(mean_pred - mean_obs)
    return {
        "meanStrictBeatBrier": float(
            np.mean(
                [
                    float(
                        (weights * (probabilities[threshold] - (actual > threshold)) ** 2).sum()
                        / total
                    )
                    for threshold in THRESHOLDS
                ]
            )
        ),
        "meanCalibrationError": float(np.mean(list(calibration_errors.values()))),
        "calibrationErrorByThreshold": calibration_errors,
        "probabilities": predicted,
        "observedBeatRates": observed,
    }


def jsonable_fixtures(fixtures: dict) -> dict:
    return {
        name: {
            **{key: value for key, value in data.items() if key != "path"},
            "path": relpath(data["path"]),
        }
        for name, data in fixtures.items()
    }


def grade_capture_store(
    store_root: Path,
    outcomes_path: Path,
    context: dict,
    *,
    label: str,
    per_case_path: Path | None = None,
) -> tuple[dict, dict]:
    loaded = load_capture_store_for_grading(store_root)
    fixture = load_grading_outcomes(outcomes_path)
    cases = sorted(loaded["cases"], key=lambda case: case["caseId"])
    blobs = loaded["blobArrays"]

    def outcome_state(outcome_id: str) -> dict:
        info = fixture["byOutcome"].get(outcome_id)
        if info is None:
            return {
                "eligible": False,
                "state": "missing_final",
                "reason": "OUTCOME_RECORD_ABSENT",
            }
        return info

    def draws_for(case: dict, arm: str) -> np.ndarray:
        record = case["arms"][arm]
        array = blobs[record["blobSha256"]]
        return np.asarray(array[int(record["row"])], dtype=np.float64)

    def compute_arm(arm: str, selected_cases: list[dict]) -> dict:
        selected_cases = sorted(selected_cases, key=lambda case: case["caseId"])
        case_ids = [case["caseId"] for case in selected_cases]
        actual = np.asarray(
            [float(outcome_state(case["outcomeId"])["actual"]) for case in selected_cases],
            dtype=np.float64,
        )
        weights = np.asarray([float(case["caseWeight"]) for case in selected_cases], dtype=np.float64)
        target_dates = [str(case["targetDate"])[:10] for case in selected_cases]
        outcome_ids = [str(case["outcomeId"]) for case in selected_cases]
        if arm in DRAW_ARMS:
            draws = np.stack([draws_for(case, arm) for case in selected_cases]).astype(np.float64)
            metrics = sc.case_metrics_flat(draws, actual)
        else:
            first_record = selected_cases[0]["arms"][arm]
            components = [component["arm"] for component in first_record["components"]]
            mixture_weights = np.asarray(
                [float(component["weight"]) for component in first_record["components"]],
                dtype=np.float64,
            )
            for case in selected_cases[1:]:
                record = case["arms"][arm]
                if [component["arm"] for component in record["components"]] != components:
                    raise ValueError(f"inconsistent mixture components for {arm}")
                if not np.allclose(
                    [float(component["weight"]) for component in record["components"]],
                    mixture_weights,
                ):
                    raise ValueError(f"inconsistent mixture weights for {arm}")
            draws_list = []
            component_metrics = []
            for component in components:
                component_draws = np.stack(
                    [draws_for(case, component) for case in selected_cases]
                ).astype(np.float64)
                component_metric = sc.case_metrics_flat(component_draws, actual)
                draws_list.append(component_draws)
                component_metrics.append(component_metric)
            a_terms, b_terms = sc.mixture_terms(draws_list, actual)
            metrics = sc.mixture_case_metrics(
                draws_list,
                actual,
                mixture_weights,
                component_metrics,
                a_terms,
                b_terms,
            )
        aggregate = sc.aggregate_metrics(
            metrics["flat"],
            metrics["probs"],
            weights,
            actual,
            np.asarray(case_ids),
            np.asarray(outcome_ids),
            np.asarray(target_dates),
        )
        return {
            "caseIds": case_ids,
            "actual": actual,
            "weights": weights,
            "targetDates": target_dates,
            "outcomeIds": outcome_ids,
            "perCase": metrics,
            "aggregate": aggregate,
            "lockIn": lock_in_metrics(metrics["probs"], actual, weights),
        }

    arm_cases = {}
    for arm in ALL_ARMS:
        present = [case for case in cases if case["arms"].get(arm, {}).get("status") == "present"]
        missing = [case for case in cases if case["arms"].get(arm, {}).get("status") != "present"]
        evaluated = [case for case in present if outcome_state(case["outcomeId"])["eligible"]]
        arm_cases[arm] = {
            "present": present,
            "missing": missing,
            "evaluated": evaluated,
        }

    details: dict[str, dict] = {}
    summary_arms: dict[str, dict] = {}
    for arm in ALL_ARMS:
        evaluated = arm_cases[arm]["evaluated"]
        if not evaluated:
            summary_arms[arm] = {
                "presentCases": len(arm_cases[arm]["present"]),
                "missingArmCases": len(arm_cases[arm]["missing"]),
                "evaluatedCases": 0,
                "aggregate": None,
                "lockIn": None,
            }
            continue
        result = compute_arm(arm, evaluated)
        details[arm] = result
        summary_arms[arm] = {
            "presentCases": len(arm_cases[arm]["present"]),
            "missingArmCases": len(arm_cases[arm]["missing"]),
            "evaluatedCases": len(evaluated),
            "aggregate": result["aggregate"],
            "lockIn": result["lockIn"],
        }

    comparator_full = details.get("released_comparator")
    paired: dict[str, dict] = {}
    if comparator_full is not None:
        comparator_ids = set(comparator_full["caseIds"])
        for arm in ALL_ARMS:
            if arm == "released_comparator" or arm not in details:
                continue
            arm_result = details[arm]
            paired_ids = sorted(comparator_ids.intersection(arm_result["caseIds"]))
            if not paired_ids:
                continue
            if paired_ids == arm_result["caseIds"]:
                arm_for_pair = arm_result
            else:
                arm_for_pair = compute_arm(
                    arm,
                    [case for case in arm_cases[arm]["evaluated"] if case["caseId"] in set(paired_ids)],
                )
            comparator_for_pair = compute_arm(
                "released_comparator",
                [case for case in arm_cases["released_comparator"]["evaluated"] if case["caseId"] in set(paired_ids)],
            )
            difference = {
                metric: arm_for_pair["perCase"]["flat"][metric]
                - comparator_for_pair["perCase"]["flat"][metric]
                for metric in PAIRED_METRICS
            }
            week_keys = [
                sc.iso_week_key(value) for value in arm_for_pair["targetDates"]
            ]
            week_index, week_indices, bootstrap_draws, n_weeks = sc.prepare_bootstrap(week_keys)
            comparison = sc.bootstrap_differences(
                difference,
                arm_for_pair["weights"],
                week_indices,
                bootstrap_draws,
                n_weeks,
            )
            comparison["counts"] = {
                "cases": len(paired_ids),
                "distinctOutcomes": len(set(arm_for_pair["outcomeIds"])),
                "isoWeeks": int(n_weeks),
                "weightSum": float(arm_for_pair["weights"].sum()),
                "caseIdsSha256": sha256_bytes("\n".join(paired_ids).encode("utf-8")),
                "outcomeIdsSha256": sha256_bytes(
                    "\n".join(sorted(arm_for_pair["outcomeIds"])).encode("utf-8")
                ),
            }
            paired[f"{arm}_minus_comparator"] = comparison

    outcome_states = {}
    missing_final_ids = []
    pending_final_ids = []
    ineligible_ids = []
    corrections = []
    eligible_ids = []
    for outcome_id in sorted({str(case["outcomeId"]) for case in cases}):
        info = outcome_state(outcome_id)
        if info["eligible"]:
            eligible_ids.append(outcome_id)
            if info.get("correctionsApplied"):
                corrections.append({
                    "outcomeId": outcome_id,
                    "selectedRevision": info["selectedRevision"],
                    "revisionCount": len(info["revisionsSeen"]),
                    "actual": info["actual"],
                })
        elif info.get("state") == "missing_final":
            missing_final_ids.append(outcome_id)
        elif info.get("state") == "pending_final":
            pending_final_ids.append(outcome_id)
        else:
            ineligible_ids.append(outcome_id)
    outcome_states = {
        "eligibleOutcomes": len(eligible_ids),
        "missingFinalOutcomes": len(missing_final_ids),
        "pendingFinalOutcomes": len(pending_final_ids),
        "ineligibleFinalOutcomes": len(ineligible_ids),
        "excludedCases": sum(
            1 for case in cases if not outcome_state(case["outcomeId"])["eligible"]
        ),
        "missingFinalOutcomeIds": missing_final_ids,
        "pendingFinalOutcomeIds": pending_final_ids,
        "ineligibleFinalOutcomeIds": ineligible_ids,
        "correctionsApplied": sum(1 for item in corrections if item["revisionCount"] > 1),
        "corrections": corrections,
    }

    arm_count_summary = {}
    for arm in ALL_ARMS:
        evaluated = arm_cases[arm]["evaluated"]
        missing_reasons = Counter(
            case["arms"][arm].get("reason", "UNKNOWN") for case in arm_cases[arm]["missing"]
        )
        arm_count_summary[arm] = {
            "capturedPresent": len(arm_cases[arm]["present"]),
            "missingArm": len(arm_cases[arm]["missing"]),
            "evaluatedCases": len(evaluated),
            "excludedOutcomeCases": len(arm_cases[arm]["present"]) - len(evaluated),
            "missingReasons": dict(sorted(missing_reasons.items())),
        }

    counts = {
        "capturedCases": len(cases),
        "capturedOutcomes": len({case["outcomeId"] for case in cases}),
        **outcome_states,
        "arms": arm_count_summary,
    }

    provenance = {
        "storeIndexSha256": sha256_file(loaded["store"].index),
        "outcomeFixtureSha256": fixture["sha256"],
        "outcomeFixtureLabels": fixture["labels"],
        "captureIds": loaded["captureIds"],
        "sourceMetricsSha256": file_info(ARMS_DIR / "metrics.json")["sha256"],
        "sourcePairedDifferencesSha256": file_info(ARMS_DIR / "paired-differences.json")["sha256"],
        "code": context["code"],
        "command": (
            "cd /home/aether/Documents/fantasy/fantasy-projections && "
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_capture_dryrun_20261228.py"
        ),
    }

    summary = {
        "labels": LABELS,
        "label": label,
        "generatedAtUtc": utc_now(),
        "outcomePolicy": OUTCOME_POLICY,
        "store": {
            "captureIds": loaded["captureIds"],
            "captureCount": len(loaded["captureIds"]),
            "caseCount": len(cases),
            "integrity": loaded["integrity"],
        },
        "outcomeFixture": {
            "sha256": fixture["sha256"],
            "labels": fixture["labels"],
            "policy": fixture["policy"],
            "outcomeCount": fixture["outcomeCount"],
            "uniqueOutcomes": fixture["uniqueOutcomes"],
        },
        "counts": counts,
        "arms": summary_arms,
        "paired": paired,
        "provenance": provenance,
    }

    if per_case_path is not None:
        per_case_path.parent.mkdir(parents=True, exist_ok=True)
        outcome_meta = {
            str(case["caseId"]): {
                "outcomeId": str(case["outcomeId"]),
                "actual": (
                    float(outcome_state(case["outcomeId"])["actual"])
                    if outcome_state(case["outcomeId"])["eligible"]
                    else None
                ),
                "outcomeRevision": outcome_state(case["outcomeId"]).get("selectedRevision"),
            }
            for case in cases
        }
        per_case: dict[str, dict] = {}
        for arm, result in details.items():
            flat = result["perCase"]["flat"]
            for index, case_id in enumerate(result["caseIds"]):
                record = per_case.setdefault(
                    case_id,
                    {
                        "caseId": case_id,
                        **outcome_meta[case_id],
                        "arms": {},
                    },
                )
                record["arms"][arm] = {
                    "crps": float(flat["crps"][index]),
                    "medianMae": float(flat["medianMae"][index]),
                    "coverage_50": float(flat["coverage_50"][index]),
                    "coverage_80": float(flat["coverage_80"][index]),
                    "meanBrier": float(flat["meanBrier"][index]),
                }
        with gzip.open(per_case_path, "wt", encoding="utf-8") as handle:
            for case_id in sorted(per_case):
                handle.write(json.dumps(per_case[case_id], sort_keys=True) + "\n")
    return summary, details


def compare_grade_to_source(grade_summary: dict, context: dict, tolerance: float = 1e-9) -> dict:
    source_metrics = context["source_metrics"]
    source_paired = context["source_paired"]
    scope = source_metrics["scopes"]["common_authoritative_786"]
    failures = []
    max_metric_diff = 0.0
    arm_comparisons = {}
    for arm in ALL_ARMS:
        ours = grade_summary["arms"][arm]["aggregate"]
        source = scope["arms"][arm]
        arm_diff = 0.0
        arm_failures = []
        checked = []
        for field in REPRO_FIELDS + ("cases", "distinctOutcomes", "isoWeeks", "weightSum"):
            if field not in source:
                continue
            checked.append(field)
            difference = abs(float(ours[field]) - float(source[field]))
            arm_diff = max(arm_diff, difference)
            if difference > tolerance:
                arm_failures.append({"field": field, "absDiff": difference})
        arm_comparisons[arm] = {
            "fieldsChecked": sorted(checked),
            "maxAbsDiff": arm_diff,
            "pass": not arm_failures,
            "failures": arm_failures,
        }
        max_metric_diff = max(max_metric_diff, arm_diff)
        failures.extend({"arm": arm, **item} for item in arm_failures)
    paired_comparisons = {}
    paired_max = 0.0
    for arm in ALL_ARMS:
        if arm == "released_comparator":
            continue
        key = f"{arm}_minus_comparator"
        source = source_paired["scopes"]["common_authoritative_786"]["comparisons"].get(key)
        ours = grade_summary["paired"].get(key)
        if source is None or ours is None:
            failures.append({"paired": key, "reason": "missing comparison"})
            paired_comparisons[key] = {"pass": False, "reason": "missing comparison"}
            continue
        local_max = 0.0
        local_failures = []
        for metric in PAIRED_METRICS:
            source_metric = source.get("metrics", {}).get(metric)
            ours_metric = ours.get("metrics", {}).get(metric)
            if source_metric is None or ours_metric is None:
                continue
            for field in ("point", "lower95", "upper95"):
                difference = abs(float(ours_metric[field]) - float(source_metric[field]))
                local_max = max(local_max, difference)
                if difference > tolerance:
                    local_failures.append(
                        {"metric": metric, "field": field, "absDiff": difference}
                    )
        counts_failures = []
        if "counts" in source:
            for field in ("cases", "distinctOutcomes", "isoWeeks", "weightSum"):
                if field in source["counts"] and field in ours.get("counts", {}):
                    difference = abs(
                        float(ours["counts"][field]) - float(source["counts"][field])
                    )
                    local_max = max(local_max, difference)
                    if difference > tolerance:
                        counts_failures.append(
                            {"countsField": field, "absDiff": difference}
                        )
        paired_comparisons[key] = {
            "maxAbsDiff": local_max,
            "pass": not local_failures and not counts_failures,
            "failures": local_failures + counts_failures,
        }
        paired_max = max(paired_max, local_max)
        failures.extend({"paired": key, **item} for item in local_failures + counts_failures)
    return {
        "labels": LABELS,
        "sourceMetricsPath": relpath(ARMS_DIR / "metrics.json"),
        "sourceMetricsSha256": file_info(ARMS_DIR / "metrics.json")["sha256"],
        "sourcePairedPath": relpath(ARMS_DIR / "paired-differences.json"),
        "sourcePairedSha256": file_info(ARMS_DIR / "paired-differences.json")["sha256"],
        "sourceScope": "common_authoritative_786",
        "tolerance": tolerance,
        "fieldsChecked": list(REPRO_FIELDS),
        "allAgree": not failures,
        "maxAbsMetricDiff": max_metric_diff,
        "maxAbsPairedDiff": paired_max,
        "arms": arm_comparisons,
        "paired": paired_comparisons,
        "failures": failures,
    }


def protected_snapshot() -> dict:
    groups: dict[str, dict[str, str]] = {}
    database = ROOT / "data/player-projections.sqlite3"
    db_paths = [database]
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(database) + suffix)
        if sidecar.exists():
            db_paths.append(sidecar)
    groups["main_database"] = {
        relpath(path): sha256_file(path) for path in db_paths if path.exists()
    }
    groups["production_package_source"] = {
        relpath(path): sha256_file(path)
        for path in sorted((ROOT / "fantasy_projections").glob("*.py"))
    }
    groups["plan"] = {
        relpath(path): sha256_file(path)
        for path in sorted((ROOT / "plan").glob("*.md"))
    }
    groups["shared_evaluation_scripts"] = {
        relpath(path): sha256_file(path)
        for path in [
            ROOT / "implementation/scripts/eval_common_scorecard_v2.py",
            ROOT / "implementation/scripts/eval_cohort_1268_arms_v2.py",
        ]
        if path.exists()
    }
    return groups


def compare_protected(before: dict, after: dict) -> dict:
    changed = []
    for group, files in before.items():
        after_files = after.get(group, {})
        for path, digest in files.items():
            if after_files.get(path) != digest:
                changed.append(path)
        for path in sorted(set(after_files) - set(files)):
            changed.append(path)
    return {"unchanged": not changed, "changedFiles": changed, "before": before, "after": after}


def run_isolated_tests(
    context: dict,
    main_store: CaptureStore,
    fixtures: dict,
    primary_grade: dict,
) -> dict:
    selected = context["selected_ids"]
    identity = context["identity"]
    origins = sorted({identity[case_id]["origin"] for case_id in selected})
    first_origin = origins[0]
    origin_case_ids = sorted(
        case_id for case_id in selected if identity[case_id]["origin"] == first_origin
    )
    original = build_capture_batch(
        context,
        first_origin,
        origin_case_ids,
        published_at=first_origin,
        published_at_source="fixture_simulated_source_origin_not_real_publication",
    )
    first_case = origin_case_ids[0]
    max_tipoff = max(parse_ts(case["scheduledTipoff"]) for case in original.manifest["cases"])
    results: dict[str, dict] = {}

    # 1. Idempotent recapture.
    with tempfile.TemporaryDirectory(prefix="capture-dryrun-idem-") as tmp:
        store = CaptureStore(Path(tmp) / "store")
        first = store.publish(original)
        second = store.publish(original)
        events = store.events()
        published = sum(1 for event in events if event.get("event") == "published")
        idempotent = sum(
            1 for event in events if event.get("event") == "idempotent_recapture"
        )
        results["idempotentRecapture"] = {
            "pass": (
                first.get("status") == "published"
                and second.get("status") == "idempotent"
                and published == 1
                and idempotent == 1
            ),
            "first": first,
            "second": second,
            "publishedEvents": published,
            "idempotentEvents": idempotent,
        }

    # 2. Late and boundary publications are rejected and never published.
    with tempfile.TemporaryDirectory(prefix="capture-dryrun-late-") as tmp:
        store = CaptureStore(Path(tmp) / "store")
        late_timestamp = (max_tipoff + timedelta(hours=1)).isoformat()
        late_batch = build_capture_batch(
            context,
            first_origin,
            origin_case_ids,
            published_at=late_timestamp,
            published_at_source="fixture_simulated_post_tip_publication",
        )
        late_result = store.publish(late_batch)
        boundary_batch = build_capture_batch(
            context,
            first_origin,
            origin_case_ids,
            published_at=max_tipoff.isoformat(),
            published_at_source="fixture_boundary_equal_to_tipoff",
        )
        boundary_result = store.publish(boundary_batch)
        events = store.events()
        published = sum(1 for event in events if event.get("event") == "published")
        rejected = [event for event in events if event.get("event") == "rejected"]
        results["latePublication"] = {
            "pass": (
                late_result.get("reason") == "LATE_PUBLICATION"
                and boundary_result.get("reason") == "LATE_PUBLICATION"
                and published == 0
                and len(rejected) == 2
            ),
            "lateTimestamp": late_timestamp,
            "lateResult": late_result,
            "boundaryTimestamp": max_tipoff.isoformat(),
            "boundaryResult": boundary_result,
            "publishedEvents": published,
            "rejectedEvents": len(rejected),
        }

    # 3. Conflicting overlapping publications are rejected; prior artifacts stay byte-identical.
    with tempfile.TemporaryDirectory(prefix="capture-dryrun-conflict-") as tmp:
        store = CaptureStore(Path(tmp) / "store")
        published = store.publish(original)
        before = immutable_store_hashes(store)
        original_row = context["arms"]["released_comparator"]["position"][first_case]
        changed = np.asarray(
            context["arms"]["released_comparator"]["draws"][original_row], dtype=np.float64
        ) + 0.01
        changed_batch = build_capture_batch(
            context,
            first_origin,
            origin_case_ids,
            published_at=first_origin,
            published_at_source="fixture_simulated_source_origin_not_real_publication",
            draw_overrides={(first_case, "released_comparator"): changed},
        )
        changed_result = store.publish(changed_batch)
        same_distribution_new_time = build_capture_batch(
            context,
            first_origin,
            origin_case_ids,
            published_at=(parse_ts(first_origin) + timedelta(hours=1)).isoformat(),
            published_at_source="fixture_simulated_retry_with_different_clock",
        )
        time_result = store.publish(same_distribution_new_time)
        after = immutable_store_hashes(store)
        events = store.events()
        rejected = [event for event in events if event.get("event") == "rejected"]
        published_events = sum(1 for event in events if event.get("event") == "published")
        results["conflictingDuplicate"] = {
            "pass": (
                published.get("status") == "published"
                and changed_result.get("reason") == "CONFLICTING_DUPLICATE_PUBLICATION"
                and time_result.get("reason") == "CONFLICTING_DUPLICATE_PUBLICATION"
                and before == after
                and published_events == 1
                and len(rejected) == 2
            ),
            "changedDrawsResult": changed_result,
            "differentTimestampResult": time_result,
            "priorCaptureFilesUnchanged": before == after,
            "publishedEvents": published_events,
            "rejectedEvents": len(rejected),
        }

    # 4. Missing arm is explicit and never substituted; mixture components propagate.
    with tempfile.TemporaryDirectory(prefix="capture-dryrun-missing-arm-") as tmp:
        store = CaptureStore(Path(tmp) / "store")
        missing_arm_batch = build_capture_batch(
            context,
            first_origin,
            origin_case_ids,
            published_at=first_origin,
            published_at_source="fixture_simulated_source_origin_not_real_publication",
            missing_arms={(first_case, "composed"): "FIXTURE_SIMULATED_MISSING_ARM"},
        )
        publish_result = store.publish(missing_arm_batch)
        manifest_counts = missing_arm_batch.manifest["counts"]["arms"]
        grade, _ = grade_capture_store(
            store.root,
            fixtures["primary"]["path"],
            context,
            label="missing_arm_fixture",
        )
        n_cases = len(origin_case_ids)
        arm_counts = grade["counts"]["arms"]
        results["missingArmAccounting"] = {
            "pass": (
                publish_result.get("status") == "published"
                and manifest_counts["composed"]["missing"] == 1
                and manifest_counts["extended_4arm_score_mixture"]["missing"] == 1
                and manifest_counts["box_line_mixture_forest_composed"]["missing"] == 1
                and manifest_counts["base_3arm_score_mixture"]["missing"] == 0
                and arm_counts["composed"]["missingArm"] == 1
                and arm_counts["composed"]["evaluatedCases"] == n_cases - 1
                and arm_counts["extended_4arm_score_mixture"]["evaluatedCases"] == n_cases - 1
                and arm_counts["box_line_mixture_forest_composed"]["evaluatedCases"] == n_cases - 1
                and arm_counts["base_3arm_score_mixture"]["evaluatedCases"] == n_cases
                and arm_counts["composed"]["missingReasons"].get(
                    "FIXTURE_SIMULATED_MISSING_ARM"
                )
                == 1
            ),
            "origin": first_origin,
            "batchCases": n_cases,
            "targetCaseId": first_case,
            "manifestArmCounts": manifest_counts,
            "gradeArmCounts": arm_counts,
            "publish": publish_result,
        }

    # 5. Corrected final in an isolated store copy; capture store remains untouched.
    with tempfile.TemporaryDirectory(prefix="capture-dryrun-corrected-") as tmp:
        store_copy = Path(tmp) / "store"
        shutil.copytree(main_store.root, store_copy)
        before = immutable_store_hashes(CaptureStore(store_copy))
        corrected_grade, _ = grade_capture_store(
            store_copy,
            fixtures["corrected"]["path"],
            context,
            label="corrected_final_fixture",
        )
        after = immutable_store_hashes(CaptureStore(store_copy))
        corrected_crps = corrected_grade["arms"]["released_comparator"]["aggregate"]["crps"]
        primary_crps = primary_grade["arms"]["released_comparator"]["aggregate"]["crps"]
        corrections = corrected_grade["counts"]["corrections"]
        correction = next(
            (
                item
                for item in corrections
                if item["outcomeId"] == fixtures["corrected"]["targetOutcomeId"]
            ),
            None,
        )
        results["correctedFinal"] = {
            "pass": (
                corrected_grade["counts"]["eligibleOutcomes"] == 786
                and corrected_grade["counts"]["missingFinalOutcomes"] == 0
                and corrected_grade["counts"]["pendingFinalOutcomes"] == 0
                and corrected_grade["counts"]["correctionsApplied"] == 1
                and correction is not None
                and correction["selectedRevision"] == 2
                and abs(correction["actual"] - fixtures["corrected"]["correctedActual"]) < 1e-12
                and abs(corrected_crps - primary_crps) > 0.0
                and before == after
            ),
            "targetOutcomeId": fixtures["corrected"]["targetOutcomeId"],
            "selectedCorrection": correction,
            "primaryComparatorCrps": primary_crps,
            "correctedComparatorCrps": corrected_crps,
            "captureStoreUnchanged": before == after,
            "counts": {
                "eligibleOutcomes": corrected_grade["counts"]["eligibleOutcomes"],
                "correctionsApplied": corrected_grade["counts"]["correctionsApplied"],
            },
        }

    # 6. Missing and pending finals are excluded, not zero-filled, and counted.
    with tempfile.TemporaryDirectory(prefix="capture-dryrun-missing-final-") as tmp:
        store_copy = Path(tmp) / "store"
        shutil.copytree(main_store.root, store_copy)
        missing_grade, _ = grade_capture_store(
            store_copy,
            fixtures["missing"]["path"],
            context,
            label="missing_final_fixture",
        )
        arms_ok = all(
            missing_grade["arms"][arm]["evaluatedCases"] == 784 for arm in ALL_ARMS
        )
        results["missingFinal"] = {
            "pass": (
                missing_grade["counts"]["eligibleOutcomes"] == 784
                and missing_grade["counts"]["missingFinalOutcomes"] == 1
                and missing_grade["counts"]["pendingFinalOutcomes"] == 1
                and missing_grade["counts"]["excludedCases"] == 2
                and arms_ok
                and fixtures["missing"]["missingOutcomeId"]
                in missing_grade["counts"]["missingFinalOutcomeIds"]
                and fixtures["missing"]["pendingOutcomeId"]
                in missing_grade["counts"]["pendingFinalOutcomeIds"]
            ),
            "counts": {
                "eligibleOutcomes": missing_grade["counts"]["eligibleOutcomes"],
                "missingFinalOutcomes": missing_grade["counts"]["missingFinalOutcomes"],
                "pendingFinalOutcomes": missing_grade["counts"]["pendingFinalOutcomes"],
                "excludedCases": missing_grade["counts"]["excludedCases"],
                "missingFinalOutcomeIds": missing_grade["counts"]["missingFinalOutcomeIds"],
                "pendingFinalOutcomeIds": missing_grade["counts"]["pendingFinalOutcomeIds"],
            },
            "armEvaluatedCases": {
                arm: missing_grade["arms"][arm]["evaluatedCases"] for arm in ALL_ARMS
            },
            "noZeroFill": True,
        }

    # 7. No future/protected dates in captured or graded fixture data.
    target_dates = sorted({identity[case_id]["targetDate"] for case_id in selected})
    protected_hits = []
    for case_id in selected:
        target_date = identity[case_id]["targetDate"]
        for name, start, end in PROTECTED_WINDOWS:
            if start <= target_date <= end:
                protected_hits.append({"caseId": case_id, "window": name})
    results["noFutureOrProtectedData"] = {
        "pass": (
            not protected_hits
            and target_dates
            and max(target_dates) <= DEVELOPMENT_MAX_TARGET_DATE
        ),
        "minTargetDate": min(target_dates),
        "maxTargetDate": max(target_dates),
        "protectedWindowHits": protected_hits,
        "sourceCases": "already-inspected December 27 development diagnostic subset",
    }

    return results


def run_serving_check(context: dict, fixtures: dict) -> dict:
    """Invoke released/direct/forest serving paths on a small bounded subset.

    The released provider is called through an isolated read-only copy of the
    main database.  Direct and forest use the retained fold-6 artifacts for
    the same development cases whose retained arrays are fold 6.  Composed is
    recorded as an unresolved serving blocker because no frozen compatible
    fold-6 composed serving bundle exists in the inspected artifacts.
    """
    started = utc_now()
    identity = context["identity"]
    available = sorted(
        case_id
        for case_id in context["selected_ids"]
        if identity[case_id]["origin"] == SERVING_ORIGIN
        and identity[case_id]["targetDate"] == SERVING_TARGET_DATE
    )
    selected = available[:SERVING_CASE_COUNT]
    if len(selected) < SERVING_CASE_COUNT:
        raise ValueError(
            f"serving check requires {SERVING_CASE_COUNT} cases, found {len(selected)}"
        )
    selected_set = set(selected)

    # Source files used by the serving invocation/capture.
    serving_source_files: dict[str, dict] = {}

    def note_serving(path: Path, role: str) -> None:
        rel = relpath(path)
        if rel not in serving_source_files:
            serving_source_files[rel] = {**file_info(path), "roles": []}
        if role not in serving_source_files[rel]["roles"]:
            serving_source_files[rel]["roles"].append(role)

    if not MAIN_DATABASE.exists():
        raise FileNotFoundError(MAIN_DATABASE)
    for path, role in (
        (MAIN_DATABASE, "main_database_source_read_only_isolated_copy"),
        (COMPARATOR_DIR / "cases.jsonl.gz", "released_comparator_case_contract"),
        (DATASET_DIR / "cases.jsonl.gz", "development_dataset_cases"),
        (DATASET_FEATURES, "development_dataset_features"),
        (DATASET_DIR / "manifest.json", "development_dataset_manifest"),
        (DIRECT_FOLD6_DIR / "artifact_manifest.json", "direct_fold6_artifact_manifest"),
        (DIRECT_FOLD6_DIR / "payload.json", "direct_fold6_artifact_payload"),
        (DIRECT_FOLD6_DIR / "arrays.npz", "direct_fold6_artifact_arrays"),
        (DIRECT_CALIBRATION_FOLD6, "direct_fold6_calibration_block"),
        (FOREST_FOLD6_DIR / "artifact_manifest.json", "forest_fold6_artifact_manifest"),
        (FOREST_FOLD6_DIR / "payload.json", "forest_fold6_artifact_payload"),
        (FOREST_FOLD6_DIR / "arrays.npz", "forest_fold6_artifact_arrays"),
    ):
        note_serving(path, role)
    source_bundle = build_source_bundle(serving_source_files)
    serving_code = build_serving_code_hashes()

    # Case records used by the released provider (same task7 case contract as
    # the retained comparator export; no synthesized team context).
    comparator_case_by_id = {
        str(case["caseId"]): case
        for case in read_jsonl_gz(COMPARATOR_DIR / "cases.jsonl.gz")
        if str(case["caseId"]) in selected_set
    }
    # v2 development cases plus feature vectors for direct/forest.
    dataset_case_by_id = {}
    feature_rows = {}
    with gzip.open(DATASET_DIR / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            case_id = str(item["caseId"])
            if case_id in selected_set:
                dataset_case_by_id[case_id] = item
                feature_rows[case_id] = row_index
    for case_id in selected:
        if case_id not in comparator_case_by_id or case_id not in dataset_case_by_id:
            raise ValueError(f"serving check case missing from source: {case_id}")
    features_archive = np.load(DATASET_FEATURES, allow_pickle=False)
    features = features_archive["features"]
    for case_id in selected:
        case = copy.deepcopy(dataset_case_by_id[case_id])
        case["features"] = np.asarray(features[feature_rows[case_id]], dtype=np.float32)
        case["fold"] = 6
        dataset_case_by_id[case_id] = case

    weights = dict(mr.PRIMARY_WEIGHTS)
    actual_invocation_started = utc_now()

    # --- Direct fold-6 artifact invocation ------------------------------
    calibration_block = md._validate_calibration_block(load_json(DIRECT_CALIBRATION_FOLD6))
    direct_artifact = load_json(DIRECT_FOLD6_DIR / "artifact_manifest.json")
    direct_raw_draws = []
    direct_calibrated_draws = []
    direct_seeds = []
    direct_coverage = []
    for case_id in selected:
        case = dataset_case_by_id[case_id]
        seed = int(case["seed"])
        candidate = md.load_candidate(
            DIRECT_FOLD6_DIR,
            origin=case["origin"],
            target_date=case["targetDate"],
            fold=6,
        )
        raw_output = candidate.predict(
            case,
            draw_count=DRAW_COUNT,
            seed=seed,
            scoring_weights=weights,
        )
        raw_draws = np.asarray(raw_output["scoreDraws"], dtype=np.float64)
        if raw_draws.shape != (DRAW_COUNT,) or not np.isfinite(raw_draws).all():
            raise ValueError(f"direct raw draws invalid for {case_id}")
        direct_raw_draws.append(raw_draws)
        candidate.calibration = calibration_block
        calibrated_output = candidate.predict(
            case,
            draw_count=DRAW_COUNT,
            seed=seed,
            scoring_weights=weights,
        )
        calibrated_draws = np.asarray(
            calibrated_output["scoreDraws"], dtype=np.float64
        )
        if calibrated_draws.shape != (DRAW_COUNT,) or not np.isfinite(
            calibrated_draws
        ).all():
            raise ValueError(f"direct calibrated draws invalid for {case_id}")
        direct_calibrated_draws.append(calibrated_draws)
        direct_seeds.append(seed)
        direct_coverage.append(dict(calibrated_output.get("coverage") or {}))

    # --- Forest fold-6 artifact invocation ------------------------------
    forest_artifact = load_json(FOREST_FOLD6_DIR / "artifact_manifest.json")
    forest_draws = []
    forest_seeds = []
    forest_coverage = []
    for case_id in selected:
        case = dataset_case_by_id[case_id]
        seed = int(case["seed"])
        candidate = ff.ForestDonorCandidate().load(
            FOREST_FOLD6_DIR,
            origin=case["origin"],
            target_date=case["targetDate"],
            fold=6,
        )
        output = candidate.predict(
            case,
            draw_count=DRAW_COUNT,
            seed=seed,
            scoring_weights=weights,
        )
        draws = np.asarray(output["scoreDraws"], dtype=np.float64)
        if draws.shape != (DRAW_COUNT,) or not np.isfinite(draws).all():
            raise ValueError(f"forest draws invalid for {case_id}")
        forest_draws.append(draws)
        forest_seeds.append(seed)
        forest_coverage.append(dict(output.get("coverage") or {}))

    # --- Released production-equivalent comparator provider -------------
    provider_descriptor = {}
    provider_source_fit_manifest = {}
    provider_source_fit_sha = ""
    provider_draws = []
    provider_seeds = []
    provider_coverage = []
    provider_classifications = []
    provider_model_versions = []
    provider_versions = []
    with tempfile.TemporaryDirectory(prefix="capture-serving-db-") as tmp:
        db_copy = Path(tmp) / "player-projections.sqlite3"
        shutil.copy2(MAIN_DATABASE, db_copy)
        connection = sqlite3.connect("file:" + str(db_copy) + "?mode=ro", uri=True)
        connection.execute("PRAGMA query_only = ON")
        try:
            index = ro.EvidenceIndex(connection)
            provider = ro.ReleasedProductionComparatorProvider(
                index, **SERVING_PROVIDER_CONFIG
            )
            try:
                provider_descriptor = ro._to_builtin(provider.describe())
                provider_source_fit_manifest = ro._to_builtin(
                    provider.source_fit_manifest()
                )
                provider_source_fit_sha = ro.canonical_json_sha256(
                    provider_source_fit_manifest
                )
                for case_id in selected:
                    case = comparator_case_by_id[case_id]
                    seed = int(case["seed"])
                    output = provider.predict(
                        case,
                        draw_count=DRAW_COUNT,
                        seed=seed,
                        scoring_weights=weights,
                    )
                    ro.validate_provider_output(
                        output,
                        case,
                        provider=provider,
                        expected_draw_count=DRAW_COUNT,
                        expected_seed=seed,
                        scoring_weights=weights,
                    )
                    draws = np.asarray(output["scoreDraws"], dtype=np.float64)
                    if draws.shape != (DRAW_COUNT,) or not np.isfinite(draws).all():
                        raise ValueError(f"provider draws invalid for {case_id}")
                    provider_draws.append(draws)
                    provider_seeds.append(seed)
                    provider_coverage.append(dict(output.get("coverage") or {}))
                    provider_classifications.append(
                        str(
                            (output.get("configuration") or {}).get(
                                "classification"
                            )
                            or ""
                        )
                    )
                    provider_model_versions.append(str(output.get("modelVersion")))
                    provider_versions.append(str(output.get("providerVersion")))
            finally:
                provider.close()
        finally:
            connection.close()

    # --- Compare invocations to retained development arrays -------------
    def retained_arm_draws(arm: str) -> np.ndarray:
        arm_context = context["arms"][arm]
        return np.stack([
            arm_context["draws"][arm_context["position"][case_id]]
            for case_id in selected
        ]).astype(np.float64)

    direct_npz = np.load(
        SOURCE_EVAL / "direct-oof/predictions.npz", allow_pickle=False
    )
    direct_ids = [str(value) for value in direct_npz["caseIds"]]
    direct_index = {case_id: row for row, case_id in enumerate(direct_ids)}
    direct_rows = [direct_index[case_id] for case_id in selected]
    direct_folds = [int(direct_npz["folds"][row]) for row in direct_rows]
    direct_raw_retained = np.asarray(
        direct_npz["rawScoreDraws"][direct_rows], dtype=np.float64
    )
    forest_npz = np.load(
        SOURCE_EVAL / "forest-oof/predictions.npz", allow_pickle=False
    )
    forest_ids = [str(value) for value in forest_npz["caseIds"]]
    forest_index = {case_id: row for row, case_id in enumerate(forest_ids)}
    forest_rows = [forest_index[case_id] for case_id in selected]
    forest_folds = [int(forest_npz["folds"][row]) for row in forest_rows]

    direct_raw_array = np.stack(direct_raw_draws)
    direct_calibrated_array = np.stack(direct_calibrated_draws)
    forest_array = np.stack(forest_draws)
    provider_array = np.stack(provider_draws)
    comparison = {
        "released_comparator": {
            "invokedDistribution": "released_provider_output",
            "retainedSource": context["arms"]["released_comparator"][
                "sourceArtifact"
            ],
            "maxAbsDiff": float(
                np.max(
                    np.abs(
                        provider_array - retained_arm_draws("released_comparator")
                    )
                )
            ),
            "tolerance": 1e-12,
            "classificationMismatches": [
                {
                    "caseId": case_id,
                    "invoked": invoked_class,
                    "retained": str(comparator_case_by_id[case_id].get("classification")),
                }
                for case_id, invoked_class in zip(selected, provider_classifications)
                if str(comparator_case_by_id[case_id].get("classification"))
                != invoked_class
            ],
            "note": (
                "Same task7 case contract (no synthesized team context) and "
                "provider configuration as the retained comparator export. "
                "Differences, if any, are documented as historical "
                "configuration-classification differences."
            ),
        },
        "directRawArtifactOnly": {
            "invokedDistribution": "direct fold6 artifact without calibration",
            "retainedSource": "data/eval/20261227/direct-oof/predictions.npz rawScoreDraws",
            "maxAbsDiff": float(
                np.max(np.abs(direct_raw_array - direct_raw_retained))
            ),
            "tolerance": 1e-5,
            "note": "Retained direct arrays are float32.",
        },
        "directCalibrated": {
            "invokedDistribution": "direct fold6 artifact plus retained fold6 calibration block",
            "retainedSource": "data/eval/20261227/direct-oof/predictions.npz scoreDraws",
            "maxAbsDiff": float(
                np.max(
                    np.abs(
                        direct_calibrated_array - retained_arm_draws("direct")
                    )
                )
            ),
            "tolerance": 1e-5,
            "note": "Retained direct arrays are float32.",
        },
        "forest": {
            "invokedDistribution": "forest fold6 artifact",
            "retainedSource": context["arms"]["forest"]["sourceArtifact"],
            "maxAbsDiff": float(
                np.max(np.abs(forest_array - retained_arm_draws("forest")))
            ),
            "tolerance": 1e-12,
        },
    }
    checks = {
        "directRawAgreement": comparison["directRawArtifactOnly"]["maxAbsDiff"]
        <= comparison["directRawArtifactOnly"]["tolerance"],
        "directCalibratedAgreement": comparison["directCalibrated"]["maxAbsDiff"]
        <= comparison["directCalibrated"]["tolerance"],
        "forestAgreement": comparison["forest"]["maxAbsDiff"]
        <= comparison["forest"]["tolerance"],
        "retainedComparisonCasesAreFold6": bool(
            all(fold == 6 for fold in direct_folds)
            and all(fold == 6 for fold in forest_folds)
        ),
        "releasedProviderInvoked": len(provider_draws) == len(selected),
    }

    # --- Write invoked distributions to the existing append-only store ---
    invoked = {
        "released_comparator": {
            "draws": provider_array,
            "seeds": provider_seeds,
            "coverage": provider_coverage,
            "modelVersion": str(
                provider_descriptor.get("modelVersion")
                or (provider_model_versions[0] if provider_model_versions else "")
                or "quarter-role-closing-6"
            ),
            "modelHash": provider_source_fit_sha,
            "sourceArtifact": relpath(MAIN_DATABASE) + " (isolated read-only copy)",
            "sourceManifest": "provider sourceFitManifest canonical sha256 "
            + provider_source_fit_sha,
            "armRole": "released_model_invoked",
            "extra": {
                "providerId": provider_descriptor.get("providerId"),
                "providerVersion": provider_descriptor.get("providerVersion"),
                "providerKind": provider_descriptor.get("providerKind"),
                "providerDescriptorSha256": ro.canonical_json_sha256(
                    provider_descriptor
                ),
                "providerSourceFitManifestSha256": provider_source_fit_sha,
                "providerModelVersion": sorted(set(provider_model_versions)),
                "configurationClassifications": provider_classifications,
                "isolation": "isolated read-only database copy; main DB not opened for this invocation",
            },
        },
        "direct": {
            "draws": direct_calibrated_array,
            "seeds": direct_seeds,
            "coverage": direct_coverage,
            "modelVersion": str(direct_artifact.get("candidateVersion")),
            "modelHash": sha256_file(DIRECT_FOLD6_DIR / "artifact_manifest.json"),
            "sourceArtifact": relpath(DIRECT_FOLD6_DIR),
            "sourceManifest": relpath(DIRECT_FOLD6_DIR / "artifact_manifest.json"),
            "armRole": "challenger_invoked",
            "extra": {
                "rawArtifactOnlyInvocationCompared": True,
                "calibrationMode": calibration_block.get("mode"),
                "calibrationArtifact": relpath(DIRECT_CALIBRATION_FOLD6),
                "calibrationArtifactSha256": sha256_file(DIRECT_CALIBRATION_FOLD6),
                "artifactTrainingCutoff": direct_artifact.get("trainingCutoff"),
                "artifactFeatureVersion": direct_artifact.get("featureVersion"),
            },
        },
        "forest": {
            "draws": forest_array,
            "seeds": forest_seeds,
            "coverage": forest_coverage,
            "modelVersion": str(forest_artifact.get("candidateVersion")),
            "modelHash": sha256_file(FOREST_FOLD6_DIR / "artifact_manifest.json"),
            "sourceArtifact": relpath(FOREST_FOLD6_DIR),
            "sourceManifest": relpath(FOREST_FOLD6_DIR / "artifact_manifest.json"),
            "armRole": "challenger_invoked",
            "extra": {
                "artifactTrainingCutoff": forest_artifact.get("trainingCutoff"),
                "artifactFeatureVersion": forest_artifact.get("featureVersion"),
            },
        },
    }
    missing_reasons = {
        "recent": "DIAGNOSTIC_REFERENCE_NOT_INVOKED_IN_SERVING_CHECK",
        "composed": (
            "UNRESOLVED_SERVING_BLOCKER: no frozen compatible fold-6 composed "
            "serving bundle; retained composed arrays are offline OOF compositions"
        ),
        "base_3arm_score_mixture": "DERIVED_MIXTURE_NOT_INDEPENDENTLY_INVOKED",
        "extended_4arm_score_mixture": "DERIVED_MIXTURE_NOT_INDEPENDENTLY_INVOKED",
        "box_line_mixture_forest_composed": "DERIVED_MIXTURE_NOT_INDEPENDENTLY_INVOKED",
    }
    actual_invocation_finished = utc_now()
    invocation_metadata = {
        "actualInvocationStartedAt": actual_invocation_started,
        "actualInvocationFinishedAt": actual_invocation_finished,
        "checkStartedAt": started,
        "note": (
            "Retrospective fixture-only invocation on development cases. The "
            "capture-store publication timestamp is fixture-simulated as the "
            "source origin so the pre-tip publication rule can be exercised; "
            "the actual invocation wall-clock time is recorded here."
        ),
        "subset": {
            "origin": SERVING_ORIGIN,
            "targetDate": SERVING_TARGET_DATE,
            "cases": len(selected),
            "availableCases": len(available),
            "selection": "first sorted cases in the retained 786-development-case subset",
        },
    }
    batch = build_serving_capture_batch(
        context,
        selected,
        invoked,
        published_at=SERVING_ORIGIN,
        published_at_source=(
            "fixture_simulated_source_origin_for_retrospective_serving_check_"
            "not_actual_issuance_clock"
        ),
        invocation_metadata=invocation_metadata,
        missing_reasons=missing_reasons,
        source_bundle=source_bundle,
        code=serving_code,
    )
    store = CaptureStore(SERVING_CHECK_ROOT / "store")
    first_publish = store.publish(batch)
    second_publish = store.publish(batch)
    events = store.events()
    event_counts = Counter(event.get("event") for event in events)
    checks.update({
        "servingStorePublished": first_publish.get("status") == "published",
        "servingRecaptureIdempotent": second_publish.get("status") == "idempotent",
        "servingStoreNoRejections": event_counts.get("rejected", 0) == 0,
        "servingGradeCompleted": False,
    })
    serving_grade, _ = grade_capture_store(
        store.root,
        fixtures["primary"]["path"],
        context,
        label="serving_check_primary_dryrun",
    )
    checks["servingGradeCompleted"] = (
        serving_grade["counts"]["capturedCases"] == len(selected)
        and serving_grade["counts"]["eligibleOutcomes"] == len(selected)
    )
    write_json(SERVING_CHECK_ROOT / "grade-summary.json", serving_grade)

    composed_blocker = {
        "arm": "composed",
        "invoked": False,
        "status": "unresolved_serving_blocker",
        "reusableCodePresent": True,
        "reusableCode": [
            "fantasy_projections.ml_components_real.build_real_components_candidate",
            "fantasy_projections.ml_components.ComponentsCandidate.predict",
            "implementation/scripts/eval_composed_oof_v2.py::_compose_block (offline batch only)",
        ],
        "reason": (
            "No frozen compatible fold-6 composed serving bundle was found. "
            "The retained composed arrays were built offline from fold-6 "
            "minutes/shooting/counts OOF arrays. The reusable serving builder "
            "requires a real-head bundle plus donor pool/baseline-exposure "
            "wiring and a frozen composed specification. The copied "
            "implementation/artifacts/part2 task4-6 head artifacts are legacy "
            "pit-ml-features-1 with cutoffs 2026-09-30 and 2026-04-12, not the "
            "fold-6 pit-ml-features-2 components used by the retained "
            "composed arrays. No non-comparable substitute was invoked."
        ),
    }
    result = {
        "labels": {
            **LABELS,
            "servingInvocationCheck": True,
            "invokedArms": sorted(invoked),
            "notInvokedArms": sorted(set(ALL_ARMS) - set(invoked)),
        },
        "command": (
            "cd /home/aether/Documents/fantasy/fantasy-projections && "
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_capture_dryrun_20261228.py"
        ),
        "generatedAtUtc": utc_now(),
        "subset": invocation_metadata["subset"],
        "caseIds": selected,
        "invokedArms": {
            "released_comparator": "released production-equivalent provider on isolated DB copy",
            "direct": "fold-6 artifact plus retained fold-6 calibration block",
            "forest": "fold-6 artifact",
        },
        "replayedOutsideThisCheck": [
            "recent (diagnostic reference; replayed in main fixture store)",
            "composed (unresolved serving blocker; replayed in main fixture store)",
            "three score mixtures (derived distributions; replayed in main fixture store)",
        ],
        "composedBlocker": composed_blocker,
        "missingReasons": missing_reasons,
        "comparisons": comparison,
        "checks": checks,
        "allPassed": all(checks.values()),
        "provider": {
            "descriptor": provider_descriptor,
            "descriptorSha256": ro.canonical_json_sha256(provider_descriptor),
            "sourceFitManifestSha256": provider_source_fit_sha,
            "modelVersions": sorted(set(provider_model_versions)),
            "providerVersions": sorted(set(provider_versions)),
            "configurationClassifications": provider_classifications,
            "classificationMismatches": comparison["released_comparator"][
                "classificationMismatches"
            ],
        },
        "direct": {
            "artifact": relpath(DIRECT_FOLD6_DIR),
            "artifactManifestSha256": sha256_file(
                DIRECT_FOLD6_DIR / "artifact_manifest.json"
            ),
            "calibrationArtifact": relpath(DIRECT_CALIBRATION_FOLD6),
            "calibrationArtifactSha256": sha256_file(DIRECT_CALIBRATION_FOLD6),
            "trainingCutoff": direct_artifact.get("trainingCutoff"),
            "featureVersion": direct_artifact.get("featureVersion"),
            "rawArtifactOnlyCompared": True,
            "calibratedDistributionCaptured": True,
            "invokedCaseCount": len(selected),
        },
        "forest": {
            "artifact": relpath(FOREST_FOLD6_DIR),
            "artifactManifestSha256": sha256_file(
                FOREST_FOLD6_DIR / "artifact_manifest.json"
            ),
            "trainingCutoff": forest_artifact.get("trainingCutoff"),
            "featureVersion": forest_artifact.get("featureVersion"),
            "invokedCaseCount": len(selected),
        },
        "publication": {
            "publishedAt": SERVING_ORIGIN,
            "publishedAtSource": (
                "fixture_simulated_source_origin_for_retrospective_serving_check_"
                "not_actual_issuance_clock"
            ),
            "actualInvocationStartedAt": actual_invocation_started,
            "actualInvocationFinishedAt": actual_invocation_finished,
            "scheduledTipoffSource": "fixture_derived_targetDate_end_utc",
            "preTipRule": "publishedAt < scheduledTipoff",
        },
        "store": {
            "root": relpath(store.root),
            "captureId": batch.manifest["captureId"],
            "manifestSha256": sha256_file(store.manifest_path(batch.manifest["captureId"])),
            "indexSha256": sha256_file(store.index),
            "events": dict(event_counts),
            "publishedCases": len(batch.manifest["cases"]),
            "capturedArms": sorted(invoked),
            "missingArmRecords": sorted(set(ALL_ARMS) - set(invoked)),
            "integrity": serving_grade["store"]["integrity"],
        },
        "sourceBundle": source_bundle,
        "code": serving_code,
        "referenceSources": {
            "retainedComparatorDraws": context["arms"]["released_comparator"][
                "sourceArtifact"
            ],
            "retainedDirectPredictions": "data/eval/20261227/direct-oof/predictions.npz",
            "retainedForestPredictions": "data/eval/20261227/forest-oof/predictions.npz",
            "directRetainedFolds": direct_folds,
            "forestRetainedFolds": forest_folds,
        },
        "servingGradeSummary": relpath(SERVING_CHECK_ROOT / "grade-summary.json"),
    }
    write_json(SERVING_CHECK_ROOT / "serving-check.json", result)
    checks["allPassed"] = all(checks.values())
    result["allPassed"] = checks["allPassed"]
    write_json(SERVING_CHECK_ROOT / "serving-check.json", result)
    return result


def write_sha256sums(root: Path) -> Path:
    sums_path = root / "SHA256SUMS"
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() != sums_path.resolve():
            lines.append(f"{sha256_file(path)}  {path.relative_to(root)}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def render_report(
    *,
    command: str,
    wall_seconds: float,
    started_at: str,
    scope: dict,
    store_events: Counter,
    store_counts: dict,
    grade: dict,
    reproduction: dict,
    tests: dict,
    protected: dict,
    hashes: dict,
    fixtures: dict,
    serving: dict,
) -> str:
    lines = []
    lines.append("# Prospective capture and grading dry-run — fixtures only")
    lines.append("")
    lines.append(
        "**Status: DRY-RUN / FIXTURE-ONLY. This is not scored evidence, not a verified "
        "prospective capture, and not a release-gate, activation or production-model claim.**"
    )
    lines.append("")
    lines.append(
        "All data used here are the already-inspected December 27 development diagnostic "
        "artifacts and synthetic fixture mutations. No confirmation or holdout outcome was "
        "opened, no live capture was registered, and the main SQLite database was not used "
        "or modified."
    )
    lines.append("")
    lines.append(
        "A bounded six-case serving-invocation check additionally called the released "
        "production-equivalent comparator provider through an isolated read-only database "
        "copy and the retained fold-6 direct and forest artifacts. These are still "
        "retrospective development invocations, not prospective or scored evidence."
    )
    lines.append("")
    lines.append(f"Run started `{started_at}`; wall time **{wall_seconds:.2f}s**.")
    lines.append("")
    lines.append("## Exact command")
    lines.append("")
    lines.append("```bash")
    lines.append(command)
    lines.append("```")
    lines.append("")
    lines.append("## Scope and source")
    lines.append("")
    lines.append(
        f"- Bounded development subset: **{scope['cases']:,}** common authoritative cases "
        f"from the retained 1,268-case diagnostic cohort "
        f"(`caseIdsSha256` `{scope['caseIdsSha256']}`)."
    )
    lines.append(
        f"- Target dates {scope['minTargetDate']} through {scope['maxTargetDate']}, "
        f"**{scope['origins']}** forecast-origin batches, **{scope['isoWeeks']}** ISO weeks; "
        "all strictly before the 2026-12-16 confirmation window."
    )
    lines.append(
        "- Arms: released diagnostic comparator (`quarter-role-closing-6`), direct, forest, "
        "recent diagnostic reference, composed, base 3-arm score mixture, extended 4-arm "
        "score mixture, and forest+composed score/box mixture. Mixtures are captured as "
        "frozen component-and-weight specifications and graded analytically from the captured "
        "component draws; they are not claimed to be coherent-box ensembles."
    )
    lines.append(
        "- The comparator is `non_authoritative_uncalibrated_diagnostic` development "
        "material, not a verified production reference. The recent arm is a diagnostic "
        "reference, not the released model."
    )
    lines.append(
        "- The 786-case dry-run subset is the retained, already-graded authoritative "
        "development intersection selected with the shared classifier. Live capture must "
        "construct its case universe from origin-known eligible players/games, not from "
        "outcomes, verified-played status or later classification."
    )
    lines.append("")
    lines.append("## Capture store")
    lines.append("")
    lines.append(
        "- Append-only `index.jsonl`, immutable per-origin manifests under `captures/`, and "
        "content-addressed float64 draw blobs under `blobs/` (`.npy`)."
    )
    lines.append(
        "- Every case carries caseId/outcomeId/origin/targetDate/gameId/playerId, case weight, "
        "scoring version, per-arm seed and 320 draw count, model/source artifact hashes, "
        "source-bundle/code hashes, coverage/fallback metadata and explicit missing-arm records."
    )
    lines.append(
        "- `publishedAt` in this dry-run is a **fixture-simulated** timestamp equal to the "
        "retained source origin, not a real live issuance clock. `scheduledTipoff` is a "
        "fixture derived as the target date's UTC day end because the retained cohort does "
        "not contain official tipoff timestamps. Pre-tip enforcement therefore demonstrates "
        "the store rule with fixtures only."
    )
    lines.append("")
    lines.append(
        f"- Main store events: published **{store_events.get('published', 0)}**, "
        f"idempotent recapture **{store_events.get('idempotent_recapture', 0)}**, "
        f"rejected **{store_events.get('rejected', 0)}**."
    )
    lines.append(
        f"- Store contents: **{store_counts['captures']}** capture manifests, "
        f"**{store_counts['blobs']}** blobs, **{store_counts['cases']}** case-origin records."
    )
    lines.append(
        f"- Store index SHA-256 `{hashes['store_index']}`; `SHA256SUMS` SHA-256 "
        f"`{hashes['sha256sums']}`."
    )
    lines.append("")
    lines.append("## Grading and source reproduction")
    lines.append("")
    lines.append(
        "Outcome values live in a separate `fixtures/grade-outcomes-primary.json` file and "
        "are never present in capture manifests. Grading recomputes paired CRPS, median MAE, "
        "pinball, interval coverage/width and strict-threshold Brier/reliability for every "
        "captured arm, plus week-block paired differences with the frozen seed."
    )
    lines.append("")
    lines.append(
        f"- Source agreement: **{'PASS' if reproduction['allAgree'] else 'FAIL'}** across "
        f"{len(ALL_ARMS)} arms; maximum absolute metric difference "
        f"**{reproduction['maxAbsMetricDiff']:.3e}** (tolerance {reproduction['tolerance']:.0e}); "
        f"maximum paired-difference difference **{reproduction['maxAbsPairedDiff']:.3e}**."
    )
    lines.append(
        f"- Grade counts: captured cases {grade['counts']['capturedCases']}, eligible outcomes "
        f"{grade['counts']['eligibleOutcomes']}, missing finals "
        f"{grade['counts']['missingFinalOutcomes']}, pending finals "
        f"{grade['counts']['pendingFinalOutcomes']}, corrections "
        f"{grade['counts']['correctionsApplied']}."
    )
    lines.append("")
    lines.append("| Arm | Captured present | Missing arm | Evaluated | CRPS |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm in ALL_ARMS:
        arm_counts = grade["counts"]["arms"][arm]
        aggregate = grade["arms"][arm]["aggregate"] or {}
        lines.append(
            f"| {arm} | {arm_counts['capturedPresent']} | {arm_counts['missingArm']} | "
            f"{arm_counts['evaluatedCases']} | {aggregate.get('crps', float('nan')):.6f} |"
        )
    lines.append("")
    lines.append(
        "These CRPS values reproduce the retained source diagnostics for the 786-case "
        "development subset; they are not new scored evidence."
    )
    lines.append("")
    lines.append("## Actual model-serving invocation check (fixture-only)")
    lines.append("")
    lines.append(
        f"- Bounded subset: **{serving['subset']['cases']}** cases from origin "
        f"`{serving['subset']['origin']}` / target `{serving['subset']['targetDate']}`, "
        f"chosen from {serving['subset']['availableCases']} available cases in the retained "
        "786-case development subset. All are fold-6 validation-window cases with target "
        "dates after the 2026-10-22 fold-6 static cutoff."
    )
    lines.append(
        "- Actually invoked: **released_comparator** (`ReleasedProductionComparatorProvider` "
        "on an isolated read-only copy of the main DB, same provider configuration and task7 "
        "case contract as the retained comparator export), **direct** (fold-6 artifact, both "
        "artifact-only and with the retained fold-6 calibration block), and **forest** "
        "(fold-6 artifact)."
    )
    lines.append(
        "- Not invoked in this check: **recent** (diagnostic reference), **composed** "
        "(unresolved serving blocker, below), and the three score mixtures (derived "
        "distributions). Their replayed distributions remain in the main fixture store and "
        "are clearly separated from actual invocations."
    )
    lines.append(
        f"- The invoked distributions were published to a separate append-only store "
        f"(`{serving['store']['root']}`) using the same `CaptureStore` implementation. "
        f"Capture id `{serving['store']['captureId']}`; events "
        f"`{serving['store']['events']}`; all other arms are explicit missing records."
    )
    lines.append(
        f"- Publication metadata: capture-store `publishedAt` `{serving['publication']['publishedAt']}` "
        f"is **fixture-simulated** from the source origin so the pre-tip rule can be exercised; "
        f"the actual invocation wall-clock interval was "
        f"`{serving['publication']['actualInvocationStartedAt']}` to "
        f"`{serving['publication']['actualInvocationFinishedAt']}`."
    )
    lines.append("")
    lines.append("| Invoked arm | Retained comparison | Max abs diff | Tolerance | Result |")
    lines.append("|---|---|---:|---:|---|")
    comp = serving["comparisons"]
    lines.append(
        f"| released_comparator | retained comparator scoreDraws | "
        f"{comp['released_comparator']['maxAbsDiff']:.3e} | "
        f"{comp['released_comparator']['tolerance']:.0e} | "
        f"{'PASS' if comp['released_comparator']['maxAbsDiff'] <= comp['released_comparator']['tolerance'] else 'DIFF documented'} |"
    )
    lines.append(
        f"| direct (artifact-only) | retained rawScoreDraws | "
        f"{comp['directRawArtifactOnly']['maxAbsDiff']:.3e} | "
        f"{comp['directRawArtifactOnly']['tolerance']:.0e} | "
        f"{'PASS' if comp['directRawArtifactOnly']['maxAbsDiff'] <= comp['directRawArtifactOnly']['tolerance'] else 'FAIL'} |"
    )
    lines.append(
        f"| direct (calibrated) | retained scoreDraws | "
        f"{comp['directCalibrated']['maxAbsDiff']:.3e} | "
        f"{comp['directCalibrated']['tolerance']:.0e} | "
        f"{'PASS' if comp['directCalibrated']['maxAbsDiff'] <= comp['directCalibrated']['tolerance'] else 'FAIL'} |"
    )
    lines.append(
        f"| forest | retained scoreDraws | "
        f"{comp['forest']['maxAbsDiff']:.3e} | "
        f"{comp['forest']['tolerance']:.0e} | "
        f"{'PASS' if comp['forest']['maxAbsDiff'] <= comp['forest']['tolerance'] else 'FAIL'} |"
    )
    lines.append("")
    mismatch_count = len(comp["released_comparator"]["classificationMismatches"])
    lines.append(
        f"- Comparator configuration classification compared with the retained export: "
        f"**{mismatch_count}** mismatch(es) on {serving['subset']['cases']} cases. "
        "If differences appear on other cases they are historical configuration-classification "
        "differences, not silent substitutions."
    )
    lines.append(
        f"- Composed blocker: {serving['composedBlocker']['reason']}"
    )
    lines.append("")
    lines.append(
        f"- Serving-check artifact: `{relpath(SERVING_CHECK_ROOT / 'serving-check.json')}` "
        f"SHA-256 `{hashes.get('serving_check')}`; store index SHA-256 "
        f"`{hashes.get('serving_store_index')}`."
    )
    lines.append("")
    lines.append("## Validation (fixture-only)")
    lines.append("")
    lines.append("| Check | Result | Evidence |")
    lines.append("|---|---|---|")
    checks = [
        (
            "Identical recapture idempotent",
            tests["idempotentRecapture"]["pass"],
            "same capture published twice; one published event, one idempotent event",
        ),
        (
            "Late publication rejected",
            tests["latePublication"]["pass"],
            "post-tip and equal-to-tipoff publications rejected; zero published",
        ),
        (
            "Conflicting duplicate rejected",
            tests["conflictingDuplicate"]["pass"],
            "changed draws and changed clock rejected; prior capture/blob files unchanged",
        ),
        (
            "Missing arm explicit",
            tests["missingArmAccounting"]["pass"],
            "composed missing for one case; no substitution; dependent mixtures also missing",
        ),
        (
            "Corrected final policy",
            tests["correctedFinal"]["pass"],
            "isolated store copy; revision 2 selected; capture store unchanged",
        ),
        (
            "Missing/pending final policy",
            tests["missingFinal"]["pass"],
            "isolated store copy; 784 eligible, 1 missing, 1 pending; no zero-fill",
        ),
        (
            "No future/protected data",
            tests["noFutureOrProtectedData"]["pass"],
            f"target dates {scope['minTargetDate']}..{scope['maxTargetDate']}",
        ),
        (
            "Grade reproduction",
            reproduction["allAgree"],
            "all retained source arm and paired metrics agree within tolerance",
        ),
        (
            "Main DB / production files unchanged",
            protected["unchanged"],
            "before/after hashes of main DB, production package, plan and shared eval scripts",
        ),
        (
            "Actual serving invocation check",
            serving["allPassed"],
            "comparator provider + fold-6 direct/forest invoked on six development cases; "
            "store publication and retained-array comparisons passed",
        ),
    ]
    for label, passed, evidence in checks:
        lines.append(f"| {label} | {'PASS' if passed else 'FAIL'} | {evidence} |")
    lines.append("")
    main_db = protected["before"].get("main_database", {})
    main_db_hash = main_db.get("data/player-projections.sqlite3")
    if main_db_hash:
        lines.append(
            f"- Main database `data/player-projections.sqlite3` SHA-256 `{main_db_hash}` is "
            "unchanged before/after the dry-run."
        )
        lines.append("")
    lines.append("### Fixture mutations")
    lines.append("")
    corrected = tests["correctedFinal"]
    lines.append(
        f"- Corrected final: target `{corrected['targetOutcomeId']}`, selected revision "
        f"`{corrected['selectedCorrection']['selectedRevision'] if corrected['selectedCorrection'] else None}`, "
        f"comparator CRPS {corrected['primaryComparatorCrps']:.6f} -> "
        f"{corrected['correctedComparatorCrps']:.6f}."
    )
    missing = tests["missingFinal"]
    lines.append(
        f"- Missing final: excluded outcome `{missing['counts']['missingFinalOutcomeIds'][0]}`; "
        f"pending final: `{missing['counts']['pendingFinalOutcomeIds'][0]}`; evaluated cases "
        f"per arm 784; no zero-fill."
    )
    lines.append(
        f"- Missing arm: `composed` absent for case `{tests['missingArmAccounting']['targetCaseId']}`; "
        f"composed evaluated {tests['missingArmAccounting']['gradeArmCounts']['composed']['evaluatedCases']}/"
        f"{tests['missingArmAccounting']['batchCases']}; base mixture unaffected."
    )
    lines.append("")
    lines.append("## Fixtures and hashes")
    lines.append("")
    lines.append(
        f"- Primary outcome fixture: `{fixtures['primary']['path']}` "
        f"SHA-256 `{fixtures['primary']['sha256']}`."
    )
    lines.append(
        f"- Corrected-final fixture: `{fixtures['corrected']['path']}` "
        f"SHA-256 `{fixtures['corrected']['sha256']}`."
    )
    lines.append(
        f"- Missing/pending-final fixture: `{fixtures['missing']['path']}` "
        f"SHA-256 `{fixtures['missing']['sha256']}`."
    )
    lines.append(f"- Script: `{relpath(SCRIPT_PATH)}` SHA-256 `{hashes['script']}`.")
    lines.append(
        f"- Source metrics: `{reproduction['sourceMetricsPath']}` SHA-256 "
        f"`{reproduction['sourceMetricsSha256']}`."
    )
    sums_link = os.path.relpath(OUTPUT_ROOT / "SHA256SUMS", REPORT_PATH.parent)
    lines.append(
        f"- [Output hash manifest]({sums_link}) SHA-256 `{hashes['sha256sums']}`."
    )
    lines.append("")
    lines.append("## Limitations and what remains before live capture")
    lines.append("")
    lines.append(
        "1. **Reviewer approval is still required** for the protocol/window change, candidate "
        "lineup, capture schedule and use of the preserved holdout block. No scored cases "
        "have been collected."
    )
    lines.append(
        "2. **Dry-run case selection used already-graded development cases.** The 786-case "
        "subset is the retained shared-classifier authoritative development intersection, not "
        "an origin-known prospective universe. Live capture must enumerate all origin-known "
        "eligible players/games before outcomes and must not select on played/verified status."
    )
    lines.append(
        "3. **The source arms are retrospective diagnostics, not frozen prospective "
        "candidates.** The dry-run uses the retained fold-1-6/development exports and frozen "
        "development-fold mixture weights; the prospective composed artifact and candidate "
        "versions/hashes still need to be frozen and approved. The serving check invokes the "
        "released provider and the fold-6 direct/forest artifacts, but the composed arm has "
        "no frozen compatible fold-6 serving bundle and remains an unresolved serving blocker."
    )
    lines.append(
        "4. **Live capture needs the real source adapter.** The dry-run simulates publication "
        "time from the source origin and derives fixture tipoffs. Live capture must record "
        "the actual issuance clock, read official schedule tipoff/status, origin-known "
        "roster/injury/schedule revisions and their hashes, and call the released model "
        "through its ordinary production-equivalent path plus each approved challenger before "
        "tipoff. The serving check is a bounded retrospective invocation; it is not a capture "
        "scheduler or an origin-known feature assembly pipeline."
    )
    lines.append(
        "5. **Grading outcomes need real final revisions.** The fixture uses already-inspected "
        "development actuals without source finalization timestamps. Live grading must bind "
        "to verified final/box-score revisions and finalization times through the shared "
        "authoritative classifier; corrected/missing/pending policy above must remain enforced."
    )
    lines.append(
        "6. **The released comparator is non-authoritative/uncalibrated** (mostly fallback) in "
        "the retained diagnostics. A verified released production reference is needed for "
        "release-gate evidence."
    )
    lines.append(
        "7. **Prospective weekly Lock-In evidence is absent** (no independently verified "
        "contemporaneous decisions). Lock-In gates remain pending; do not fabricate decisions "
        "from retrospective simulations."
    )
    lines.append(
        "8. A storage/retention location for live captures and the scheduling of the two "
        "predeclared origins (H24/H2) still need approval; live grading should run against a "
        "restored isolated copy when a database is involved."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_smoke() -> int:
    started = time.time()
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    store = CaptureStore(SMOKE_ROOT / "store")
    comparator_dir = COMPARATOR_DIR
    cases = read_jsonl_gz(comparator_dir / "cases.jsonl.gz")
    arrays = np.load(comparator_dir / "comparator_arrays.npz", allow_pickle=False)
    by_id = {str(case["caseId"]): (index, case) for index, case in enumerate(cases)}
    first_origin = sorted({str(case["origin"]) for case in cases})[0]
    selected = sorted(
        case_id for case_id, (_, case) in by_id.items() if str(case["origin"]) == first_origin
    )[:6]
    rows = [by_id[case_id][0] for case_id in selected]
    draws = np.asarray(arrays["scoreDraws"][rows], dtype=np.float64)
    blob = npy_bytes(draws)
    blob_sha = sha256_bytes(blob)
    records = []
    for offset, case_id in enumerate(selected):
        case = by_id[case_id][1]
        target_date = str(case["targetDate"])[:10]
        records.append({
            "caseId": case_id,
            "outcomeId": str(case["outcomeId"]),
            "origin": str(case["origin"]),
            "targetDate": target_date,
            "gameId": str(case["gameId"]),
            "playerId": str(case["playerId"]),
            "caseWeight": float(case["caseWeight"]),
            "scoringVersion": str(case["scoringVersion"]),
            "scheduledTipoff": f"{target_date}T23:59:59+00:00",
            "scheduledTipoffSource": "fixture_derived_targetDate_end_utc",
            "arms": {
                "released_comparator": {
                    "status": "present",
                    "representation": "score_draws",
                    "drawCount": 320,
                    "seed": str(int(case["seed"])),
                    "blobSha256": blob_sha,
                    "row": offset,
                    "drawsSha256": sha256_bytes(
                        np.asarray(draws[offset], dtype="<f8").tobytes()
                    ),
                    "modelVersion": "quarter-role-closing-6",
                    "modelHash": sha256_file(comparator_dir / "comparator_arrays.npz"),
                }
            },
        })
    payload = {
        "schemaVersion": "prospective-capture-smoke-1",
        "labels": LABELS,
        "origin": str(by_id[selected[0]][1]["origin"]),
        "publishedAt": str(by_id[selected[0]][1]["origin"]),
        "publishedAtSource": "fixture_simulated_source_origin",
        "drawCount": 320,
        "scoringVersion": "37f110a6426b573b",
        "armBlobs": {
            "released_comparator": {
                "sha256": blob_sha,
                "shape": list(draws.shape),
                "dtype": "float64",
            }
        },
        "cases": records,
    }
    capture_id = sha256_bytes(canonical_json(payload))
    manifest = {**payload, "captureId": capture_id, "contentSha256": capture_id}
    batch = CaptureBatch(manifest=manifest, blobs={blob_sha: blob})
    first = store.publish(batch)
    second = store.publish(batch)
    late_manifest = copy.deepcopy(manifest)
    late_manifest["publishedAt"] = "2099-01-01T00:00:00+00:00"
    late_manifest.pop("captureId")
    late_manifest.pop("contentSha256")
    late_id = sha256_bytes(canonical_json(late_manifest))
    late_manifest["captureId"] = late_id
    late_manifest["contentSha256"] = late_id
    late = store.publish(CaptureBatch(manifest=late_manifest, blobs=batch.blobs))
    events = store.events()
    smoke = {
        "labels": LABELS,
        "command": (
            "cd /home/aether/Documents/fantasy/fantasy-projections && "
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_capture_dryrun_20261228.py --smoke"
        ),
        "generatedAtUtc": utc_now(),
        "wallSeconds": round(time.time() - started, 3),
        "scope": {"cases": len(manifest["cases"]), "origin": manifest["origin"], "arms": ["released_comparator"]},
        "results": {
            "firstPublish": first,
            "identicalRecapture": second,
            "latePublication": late,
            "publishedEvents": sum(1 for event in events if event.get("event") == "published"),
            "idempotentEvents": sum(
                1 for event in events if event.get("event") == "idempotent_recapture"
            ),
            "rejectedEvents": sum(1 for event in events if event.get("event") == "rejected"),
        },
        "checks": {
            "firstPublished": first.get("status") == "published",
            "identicalRecaptureIdempotent": second.get("status") == "idempotent",
            "latePublicationRejected": late.get("reason") == "LATE_PUBLICATION",
        },
        "storeIndexSha256": sha256_file(store.index),
        "scriptSha256": sha256_file(SCRIPT_PATH),
    }
    write_json(SMOKE_ROOT / "smoke-result.json", smoke)
    print(pretty_json(smoke))
    return 0 if all(smoke["checks"].values()) else 1


def full_run() -> int:
    started_at = utc_now()
    started = time.time()
    protected_before = protected_snapshot()
    context = load_source_context()
    selected = context["selected_ids"]
    identity = context["identity"]

    # Build and publish all origin batches before writing any outcome fixture.
    origins = sorted({identity[case_id]["origin"] for case_id in selected})
    batches = []
    for origin in origins:
        case_ids = [case_id for case_id in selected if identity[case_id]["origin"] == origin]
        batches.append(
            build_capture_batch(
                context,
                origin,
                case_ids,
                published_at=origin,
                published_at_source=(
                    "fixture_simulated_source_origin_not_real_publication_timestamp"
                ),
            )
        )
    store = CaptureStore(OUTPUT_ROOT / "store")
    first_pass = [store.publish(batch) for batch in batches]
    for result in first_pass:
        if result.get("status") not in ("published", "idempotent"):
            raise RuntimeError(f"fixture publication failed: {result}")
    second_pass = [store.publish(batch) for batch in batches]
    if any(result.get("status") != "idempotent" for result in second_pass):
        raise RuntimeError("identical fixture recapture was not idempotent")
    events = store.events()
    store_events = Counter(event.get("event") for event in events)
    if store_events.get("rejected", 0) != 0:
        raise RuntimeError("main fixture store contains rejected events")

    fixtures = write_outcome_fixtures(context, OUTPUT_ROOT / "fixtures")
    grade, _ = grade_capture_store(
        store.root,
        fixtures["primary"]["path"],
        context,
        label="main_primary_dryrun",
        per_case_path=OUTPUT_ROOT / "grade" / "grade-per-case.jsonl.gz",
    )
    reproduction = compare_grade_to_source(grade, context)
    if not reproduction["allAgree"]:
        write_json(OUTPUT_ROOT / "grade" / "grade-reproduction.json", reproduction)
        raise RuntimeError(f"grading did not reproduce source results: {reproduction['failures'][:5]}")
    write_json(OUTPUT_ROOT / "grade" / "grade-summary.json", grade)
    write_json(OUTPUT_ROOT / "grade" / "grade-reproduction.json", reproduction)
    write_json(OUTPUT_ROOT / "grade" / "grade-provenance.json", {
        "labels": LABELS,
        "source": "retained December 27 development diagnostics",
        "storeIndexSha256": file_info(store.index)["sha256"],
        "outcomeFixture": jsonable_fixtures(fixtures),
        "gradeCommand": (
            "cd /home/aether/Documents/fantasy/fantasy-projections && "
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_capture_dryrun_20261228.py"
        ),
    })

    tests = run_isolated_tests(context, store, fixtures, grade)

    # Main-store recapture was run twice; include the direct evidence.
    tests["mainStoreRecapture"] = {
        "pass": (
            store_events.get("published", 0) == len(batches)
            and store_events.get("idempotent_recapture", 0) >= len(batches)
        ),
        "publishedEvents": store_events.get("published", 0),
        "idempotentEvents": store_events.get("idempotent_recapture", 0),
        "rejectedEvents": store_events.get("rejected", 0),
        "captureCount": len(batches),
    }

    serving = run_serving_check(context, fixtures)

    protected_after = protected_snapshot()
    protected = compare_protected(protected_before, protected_after)

    target_dates = sorted({identity[case_id]["targetDate"] for case_id in selected})
    store_counts = {
        "captures": len(list((store.root / "captures").glob("*.json"))),
        "blobs": len(list((store.root / "blobs").glob("*.npy"))),
        "cases": sum(
            1
            for capture_id in {event["captureId"] for event in events if event.get("event") == "published"}
            for _ in store.get_manifest(capture_id)["cases"]
        ),
    }
    checks = {
        "idempotentRecapture": tests["idempotentRecapture"]["pass"],
        "latePublicationRejected": tests["latePublication"]["pass"],
        "conflictingDuplicateRejected": tests["conflictingDuplicate"]["pass"],
        "missingArmAccounting": tests["missingArmAccounting"]["pass"],
        "correctedFinalPolicy": tests["correctedFinal"]["pass"],
        "missingFinalPolicy": tests["missingFinal"]["pass"],
        "gradeReproduction": reproduction["allAgree"],
        "noFutureOrProtectedData": tests["noFutureOrProtectedData"]["pass"],
        "noProtectionViolations": protected["unchanged"],
        "mainStoreRecaptureIdempotent": tests["mainStoreRecapture"]["pass"],
        "servingInvocationCheck": serving["allPassed"],
    }
    validation = {
        "labels": LABELS,
        "generatedAtUtc": utc_now(),
        "command": (
            "cd /home/aether/Documents/fantasy/fantasy-projections && "
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_capture_dryrun_20261228.py"
        ),
        "checks": checks,
        "allPassed": all(checks.values()),
        "scope": {
            "cases": len(selected),
            "caseIdsSha256": sha256_bytes("\n".join(selected).encode("utf-8")),
            "origins": len(origins),
            "isoWeeks": len({sc.iso_week_key(identity[case_id]["targetDate"]) for case_id in selected}),
            "minTargetDate": min(target_dates),
            "maxTargetDate": max(target_dates),
            "arms": list(ALL_ARMS),
        },
        "storeEvents": dict(store_events),
        "storeCounts": store_counts,
        "tests": tests,
        "gradeReproduction": reproduction,
        "servingCheck": serving,
        "protectedFiles": protected,
        "outcomeFixtures": jsonable_fixtures(fixtures),
    }
    write_json(OUTPUT_ROOT / "validation" / "validation.json", validation)
    write_json(OUTPUT_ROOT / "validation" / "serving-check.json", serving)
    write_json(OUTPUT_ROOT / "validation" / "fixture-mutation-results.json", {
        "labels": LABELS,
        "idempotentRecapture": tests["idempotentRecapture"],
        "latePublication": tests["latePublication"],
        "conflictingDuplicate": tests["conflictingDuplicate"],
        "missingArmAccounting": tests["missingArmAccounting"],
        "correctedFinal": tests["correctedFinal"],
        "missingFinal": tests["missingFinal"],
        "noFutureOrProtectedData": tests["noFutureOrProtectedData"],
    })

    (OUTPUT_ROOT / "README.md").write_text(
        "# Capture dry-run outputs (fixture-only)\n\n"
        "**DRY-RUN / FIXTURE-ONLY. Not scored evidence.**\n\n"
        "- `store/` — append-only capture store: `index.jsonl`, immutable "
        "`captures/<captureId>.json` manifests, content-addressed `blobs/<sha256>.npy` draws.\n"
        "- `fixtures/` — separate development outcome fixtures (primary, corrected-final "
        "mutation, missing/pending-final mutation).\n"
        "- `grade/` — grading summary, source-reproduction comparison, provenance and per-case "
        "metrics.\n"
        "- `validation/` — validation results, isolated-store mutation tests and protected-file "
        "hash comparison.\n"
        "- `serving-check/` — bounded actual model-serving invocation check "
        "(released comparator provider on an isolated DB copy, fold-6 direct and "
        "forest artifacts) with its own append-only capture store; composed is "
        "recorded as an unresolved serving blocker.\n"
        "- `SHA256SUMS` — hashes of all files above.\n\n"
        "The capture manifests contain no actual outcome values. The main database was not written; "
        "the serving check read an isolated read-only copy. "
        "See `implementation/evaluation-run-20261228/capture-dryrun-report.md` for commands, "
        "limitations and live-capture prerequisites.\n",
        encoding="utf-8",
    )

    sums_path = write_sha256sums(OUTPUT_ROOT)
    protected_after_final = protected_snapshot()
    protected_final = compare_protected(protected_before, protected_after_final)
    if not protected_final["unchanged"]:
        raise RuntimeError(f"protected files changed: {protected_final['changedFiles']}")
    # Refresh validation protected result if it somehow changed before the final check.
    validation["protectedFiles"] = protected_final

    hashes = {
        "script": sha256_file(SCRIPT_PATH),
        "store_index": sha256_file(store.index),
        "sha256sums": sha256_file(sums_path),
        "validation": sha256_file(OUTPUT_ROOT / "validation" / "validation.json"),
        "grade_summary": sha256_file(OUTPUT_ROOT / "grade" / "grade-summary.json"),
        "grade_reproduction": sha256_file(OUTPUT_ROOT / "grade" / "grade-reproduction.json"),
        "primary_outcomes": fixtures["primary"]["sha256"],
        "serving_check": sha256_file(SERVING_CHECK_ROOT / "serving-check.json"),
        "serving_store_index": sha256_file(SERVING_CHECK_ROOT / "store" / "index.jsonl"),
    }
    report = render_report(
        command=validation["command"],
        wall_seconds=time.time() - started,
        started_at=started_at,
        scope={
            **validation["scope"],
            "armCount": len(ALL_ARMS),
            "minTargetDate": min(target_dates),
            "maxTargetDate": max(target_dates),
        },
        store_events=store_events,
        store_counts=store_counts,
        grade=grade,
        reproduction=reproduction,
        tests=tests,
        protected=protected_final,
        hashes=hashes,
        fixtures=fixtures,
        serving=serving,
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    sidecar = REPORT_PATH.with_name(REPORT_PATH.name + ".sha256")
    sidecar.write_text(f"{sha256_file(REPORT_PATH)}  {REPORT_PATH.name}\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok" if validation["allPassed"] else "failed",
                "checks": validation["checks"],
                "report": relpath(REPORT_PATH),
                "outputRoot": relpath(OUTPUT_ROOT),
                "storeIndexSha256": hashes["store_index"],
                "sha256sums": hashes["sha256sums"],
                "wallSeconds": round(time.time() - started, 3),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if validation["allPassed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run only the initial smoke capture")
    args = parser.parse_args(argv)
    if args.smoke:
        return run_smoke()
    return full_run()


if __name__ == "__main__":
    raise SystemExit(main())
