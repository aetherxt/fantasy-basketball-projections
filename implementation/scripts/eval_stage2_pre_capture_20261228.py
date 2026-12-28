#!/usr/bin/env python3
"""Stage 2 pre-capture fixture-only fresh-origin dry run.

This prepares the Stage 2 pre-capture package for explicit live-capture
approval.  It does NOT collect live cases, open protected outcomes, schedule
live capture, change production defaults or write to the main database.

Fresh development origin: 2026-12-01T12:00:00+00:00 / target 2026-12-02
(already-inspected v2 development diagnostic block).  A small bounded set of
six authoritative cases is served through the three-arm Stage 2 lineup:
released comparator, direct fold-6 + calibration, and forest fold-6.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))
if str(ROOT / "implementation/scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "implementation/scripts"))

import eval_capture_dryrun_20261228 as capture_dryrun  # noqa: E402
import eval_common_scorecard_v2 as sc  # noqa: E402
import stage2_serving_adapters_20261228 as adapters  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402

STAGE2_ORIGIN = "2026-12-01T12:00:00+00:00"
STAGE2_TARGET_DATE = "2026-12-02"
STAGE2_CASE_COUNT = 6
STAGE2_OUTPUT_ROOT = ROOT / "data/eval/20261228/stage2-pre-capture"
STAGE2_PACKAGE_DIR = ROOT / "implementation/stage2-pre-capture-20261228"
STAGE2_FIXTURE_TIPOFF = "2026-12-02T12:00:00+00:00"
PRIOR_DRYRUN_ROOT = ROOT / "data/eval/20261228/capture-dryrun"
PRIOR_DRYRUN_REPORT = ROOT / "implementation/evaluation-run-20261228/capture-dryrun-report.md"
PRIOR_DRYRUN_VALIDATION = PRIOR_DRYRUN_ROOT / "validation/validation.json"
PRIOR_DRYRUN_SCRIPT = ROOT / "implementation/scripts/eval_capture_dryrun_20261228.py"

LABELS = {
    "artifactKind": "stage2_pre_capture_fresh_origin_dryrun_fixture_only",
    "dryRun": True,
    "fixtureOnly": True,
    "liveCapture": False,
    "scoredEvidence": False,
    "authoritative": False,
    "releaseGateEvidence": False,
    "activationAllowed": False,
    "stage2PreCapture": True,
    "developmentOnly": True,
    "protectedWindowsTouched": False,
    "label": (
        "Stage 2 pre-capture fixture-only dry run for explicit live-capture "
        "approval. Uses the already-inspected v2 development diagnostic block. "
        "Not live capture, not scored evidence and not activation."
    ),
}
LINEUP = list(adapters.LINEUP)
LEAD = "forest"
EXCLUDED_ARMS = list(adapters.EXCLUDED_LIVE_ARMS)
MISSING_REASONS = {
    "composed": (
        "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_NO_COMPATIBLE_FROZEN_SERVING_BUNDLE"
    ),
    "recent": "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_DIAGNOSTIC_REFERENCE",
    "base_3arm_score_mixture": (
        "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_SCORE_MIXTURE_RETROSPECTIVE_ONLY"
    ),
    "extended_4arm_score_mixture": (
        "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_SCORE_MIXTURE_RETROSPECTIVE_ONLY"
    ),
    "box_line_mixture_forest_composed": (
        "EXCLUDED_FROM_STAGE2_LIVE_LINEUP_COHERENT_BOX_MIXTURE_RESEARCH_ONLY"
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return adapters.sha256_file(path)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def tree_hash(root: Path) -> str:
    root = Path(root)
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def build_stage2_code_hashes() -> dict:
    paths = [
        SCRIPT_PATH,
        ROOT / "implementation/scripts/stage2_serving_adapters_20261228.py",
        PRIOR_DRYRUN_SCRIPT,
        ROOT / "implementation/scripts/eval_common_scorecard_v2.py",
        ROOT / "fantasy_projections/ml_direct.py",
        ROOT / "fantasy_projections/ml_forest.py",
        ROOT / "fantasy_projections/replay_origin.py",
        ROOT / "fantasy_projections/ml_replay.py",
        ROOT / "fantasy_projections/ml_features.py",
        ROOT / "fantasy_projections/grading_evidence.py",
        ROOT / "fantasy_projections/result_evidence.py",
        ROOT / "fantasy_projections/model.py",
        ROOT / "fantasy_projections/scoring_line.py",
    ]
    files = {adapters._relpath(path): adapters.file_info(path) for path in paths if path.exists()}
    body = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "files": files,
        "stage2PreCapture": True,
    }
    return {**body, "sha256": adapters.canonical_json_sha256(body)}


def build_source_bundle(source_files: dict) -> dict:
    files = {
        rel: {
            "bytes": int(info["bytes"]),
            "sha256": info["sha256"],
            "roles": sorted(info.get("roles") or []),
        }
        for rel, info in sorted(source_files.items())
    }
    body = {"schemaVersion": "stage2-source-bundle-1", "files": files}
    return {**body, "sha256": adapters.canonical_json_sha256(body)}


def _source_note(registry: dict, path: Path, role: str) -> None:
    rel = adapters._relpath(path)
    if rel not in registry:
        registry[rel] = {**adapters.file_info(path), "roles": []}
    if role not in registry[rel]["roles"]:
        registry[rel]["roles"].append(role)


def build_stage2_capture_batch(
    identity: dict,
    case_ids: list[str],
    invoked: dict,
    *,
    published_at: str,
    published_at_source: str,
    scheduled_tipoff: str,
    scheduled_tipoff_source: str,
    invocation_metadata: dict,
    missing_reasons: dict[str, str],
    source_bundle: dict,
    code: dict,
) -> tuple[dict, dict[str, bytes]]:
    case_ids = sorted(str(case_id) for case_id in case_ids)
    blobs: dict[str, bytes] = {}
    blob_meta: dict[str, dict] = {}
    row_by_arm: dict[str, dict[str, int]] = {}
    row_hashes: dict[str, dict[str, str]] = {}
    for arm, data in invoked.items():
        draws = np.asarray(data["draws"], dtype=np.float64)
        if draws.shape != (len(case_ids), adapters.DRAW_COUNT) or not np.isfinite(draws).all():
            raise ValueError(f"invalid invoked draws for {arm}: {draws.shape}")
        blob = capture_dryrun.npy_bytes(draws)
        digest = capture_dryrun.sha256_bytes(blob)
        blobs[digest] = blob
        blob_meta[arm] = {
            "sha256": digest,
            "shape": list(draws.shape),
            "dtype": "float64",
            "presentCases": len(case_ids),
            "caseIdsSha256": capture_dryrun.sha256_bytes("\n".join(case_ids).encode("utf-8")),
        }
        row_by_arm[arm] = {case_id: index for index, case_id in enumerate(case_ids)}
        row_hashes[arm] = {
            case_id: capture_dryrun.sha256_bytes(
                np.asarray(draws[index], dtype="<f8").tobytes()
            )
            for case_id, index in row_by_arm[arm].items()
        }

    records = []
    for case_id in case_ids:
        ident = identity[case_id]
        arms_record = {}
        for arm in capture_dryrun.ALL_ARMS:
            if arm not in invoked:
                arms_record[arm] = {
                    "status": "missing",
                    "reason": missing_reasons.get(arm, "NOT_IN_STAGE2_LIVE_LINEUP"),
                    "expectedRepresentation": "score_draws",
                }
                continue
            data = invoked[arm]
            index = row_by_arm[arm][case_id]
            coverage = data["coverage"][index]
            arms_record[arm] = {
                "status": "present",
                "representation": "score_draws",
                "armRole": data["armRole"],
                "modelVersion": data["modelVersion"],
                "modelHash": data["modelHash"],
                "sourceArtifact": data["sourceArtifact"],
                "sourceManifest": data.get("sourceManifest"),
                "seed": str(data["seeds"][index]),
                "drawCount": adapters.DRAW_COUNT,
                "scoringVersion": adapters.SCORING_VERSION,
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
            "scheduledTipoff": scheduled_tipoff,
            "scheduledTipoffSource": scheduled_tipoff_source,
            "arms": arms_record,
        })

    arm_counts = {}
    missing_reason_counts: Counter = Counter()
    for arm in capture_dryrun.ALL_ARMS:
        present = sum(1 for record in records if record["arms"][arm]["status"] == "present")
        arm_counts[arm] = {
            "requested": len(records),
            "present": present,
            "missing": len(records) - present,
        }
        for record in records:
            if record["arms"][arm]["status"] == "missing":
                missing_reason_counts[
                    f"{arm}:{record['arms'][arm].get('reason', 'UNKNOWN')}"
                ] += 1
    arms_meta = {}
    for arm in capture_dryrun.ALL_ARMS:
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
                "drawCount": adapters.DRAW_COUNT,
                "scoringVersion": adapters.SCORING_VERSION,
                "invocationMetadata": data.get("extra") or {},
            }
        else:
            arms_meta[arm] = {
                "status": "missing",
                "reason": missing_reasons.get(arm, "NOT_IN_STAGE2_LIVE_LINEUP"),
                "representation": "not_invoked",
            }

    labels = {
        **LABELS,
        "stage2Lineup": LINEUP,
        "stage2Lead": LEAD,
        "excludedLiveArms": EXCLUDED_ARMS,
        "invokedArms": sorted(invoked),
        "notInvokedArms": sorted(set(capture_dryrun.ALL_ARMS) - set(invoked)),
    }
    publication_metadata = {
        "publishedAt": published_at,
        "publishedAtSource": published_at_source,
        "scheduledTipoff": scheduled_tipoff,
        "scheduledTipoffSource": scheduled_tipoff_source,
        "h24Target": STAGE2_ORIGIN,
        "publicationWindowMinutes": 30,
        "preTipRule": "publishedAt < scheduledTipoff",
        "actualInvocation": invocation_metadata,
    }
    payload = {
        "schemaVersion": "stage2-prospective-capture-dryrun-1",
        "labels": labels,
        "origin": STAGE2_ORIGIN,
        "publishedAt": published_at,
        "publishedAtSource": published_at_source,
        "scheduledTipoff": scheduled_tipoff,
        "scheduledTipoffSource": scheduled_tipoff_source,
        "h24Target": STAGE2_ORIGIN,
        "publicationWindowMinutes": 30,
        "invocationMetadata": invocation_metadata,
        "publicationMetadata": publication_metadata,
        "scoringVersion": adapters.SCORING_VERSION,
        "drawCount": adapters.DRAW_COUNT,
        "caseSetSha256": capture_dryrun.sha256_bytes("\n".join(case_ids).encode("utf-8")),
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
    content_id = adapters.canonical_json_sha256(payload)
    manifest = {**payload, "captureId": content_id, "contentSha256": content_id}
    capture_dryrun.assert_no_outcome_values(manifest)
    return manifest, blobs


def _provider_path_verification(outputs: list[dict]) -> dict:
    records = []
    for output in outputs:
        verification = (output.get("metadata") or {}).get(
            "directProductionPathVerification"
        ) or {}
        records.append({
            "caseId": output["caseId"],
            "verified": bool(verification.get("verified")),
            "scoreDrawsMaxAbsDiff": verification.get("scoreDrawsMaxAbsDiff"),
            "boxLinesMaxAbsDiff": verification.get("boxLinesMaxAbsDiff"),
            "checks": verification.get("checks"),
            "providerModelVersion": verification.get("providerModelVersion"),
            "directModelVersion": verification.get("directModelVersion"),
            "providerClassification": verification.get("providerClassification"),
            "directClassification": verification.get("directClassification"),
            "providerScoringVersion": verification.get("providerScoringVersion"),
            "directScoringVersion": verification.get("directScoringVersion"),
            "providerForecastBasis": verification.get("providerForecastBasis"),
            "directForecastBasis": verification.get("directForecastBasis"),
        })
    score_diffs = [
        item["scoreDrawsMaxAbsDiff"]
        for item in records
        if item["scoreDrawsMaxAbsDiff"] is not None
    ]
    box_diffs = [
        item["boxLinesMaxAbsDiff"]
        for item in records
        if item["boxLinesMaxAbsDiff"] is not None
    ]
    return {
        "allVerified": bool(records) and all(item["verified"] for item in records),
        "caseCount": len(records),
        "verifiedCount": sum(1 for item in records if item["verified"]),
        "maxScoreDrawsAbsDiff": max(score_diffs) if score_diffs else None,
        "maxBoxLinesAbsDiff": max(box_diffs) if box_diffs else None,
        "cases": records,
        "note": (
            "Every provider invocation was compared with an independent direct "
            "production_forecast invocation using the same evidence/case and "
            "research export."
        ),
    }


def _candidate_ledger() -> dict:
    direct_manifest = adapters._load_json(
        adapters.DIRECT_FOLD6_DIR / "artifact_manifest.json"
    )
    forest_manifest = adapters._load_json(
        adapters.FOREST_FOLD6_DIR / "artifact_manifest.json"
    )
    direct_payload = adapters._load_json(
        adapters.DIRECT_FOLD6_DIR / "payload.json"
    )
    forest_payload = adapters._load_json(
        adapters.FOREST_FOLD6_DIR / "payload.json"
    )
    calibration = adapters._load_json(adapters.DIRECT_CALIBRATION_FOLD6)
    direct_fit = direct_manifest.get("fitManifest") or {}
    forest_fit = forest_manifest.get("fitManifest") or {}
    direct_train_ids = [str(x) for x in (direct_fit.get("trainingOutcomeIds") or [])]
    forest_train_ids = [str(x) for x in (forest_fit.get("trainingOutcomeIds") or [])]
    calibration_ids = [str(x) for x in (calibration.get("calibrationOutcomeIds") or [])]
    ledger_dir = STAGE2_PACKAGE_DIR / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger_files = {}

    def write_ids(name: str, ids: list[str]) -> None:
        path = ledger_dir / name
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for outcome_id in ids:
                handle.write(outcome_id + "\n")
        ledger_files[name] = adapters.file_info(path)

    write_ids("direct_fold6_training_outcomes.txt.gz", direct_train_ids)
    write_ids("direct_fold6_calibration_outcomes.txt.gz", calibration_ids)
    write_ids("forest_fold6_training_outcomes.txt.gz", forest_train_ids)
    return {
        "direct": {
            "candidateId": direct_manifest.get("candidateId"),
            "candidateVersion": direct_manifest.get("candidateVersion"),
            "artifactPath": adapters._relpath(adapters.DIRECT_FOLD6_DIR),
            "artifactFiles": {
                name: adapters.file_info(adapters.DIRECT_FOLD6_DIR / name)
                for name in ("artifact_manifest.json", "payload.json", "arrays.npz")
            },
            "trainingCutoff": direct_manifest.get("trainingCutoff"),
            "fitInformationCutoff": direct_fit.get("fitInformationCutoff"),
            "featureVersion": direct_manifest.get("featureVersion"),
            "scoringVersion": direct_manifest.get("scoringVersion"),
            "trainingOutcomes": {
                "count": len(direct_train_ids),
                "sha256": adapters.canonical_json_sha256(sorted(direct_train_ids)),
                "dateRange": direct_fit.get("trainingOutcomeDateRange"),
                "file": "ledgers/direct_fold6_training_outcomes.txt.gz",
            },
            "modelConfig": direct_payload.get("modelConfig"),
            "calibration": {
                "mode": calibration.get("mode"),
                "calibrationVersion": calibration.get("calibrationVersion"),
                "informationCutoff": calibration.get("calibrationInformationCutoff"),
                "throughDate": calibration.get("throughDate"),
                "artifactPath": adapters._relpath(adapters.DIRECT_CALIBRATION_FOLD6),
                "artifactSha256": sha256_file(adapters.DIRECT_CALIBRATION_FOLD6),
                "outcomeCount": len(calibration_ids),
                "outcomeIdsSha256": calibration.get("calibrationOutcomeIdsSha256")
                or adapters.canonical_json_sha256(sorted(calibration_ids)),
                "outcomeIdsFile": "ledgers/direct_fold6_calibration_outcomes.txt.gz",
            },
        },
        "forest": {
            "candidateId": forest_manifest.get("candidateId"),
            "candidateVersion": forest_manifest.get("candidateVersion"),
            "artifactPath": adapters._relpath(adapters.FOREST_FOLD6_DIR),
            "artifactFiles": {
                name: adapters.file_info(adapters.FOREST_FOLD6_DIR / name)
                for name in ("artifact_manifest.json", "payload.json", "arrays.npz")
            },
            "trainingCutoff": forest_manifest.get("trainingCutoff"),
            "fitInformationCutoff": forest_fit.get("fitInformationCutoff"),
            "featureVersion": forest_manifest.get("featureVersion"),
            "scoringVersion": forest_manifest.get("scoringVersion"),
            "trainingOutcomes": {
                "count": len(forest_train_ids),
                "sha256": adapters.canonical_json_sha256(sorted(forest_train_ids)),
                "dateRange": forest_fit.get("trainingOutcomeDateRange"),
                "file": "ledgers/forest_fold6_training_outcomes.txt.gz",
            },
            "modelConfig": forest_payload.get("config"),
        },
        "ledgerFiles": ledger_files,
    }


def _report_text(
    *,
    command: str,
    adapter_cli_command: str,
    started_at: str,
    wall_seconds: float,
    validation: dict,
    freeze_manifest: dict,
    grade_summary: dict,
    hashes: dict,
) -> str:
    lines = []
    lines.append("# Stage 2 pre-capture package — fixture-only fresh-origin dry run")
    lines.append("")
    lines.append(
        "**Status: STAGE 2 PRE-CAPTURE / FIXTURE-ONLY. Not live capture, not "
        "scored evidence, not activation, and not authorization to collect.**"
    )
    lines.append("")
    lines.append(
        "This package is submitted for explicit live-capture approval. It uses "
        "the already-inspected v2 development diagnostic block and synthetic "
        "fixture-only publication/tipoff metadata. No protected confirmation "
        "or holdout outcome was opened; no live capture was scheduled or started; "
        "the main database was read only through an isolated temporary copy."
    )
    lines.append("")
    lines.append(f"Run started `{started_at}`; wall time **{wall_seconds:.2f}s**.")
    lines.append("")
    lines.append("## Exact commands")
    lines.append("")
    lines.append("```bash")
    lines.append(command)
    lines.append("```")
    lines.append("")
    lines.append("Operator serving-adapter CLI (tested on a one-case smoke subset):")
    lines.append("")
    lines.append("```bash")
    lines.append(adapter_cli_command)
    lines.append("```")
    lines.append("")
    lines.append("## Frozen Stage 2 lineup")
    lines.append("")
    lines.append(
        "- **Included:** released comparator `quarter-role-closing-6` through the "
        "production-equivalent provider; direct head "
        "`part2-task2-direct-quantile-2` (fold-6 artifact plus fold-6 earlier-block "
        "PIT calibration); forest head `part2-task3-forest-weighted-box-lines-2` "
        "(fold-6 artifact)."
    )
    lines.append(f"- **Lead:** `{LEAD}`.")
    lines.append(
        "- **Excluded from live capture:** composed, coherent-box mixture, "
        "score-only mixtures and recent reference. They remain retrospective "
        "diagnostic results only and are explicit missing records in the fresh "
        "Stage 2 capture store."
    )
    lines.append(
        "- **Protocol:** provisional blind comparison; H24 only with ±30 minute "
        "publication window; confirmation `2027-01-04..2027-01-31`; holdout "
        "`2027-02-01..2027-03-31`; ISO-week primary counts/bootstrap; strict "
        "Brier grid `[10.6, 16.5, 19.95, 22.35]`; Lock-In gates pending."
    )
    lines.append("")
    lines.append("## Fresh-origin dry run")
    lines.append("")
    lines.append(
        f"- Origin `{STAGE2_ORIGIN}`, target `{STAGE2_TARGET_DATE}` "
        "(already-inspected v2 development diagnostic block), "
        f"{STAGE2_CASE_COUNT} authoritative cases selected from "
        f"{validation['details']['freshOrigin']['availableAuthoritativeCases']} "
        "authoritative cases at that origin/target."
    )
    lines.append(
        "- Released comparator invoked through `ReleasedProductionComparatorProvider` "
        "against an isolated read-only database copy. Each invocation was independently "
        "compared with a direct `production_forecast` call using the same evidence/case: "
        f"**{validation['details']['freshOrigin']['providerPathVerification']['verifiedCount']}/"
        f"{validation['details']['freshOrigin']['providerPathVerification']['caseCount']} verified**, "
        f"score-draw max abs diff "
        f"`{validation['details']['freshOrigin']['providerPathVerification']['maxScoreDrawsAbsDiff']}`, "
        f"box-line max abs diff "
        f"`{validation['details']['freshOrigin']['providerPathVerification']['maxBoxLinesAbsDiff']}`."
    )
    lines.append(
        "- Direct and forest fold-6 artifacts were invoked as frozen models "
        "(fit-cutoff and feature validation) without asserting OOF fold membership; "
        "fresh 2026-12-02 and live 2027 origins lie outside the fold-6 OOF window. "
        "Prepared OOF fold metadata is ignored only by the serving adapter and is "
        "recorded."
    )
    lines.append(
        "- Fresh-origin distributions were written through the existing append-only "
        "`CaptureStore`: published once and idempotently recaptured once; no rejections "
        "in the Stage 2 store. Fixture-simulated publication time is the H24 origin; "
        "fixture tipoff is origin + 24h. Actual invocation wall-clock times are recorded "
        "in the manifest/report."
    )
    lines.append(
        "- Missing records are explicit for composed, the mixtures and recent. "
        "The three joined arms are the only present arms in the Stage 2 store."
    )
    lines.append("")
    lines.append("### Fixture grading")
    lines.append("")
    lines.append(
        f"- Primary grading: {grade_summary['counts']['capturedCases']} captured cases, "
        f"{grade_summary['counts']['eligibleOutcomes']} eligible outcomes; "
        f"arms present: {', '.join(validation['details']['freshOrigin']['invokedArms'])}."
    )
    lines.append(
        f"- Corrected-final policy: passed ({validation['details']['fixturePolicies']['correctedFinal']})."
    )
    lines.append(
        f"- Missing/pending-final policy: passed ({validation['details']['fixturePolicies']['missingFinal']})."
    )
    lines.append(
        "- No retained-array equality claim is made for the fresh origin: retained "
        "direct/forest diagnostic arrays at 2026-12-01/2026-12-02 were produced by "
        "the later diagnostic-fold artifacts, not by the fold-6 artifacts served here."
    )
    lines.append("")
    lines.append("## Validation checks")
    lines.append("")
    lines.append("| Check | Result |")
    lines.append("|---|---|")
    for name, passed in validation["checks"].items():
        if name == "allPassed":
            continue
        lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} |")
    lines.append(f"| **allPassed** | **{'PASS' if validation['allPassed'] else 'FAIL'}** |")
    lines.append("")
    lines.append("## Candidate artifact references and freeze hashes")
    lines.append("")
    lines.append(
        f"- Released comparator: model `{freeze_manifest['candidates']['released_comparator']['modelVersion']}`, "
        f"provider `{freeze_manifest['candidates']['released_comparator']['providerVersion']}`, "
        f"main DB SHA-256 `{freeze_manifest['candidates']['released_comparator']['databaseSha256']}`, "
        f"provider source-fit manifest SHA-256 "
        f"`{freeze_manifest['candidates']['released_comparator']['providerSourceFitManifestSha256']}`."
    )
    lines.append(
        f"- Direct: `{freeze_manifest['candidates']['direct']['candidateVersion']}`, "
        f"artifact manifest SHA-256 "
        f"`{freeze_manifest['candidates']['direct']['artifactFiles']['artifact_manifest.json']['sha256']}`, "
        f"calibration SHA-256 "
        f"`{freeze_manifest['candidates']['direct']['calibration']['artifactSha256']}`, "
        f"training cutoff `{freeze_manifest['candidates']['direct']['trainingCutoff']}`, "
        f"calibration cutoff "
        f"`{freeze_manifest['candidates']['direct']['calibration']['informationCutoff']}`."
    )
    lines.append(
        f"- Forest: `{freeze_manifest['candidates']['forest']['candidateVersion']}`, "
        f"artifact manifest SHA-256 "
        f"`{freeze_manifest['candidates']['forest']['artifactFiles']['artifact_manifest.json']['sha256']}`, "
        f"training cutoff `{freeze_manifest['candidates']['forest']['trainingCutoff']}`."
    )
    lines.append(
        "- Consumed-evidence ledgers are in "
        "`implementation/stage2-pre-capture-20261228/ledgers/` and summarized in "
        "`consumed-evidence-ledger.json`."
    )
    lines.append(
        "- Source-v2 dataset hashes and code hashes are in "
        "`stage2-pre-capture-manifest.json`."
    )
    completed = validation["details"].get("completedCandidateBundles") or {}
    if completed:
        lines.append(
            "- Completed candidate bundles from the ledger agent: "
            f"`{completed.get('bundleDirectory')}` (tree SHA-256 "
            f"`{completed.get('bundleTreeSha256')}`); consumed-evidence ledger "
            f"`{completed.get('consumedEvidenceLedgerPath')}` SHA-256 "
            f"`{completed.get('consumedEvidenceLedgerSha256')}`."
        )
    lines.append("")
    lines.append("## Remaining live-capture prerequisites")
    lines.append("")
    lines.append(
        "1. **Explicit live-capture approval** from the reviewer before the first "
        "H24 capture for the 2027-01-04 00:00 UTC game. This package is preparation "
        "and does not authorize collection."
    )
    lines.append(
        "2. **Origin-known source adapter/scheduler:** enumerate the player/game "
        "universe from origin-known evidence before outcomes, capture source "
        "snapshots/revisions and hashes, complete publication inside ±30 minutes "
        "of H24 and before tipoff, and record actual issuance timestamps. The "
        "fresh-origin dry run uses inspected retrospective schedule data and "
        "fixture-simulated publication/tipoff metadata."
    )
    lines.append(
        "3. **Storage/retention:** capacity check and restore/retention record for "
        "`data/eval/prospective-2027/` confirmation and holdout append-only stores."
    )
    lines.append(
        "4. **Freeze/commit:** the final code version and artifact hashes must be "
        "committed/frozen before live capture. This working tree was left uncommitted "
        "for the lead to commit after review."
    )
    lines.append(
        "5. **Comparator status:** the released production-equivalent provider at the "
        "fresh origin remains classified as non-authoritative/uncalibrated diagnostic "
        "material because historical origin-known inputs are unavailable. No activation "
        "is possible under the provisional path."
    )
    lines.append(
        "6. **Holdout seal/review:** holdout forecasts are to be captured on schedule "
        "under the same freeze with holdout outcomes sealed until the confirmation "
        "review passes."
    )
    lines.append(
        "7. **Lock-In:** gates remain pending; no synthetic/backfilled decisions."
    )
    lines.append("")
    lines.append("## Hashes and files")
    lines.append("")
    lines.append(
        f"- Stage 2 report/package directory: "
        f"`{adapters._relpath(STAGE2_PACKAGE_DIR)}`"
    )
    lines.append(
        f"- Fresh-origin output root: `{adapters._relpath(STAGE2_OUTPUT_ROOT)}`"
    )
    lines.append(
        f"- Output hash manifest: `{adapters._relpath(STAGE2_OUTPUT_ROOT / 'SHA256SUMS')}` "
        f"SHA-256 `{hashes['output_sha256sums']}`"
    )
    lines.append(
        f"- Stage 2 package manifest: "
        f"`{adapters._relpath(STAGE2_PACKAGE_DIR / 'stage2-pre-capture-manifest.json')}` "
        f"SHA-256 `{hashes['package_manifest']}`"
    )
    lines.append(
        f"- Adapter script: `{adapters._relpath(ROOT / 'implementation/scripts/stage2_serving_adapters_20261228.py')}` "
        f"SHA-256 `{hashes['adapter_script']}`"
    )
    lines.append(
        f"- Stage 2 runner script: `{adapters._relpath(SCRIPT_PATH)}` "
        f"SHA-256 `{hashes['runner_script']}`"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def run() -> int:
    started_at = utc_now()
    started = time.time()
    captured_protected_before = capture_dryrun.protected_snapshot()
    prior_tree_before = tree_hash(PRIOR_DRYRUN_ROOT)
    prior_report_before = sha256_file(PRIOR_DRYRUN_REPORT) if PRIOR_DRYRUN_REPORT.exists() else None
    prior_script_before = sha256_file(PRIOR_DRYRUN_SCRIPT) if PRIOR_DRYRUN_SCRIPT.exists() else None
    prior_validation = (
        json.loads(PRIOR_DRYRUN_VALIDATION.read_text(encoding="utf-8"))
        if PRIOR_DRYRUN_VALIDATION.exists()
        else {}
    )

    dataset_dir = adapters.SOURCE_EVAL / "v2-diagnostic-full"
    dataset_manifest, dataset_cases, dataset_outcomes = sc.load_dataset(dataset_dir)
    primary_weights = dict(mr.PRIMARY_WEIGHTS)
    origin_cases = sorted(
        case_id
        for case_id, case in dataset_cases.items()
        if case.get("origin") == STAGE2_ORIGIN
        and str(case.get("targetDate"))[:10] == STAGE2_TARGET_DATE
    )
    needed_outcomes = {
        str(dataset_cases[case_id]["outcomeId"]) for case_id in origin_cases
    }
    outcome_info = sc.build_outcome_info(
        dataset_outcomes, needed_outcomes, primary_weights
    )
    authoritative_ids = sorted(
        case_id
        for case_id in origin_cases
        if outcome_info.get(
            str(dataset_cases[case_id]["outcomeId"]), {}
        ).get("bucket")
        == "authoritative_played"
    )
    selected_ids = authoritative_ids[:STAGE2_CASE_COUNT]
    if len(selected_ids) < STAGE2_CASE_COUNT:
        raise ValueError(
            f"expected {STAGE2_CASE_COUNT} authoritative fresh-origin cases, "
            f"found {len(selected_ids)}"
        )
    case_by_id = {
        str(case["caseId"]): case
        for case in adapters.load_prepared_case_bundle(
            dataset_dir, case_ids=selected_ids, require_features=True
        )
    }
    cases = [case_by_id[case_id] for case_id in selected_ids]

    identity = {}
    case_actuals = {}
    for case_id in selected_ids:
        case = case_by_id[case_id]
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
            raise ValueError(f"caseId disagrees with fields: {case_id}")
        outcome_id = str(case["outcomeId"])
        info = outcome_info[outcome_id]
        if info.get("bucket") != "authoritative_played":
            raise ValueError(f"selected case has non-authoritative outcome: {case_id}")
        identity[case_id] = {
            "caseId": case_id,
            "outcomeId": outcome_id,
            "origin": origin,
            "targetDate": target_date,
            "gameId": game_id,
            "playerId": player_id,
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "scoringVersion": str(case.get("scoringVersion") or adapters.SCORING_VERSION),
            "season": str(case.get("season") or "2026"),
        }
        case_actuals[case_id] = float(info["actual"])
    if len({item["outcomeId"] for item in identity.values()}) != len(identity):
        raise ValueError("fresh-origin fixture is not one case per outcome")

    stage2_code = build_stage2_code_hashes()
    stage2_context = {
        "selected_ids": selected_ids,
        "identity": identity,
        "case_actuals": case_actuals,
        "code": stage2_code,
    }

    # --- Actual serving invocations -------------------------------------
    invocation_started = utc_now()
    arm_timings = {}
    provider_descriptor = {}
    provider_source_fit_manifest = {}
    provider_source_fit_sha = ""
    provider_descriptor_sha = ""
    provider_database_sha = ""

    arm_start = utc_now()
    t0 = time.time()
    with adapters.open_isolated_released_adapter(
        adapters.MAIN_DATABASE, draw_count=adapters.DRAW_COUNT
    ) as provider_adapter:
        provider_descriptor = provider_adapter.descriptor
        provider_source_fit_manifest = provider_adapter.source_fit_manifest
        provider_source_fit_sha = provider_adapter.source_fit_manifest_sha256
        provider_descriptor_sha = provider_adapter.descriptor_sha256
        provider_database_sha = provider_adapter.database_sha256
        provider_outputs = [
            provider_adapter.predict_case(
                case,
                draw_count=adapters.DRAW_COUNT,
                seed=int(case["seed"]),
                scoring_weights=dict(case.get("scoringWeights") or mr.PRIMARY_WEIGHTS),
                verify_direct_production_path=True,
            )
            for case in cases
        ]
    arm_timings["released_comparator"] = {
        "startedAt": arm_start,
        "finishedAt": utc_now(),
        "wallSeconds": round(time.time() - t0, 3),
    }

    arm_start = utc_now()
    t0 = time.time()
    direct_adapter = adapters.DirectFold6Adapter(draw_count=adapters.DRAW_COUNT)
    direct_outputs = [
        direct_adapter.predict_case(
            case,
            draw_count=adapters.DRAW_COUNT,
            seed=int(case["seed"]),
            scoring_weights=dict(case.get("scoringWeights") or mr.PRIMARY_WEIGHTS),
        )
        for case in cases
    ]
    arm_timings["direct"] = {
        "startedAt": arm_start,
        "finishedAt": utc_now(),
        "wallSeconds": round(time.time() - t0, 3),
    }

    arm_start = utc_now()
    t0 = time.time()
    forest_adapter = adapters.ForestFold6Adapter(draw_count=adapters.DRAW_COUNT)
    forest_outputs = [
        forest_adapter.predict_case(
            case,
            draw_count=adapters.DRAW_COUNT,
            seed=int(case["seed"]),
            scoring_weights=dict(case.get("scoringWeights") or mr.PRIMARY_WEIGHTS),
        )
        for case in cases
    ]
    arm_timings["forest"] = {
        "startedAt": arm_start,
        "finishedAt": utc_now(),
        "wallSeconds": round(time.time() - t0, 3),
    }
    invocation_finished = utc_now()
    provider_verification = _provider_path_verification(provider_outputs)

    # Write provider metadata files for capture provenance.
    serving_dir = STAGE2_OUTPUT_ROOT / "serving"
    serving_dir.mkdir(parents=True, exist_ok=True)
    write_json(serving_dir / "provider-describe.json", provider_descriptor)
    write_json(
        serving_dir / "provider-source-fit-manifest.json",
        provider_source_fit_manifest,
    )
    write_json(
        serving_dir / "provider-path-verification.json",
        provider_verification,
    )

    outputs_by_arm = {
        "released_comparator": provider_outputs,
        "direct": direct_outputs,
        "forest": forest_outputs,
    }
    if any(output.get("scoreDraws") is None for outputs in outputs_by_arm.values() for output in outputs):
        raise RuntimeError("one or more Stage 2 serving invocations returned no score draws")

    def arm_invocation_entry(arm: str) -> dict:
        outputs = outputs_by_arm[arm]
        draws = np.stack([np.asarray(output["scoreDraws"], dtype=np.float64) for output in outputs])
        if arm == "released_comparator":
            return {
                "draws": draws,
                "seeds": [int(output["seed"]) for output in outputs],
                "coverage": [output["coverage"] for output in outputs],
                "modelVersion": str(outputs[0]["modelVersion"]),
                "modelHash": provider_source_fit_sha,
                "sourceArtifact": adapters._relpath(adapters.MAIN_DATABASE)
                + " (isolated read-only copy)",
                "sourceManifest": "provider sourceFitManifest canonical sha256 "
                + provider_source_fit_sha,
                "armRole": "released_model_lead_comparator",
                "extra": {
                    "providerId": provider_descriptor.get("providerId"),
                    "providerVersion": provider_descriptor.get("providerVersion"),
                    "providerKind": provider_descriptor.get("providerKind"),
                    "providerDescriptorSha256": provider_descriptor_sha,
                    "providerSourceFitManifestSha256": provider_source_fit_sha,
                    "databaseSha256": provider_database_sha,
                    "databaseIsolation": "isolated temporary read-only copy of main DB",
                    "providerConfig": adapters.SERVING_PROVIDER_CONFIG,
                    "configurationClassifications": [
                        output["metadata"].get("configurationClassification")
                        for output in outputs
                    ],
                    "directProductionPathVerification": provider_verification,
                },
            }
        if arm == "direct":
            return {
                "draws": draws,
                "seeds": [int(output["seed"]) for output in outputs],
                "coverage": [output["coverage"] for output in outputs],
                "modelVersion": str(direct_adapter.artifact_manifest.get("candidateVersion")),
                "modelHash": direct_adapter.model_hash,
                "sourceArtifact": direct_adapter.source_artifact,
                "sourceManifest": direct_adapter.source_manifest,
                "armRole": "challenger_frozen_fold6_artifact_plus_calibration",
                "extra": {
                    "candidateId": direct_adapter.artifact_manifest.get("candidateId"),
                    "candidateVersion": direct_adapter.artifact_manifest.get("candidateVersion"),
                    "trainingCutoff": direct_adapter.artifact_manifest.get("trainingCutoff"),
                    "featureVersion": direct_adapter.artifact_manifest.get("featureVersion"),
                    "calibrationMode": direct_adapter.calibration_block.get("mode"),
                    "calibrationVersion": direct_adapter.calibration_block.get("calibrationVersion"),
                    "calibrationInformationCutoff": direct_adapter.calibration_block.get(
                        "calibrationInformationCutoff"
                    ),
                    "calibrationArtifact": adapters._relpath(adapters.DIRECT_CALIBRATION_FOLD6),
                    "calibrationArtifactSha256": sha256_file(adapters.DIRECT_CALIBRATION_FOLD6),
                    "artifactFiles": {
                        name: adapters.file_info(adapters.DIRECT_FOLD6_DIR / name)
                        for name in ("artifact_manifest.json", "payload.json", "arrays.npz")
                    },
                    "servingMode": "frozen_fold6_artifact_plus_fold6_pit_calibration",
                    "ignoredFoldMembershipMetadata": [
                        output["metadata"].get("ignoredFoldMembershipMetadata")
                        for output in outputs
                    ],
                },
            }
        return {
            "draws": draws,
            "seeds": [int(output["seed"]) for output in outputs],
            "coverage": [output["coverage"] for output in outputs],
            "modelVersion": str(forest_adapter.artifact_manifest.get("candidateVersion")),
            "modelHash": forest_adapter.model_hash,
            "sourceArtifact": forest_adapter.source_artifact,
            "sourceManifest": forest_adapter.source_manifest,
            "armRole": "challenger_frozen_fold6_artifact_lead",
            "extra": {
                "candidateId": forest_adapter.artifact_manifest.get("candidateId"),
                "candidateVersion": forest_adapter.artifact_manifest.get("candidateVersion"),
                "trainingCutoff": forest_adapter.artifact_manifest.get("trainingCutoff"),
                "featureVersion": forest_adapter.artifact_manifest.get("featureVersion"),
                "artifactFiles": {
                    name: adapters.file_info(adapters.FOREST_FOLD6_DIR / name)
                    for name in ("artifact_manifest.json", "payload.json", "arrays.npz")
                },
                "servingMode": "frozen_fold6_artifact",
                "ignoredFoldMembershipMetadata": [
                    output["metadata"].get("ignoredFoldMembershipMetadata")
                    for output in outputs
                ],
            },
        }

    invoked = {arm: arm_invocation_entry(arm) for arm in LINEUP}

    # --- Source bundle and code hashes ----------------------------------
    source_files: dict[str, dict] = {}
    for path, role in (
        (adapters.MAIN_DATABASE, "main_database_source_read_only_isolated_copy"),
        (dataset_dir / "manifest.json", "v2_development_dataset_manifest"),
        (dataset_dir / "cases.jsonl.gz", "v2_development_dataset_cases"),
        (dataset_dir / "outcomes.jsonl.gz", "v2_development_dataset_outcomes"),
        (dataset_dir / "features.npz", "v2_development_dataset_features"),
        (adapters.DIRECT_FOLD6_DIR / "artifact_manifest.json", "direct_fold6_artifact_manifest"),
        (adapters.DIRECT_FOLD6_DIR / "payload.json", "direct_fold6_artifact_payload"),
        (adapters.DIRECT_FOLD6_DIR / "arrays.npz", "direct_fold6_artifact_arrays"),
        (adapters.DIRECT_CALIBRATION_FOLD6, "direct_fold6_calibration"),
        (adapters.FOREST_FOLD6_DIR / "artifact_manifest.json", "forest_fold6_artifact_manifest"),
        (adapters.FOREST_FOLD6_DIR / "payload.json", "forest_fold6_artifact_payload"),
        (adapters.FOREST_FOLD6_DIR / "arrays.npz", "forest_fold6_artifact_arrays"),
        (serving_dir / "provider-describe.json", "fresh_origin_provider_descriptor"),
        (serving_dir / "provider-source-fit-manifest.json", "fresh_origin_provider_source_fit_manifest"),
        (serving_dir / "provider-path-verification.json", "fresh_origin_provider_path_verification"),
    ):
        _source_note(source_files, path, role)
    source_bundle = build_source_bundle(source_files)
    invocation_metadata = {
        "actualInvocationStartedAt": invocation_started,
        "actualInvocationFinishedAt": invocation_finished,
        "armTimings": arm_timings,
        "note": (
            "Retrospective fixture-only serving invocation on the already-inspected "
            "2026-12-01/2026-12-02 development diagnostic origin. The capture-store "
            "publication time is fixture-simulated as the H24 target for dry-run "
            "store validation; actual invocation wall-clock times are recorded here."
        ),
        "h24Target": STAGE2_ORIGIN,
        "fixtureTipoff": STAGE2_FIXTURE_TIPOFF,
        "fixtureTipoffSource": "fixture_simulated_H24_origin_plus_24h_not_official_tipoff",
    }
    batch_manifest, batch_blobs = build_stage2_capture_batch(
        identity,
        selected_ids,
        invoked,
        published_at=STAGE2_ORIGIN,
        published_at_source="fixture_simulated_H24_target_not_actual_issuance_clock",
        scheduled_tipoff=STAGE2_FIXTURE_TIPOFF,
        scheduled_tipoff_source="fixture_simulated_H24_origin_plus_24h_not_official_tipoff",
        invocation_metadata=invocation_metadata,
        missing_reasons=MISSING_REASONS,
        source_bundle=source_bundle,
        code=stage2_code,
    )
    batch = capture_dryrun.CaptureBatch(manifest=batch_manifest, blobs=batch_blobs)

    # --- Publish to append-only store and run policy checks --------------
    store = capture_dryrun.CaptureStore(STAGE2_OUTPUT_ROOT / "store")
    first_publish = store.publish(batch)
    second_publish = store.publish(batch)
    events = store.events()
    event_counts = Counter(event.get("event") for event in events)
    if first_publish.get("status") != "published" or second_publish.get("status") != "idempotent":
        raise RuntimeError(
            f"Stage 2 store publication failed: {first_publish} / {second_publish}"
        )

    # Late and boundary publication rejection in isolated temp stores.
    late_timestamp = (
        datetime.fromisoformat(STAGE2_FIXTURE_TIPOFF.replace("Z", "+00:00"))
        + timedelta(hours=1)
    ).isoformat()
    late_manifest, late_blobs = build_stage2_capture_batch(
        identity,
        selected_ids,
        invoked,
        published_at=late_timestamp,
        published_at_source="fixture_simulated_post_tip_publication",
        scheduled_tipoff=STAGE2_FIXTURE_TIPOFF,
        scheduled_tipoff_source="fixture_simulated_H24_origin_plus_24h_not_official_tipoff",
        invocation_metadata=invocation_metadata,
        missing_reasons=MISSING_REASONS,
        source_bundle=source_bundle,
        code=stage2_code,
    )
    with tempfile.TemporaryDirectory(prefix="stage2-late-") as tmp:
        late_store = capture_dryrun.CaptureStore(Path(tmp) / "store")
        late_result = late_store.publish(
            capture_dryrun.CaptureBatch(late_manifest, late_blobs)
        )
        late_events = late_store.events()
    # Conflict: changed draws for one case after an original publication.
    conflict_invoked = copy.deepcopy(invoked)
    changed = np.asarray(conflict_invoked["forest"]["draws"], dtype=np.float64)
    changed[0] = changed[0] + 0.01
    conflict_invoked["forest"]["draws"] = changed
    conflict_manifest, conflict_blobs = build_stage2_capture_batch(
        identity,
        selected_ids,
        conflict_invoked,
        published_at=STAGE2_ORIGIN,
        published_at_source="fixture_simulated_H24_target_not_actual_issuance_clock",
        scheduled_tipoff=STAGE2_FIXTURE_TIPOFF,
        scheduled_tipoff_source="fixture_simulated_H24_origin_plus_24h_not_official_tipoff",
        invocation_metadata=invocation_metadata,
        missing_reasons=MISSING_REASONS,
        source_bundle=source_bundle,
        code=stage2_code,
    )
    with tempfile.TemporaryDirectory(prefix="stage2-conflict-") as tmp:
        conflict_store = capture_dryrun.CaptureStore(Path(tmp) / "store")
        conflict_first = conflict_store.publish(batch)
        conflict_before = capture_dryrun.immutable_store_hashes(conflict_store)
        conflict_result = conflict_store.publish(
            capture_dryrun.CaptureBatch(conflict_manifest, conflict_blobs)
        )
        conflict_after = capture_dryrun.immutable_store_hashes(conflict_store)
        conflict_events = conflict_store.events()

    # --- Fixtures and grading -------------------------------------------
    fixtures = capture_dryrun.write_outcome_fixtures(
        stage2_context, STAGE2_OUTPUT_ROOT / "fixtures"
    )
    primary_grade, _ = capture_dryrun.grade_capture_store(
        store.root,
        fixtures["primary"]["path"],
        stage2_context,
        label="stage2_fresh_origin_primary_dryrun",
        per_case_path=STAGE2_OUTPUT_ROOT / "grade" / "grade-per-case.jsonl.gz",
    )
    write_json(STAGE2_OUTPUT_ROOT / "grade" / "grade-summary.json", primary_grade)

    corrected_grade = None
    corrected_store_unchanged = False
    with tempfile.TemporaryDirectory(prefix="stage2-corrected-") as tmp:
        store_copy = Path(tmp) / "store"
        shutil.copytree(store.root, store_copy)
        corrected_before = capture_dryrun.immutable_store_hashes(
            capture_dryrun.CaptureStore(store_copy)
        )
        corrected_grade, _ = capture_dryrun.grade_capture_store(
            store_copy,
            fixtures["corrected"]["path"],
            stage2_context,
            label="stage2_corrected_final_fixture",
        )
        corrected_after = capture_dryrun.immutable_store_hashes(
            capture_dryrun.CaptureStore(store_copy)
        )
        corrected_store_unchanged = corrected_before == corrected_after
    missing_grade = None
    with tempfile.TemporaryDirectory(prefix="stage2-missing-") as tmp:
        store_copy = Path(tmp) / "store"
        shutil.copytree(store.root, store_copy)
        missing_grade, _ = capture_dryrun.grade_capture_store(
            store_copy,
            fixtures["missing"]["path"],
            stage2_context,
            label="stage2_missing_final_fixture",
        )

    # --- Validation and preserved previous checks ------------------------
    prior_tree_after = tree_hash(PRIOR_DRYRUN_ROOT)
    prior_report_after = sha256_file(PRIOR_DRYRUN_REPORT) if PRIOR_DRYRUN_REPORT.exists() else None
    prior_script_after = sha256_file(PRIOR_DRYRUN_SCRIPT) if PRIOR_DRYRUN_SCRIPT.exists() else None
    protected_after = capture_dryrun.protected_snapshot()
    protected = capture_dryrun.compare_protected(
        captured_protected_before, protected_after
    )
    prior_checks = prior_validation.get("checks") or {}
    checks = {
        "releasedComparatorInvoked": len(provider_outputs) == len(selected_ids),
        "releasedComparatorDirectProductionPathVerified": provider_verification[
            "allVerified"
        ],
        "directFold6Invoked": len(direct_outputs) == len(selected_ids),
        "forestFold6Invoked": len(forest_outputs) == len(selected_ids),
        "allInvokedHaveScoreDraws": all(
            output.get("scoreDraws") is not None
            for outputs in outputs_by_arm.values()
            for output in outputs
        ),
        "stage2StorePublished": first_publish.get("status") == "published",
        "identicalRecaptureIdempotent": second_publish.get("status") == "idempotent",
        "latePublicationRejected": late_result.get("reason") == "LATE_PUBLICATION",
        "conflictingDuplicateRejected": conflict_result.get("reason")
        == "CONFLICTING_DUPLICATE_PUBLICATION",
        "priorCaptureFilesUnchangedOnConflict": conflict_before == conflict_after,
        "missingArmRecordsExplicit": all(
            batch_manifest["counts"]["arms"][arm]["missing"] == len(selected_ids)
            for arm in EXCLUDED_ARMS
        ),
        "primaryGradeCompleted": primary_grade["counts"]["capturedCases"] == len(selected_ids)
        and primary_grade["counts"]["eligibleOutcomes"] == len(selected_ids),
        "correctedFinalPolicy": corrected_grade is not None
        and corrected_grade["counts"]["eligibleOutcomes"] == len(selected_ids)
        and corrected_grade["counts"]["correctionsApplied"] == 1
        and corrected_store_unchanged,
        "missingFinalPolicy": missing_grade is not None
        and missing_grade["counts"]["eligibleOutcomes"] == len(selected_ids) - 2
        and missing_grade["counts"]["missingFinalOutcomes"] == 1
        and missing_grade["counts"]["pendingFinalOutcomes"] == 1,
        "priorDryRunPreserved": prior_tree_before == prior_tree_after
        and prior_report_before == prior_report_after
        and prior_script_before == prior_script_after
        and bool(prior_checks)
        and all(bool(value) for value in prior_checks.values()),
        "noProtectedOrMainDbChanges": protected["unchanged"],
        "fixtureOnlyLabels": bool(
            batch_manifest.get("labels", {}).get("fixtureOnly")
            and not batch_manifest.get("labels", {}).get("liveCapture")
        ),
        "allPassed": False,
    }
    checks["allPassed"] = all(
        value for key, value in checks.items() if key != "allPassed"
    )

    candidate_ledger = _candidate_ledger()
    agent_bundle_dir = ROOT / "implementation/stage2-candidate-bundles-20261228"
    agent_ledger_path = (
        ROOT / "implementation/stage2-consumed-evidence-ledger-20261228.json"
    )
    completed_candidate_bundles = {
        "bundleDirectory": adapters._relpath(agent_bundle_dir)
        if agent_bundle_dir.exists()
        else None,
        "bundleTreeSha256": tree_hash(agent_bundle_dir)
        if agent_bundle_dir.exists()
        else None,
        "verificationPath": adapters._relpath(
            agent_bundle_dir / "verification-20261228.json"
        )
        if (agent_bundle_dir / "verification-20261228.json").exists()
        else None,
        "verificationSha256": sha256_file(
            agent_bundle_dir / "verification-20261228.json"
        )
        if (agent_bundle_dir / "verification-20261228.json").exists()
        else None,
        "consumedEvidenceLedgerPath": adapters._relpath(agent_ledger_path)
        if agent_ledger_path.exists()
        else None,
        "consumedEvidenceLedgerSha256": sha256_file(agent_ledger_path)
        if agent_ledger_path.exists()
        else None,
        "note": (
            "Completed candidate bundle and consumed-evidence ledger produced by "
            "the ledger workstream; referenced by path/hash, not copied."
        ),
    }
    freeze_manifest = {
        "labels": LABELS,
        "generatedAtUtc": utc_now(),
        "lineup": LINEUP,
        "lead": LEAD,
        "excludedFromLiveCapture": EXCLUDED_ARMS,
        "windows": {
            "confirmation": "2027-01-04T00:00:00Z..2027-01-31T23:59:59Z",
            "holdout": "2027-02-01..2027-03-31",
            "holdoutOutcomesSealedUntilConfirmationReview": True,
        },
        "horizon": {
            "primary": "H24",
            "publicationWindowMinutes": 30,
            "preTipRequired": True,
            "H2Excluded": True,
        },
        "scoringVersion": adapters.SCORING_VERSION,
        "thresholds": list(sc.THRESHOLDS),
        "bootstrap": {
            "seed": sc.BOOTSTRAP_SEED,
            "replicates": sc.BOOTSTRAP_REPLICATES,
            "unit": "ISO week",
        },
        "candidates": {
            "released_comparator": {
                "modelVersion": provider_outputs[0]["modelVersion"],
                "providerVersion": provider_descriptor.get("providerVersion"),
                "providerId": provider_descriptor.get("providerId"),
                "providerKind": provider_descriptor.get("providerKind"),
                "providerConfig": adapters.SERVING_PROVIDER_CONFIG,
                "databasePath": adapters._relpath(adapters.MAIN_DATABASE),
                "databaseSha256": provider_database_sha,
                "providerDescriptorSha256": provider_descriptor_sha,
                "providerSourceFitManifestSha256": provider_source_fit_sha,
                "freshOriginConfigurationClassifications": [
                    output["metadata"].get("configurationClassification")
                    for output in provider_outputs
                ],
                "freshOriginDirectProductionPathVerified": provider_verification[
                    "allVerified"
                ],
            },
            "direct": candidate_ledger["direct"],
            "forest": candidate_ledger["forest"],
        },
        "consumedEvidenceLedger": candidate_ledger,
        "completedCandidateBundles": completed_candidate_bundles,
        "sourceHashes": source_bundle,
        "codeHashes": stage2_code,
        "remainingLivePrerequisites": [
            "explicit reviewer live-capture approval before first H24 capture",
            "origin-known source adapter/scheduler and real publication clock",
            "storage/retention capacity and restore record for data/eval/prospective-2027",
            "commit/freeze final code and artifacts",
            "comparator remains non-authoritative under provisional path",
            "holdout outcomes remain sealed until confirmation review",
            "Lock-In gates remain pending",
        ],
    }
    write_json(STAGE2_PACKAGE_DIR / "candidate-freeze-manifest.json", freeze_manifest)
    write_json(STAGE2_PACKAGE_DIR / "consumed-evidence-ledger.json", candidate_ledger)

    validation = {
        "labels": LABELS,
        "generatedAtUtc": utc_now(),
        "command": (
            "cd /home/aether/Documents/fantasy/fantasy-projections && "
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/eval_stage2_pre_capture_20261228.py"
        ),
        "checks": checks,
        "allPassed": checks["allPassed"],
        "details": {
            "freshOrigin": {
                "origin": STAGE2_ORIGIN,
                "targetDate": STAGE2_TARGET_DATE,
                "availableAuthoritativeCases": len(authoritative_ids),
                "selectedCases": len(selected_ids),
                "caseIds": selected_ids,
                "invokedArms": LINEUP,
                "missingArms": EXCLUDED_ARMS,
                "perArmStatus": {
                    arm: {
                        "present": batch_manifest["counts"]["arms"][arm]["present"],
                        "missing": batch_manifest["counts"]["arms"][arm]["missing"],
                    }
                    for arm in capture_dryrun.ALL_ARMS
                },
                "providerPathVerification": provider_verification,
                "armTimings": arm_timings,
                "actualInvocationStartedAt": invocation_started,
                "actualInvocationFinishedAt": invocation_finished,
                "fixturePublication": {
                    "publishedAt": batch_manifest["publishedAt"],
                    "publishedAtSource": batch_manifest["publishedAtSource"],
                    "scheduledTipoff": batch_manifest["scheduledTipoff"],
                    "scheduledTipoffSource": batch_manifest["scheduledTipoffSource"],
                    "h24Target": batch_manifest["h24Target"],
                },
                "stage2Store": {
                    "captureId": batch_manifest["captureId"],
                    "manifestHash": sha256_file(
                        store.manifest_path(batch_manifest["captureId"])
                    ),
                    "indexSha256": sha256_file(store.index),
                    "events": dict(event_counts),
                    "integrity": primary_grade["store"]["integrity"],
                },
                "fixtureGrading": {
                    "primaryEligibleOutcomes": primary_grade["counts"][
                        "eligibleOutcomes"
                    ],
                    "correctedEligibleOutcomes": corrected_grade["counts"][
                        "eligibleOutcomes"
                    ],
                    "correctedCorrectionsApplied": corrected_grade["counts"][
                        "correctionsApplied"
                    ],
                    "missingEligibleOutcomes": missing_grade["counts"][
                        "eligibleOutcomes"
                    ],
                    "missingFinalOutcomes": missing_grade["counts"][
                        "missingFinalOutcomes"
                    ],
                    "pendingFinalOutcomes": missing_grade["counts"][
                        "pendingFinalOutcomes"
                    ],
                    "gradeSummaryPath": "grade/grade-summary.json",
                },
            },
            "fixturePolicies": {
                "correctedFinal": checks["correctedFinalPolicy"],
                "missingFinal": checks["missingFinalPolicy"],
            },
            "latePublication": {
                "timestamp": late_timestamp,
                "result": late_result,
                "events": [event.get("reason") for event in late_events],
            },
            "conflict": {
                "result": conflict_result,
                "priorCaptureFilesUnchanged": conflict_before == conflict_after,
                "events": [event.get("reason") for event in conflict_events],
            },
            "priorDryRun": {
                "treeHashBefore": prior_tree_before,
                "treeHashAfter": prior_tree_after,
                "reportSha256Before": prior_report_before,
                "reportSha256After": prior_report_after,
                "scriptSha256Before": prior_script_before,
                "scriptSha256After": prior_script_after,
                "priorValidationAllPassed": prior_validation.get("allPassed"),
                "priorChecks": prior_checks,
            },
            "protectedFiles": protected,
            "candidateLedger": candidate_ledger,
            "completedCandidateBundles": completed_candidate_bundles,
            "sourceBundle": source_bundle,
            "codeHashes": stage2_code,
        },
    }
    write_json(STAGE2_OUTPUT_ROOT / "validation" / "validation.json", validation)
    write_json(
        STAGE2_OUTPUT_ROOT / "validation" / "provider-path-verification.json",
        provider_verification,
    )
    write_json(
        STAGE2_PACKAGE_DIR / "stage2-pre-capture-manifest.json",
        {
            "labels": LABELS,
            "generatedAtUtc": utc_now(),
            "lineup": LINEUP,
            "lead": LEAD,
            "excludedFromLiveCapture": EXCLUDED_ARMS,
            "freshOriginDryRun": {
                "origin": STAGE2_ORIGIN,
                "targetDate": STAGE2_TARGET_DATE,
                "caseCount": len(selected_ids),
                "providerDirectProductionPathVerified": provider_verification[
                    "allVerified"
                ],
                "validationAllPassed": checks["allPassed"],
            },
            "candidateFreezeManifest": {
                "path": adapters._relpath(
                    STAGE2_PACKAGE_DIR / "candidate-freeze-manifest.json"
                ),
                "sha256": sha256_file(
                    STAGE2_PACKAGE_DIR / "candidate-freeze-manifest.json"
                ),
            },
            "consumedEvidenceLedger": {
                "path": adapters._relpath(
                    STAGE2_PACKAGE_DIR / "consumed-evidence-ledger.json"
                ),
                "sha256": sha256_file(
                    STAGE2_PACKAGE_DIR / "consumed-evidence-ledger.json"
                ),
            },
            "outputs": {
                "root": adapters._relpath(STAGE2_OUTPUT_ROOT),
                "validation": adapters._relpath(
                    STAGE2_OUTPUT_ROOT / "validation/validation.json"
                ),
                "gradeSummary": adapters._relpath(
                    STAGE2_OUTPUT_ROOT / "grade/grade-summary.json"
                ),
                "captureStore": adapters._relpath(STAGE2_OUTPUT_ROOT / "store"),
            },
            "adapterScript": adapters.file_info(
                ROOT / "implementation/scripts/stage2_serving_adapters_20261228.py"
            ),
            "runnerScript": adapters.file_info(SCRIPT_PATH),
            "remainingLivePrerequisites": freeze_manifest[
                "remainingLivePrerequisites"
            ],
        },
    )
    (STAGE2_OUTPUT_ROOT / "README.md").write_text(
        "# Stage 2 pre-capture fresh-origin dry-run outputs\n\n"
        "**FIXTURE-ONLY / PRE-CAPTURE. Not live capture, not scored evidence, not activation.**\n\n"
        "- `store/` — Stage 2 append-only capture store (3 invoked arms; excluded arms explicit missing records).\n"
        "- `fixtures/` — development outcome fixtures (primary, corrected-final, missing/pending-final).\n"
        "- `grade/` — fresh-origin fixture grading summary and per-case metrics.\n"
        "- `serving/` — provider metadata and independent direct production_forecast path verification.\n"
        "- `validation/` — validation results and preserved prior-dry-run hashes.\n"
        "- `SHA256SUMS` — hashes of all files above.\n\n"
        "See `implementation/stage2-pre-capture-20261228/stage2-pre-capture-report.md`.\n",
        encoding="utf-8",
    )
    output_sums = capture_dryrun.write_sha256sums(STAGE2_OUTPUT_ROOT)
    package_manifest_path = STAGE2_PACKAGE_DIR / "stage2-pre-capture-manifest.json"
    hashes = {
        "adapter_script": sha256_file(
            ROOT / "implementation/scripts/stage2_serving_adapters_20261228.py"
        ),
        "runner_script": sha256_file(SCRIPT_PATH),
        "output_sha256sums": sha256_file(output_sums),
        "package_manifest": sha256_file(package_manifest_path),
        "validation": sha256_file(STAGE2_OUTPUT_ROOT / "validation/validation.json"),
        "capture_store_index": sha256_file(STAGE2_OUTPUT_ROOT / "store/index.jsonl"),
        "candidate_freeze_manifest": sha256_file(
            STAGE2_PACKAGE_DIR / "candidate-freeze-manifest.json"
        ),
        "consumed_evidence_ledger": sha256_file(
            STAGE2_PACKAGE_DIR / "consumed-evidence-ledger.json"
        ),
    }
    report_text = _report_text(
        command=validation["command"],
        adapter_cli_command=(
            "cd /home/aether/Documents/fantasy/fantasy-projections && "
            "OUT=$(mktemp -d /tmp/stage2-adapter-smoke.XXXXXX) && "
            "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
            "implementation/scripts/stage2_serving_adapters_20261228.py predict "
            "--arm all --case-bundle data/eval/20261227/v2-diagnostic-full "
            "--origin 2026-12-01T12:00:00+00:00 --target-date 2026-12-02 "
            "--limit 1 --output-dir \"$OUT\""
        ),
        started_at=started_at,
        wall_seconds=time.time() - started,
        validation=validation,
        freeze_manifest=freeze_manifest,
        grade_summary=primary_grade,
        hashes=hashes,
    )
    report_path = STAGE2_PACKAGE_DIR / "stage2-pre-capture-report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    (report_path.with_name(report_path.name + ".sha256")).write_text(
        f"{sha256_file(report_path)}  {report_path.name}\n", encoding="utf-8"
    )
    package_sums = STAGE2_PACKAGE_DIR / "SHA256SUMS"
    package_lines = []
    for path in sorted(STAGE2_PACKAGE_DIR.rglob("*")):
        if path.is_file() and path.resolve() != package_sums.resolve():
            package_lines.append(
                f"{sha256_file(path)}  {path.relative_to(STAGE2_PACKAGE_DIR)}"
            )
    package_sums.write_text("\n".join(package_lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "ok" if checks["allPassed"] else "failed",
                "checks": checks,
                "report": adapters._relpath(report_path),
                "outputRoot": adapters._relpath(STAGE2_OUTPUT_ROOT),
                "packageDir": adapters._relpath(STAGE2_PACKAGE_DIR),
                "outputSha256sums": hashes["output_sha256sums"],
                "packageManifestSha256": hashes["package_manifest"],
                "reportSha256": sha256_file(report_path),
                "wallSeconds": round(time.time() - started, 3),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if checks["allPassed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
