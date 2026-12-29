#!/usr/bin/env python3
"""Reconstruct the released model on Dec 16-29 cases with role HMM on/off."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fantasy_projections import replay_origin as ro  # noqa: E402

import eval_released_comparator_1268 as released  # noqa: E402
from stage2_serving_adapters_20261228 import (  # noqa: E402
    SERVING_PROVIDER_CONFIG,
)

DEFAULT_DATASET = ROOT / "data/eval/20261229/dec16-29/test-dataset"
DEFAULT_DB = (
    ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
)
DEFAULT_OUTPUT = ROOT / "data/eval/20261229/dec16-29/predictions"
DRAW_COUNT = 320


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


def provider_config(role_enabled: bool) -> dict:
    config = dict(SERVING_PROVIDER_CONFIG)
    config["include_role"] = bool(role_enabled)
    return config


def _compact_case(case: dict) -> dict:
    keep = {
        key: value for key, value in case.items()
        if key not in {
            "features", "missingness", "missingnessFlags", "featureRow",
            "approximations", "caseKey", "unavailable",
        }
    }
    return keep


def _run_group(spec: dict) -> dict:
    db_path = str(spec["dbPath"])
    cases = spec["cases"]
    draw_count = int(spec["drawCount"])
    weights = dict(spec["weights"])
    alternate = dict(spec["alternateWeights"])
    configs = spec["providerConfigs"]
    started = time.time()
    con = sqlite3.connect(
        "file:" + str(Path(db_path).resolve()) + "?mode=ro&immutable=1",
        uri=True,
    )
    con.execute("PRAGMA query_only = ON")
    providers = {}
    outputs = {}
    try:
        index = ro.EvidenceIndex(con)
        for arm, config in configs.items():
            providers[arm] = ro.ReleasedProductionComparatorProvider(
                index, **config
            )
        for arm, provider in providers.items():
            rows = []
            for case in cases:
                result = released._process_case(
                    provider,
                    case,
                    draw_count,
                    weights,
                    alternate,
                    "dec16_29_reconstructed",
                    "",
                )
                metadata = result["metadata"] or {}
                configuration = metadata.get("configuration") or {}
                applied = configuration.get("applied") or {}
                available = configuration.get("available") or {}
                rows.append({
                    "caseId": str(case.get("caseId")),
                    "status": str(result.get("status") or "unknown"),
                    "classification": str(
                        configuration.get("classification")
                        or metadata.get("classification") or "unknown"
                    ),
                    "forecastBasis": str(
                        metadata.get("forecastBasis") or "unknown"
                    ),
                    "roleApplied": bool(applied.get("role")),
                    "roleStatus": str(applied.get("roleStatus") or ""),
                    "roleHmmAvailable": bool(available.get("roleHmm")),
                    "rolePriorsAvailable": bool(available.get("rolePriors")),
                    "modelVersion": str(metadata.get("modelVersion") or ""),
                    "trainingCutoff": str(metadata.get("trainingCutoff") or ""),
                    "overrideApplied": bool(metadata.get("overrideApplied")),
                    "rescoringAvailable": bool(
                        metadata.get("rescoringAvailable")
                    ),
                    "providerError": metadata.get("providerError"),
                    "coverageReason": (
                        (metadata.get("coverage") or {}).get("reason")
                        if isinstance(metadata.get("coverage"), dict) else None
                    ),
                    "scoreDraws": result["scoreDraws"],
                    "minutesDraws": result["minutesDraws"],
                })
            outputs[arm] = rows
        provider_describe = {
            arm: ro.canonical_json_sha256(provider.describe())
            for arm, provider in providers.items()
        }
        provider_source_fit = {
            arm: ro.canonical_json_sha256(provider.source_fit_manifest())
            for arm, provider in providers.items()
        }
        summary = {
            "groupKey": spec["groupKey"],
            "caseCount": len(cases),
            "elapsedSeconds": round(time.time() - started, 3),
            "statusCounts": {
                arm: dict(Counter(row["status"] for row in rows))
                for arm, rows in outputs.items()
            },
            "classificationCounts": {
                arm: dict(Counter(row["classification"] for row in rows))
                for arm, rows in outputs.items()
            },
            "roleAppliedCounts": {
                arm: sum(1 for row in rows if row["roleApplied"])
                for arm, rows in outputs.items()
            },
            "roleHmmAvailableCounts": {
                arm: sum(1 for row in rows if row["roleHmmAvailable"])
                for arm, rows in outputs.items()
            },
            "providerDescribeSha256": provider_describe,
            "providerSourceFitManifestSha256": provider_source_fit,
            "caseFailures": {
                arm: [
                    {
                        "caseId": row["caseId"],
                        "error": row["providerError"],
                    }
                    for row in rows if row["providerError"]
                ]
                for arm, rows in outputs.items()
            },
        }
    except Exception as error:  # noqa: BLE001
        summary = {
            "groupKey": spec["groupKey"],
            "caseCount": len(cases),
            "elapsedSeconds": round(time.time() - started, 3),
            "fatalError": f"{type(error).__name__}: {error}",
        }
        outputs = {}
    finally:
        for provider in providers.values():
            provider.close()
        con.close()
    return {"summary": summary, "outputs": outputs}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--case-ids",
        type=Path,
        default=DEFAULT_OUTPUT / "challengers.npz",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    from fantasy_projections import ml_features as mf

    case_ids = [str(item) for item in np.load(args.case_ids)["caseIds"].tolist()]
    dataset = mf.read_feature_dataset(args.dataset)
    by_id = {str(case.get("caseId")): case for case in dataset["cases"]}
    missing = [case_id for case_id in case_ids if case_id not in by_id]
    if missing:
        raise ValueError(f"cases missing from test dataset: {missing[:5]}")
    group_map = {}
    order = []
    for case_id in case_ids:
        case = by_id[case_id]
        key = f"{case.get('origin')}|{str(case.get('targetDate'))[:10]}"
        if key not in group_map:
            group_map[key] = []
            order.append(key)
        group_map[key].append(_compact_case(case))
    specs = []
    for key in order:
        specs.append({
            "groupKey": key,
            "cases": group_map[key],
            "dbPath": str(args.db),
            "drawCount": DRAW_COUNT,
            "weights": dict(released.PRIMARY_WEIGHTS),
            "alternateWeights": dict(released.ALTERNATE_WEIGHTS),
            "providerConfigs": {
                "role_on": provider_config(True),
                "role_off": provider_config(False),
            },
        })
    print(
        f"[released] {len(case_ids)} cases in {len(specs)} origin/target "
        f"groups; workers={args.workers}",
        flush=True,
    )
    workers = max(1, min(int(args.workers), len(specs)))
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_group, spec) for spec in specs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            summary = result.get("summary") or {}
            print(
                f"[released] group {summary.get('groupKey')} "
                f"cases={summary.get('caseCount')} "
                f"status={summary.get('statusCounts')}",
                flush=True,
            )
    by_case = {}
    group_summaries = []
    for result in results:
        summary = result.get("summary") or {}
        group_summaries.append(summary)
        for arm, rows in (result.get("outputs") or {}).items():
            for row in rows:
                by_case.setdefault(row["caseId"], {})[arm] = row
    arrays = {
        "caseIds": np.asarray(case_ids),
    }
    for arm in ("role_on", "role_off"):
        arrays[f"{arm}_scoreDraws"] = np.full(
            (len(case_ids), DRAW_COUNT), np.nan, dtype=np.float64
        )
        arrays[f"{arm}_minutesDraws"] = np.full(
            (len(case_ids), DRAW_COUNT), np.nan, dtype=np.float64
        )
        arrays[f"{arm}_present"] = np.zeros(len(case_ids), dtype=bool)
        arrays[f"{arm}_status"] = np.asarray([""] * len(case_ids), dtype="U64")
        arrays[f"{arm}_classification"] = np.asarray(
            [""] * len(case_ids), dtype="U96"
        )
        arrays[f"{arm}_forecastBasis"] = np.asarray(
            [""] * len(case_ids), dtype="U64"
        )
        arrays[f"{arm}_roleApplied"] = np.zeros(len(case_ids), dtype=bool)
        arrays[f"{arm}_roleHmmAvailable"] = np.zeros(len(case_ids), dtype=bool)
        arrays[f"{arm}_rolePriorsAvailable"] = np.zeros(len(case_ids), dtype=bool)
        arrays[f"{arm}_roleStatus"] = np.asarray([""] * len(case_ids), dtype="U64")
        arrays[f"{arm}_modelVersion"] = np.asarray(
            [""] * len(case_ids), dtype="U64"
        )
        arrays[f"{arm}_trainingCutoff"] = np.asarray(
            [""] * len(case_ids), dtype="U64"
        )
    for index, case_id in enumerate(case_ids):
        for arm in ("role_on", "role_off"):
            row = by_case.get(case_id, {}).get(arm)
            if not row:
                continue
            arrays[f"{arm}_status"][index] = row["status"]
            arrays[f"{arm}_classification"][index] = row["classification"]
            arrays[f"{arm}_forecastBasis"][index] = row["forecastBasis"]
            arrays[f"{arm}_roleApplied"][index] = row["roleApplied"]
            arrays[f"{arm}_roleHmmAvailable"][index] = row["roleHmmAvailable"]
            arrays[f"{arm}_rolePriorsAvailable"][index] = row["rolePriorsAvailable"]
            arrays[f"{arm}_roleStatus"][index] = row["roleStatus"]
            arrays[f"{arm}_modelVersion"][index] = row["modelVersion"]
            arrays[f"{arm}_trainingCutoff"][index] = row["trainingCutoff"]
            draws = np.asarray(row["scoreDraws"], dtype=np.float64)
            minutes = np.asarray(row["minutesDraws"], dtype=np.float64)
            if draws.shape == (DRAW_COUNT,) and np.all(np.isfinite(draws)):
                arrays[f"{arm}_scoreDraws"][index] = draws
                arrays[f"{arm}_present"][index] = True
            if minutes.shape == (DRAW_COUNT,) and np.all(np.isfinite(minutes)):
                arrays[f"{arm}_minutesDraws"][index] = minutes
    args.output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.output_dir / "released.npz"
    np.savez_compressed(npz_path, **arrays)
    summary = {
        "schemaVersion": "dec16-29-released-predictions-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "labels": {
            "diagnosticOnly": True,
            "authoritative": False,
            "activationAllowed": False,
            "historicalReconstruction": True,
            "testOutcomesUsedForPrediction": False,
        },
        "database": {
            "path": str(args.db.relative_to(ROOT)),
            "sha256": sha256_file(args.db),
        },
        "dataset": str(args.dataset.relative_to(ROOT)),
        "caseCount": len(case_ids),
        "groupCount": len(specs),
        "providerConfig": {
            "roleOn": provider_config(True),
            "roleOff": provider_config(False),
        },
        "providerDescribeSha256": {
            arm: group_summaries[0].get("providerDescribeSha256", {}).get(arm)
            for arm in ("role_on", "role_off")
        } if group_summaries else {},
        "providerSourceFitManifestSha256": {
            arm: group_summaries[0].get(
                "providerSourceFitManifestSha256", {}
            ).get(arm)
            for arm in ("role_on", "role_off")
        } if group_summaries else {},
        "armPresentCounts": {
            arm: int(arrays[f"{arm}_present"].sum())
            for arm in ("role_on", "role_off")
        },
        "roleAppliedCounts": {
            arm: int(arrays[f"{arm}_roleApplied"].sum())
            for arm in ("role_on", "role_off")
        },
        "roleHmmAvailableCounts": {
            arm: int(arrays[f"{arm}_roleHmmAvailable"].sum())
            for arm in ("role_on", "role_off")
        },
        "statusCounts": {
            arm: dict(Counter(str(x) for x in arrays[f"{arm}_status"].tolist()))
            for arm in ("role_on", "role_off")
        },
        "classificationCounts": {
            arm: dict(Counter(
                str(x) for x in arrays[f"{arm}_classification"].tolist()
            ))
            for arm in ("role_on", "role_off")
        },
        "groupSummaries": group_summaries,
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }
    summary_path = args.output_dir / "released-predictions-summary.json"
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
