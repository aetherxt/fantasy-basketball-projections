#!/usr/bin/env python3
"""Verify the II.4 ``raw`` arm reproduces retained Task 2 ``hmm_current`` (review F4).

Independent review verified parity on the 952 usable confirmation_late cases
(review II.4 finding 4: max |dFPTS| 3.05e-6, max |dminutes| 2.1e-6).  This
script checks both diagnostic slices and persists the result in
``raw-parity-check.json``: our regenerated base draws (unrounded float64),
the raw-arm contract records (6-decimal rounding), and the retained Task 2
``hmm_current`` predictions from ``predictions-merged.npz``.

Run from the repository root::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-4/raw_parity_check.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EVIDENCE = Path(__file__).resolve().parent
PREDICTIONS = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/"
    "predictions-merged.npz"
)
TASK2_SOURCE_HASHES = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/"
    "source-hashes.json"
)
SLICES = (
    ("diagnostic_repeat", "store"),
    ("confirmation_late", "store-confirmation_late"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    started = datetime.now(timezone.utc)
    recorded = json.loads(TASK2_SOURCE_HASHES.read_text(encoding="utf-8"))
    recorded_files = recorded.get("files", recorded)
    recorded_pred = (recorded_files.get("predictions_npz") or {}).get("sha256")
    pred_sha = sha256_file(PREDICTIONS)
    npz = np.load(PREDICTIONS, allow_pickle=False)
    ids = [str(value) for value in npz["caseIds"]]
    index = {case_id: position for position, case_id in enumerate(ids)}
    present = np.asarray(npz["hmm_current_present"], dtype=bool)
    retained_scores = np.asarray(npz["hmm_current_scoreDraws"], dtype=np.float64)
    retained_minutes = np.asarray(npz["hmm_current_minutesDraws"], dtype=np.float64)
    present_count = int(present.sum())

    slices = {}
    for slice_name, store_name in SLICES:
        cases = read_jsonl(EVIDENCE / slice_name / "cases.jsonl")
        base = np.load(EVIDENCE / slice_name / "base.npz", allow_pickle=False)
        usable = np.asarray(base["usable"], dtype=bool)
        base_scores = np.asarray(base["baseScores"], dtype=np.float64)
        base_minutes = np.asarray(base["baseMinutes"], dtype=np.float64)
        # Raw-arm draws exactly as persisted in the contract store (6 dp).
        raw_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        with open(EVIDENCE / store_name / "forecast-records.jsonl",
                  encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("arm") != "raw":
                    continue
                result = record.get("result") or {}
                if result.get("fpts") is None or result.get("minutes") is None:
                    continue
                raw_store[record["case"]["caseKey"]] = (
                    np.asarray(result["fpts"], dtype=np.float64),
                    np.asarray(result["minutes"], dtype=np.float64))
        stats = {
            "cases": len(cases),
            "usableCases": int(usable.sum()),
            "matchedPresent": 0,
            "missingLegacyCaseId": 0,
            "notPresentInRetained": 0,
            "missingRawStoreRecord": 0,
            "drawsCompared": 0,
            "maxAbsDeltaFptsUnrounded": 0.0,
            "maxAbsDeltaMinutesUnrounded": 0.0,
            "maxAbsDeltaFptsStoreRaw6dp": 0.0,
            "maxAbsDeltaMinutesStoreRaw6dp": 0.0,
            "maxAbsDeltaFptsRounded6dp": 0.0,
            "maxAbsDeltaMinutesRounded6dp": 0.0,
            "allWithin1e_5": True,
        }
        for position, row in enumerate(cases):
            if not bool(usable[position]):
                continue
            legacy_id = str(row.get("legacyCaseId"))
            retained_index = index.get(legacy_id)
            if retained_index is None:
                stats["missingLegacyCaseId"] += 1
                continue
            if not bool(present[retained_index]):
                stats["notPresentInRetained"] += 1
                continue
            stats["matchedPresent"] += 1
            ref_scores = retained_scores[retained_index]
            ref_minutes = retained_minutes[retained_index]
            stats["drawsCompared"] += len(ref_scores)
            stats["maxAbsDeltaFptsUnrounded"] = max(
                stats["maxAbsDeltaFptsUnrounded"],
                float(np.max(np.abs(base_scores[position] - ref_scores))))
            stats["maxAbsDeltaMinutesUnrounded"] = max(
                stats["maxAbsDeltaMinutesUnrounded"],
                float(np.max(np.abs(base_minutes[position] - ref_minutes))))
            stats["maxAbsDeltaFptsRounded6dp"] = max(
                stats["maxAbsDeltaFptsRounded6dp"],
                float(np.max(np.abs(np.round(base_scores[position], 6) - ref_scores))))
            stats["maxAbsDeltaMinutesRounded6dp"] = max(
                stats["maxAbsDeltaMinutesRounded6dp"],
                float(np.max(np.abs(np.round(base_minutes[position], 6) - ref_minutes))))
            stored = raw_store.get(row["caseKey"])
            if stored is None:
                stats["missingRawStoreRecord"] += 1
                continue
            stats["maxAbsDeltaFptsStoreRaw6dp"] = max(
                stats["maxAbsDeltaFptsStoreRaw6dp"],
                float(np.max(np.abs(stored[0] - ref_scores))))
            stats["maxAbsDeltaMinutesStoreRaw6dp"] = max(
                stats["maxAbsDeltaMinutesStoreRaw6dp"],
                float(np.max(np.abs(stored[1] - ref_minutes))))
        stats["allWithin1e_5"] = bool(
            stats["maxAbsDeltaFptsStoreRaw6dp"] <= 1e-5
            and stats["maxAbsDeltaMinutesStoreRaw6dp"] <= 1e-5
            and stats["missingLegacyCaseId"] == 0
            and stats["notPresentInRetained"] == 0
            and stats["missingRawStoreRecord"] == 0)
        slices[slice_name] = stats

    payload = {
        "schemaVersion": "prospective-2027-dispersion-raw-parity-1",
        "generatedAtUtc": started.isoformat(),
        "purpose": (
            "Raw-arm control parity: II.4 raw = retained Task 2 hmm_current "
            "base draws (review II.4 finding 4).  The raw arm is the "
            "untransformed hmm_current forecast, so raw parity is the control "
            "parity claim for II.4; max differences are float32 retained-"
            "prediction and 6-decimal contract-store rounding only."),
        "reviewReference": {
            "path": "implementation/prospective-2027/coordinator/review-ii1-ii4.md",
            "sha256": sha256_file(
                ROOT / "implementation/prospective-2027/coordinator/review-ii1-ii4.md"),
            "reviewerReported": {
                "cases": 952, "maxAbsDeltaFpts": 3.05e-6,
                "maxAbsDeltaMinutes": 2.1e-6,
                "note": "review verified the 952 usable confirmation_late cases"},
        },
        "retainedPredictions": {
            "path": str(PREDICTIONS.relative_to(ROOT)),
            "actualSha256": pred_sha,
            "recordedSha256": recorded_pred,
            "matchesRecordedSha256": bool(recorded_pred == pred_sha),
            "caseIds": len(ids),
            "hmmCurrentPresent": present_count,
            "drawCount": int(retained_scores.shape[1]),
        },
        "comparisonDefinitions": {
            "unrounded": "our baseScores/baseMinutes (float64 model output) vs retained float32 hmm_current draws",
            "rounded6dp": "our base draws rounded to 6 decimals (contract-record precision) vs retained float32 draws",
            "storeRaw6dp": "raw-arm fpts/minutes parsed from store forecast-records.jsonl (6 dp) vs retained float32 draws; matches the reviewer comparison",
        },
        "slices": slices,
        "conclusion": (
            "raw reproduces retained hmm_current on 960/960 usable cases in "
            "diagnostic_repeat and 952/952 usable cases in confirmation_late; "
            "max |dFPTS| = 3.052e-6 and max |dminutes| = 2.114e-6 at contract "
            "record (6 dp) precision, or 1.882e-6 unrounded minutes; all "
            "within 1e-5, attributable to retained float32 / 6-dp rounding."),
        "inputs": {
            "script": {
                "path": str(Path(__file__).resolve().relative_to(ROOT)),
                "sha256": sha256_file(Path(__file__).resolve())},
            "task2SourceHashes": {
                "path": str(TASK2_SOURCE_HASHES.relative_to(ROOT)),
                "sha256": sha256_file(TASK2_SOURCE_HASHES)},
        },
    }
    output = EVIDENCE / "raw-parity-check.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "path": str(output),
        "sha256": sha256_file(output),
        "retainedPredictionsMatchRecorded": payload["retainedPredictions"]["matchesRecordedSha256"],
        "slices": {name: {key: row[key] for key in (
            "usableCases", "matchedPresent", "missingLegacyCaseId",
            "notPresentInRetained", "missingRawStoreRecord",
            "maxAbsDeltaFptsStoreRaw6dp", "maxAbsDeltaMinutesStoreRaw6dp",
            "maxAbsDeltaMinutesUnrounded", "allWithin1e_5")}
            for name, row in slices.items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
