#!/usr/bin/env python3
"""Compare pre-patch vs patched predictor timing and prediction outputs.

Usage:
  python compare_batch.py --scratch DIR --out comparison.json \
      --merged data/eval/20261230/online-role-updates/predictions/predictions-merged.npz

Reads from DIR:
  * pre-patch.npz / pre-patch-summary.json (HEAD d84d5e8 predictor)
  * patched.npz / patched-summary.json     (monotonic timing patch)
and the retained merged predictions npz.  Writes a compact JSON report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TIMING_KEYS = (
    "elapsedSeconds", "evidenceAndModelAttachSeconds", "caseLoopSeconds",
    "arms", "groupCount", "note",
)


def _equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    pre_summary = json.loads(
        (args.scratch / "pre-patch-summary.json").read_text(encoding="utf-8"))
    post_summary = json.loads(
        (args.scratch / "patched-summary.json").read_text(encoding="utf-8"))
    pre = np.load(args.scratch / "pre-patch.npz", allow_pickle=False)
    post = np.load(args.scratch / "patched.npz", allow_pickle=False)

    # 1. pre-patch vs patched arrays (all 134 keys)
    pre_post = {"keys": len(pre.files), "mismatchedKeys": [],
                "maxAbsDrawDiff": 0.0}
    for key in pre.files:
        if key not in post.files:
            pre_post["mismatchedKeys"].append({"key": key, "reason": "missing"})
            continue
        a, b = pre[key], post[key]
        if a.shape != b.shape:
            pre_post["mismatchedKeys"].append(
                {"key": key, "reason": "shape", "a": list(a.shape),
                 "b": list(b.shape)})
            continue
        if not _equal(a, b):
            pre_post["mismatchedKeys"].append({"key": key, "reason": "values"})
        if key.endswith(("_scoreDraws", "_minutesDraws")):
            diff = np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64))) \
                if a.size else 0.0
            pre_post["maxAbsDrawDiff"] = max(
                pre_post["maxAbsDrawDiff"], float(diff))
    pre_post["identical"] = not pre_post["mismatchedKeys"]

    # 2. patched sample vs retained merged predictions for the same cases
    sample_ids = [str(x) for x in post["caseIds"]]
    merged = np.load(args.merged, allow_pickle=False)
    merged_ids = [str(x) for x in merged["caseIds"]]
    merged_row = {cid: i for i, cid in enumerate(merged_ids)}
    missing = [cid for cid in sample_ids if cid not in merged_row]
    rows = np.asarray([merged_row[cid] for cid in sample_ids], dtype=np.int64)
    vs_merged = {
        "sampleCases": len(sample_ids),
        "keysCompared": len(post.files),
        "mismatchedKeys": [],
        "maxAbsDrawDiff": 0.0,
    }
    for key in post.files:
        a = post[key]
        b = merged[key]
        b_sel = b[rows] if b.shape[:1] == (len(merged_ids),) else b
        if a.shape != b_sel.shape:
            vs_merged["mismatchedKeys"].append(
                {"key": key, "reason": "shape", "sample": list(a.shape),
                 "retained": list(b_sel.shape)})
            continue
        if not _equal(a, b_sel):
            vs_merged["mismatchedKeys"].append({"key": key, "reason": "values"})
        if key.endswith(("_scoreDraws", "_minutesDraws")):
            diff = np.nanmax(np.abs(a.astype(np.float64) - b_sel.astype(np.float64))) \
                if a.size else 0.0
            vs_merged["maxAbsDrawDiff"] = max(
                vs_merged["maxAbsDrawDiff"], float(diff))
    vs_merged["identical"] = not vs_merged["mismatchedKeys"]
    del merged

    pre_bench = pre_summary.get("runtimeBenchmark", {})
    post_bench = post_summary.get("runtimeBenchmark", {})
    timing = {
        "prePatch": {
            "elapsedSeconds": pre_summary.get("elapsedSeconds"),
            "evidenceAndModelAttachSeconds":
                pre_bench.get("evidenceAndModelAttachSeconds"),
            "caseLoopSeconds": pre_bench.get("caseLoopSeconds"),
            "perArmMillisecondsPerCase": {
                arm: values.get("millisecondsPerCase")
                for arm, values in pre_bench.get("arms", {}).items()
            },
            "perArmTotalSeconds": {
                arm: values.get("totalSeconds")
                for arm, values in pre_bench.get("arms", {}).items()
            },
        },
        "patched": {
            "elapsedSeconds": post_summary.get("elapsedSeconds"),
            "evidenceAndModelAttachSeconds":
                post_bench.get("evidenceAndModelAttachSeconds"),
            "caseLoopSeconds": post_bench.get("caseLoopSeconds"),
            "perArmMillisecondsPerCase": {
                arm: values.get("millisecondsPerCase")
                for arm, values in post_bench.get("arms", {}).items()
            },
            "perArmTotalSeconds": {
                arm: values.get("totalSeconds")
                for arm, values in post_bench.get("arms", {}).items()
            },
        },
    }
    # expected old value scale: ~epoch seconds per origin group
    if pre_bench.get("caseLoopSeconds") is not None:
        timing["oldCaseLoopPerGroupApprox"] = round(
            pre_bench["caseLoopSeconds"] / max(1, post_summary["groupCount"]),
            3)
    timing["plausibility"] = {
        "patchedElapsedNonNegative": post_summary.get("elapsedSeconds", -1) >= 0,
        "patchedElapsedUnder120s": post_summary.get("elapsedSeconds", 1e9) < 120,
        "patchedCaseLoopNonNegative":
            post_bench.get("caseLoopSeconds", -1) >= 0,
        "patchedCaseLoopUnder60s":
            post_bench.get("caseLoopSeconds", 1e9) < 60,
        "patchedEvidenceNonNegative":
            post_bench.get("evidenceAndModelAttachSeconds", -1) >= 0,
        "allArmTimingsNonNegative": all(
            values.get("millisecondsPerCase", -1) >= 0 and
            values.get("totalSeconds", -1) >= 0
            for values in post_bench.get("arms", {}).values()),
    }
    payload = {
        "schemaVersion": "task2-erratum-timing-batch-1",
        "sampleCaseIds": sample_ids,
        "sampleGroupCount": post_summary.get("groupCount"),
        "sampleCaseCount": post_summary.get("caseCount"),
        "workers": 2,
        "outputNpz": {
            "prePatchSha256": pre_summary.get("output", {}).get("sha256"),
            "patchedSha256": post_summary.get("output", {}).get("sha256"),
            "byteIdentical": (
                pre_summary.get("output", {}).get("sha256") ==
                post_summary.get("output", {}).get("sha256")),
        },
        "timing": timing,
        "prePatchVsPatchedArrays": pre_post,
        "patchedVsRetainedMergedArrays": vs_merged,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(json.dumps(payload, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
