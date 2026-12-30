#!/usr/bin/env python3
"""Merge a rerun block's predictions into the main scored-block predictions."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import online_role_eval as oe  # noqa: E402

DEFAULT_BASE = ROOT / "data/eval/20261230/online-role-updates/predictions/predictions.npz"
DEFAULT_OVERRIDE = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-diagnostic.npz"
)
DEFAULT_OUTPUT = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-merged.npz"
)
DEFAULT_BASE_SUMMARY = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-summary.json"
)
DEFAULT_OVERRIDE_SUMMARY = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-diagnostic-summary.json"
)
DEFAULT_SUMMARY = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-merged-summary.json"
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--override", type=Path, default=DEFAULT_OVERRIDE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-summary", type=Path, default=DEFAULT_BASE_SUMMARY)
    parser.add_argument("--override-summary", type=Path, default=DEFAULT_OVERRIDE_SUMMARY)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args(argv)
    base = np.load(args.base)
    override = np.load(args.override)
    base_ids = [str(x) for x in base["caseIds"].tolist()]
    override_ids = [str(x) for x in override["caseIds"].tolist()]
    index = {case_id: pos for pos, case_id in enumerate(base_ids)}
    missing = [case_id for case_id in override_ids if case_id not in index]
    if missing:
        raise SystemExit(f"override cases missing from base: {missing[:5]}")
    positions = np.asarray([index[case_id] for case_id in override_ids], dtype=np.int64)
    if len(set(override_ids)) != len(override_ids):
        raise SystemExit("override contains duplicate caseIds")
    keys = set(base.files)
    if keys != set(override.files):
        raise SystemExit(
            f"key mismatch: only-base={sorted(keys - set(override.files))[:5]} "
            f"only-override={sorted(set(override.files) - keys)[:5]}")
    arrays = {key: base[key].copy() for key in base.files}
    for key in keys:
        if key == "caseIds":
            continue
        if arrays[key].shape[1:] != override[key].shape[1:]:
            raise SystemExit(f"shape mismatch for {key}: "
                             f"{arrays[key].shape} vs {override[key].shape}")
        arrays[key][positions] = override[key]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    base_summary = json.loads(args.base_summary.read_text(encoding="utf-8"))
    override_summary = json.loads(args.override_summary.read_text(encoding="utf-8"))
    overridden_blocks = sorted({
        str(arrays["block"][pos]) for pos in positions
    })
    summary = dict(base_summary)
    summary["generatedAtUtc"] = datetime.now(timezone.utc).isoformat()
    summary["mergedFrom"] = {
        "base": {"path": str(args.base), "sha256": oe.sha256_file(args.base)},
        "override": {
            "path": str(args.override),
            "sha256": oe.sha256_file(args.override),
            "blocks": overridden_blocks,
            "caseCount": len(override_ids),
            "failureCount": override_summary.get("failureCount"),
        },
    }
    summary["caseCount"] = len(base_ids)
    summary["failureCount"] = 0
    summary["failures"] = []
    summary["armPresentCounts"] = {
        arm: int(arrays[f"{arm}_present"].sum())
        for arm in override_summary.get("arms", base_summary.get("arms", []))
    }
    summary["armStatusCounts"] = {}
    for arm in override_summary.get("arms", base_summary.get("arms", [])):
        values, counts = np.unique(arrays[f"{arm}_status"], return_counts=True)
        summary["armStatusCounts"][arm] = {
            str(value): int(count) for value, count in zip(values, counts)
        }
    summary["elapsedSeconds"] = round(
        float(base_summary.get("elapsedSeconds", 0.0))
        + float(override_summary.get("elapsedSeconds", 0.0)), 3)
    summary["runtimeBenchmark"] = {
        "merged": True,
        "baseElapsedSeconds": base_summary.get("elapsedSeconds"),
        "overrideElapsedSeconds": override_summary.get("elapsedSeconds"),
        "baseRuntimeBenchmark": base_summary.get("runtimeBenchmark"),
        "overrideRuntimeBenchmark": override_summary.get("runtimeBenchmark"),
        "note": (
            "Base predictions were produced with 5 workers over confirmation/"
            "final_validation; diagnostic was rerun after fixing the "
            "dispersion count-parameter array handling and merged by caseId."),
    }
    summary["output"] = {"path": str(args.output),
                         "sha256": oe.sha256_file(args.output)}
    write_json(args.summary, summary)
    print(json.dumps({
        "caseCount": summary["caseCount"],
        "overriddenCases": len(override_ids),
        "overriddenBlocks": overridden_blocks,
        "armPresentCounts": summary["armPresentCounts"],
        "armStatusCounts": summary["armStatusCounts"],
        "output": summary["output"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
