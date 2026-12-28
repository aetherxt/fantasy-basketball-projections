#!/usr/bin/env python3
"""Read-only integrity audit for a Stage 2 prospective capture store.

The audit verifies the append-only store's capture/content/row hashes with the
shared grading loader and additionally verifies content-addressed source and
prepared-bundle files referenced by each capture manifest.  It never grades
outcomes and never prints or extracts actual game values.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

import eval_capture_dryrun_20261228 as capture_dryrun  # noqa: E402


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_store(store_root: Path) -> dict:
    store_root = Path(store_root)
    if not store_root.exists():
        raise FileNotFoundError(f"capture store does not exist: {store_root}")
    loaded = capture_dryrun.load_capture_store_for_grading(store_root)
    captures = []
    source_checks = 0
    artifact_checks = 0
    verification_total = 0
    verification_all_ok = True
    for capture_id, manifest in sorted(loaded["manifests"].items()):
        labels = manifest.get("labels") or {}
        for item in (manifest.get("sourceBundle") or {}).get("files") or []:
            path = store_root / str(item.get("storePath"))
            if not path.is_file() or sha256_file(path) != item.get("storedSha256"):
                raise ValueError(
                    f"source file missing or mismatched in {capture_id}: "
                    f"{item.get('storePath')}")
            source_checks += 1
        for name, item in (
                (manifest.get("preparedBundle") or {}).get("files") or {}).items():
            path = store_root / str(item.get("storePath"))
            if not path.is_file() or sha256_file(path) != item.get("sha256"):
                raise ValueError(
                    f"prepared artifact missing or mismatched in {capture_id}: "
                    f"{name}")
            artifact_checks += 1
        invocation = manifest.get("invocationMetadata") or {}
        verification = invocation.get("directProductionPathVerification") or []
        verification_total += len(verification)
        if any(
                not item.get("verified")
                or not item.get("capturedScoreDrawsPresent")
                or not item.get("capturedDrawsMatch")
                for item in verification):
            verification_all_ok = False
        counts = manifest.get("counts") or {}
        arm_counts = {
            arm: {
                key: int((counts.get("arms") or {}).get(arm, {}).get(key, 0))
                for key in ("requested", "present", "missing")
            }
            for arm in capture_dryrun.ALL_ARMS
        }
        captures.append({
            "captureId": capture_id,
            "origin": manifest.get("origin"),
            "targetDate": manifest.get("targetDate"),
            "window": manifest.get("window"),
            "publishedAt": manifest.get("publishedAt"),
            "publishedAtSource": manifest.get("publishedAtSource"),
            "labels": {
                key: labels.get(key) for key in (
                    "liveCapture", "rehearsalOnly", "fixtureOnly",
                    "outcomeValuesReported", "protectedOutcomesOpened",
                    "activationAllowed")
            },
            "caseCount": len(manifest.get("cases") or []),
            "armCounts": arm_counts,
            "missingReasonCounts": counts.get("missingReasonCounts") or {},
            "sourceFileCount": len(
                (manifest.get("sourceBundle") or {}).get("files") or []),
            "preparedArtifactCount": len(
                (manifest.get("preparedBundle") or {}).get("files") or {}),
            "outcomeBodiesRetained": bool(
                (manifest.get("sourceBundle") or {}).get(
                    "outcomeBodiesRetained", False)),
            "verificationCount": len(verification),
            "originFreeze": (manifest.get("originEvidence") or {}).get("freeze"),
        })
    return {
        "schemaVersion": "stage2-live-store-audit-1",
        "storeRoot": str(store_root),
        "captureCount": len(captures),
        "cases": len(loaded["cases"]),
        "integrity": loaded["integrity"],
        "sourceFilesVerified": source_checks,
        "preparedArtifactsVerified": artifact_checks,
        "verificationRecords": verification_total,
        "verificationAllOk": verification_all_ok,
        "captures": captures,
        "events": [
            event.get("event") for event in loaded.get("events") or []
        ],
        "eventCounts": dict(sorted(Counter(
            str(event.get("event")) for event in loaded.get("events") or []
        ).items())),
        "note": (
            "Read-only audit; no outcome values are read, graded or printed."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = audit_store(args.store_root)
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
