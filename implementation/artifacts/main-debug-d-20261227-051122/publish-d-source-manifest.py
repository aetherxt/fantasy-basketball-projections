"""Publish the D live source/support manifest after the debug batch."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from fantasy_projections import checksums

root = Path(__file__).resolve().parents[3]
exclude_dirs = {"subagent_work", ".venv", "__pycache__", ".git", ".pytest_cache"}
exclude_suffix = {".pyc", ".pyo", ".orig", ".rej"}


def add_file(mapping, rel):
    path = root / rel
    if not path.is_file():
        return
    data = path.read_bytes()
    mapping[rel] = {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def walk(base_rel, out, *, exclude_prefixes=()):
    base = root / base_rel
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            name for name in dirnames
            if name not in exclude_dirs and not name.startswith("."))
        for name in sorted(filenames):
            if any(name.endswith(suffix) for suffix in exclude_suffix):
                continue
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            if any(rel.startswith(prefix) for prefix in exclude_prefixes):
                continue
            add_file(out, rel)


source = {}
for top in ("BASELINE_PATH.txt", "BASELINE_RUN_STAMP.txt", "README.md",
            "requirements.txt", "usage.md"):
    add_file(source, top)
walk("fantasy_projections", source)
support = {}
manifest_rel = (
    "implementation/integration-source-manifest-d-20261227-051122.json")
sidecar_rel = manifest_rel + ".sha256"
walk("implementation", support, exclude_prefixes=("implementation/artifacts/",))
for rel in list(support):
    if rel in (manifest_rel, sidecar_rel):
        support.pop(rel)
manifest = {
    "schemaVersion": "goal-corrective-integration-source-manifest-1",
    "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "runStamp": "20261227-051122",
    "baseline": {
        "releasedDefaultModel": "quarter-role-closing-6",
        "dataCutoff": "2026-12-17",
        "mainDbRawSha256": (
            "3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693"),
        "preDbBackupPath": (
            "data/backups/player-projections-pre-d-promotion-"
            "20261226-163115.sqlite3"),
        "preDbBackupSha256": (
            "ab45625efd3d4ba52599f00c3ec0f654732f6a0658cc62c9f71cd0ea7762ebbf"),
    },
    "integration": {
        "appliedOrder": [
            "D16", "D25b", "D26", "D23", "D10b", "D06", "D04b", "D04c",
            "D31b", "D35b", "D33", "D34", "D35", "D35b", "D42", "D43",
            "D44", "D45", "D46", "D47", "D48", "D49", "D50"],
        "completedAssignments": [
            "D16", "D25b", "D26", "D23", "D10b", "D06", "D04b", "D04c",
            "D31b", "D35b", "D33", "D34", "D35", "D35b", "D42", "D43",
            "D44", "D45", "D46", "D47", "D48", "D49", "D50"],
        "pendingOrRunningAssignments": {},
        "path": "/home/aether/Documents/fantasy/fantasy-projections",
        "sourceFileCount": len(source),
        "sourceFiles": source,
        "sourceTreeHash": checksums.canonical_json_sha256(source),
        "sourceTreeHashRule": (
            "sha256 of canonical JSON (ensure_ascii=False, sort_keys=True, "
            "separators comma/colon) of sourceFiles mapping (relative path -> "
            "raw-file sha256/bytes)"),
        "supportFileCount": len(support),
        "supportFiles": support,
        "supportTreeHash": checksums.canonical_json_sha256(support),
        "supportTreeHashRule": (
            "sha256 of canonical JSON (ensure_ascii=False, sort_keys=True, "
            "separators comma/colon) of supportFiles mapping (relative path -> "
            "raw-file sha256/bytes)"),
    },
    "notes": [
        "Promoted D integration debug batch and additional non-D verification "
        "fixes; see implementation/merge-20261227-051122.md.",
        "Support manifest excludes implementation/artifacts; evidence logs and "
        "rollback artifacts remain archived there.",
        "No candidate activation or main database write occurred; default "
        "remains quarter-role-closing-6.",
        "Pre-D C source manifest is retained immutably as a historical manifest "
        "under C07 policy; this manifest records the current live tree.",
    ],
}
data = (json.dumps(manifest, ensure_ascii=False, allow_nan=False,
                   sort_keys=True, indent=2) + "\n").encode()
path = root / manifest_rel
path.write_bytes(data)
digest = hashlib.sha256(data).hexdigest()
(root / sidecar_rel).write_bytes(f"{digest}  {path.name}\n".encode())
print("manifest", manifest_rel, "bytes", len(data), "sha256", digest)
print("source files", len(source), "tree", manifest["integration"]["sourceTreeHash"])
print("support files", len(support), "tree", manifest["integration"]["supportTreeHash"])
