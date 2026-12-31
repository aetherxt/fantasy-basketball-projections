"""Finalize ``artifact-hashes.json`` for the II.7 evidence directory.

Run after ``run_diagnostic.py`` and after final edits to the report/handoff.
It verifies every already-recorded evidence file, then adds the external
artifacts that live outside the evidence directory:

* ``handoff.md`` and the report ``../../part-2-task-7-adaptive-ensemble-*.md``
  (paths are relative to this evidence directory; the report is two levels up
  at ``implementation/part-2-task-7-...md``);
* the ensemble fixture files and its ``SHA256SUMS`` (three levels up at
  ``model/fixtures/prospective-2027/ensemble/``), cross-checked against
  ``SHA256SUMS``.

Run from the project root:

    PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-7/finalize_hashes.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
REPORT_NAME = "part-2-task-7-adaptive-ensemble-20261230-213350.md"
REPORT = ROOT / "implementation" / REPORT_NAME
REPORT_KEY = f"../../{REPORT_NAME}"
FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/ensemble"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    hashes_path = OUT / "artifact-hashes.json"
    hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
    # 1. Verify every recorded evidence-dir file still matches.  ``handoff.md``
    # and this finalizer are refreshed by this step, so they are checked
    # after their own entries are updated below rather than before.
    refreshed = {"handoff.md", "finalize_hashes.py"}
    for key, info in sorted(hashes.items()):
        if key.startswith("..") or key in refreshed:
            continue
        path = OUT / key
        if not path.exists():
            raise SystemExit(f"recorded artifact missing: {key}")
        actual = sha256_file(path)
        if actual != info["sha256"]:
            raise SystemExit(f"recorded artifact changed: {key}")
    # 2. Report + handoff (paths relative to this evidence directory).
    assert REPORT.exists(), REPORT
    assert (OUT / "handoff.md").exists()
    hashes[REPORT_KEY] = {
        "bytes": REPORT.stat().st_size,
        "sha256": sha256_file(REPORT),
    }
    hashes["handoff.md"] = {
        "bytes": (OUT / "handoff.md").stat().st_size,
        "sha256": sha256_file(OUT / "handoff.md"),
    }
    hashes["finalize_hashes.py"] = {
        "bytes": (OUT / "finalize_hashes.py").stat().st_size,
        "sha256": sha256_file(OUT / "finalize_hashes.py"),
    }
    # 3. Fixture files cross-checked against SHA256SUMS.
    sums_path = FIXTURE_DIR / "SHA256SUMS"
    listed = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        listed[rel.strip()] = digest.strip()
    fixture_files = {
        str(path.relative_to(FIXTURE_DIR))
        for path in FIXTURE_DIR.rglob("*") if path.is_file()}
    fixture_files.discard("SHA256SUMS")
    if fixture_files != set(listed):
        raise SystemExit(
            "fixture SHA256SUMS does not cover the fixture directory: "
            f"missing={sorted(fixture_files - set(listed))} "
            f"extra={sorted(set(listed) - fixture_files)}")
    for rel, digest in sorted(listed.items()):
        path = FIXTURE_DIR / rel
        actual = sha256_file(path)
        if actual != digest:
            raise SystemExit(f"fixture SHA256SUMS mismatch: {rel}")
        hashes[f"../../../model/fixtures/prospective-2027/ensemble/{rel}"] = {
            "bytes": path.stat().st_size,
            "sha256": actual,
        }
    hashes["../../../model/fixtures/prospective-2027/ensemble/SHA256SUMS"] = {
        "bytes": sums_path.stat().st_size,
        "sha256": sha256_file(sums_path),
    }
    hashes_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    resolved_report = (OUT / REPORT_KEY).resolve()
    assert resolved_report == REPORT.resolve(), (resolved_report, REPORT)
    print(f"artifact-hashes.json finalized: {len(hashes)} entries")
    print(f"  report key {REPORT_KEY!r} -> {resolved_report}")
    print(f"  handoff sha256 {hashes['handoff.md']['sha256']}")
    print(f"  report  sha256 {hashes[REPORT_KEY]['sha256']}")
    print(f"  fixture files {len(listed)} + SHA256SUMS verified")


if __name__ == "__main__":
    main()
