#!/usr/bin/env python3
"""Write and verify the Part II Task 3 evidence hash manifest.

Fills ``hashes.json`` (including the final report hash) and an evidence
``SHA256SUMS`` after evidence, handoff and report exist.  Run from the project
root:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      implementation/prospective-2027/part-2-task-3-absence/finalize_artifacts.py

Use ``--check`` to verify the existing hashes.json against file bytes without
writing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_absence as ca  # noqa: E402

EVIDENCE = Path(__file__).resolve().parent
EVIDENCE_REL = "implementation/prospective-2027/part-2-task-3-absence"
FIXTURE_REL = "model/fixtures/prospective-2027/absence"

PINNED_INPUTS = {
    "implementation/prospective-2027/part-2-task-4/fit/cases.jsonl": "ca3f0da46d23287ea917846bce8556a6686b24c360b237444acf03090d2fae57",
    "implementation/prospective-2027/part-2-task-4/fit/base.npz": "7675e0a754f9f09baee8f9219121c86eabad652353f6c0f40239c1035f4babe1",
    "implementation/prospective-2027/part-2-task-4/fit/profiles.jsonl": "c7916caad415e6a7dc492676160e11662102070a5893730d80ea95a8661ec2f4",
    "implementation/prospective-2027/part-2-task-4/confirmation_late/cases.jsonl": "52b857020586a7d0b6972a6061b49bf255cea4c1b0c5ce9463052e0968ac18cf",
    "implementation/prospective-2027/part-2-task-4/confirmation_late/base.npz": "3b176fb0a15533f245d6f690981feee9c2de58c963e9e404c6e5d8afed17f154",
    "implementation/prospective-2027/part-2-task-4/confirmation_late/profiles.jsonl": "21f359b0a4d27a2a017250d368e1ede5bcb5ce63d1c67f3ec086ec7255a4c4fc",
    "implementation/prospective-2027/part-2-task-4/diagnostic_repeat/cases.jsonl": "e6a5fe656ce46e2c3dbd2790090acca7e1ab121176053c9bee3939133b4df3fb",
    "implementation/prospective-2027/part-2-task-4/diagnostic_repeat/base.npz": "8a93eb1827165f7c5653041d8d37e5765d2915e4d2ebd3e4631c807997d4c630",
    "implementation/prospective-2027/part-2-task-4/diagnostic_repeat/profiles.jsonl": "0adaf998c2608b77343b4afe09956b13014cb4442fe17c0fdc3c0ea3652367ce",
    "implementation/evaluation-run-20261230/online-role-updates/case-manifest/cases.jsonl.gz": "9017aaee489dff2e3253037599007059d79e1501b5428fe5e222e3381959f9d0",
    "implementation/evaluation-run-20261230/online-role-updates/case-manifest/outcomes.jsonl.gz": "0aadce05137f3a51799340d0d578507d85fbe1b83987aeffa6e6615d296de5e4",
    "implementation/evaluation-run-20261230/online-role-updates/case-manifest/episodes.jsonl.gz": "2b0e86888fcac7bbeb85ebe42ddebe3d3185a87dffcb670ebfbfe4839c766cc0",
    "implementation/prospective-2027/part-2-task-5/case-meta.json": "29db6aaeed6fcc7a75cfd7d91d2c5e9ddf828bec71e3ff2b8a0acce4f8fcbde8",
    "implementation/prospective-2027/part-2-task-5/cases.jsonl": "3aece063cc5a1c006618cb93a65a007e1dee822d051bf38c4f7f1e6ccc5e4afe",
    "implementation/prospective-2027/part-2-task-5/predictions.npz": "9d6fa5b6e5b3d1456d9aa85a9b7a666d622f6146d9567e5d8ac0ec3dede7245e",
    "implementation/prospective-2027/part-2-task-5/outcomes.jsonl": "7ec61be5a9a3dc799107e26241641d6e97cfe69bf32affb2591ebfcd1b14ed1d",
}

CODE_REL = [
    "model/challenger_absence.py",
    "tests/test_challenger_absence.py",
    "model/test_challenger_absence.py",
    f"{EVIDENCE_REL}/predeclaration.json",
    f"{EVIDENCE_REL}/predeclaration.md",
    f"{EVIDENCE_REL}/fit-probe.json",
    f"{EVIDENCE_REL}/fit_probe.py",
    f"{EVIDENCE_REL}/run_diagnostic.py",
    f"{EVIDENCE_REL}/evaluate_gates.py",
    f"{EVIDENCE_REL}/finalize_artifacts.py",
    f"{EVIDENCE_REL}/fit.json",
    f"{EVIDENCE_REL}/cohort-summary.json",
    f"{EVIDENCE_REL}/evaluation-confirmation_late.json",
    f"{EVIDENCE_REL}/evaluation-diagnostic_repeat.json",
    f"{EVIDENCE_REL}/timing-audit.json",
    f"{EVIDENCE_REL}/decision.json",
    f"{EVIDENCE_REL}/run-metadata.json",
    f"{EVIDENCE_REL}/scorecard-tables.md",
    f"{EVIDENCE_REL}/handoff.md",
]
FIXTURE_FILES = [
    "README.md",
    "apply-example.json",
    "build_fixtures.py",
    "cases.json",
    "fit-example.json",
    "manifest.json",
    "SHA256SUMS",
]
EVIDENCE_FILES = [
    "predeclaration.json",
    "predeclaration.md",
    "fit-probe.json",
    "fit_probe.py",
    "run_diagnostic.py",
    "evaluate_gates.py",
    "finalize_artifacts.py",
    "fit.json",
    "cohort-summary.json",
    "evaluation-confirmation_late.json",
    "evaluation-diagnostic_repeat.json",
    "timing-audit.json",
    "decision.json",
    "run-metadata.json",
    "scorecard-tables.md",
    "handoff.md",
]


def _hash(rel: str) -> str:
    return ca.sha256_file(ROOT / rel)


def _find_report() -> str:
    reports = sorted((ROOT / "implementation").glob(
        "part-2-task-3-absence-redistribution-*.md"))
    if not reports:
        raise FileNotFoundError(
            "report implementation/part-2-task-3-absence-redistribution-<UTC>.md not found")
    if len(reports) > 1:
        raise RuntimeError(f"multiple absence reports found: {reports}")
    return reports[0].relative_to(ROOT).as_posix()


def build_manifest(report_rel: str) -> dict:
    inputs = {}
    for rel, expected in PINNED_INPUTS.items():
        actual = _hash(rel)
        inputs[rel] = {"expected": expected, "actual": actual,
                       "ok": actual == expected}
    code = {}
    for rel in CODE_REL:
        if (ROOT / rel).exists():
            code[rel] = _hash(rel)
    fixture = {f"{FIXTURE_REL}/{name}": _hash(f"{FIXTURE_REL}/{name}")
               for name in FIXTURE_FILES}
    evidence = {f"{EVIDENCE_REL}/{name}": _hash(f"{EVIDENCE_REL}/{name}")
                for name in EVIDENCE_FILES}
    report = {report_rel: _hash(report_rel)}
    digest_payload = {
        "inputs": {rel: row["actual"] for rel, row in inputs.items()},
        "code": code, "fixtures": fixture, "evidence": evidence,
        "report": report,
        "predeclaration": _hash(f"{EVIDENCE_REL}/predeclaration.json"),
    }
    digest = hashlib.sha256(json.dumps(
        digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "schemaVersion": "part-2-task-3-absence-hashes-1",
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baselineCommit": "c6a4104f6aae1accc4d4d7bdbb517d0a66dafe6f",
        "evidenceRole": "retrospective_diagnostic",
        "activationAllowed": False,
        "hashAlgorithm": "sha256-raw-file-bytes",
        "root": "project root",
        "predeclaration": {
            "path": f"{EVIDENCE_REL}/predeclaration.json",
            "sha256": _hash(f"{EVIDENCE_REL}/predeclaration.json"),
            "createdAtUtc": json.loads(
                (ROOT / EVIDENCE_REL / "predeclaration.json").read_text())["createdAtUtc"],
        },
        "report": {"path": report_rel, "sha256": report[report_rel]},
        "inputs": inputs,
        "code": code,
        "fixtures": fixture,
        "evidence": evidence,
        "artifactDigest": digest,
    }


def write_sha256sums(manifest: dict) -> None:
    entries = {}
    for group in ("inputs", "code", "fixtures", "evidence"):
        for rel, value in manifest[group].items():
            digest = value["actual"] if isinstance(value, dict) else value
            entries[rel] = digest
    entries[manifest["report"]["path"]] = manifest["report"]["sha256"]
    lines = ["# paths relative to the project root"]
    for rel in sorted(entries):
        lines.append(f"{entries[rel]}  {rel}")
    (EVIDENCE / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(manifest: dict) -> dict:
    problems = []
    checks = {}
    for group in ("inputs", "code", "fixtures", "evidence"):
        for rel, value in manifest[group].items():
            expected = value["actual"] if isinstance(value, dict) else value
            actual = _hash(rel)
            ok = actual == expected
            checks[rel] = ok
            if not ok:
                problems.append({"path": rel, "expected": expected, "actual": actual})
    report_rel = manifest["report"]["path"]
    report_actual = _hash(report_rel)
    report_ok = report_actual == manifest["report"]["sha256"]
    checks[report_rel] = report_ok
    if not report_ok:
        problems.append({"path": report_rel, "expected": manifest["report"]["sha256"],
                         "actual": report_actual})
    for rel, row in manifest["inputs"].items():
        if not row["ok"]:
            problems.append({"path": rel, "reason": "pinned input mismatch",
                             "expected": row["expected"], "actual": row["actual"]})
    if manifest["predeclaration"]["sha256"] != _hash(manifest["predeclaration"]["path"]):
        problems.append({"path": manifest["predeclaration"]["path"],
                         "reason": "predeclaration hash mismatch"})
    verification = {
        "checked": len(checks),
        "failed": [rel for rel, ok in checks.items() if not ok],
        "problems": problems,
        "ok": not problems,
        "verifiedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest["verification"] = verification
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", help="report path relative to project root")
    parser.add_argument("--check", action="store_true",
                        help="verify existing hashes.json without writing")
    args = parser.parse_args()
    if args.check:
        manifest = json.loads((EVIDENCE / "hashes.json").read_text(encoding="utf-8"))
        verification = verify(manifest)
        print(json.dumps(verification, indent=2))
        raise SystemExit(0 if verification["ok"] else 1)
    report_rel = args.report or _find_report()
    manifest = build_manifest(report_rel)
    (EVIDENCE / "hashes.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    write_sha256sums(manifest)
    # Re-read from disk and verify bytes after writing.
    reloaded = json.loads((EVIDENCE / "hashes.json").read_text(encoding="utf-8"))
    verification = verify(reloaded)
    reloaded["verification"] = verification
    (EVIDENCE / "hashes.json").write_text(
        json.dumps(reloaded, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "written": str(EVIDENCE / "hashes.json"),
        "report": report_rel,
        "reportSha256": reloaded["report"]["sha256"],
        "artifactDigest": reloaded["artifactDigest"],
        "verification": verification,
    }, indent=2))
    raise SystemExit(0 if verification["ok"] else 1)


if __name__ == "__main__":
    main()
