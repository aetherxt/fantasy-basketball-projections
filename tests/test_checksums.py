"""Regression tests for raw-file vs canonical-JSON checksum semantics."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import checksums, replay_origin


PRE_DECLARATION = {
    "criteriaVersion": "test-checksum-semantics-1",
    "frozenAt": "2026-12-20T00:00:00Z",
    "splits": {
        "train": {"from": "2025-10-21", "to": "2025-12-31"},
        "development": {"from": "2026-10-01", "to": "2026-11-30"},
        "holdout": {"from": "2026-12-01", "to": "2026-12-15"},
    },
    "sampling": {"maxCases": 100, "rule": "sha256"},
    "leadOrigins": ["target_date_minus_1d_noon_utc"],
    "seed": 20261220,
    "metrics": ["crps", "meanStrictBeatBrier"],
    "gate": {"rule": "strictly lower CRPS and beat Brier"},
}
T5_PREDECLARATION_NAME = (
    "part-1-task-5-replay-audit-predeclaration-20261220-043607.json")
T5_RAW_SHA256 = (
    "5c03656bf45f66cac26886731f5f61e332376fbf0a0223c1bb74169b60d628ab")
T5_CANONICAL_SHA256 = (
    "0e5abc8660a362f48015f9dab61001ce462901769c11fb4a29c5946ad5f424c3")


def _run_cli(*args, cwd=None):
    repo_root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-m", "fantasy_projections.checksums", *args],
        cwd=str(cwd or repo_root), capture_output=True, text=True, env=os.environ.copy())


class ChecksumSemanticsTest(unittest.TestCase):
    def test_raw_and_canonical_differ_and_are_invariant_or_sensitive(self):
        value = {"b": [1, 2, {"z": "é"}], "a": "text"}
        with TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.json"
            second = Path(tmp) / "second.json"
            first.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
            # Different whitespace and key order, same parsed JSON value.
            second.write_text(
                '{"a":"text","b":[1,2,{"z":"é"}]}', encoding="utf-8")
            raw_first = hashlib.sha256(first.read_bytes()).hexdigest()
            expected_canonical = replay_origin.canonical_sha256(value)
            self.assertEqual(checksums.raw_file_sha256(first), raw_first)
            self.assertNotEqual(raw_first, expected_canonical)
            self.assertEqual(
                checksums.canonical_file_sha256(first), expected_canonical)
            self.assertEqual(
                checksums.canonical_json_sha256(value), expected_canonical)
            # Canonical digest is whitespace/key-order invariant; raw is not.
            self.assertNotEqual(
                checksums.raw_file_sha256(first), checksums.raw_file_sha256(second))
            self.assertEqual(
                checksums.canonical_file_sha256(second), expected_canonical)
            inspected = checksums.inspect_file(first)
            self.assertEqual(inspected["rawFileSha256"], raw_first)
            self.assertEqual(
                inspected["canonicalJsonSha256"], expected_canonical)
            self.assertEqual(
                inspected["semantics"][checksums.RAW_FILE_SEMANTICS], raw_first)
            self.assertEqual(
                inspected["semantics"][checksums.CANONICAL_JSON_SEMANTICS],
                expected_canonical)
            self.assertTrue(inspected["semanticsDiffer"])

    def test_predeclaration_loader_uses_canonical_sidecar_and_rejects_bad_hashes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            # Pretty-printed, insertion order differs from canonical sorted order.
            path.write_text(
                json.dumps(PRE_DECLARATION, indent=4) + "\n", encoding="utf-8")
            canonical = replay_origin.canonical_sha256(PRE_DECLARATION)
            raw = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertNotEqual(raw, canonical)
            sidecar = Path(str(path) + ".sha256")
            sidecar.write_text(canonical + "\n", encoding="utf-8")

            # Canonical sidecar passes both the production loader and our CLI/API.
            self.assertEqual(
                replay_origin.load_predeclaration(path)["seed"], 20261220)
            ok = checksums.require_valid_checksum(
                path, mode="canonical", sidecar=sidecar)
            self.assertTrue(ok["ok"])

            # Comparing the canonical sidecar to raw bytes (the false-alarm
            # mistake) must fail and identify the wrong semantics.
            with self.assertRaises(checksums.ChecksumMismatchError) as caught:
                checksums.require_valid_checksum(
                    path, mode="raw", sidecar=sidecar)
            self.assertEqual(
                caught.exception.result["reason"], "MISMATCH_WRONG_SEMANTICS")
            self.assertTrue(caught.exception.result["wrongSemanticsMatch"])
            raw_result = checksums.verify_file_checksum(
                path, mode="raw", sidecar=sidecar)
            self.assertFalse(raw_result["ok"])
            self.assertEqual(
                raw_result["otherSemantics"]["digest"], canonical)

            # A raw-byte sidecar verifies in raw mode but fails canonical mode.
            sidecar.write_text(raw + "\n", encoding="utf-8")
            self.assertTrue(checksums.verify_file_checksum(
                path, mode="raw", sidecar=sidecar)["ok"])
            canonical_result = checksums.verify_file_checksum(
                path, mode="canonical", sidecar=sidecar)
            self.assertFalse(canonical_result["ok"])
            self.assertEqual(
                canonical_result["reason"], "MISMATCH_WRONG_SEMANTICS")

            # Deliberately invalid canonical sidecar must fail both APIs.
            sidecar.write_text("0" * 64 + "\n", encoding="utf-8")
            self.assertFalse(checksums.verify_file_checksum(
                path, mode="canonical", sidecar=sidecar)["ok"])
            with self.assertRaises(checksums.ChecksumMismatchError):
                checksums.require_valid_checksum(
                    path, mode="canonical", sidecar=sidecar)
            with self.assertRaises(ValueError):
                replay_origin.load_predeclaration(path)

            # Content change invalidates the previously valid canonical digest.
            sidecar.write_text(canonical + "\n", encoding="utf-8")
            changed = json.loads(path.read_text(encoding="utf-8"))
            changed["seed"] = 20261221
            path.write_text(json.dumps(changed, indent=4), encoding="utf-8")
            self.assertFalse(checksums.verify_file_checksum(
                path, mode="canonical", sidecar=sidecar)["ok"])
            self.assertFalse(checksums.verify_file_checksum(
                path, mode="raw", sidecar=sidecar)["ok"])
            with self.assertRaises(ValueError):
                replay_origin.load_predeclaration(path)

    def test_deliberate_invalid_raw_and_canonical_hashes_fail(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "payload.json"
            path.write_text(json.dumps({"value": 1}, indent=2), encoding="utf-8")
            raw = checksums.raw_file_sha256(path)
            canonical = checksums.canonical_file_sha256(path)
            for mode, good, bad in (
                    ("raw", raw, "0" * 64),
                    ("canonical", canonical, "f" * 64)):
                self.assertTrue(checksums.verify_file_checksum(
                    path, mode=mode, expected=good)["ok"])
                result = checksums.verify_file_checksum(
                    path, mode=mode, expected=bad)
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason"], "MISMATCH")
                with self.assertRaises(checksums.ChecksumMismatchError):
                    checksums.require_valid_checksum(
                        path, mode=mode, expected=bad)
            # Swapped expectations (raw digest in canonical mode and vice versa).
            swapped = checksums.verify_file_checksum(
                path, mode="canonical", expected=raw)
            self.assertFalse(swapped["ok"])
            self.assertEqual(swapped["reason"], "MISMATCH_WRONG_SEMANTICS")
            swapped = checksums.verify_file_checksum(
                path, mode="raw", expected=canonical)
            self.assertFalse(swapped["ok"])
            self.assertEqual(swapped["reason"], "MISMATCH_WRONG_SEMANTICS")
            # Malformed expected digests are rejected, not treated as mismatch.
            for bad_expected in ("", "abc", "g" * 64, "0" * 63):
                with self.assertRaises(ValueError):
                    checksums.verify_file_checksum(
                        path, mode="raw", expected=bad_expected)
            with self.assertRaises(ValueError):
                checksums.verify_file_checksum(path, mode="raw")

    def test_manifest_self_hash_uses_canonical_without_manifest_field(self):
        unsigned = {
            "artifactContractVersion": "part2-task1-artifact-1",
            "candidateId": "test",
            "files": {"payload.json": "abc"},
        }
        self_hash = replay_origin.canonical_sha256(unsigned)
        manifest = dict(unsigned, manifestSha256=self_hash)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifact_manifest.json"
            path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            self.assertNotEqual(
                checksums.canonical_file_sha256(path), self_hash)
            self.assertEqual(
                checksums.canonical_file_sha256(
                    path, exclude_top_level_keys=("manifestSha256",)),
                self_hash)
            result = checksums.verify_file_checksum(
                path, mode="canonical", expected=self_hash,
                exclude_top_level_keys=["manifestSha256"])
            self.assertTrue(result["ok"])
            self.assertFalse(checksums.verify_file_checksum(
                path, mode="canonical", expected=self_hash)["ok"])

    def test_sidecar_formats_and_malformed_inputs(self):
        digest = "a" * 64
        self.assertEqual(
            checksums.parse_sidecar_text(digest + "\n"),
            {"digest": digest, "format": "plain", "filename": None})
        self.assertEqual(
            checksums.parse_sidecar_text(digest.upper() + "  file.json\n"),
            {"digest": digest, "format": "sha256sum", "filename": "file.json"})
        self.assertEqual(
            checksums.parse_sidecar_text(digest + " *file.json"),
            {"digest": digest, "format": "sha256sum", "filename": "file.json"})
        self.assertEqual(
            checksums.parse_sidecar_text(
                json.dumps({"sha256": digest, "filename": "x.json"})),
            {"digest": digest, "format": "json", "filename": "x.json"})
        for bad in (
                "", "   \n", "abc", "g" * 64, digest + "\n" + "b" * 64,
                '{"sha256": "abc"}', '{"filename": "x.json"}', "{not json"):
            with self.assertRaises(ValueError):
                checksums.parse_sidecar_text(bad)

    def test_strict_json_and_non_json_handling(self):
        with TemporaryDirectory() as tmp:
            nan_file = Path(tmp) / "nan.json"
            nan_file.write_text('{"value": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                checksums.canonical_file_sha256(nan_file)
            inspected = checksums.inspect_file(nan_file)
            self.assertIsNone(inspected["canonicalJsonSha256"])
            self.assertIn("canonicalError", inspected)
            self.assertEqual(
                inspected["rawFileSha256"],
                hashlib.sha256(nan_file.read_bytes()).hexdigest())
            text_file = Path(tmp) / "plain.txt"
            text_file.write_text("not json\n", encoding="utf-8")
            self.assertTrue(checksums.verify_file_checksum(
                text_file, mode="raw",
                expected=hashlib.sha256(text_file.read_bytes()).hexdigest())["ok"])
            with self.assertRaises(ValueError):
                checksums.canonical_file_sha256(text_file)
            with self.assertRaises((OSError, ValueError)):
                checksums.canonical_file_sha256(
                    Path(tmp) / "missing.json")

    def test_cli_raw_canonical_inspect_and_verify_exit_codes(self):
        value = {"z": 1, "a": [2, 3]}
        raw = hashlib.sha256(
            (json.dumps(value, indent=2) + "\n").encode()).hexdigest()
        canonical = replay_origin.canonical_sha256(value)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
            sidecar = Path(tmp) / "data.json.sha256"

            proc = _run_cli("raw", str(path))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["sha256"], raw)
            proc = _run_cli("canonical", str(path))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["sha256"], canonical)
            proc = _run_cli("inspect", str(path))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            inspected = json.loads(proc.stdout)
            self.assertEqual(inspected["rawFileSha256"], raw)
            self.assertEqual(inspected["canonicalJsonSha256"], canonical)

            sidecar.write_text(canonical + "\n", encoding="utf-8")
            proc = _run_cli("verify", str(path), "--mode", "canonical",
                            "--sidecar", str(sidecar))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json.loads(proc.stdout)["ok"])
            # Raw mode against canonical sidecar fails with exit 1.
            proc = _run_cli("verify", str(path), "--mode", "raw",
                            "--sidecar", str(sidecar))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            result = json.loads(proc.stdout)
            self.assertFalse(result["ok"])
            self.assertEqual(result["reason"], "MISMATCH_WRONG_SEMANTICS")
            # Deliberate invalid expected digests fail with exit 1 in both modes.
            proc = _run_cli("verify", str(path), "--mode", "raw",
                            "--expected", "0" * 64)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertFalse(json.loads(proc.stdout)["ok"])
            proc = _run_cli("verify", str(path), "--mode", "canonical",
                            "--expected", "0" * 64)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertFalse(json.loads(proc.stdout)["ok"])
            # Invalid input (missing file / malformed sidecar) exits 2.
            proc = _run_cli("verify", str(Path(tmp) / "missing.json"),
                            "--mode", "raw", "--expected", "0" * 64)
            self.assertEqual(proc.returncode, 2)
            sidecar.write_text("not-a-digest\n", encoding="utf-8")
            proc = _run_cli("verify", str(path), "--mode", "canonical",
                            "--sidecar", str(sidecar))
            self.assertEqual(proc.returncode, 2)

    def test_import_does_not_load_optional_ml_modules(self):
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-c",
             "import sys; import fantasy_projections.checksums; "
             "loaded = sorted(m for m in sys.modules "
             "if m.startswith('fantasy_projections.ml')); "
             "assert not loaded, loaded; print('ok')"],
            cwd=str(repo_root), capture_output=True, text=True,
            env=os.environ.copy())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "ok")

    def test_frozen_part1_task5_sidecar_if_present(self):
        """Verify the real frozen sidecar when the main/merged repo is present."""
        relative = "implementation/" + T5_PREDECLARATION_NAME
        target = None
        for base in Path(__file__).resolve().parents:
            candidate = base / relative
            if candidate.exists():
                target = candidate
                break
        if target is None:
            self.skipTest("frozen Part I task 5 predeclaration not present")
        sidecar = Path(str(target) + ".sha256")
        raw = checksums.raw_file_sha256(target)
        canonical = checksums.canonical_file_sha256(target)
        self.assertEqual(raw, T5_RAW_SHA256)
        self.assertEqual(canonical, T5_CANONICAL_SHA256)
        self.assertEqual(sidecar.read_text(encoding="utf-8").strip(), canonical)
        self.assertTrue(checksums.verify_file_checksum(
            target, mode="canonical", sidecar=sidecar)["ok"])
        self.assertFalse(checksums.verify_file_checksum(
            target, mode="raw", sidecar=sidecar)["ok"])
        self.assertEqual(
            replay_origin.load_predeclaration(target)["criteriaVersion"],
            "part1-task5-origin-replay-rolling-audit-1")


if __name__ == "__main__":
    unittest.main()
