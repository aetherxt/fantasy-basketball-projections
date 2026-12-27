"""Regression tests for C07 fixture/manifest integrity and A09c regeneration."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from . import checksums
from . import fixture_integrity as fi


ROOT = Path(__file__).resolve().parent.parent
A09C_SOURCE = ROOT / "fantasy_projections" / "fixtures" / "a09c"
OLD_STALE_CONTRACT_DIGEST = (
    "03e31473ccacac484eaa2fae6e3a8c5d49c4ab98120d79ec2da5a12c7bf145c6")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _copy_a09c_project(tmp):
    root = Path(tmp) / "project"
    target = root / fi.A09C_REL_DIR
    shutil.copytree(A09C_SOURCE, target)
    # Ensure a clean current fixture even if the source package is stale in a
    # developer tree; the test checks the fixture package copied into temp.
    return root, target


def _rewrite_checksum(fixture_dir, name, digest):
    path = fixture_dir / "SHA256SUMS"
    lines = path.read_text(encoding="utf-8").splitlines()
    updated = []
    replaced = False
    for line in lines:
        parts = line.split(None, 1)
        listed = parts[1].strip() if len(parts) == 2 else ""
        if listed.startswith("*"):
            listed = listed[1:].strip()
        if listed == name:
            updated.append(f"{digest}  {name}")
            replaced = True
        else:
            updated.append(line)
    if not replaced:
        updated.append(f"{digest}  {name}")
    path.write_text("\n".join(updated) + "\n", encoding="utf-8")


class LiveProjectFixtureIntegrityTests(unittest.TestCase):
    def test_a09c_fixture_matches_builder_and_checksum_manifest(self):
        report = fi.verify_a09c_fixture(ROOT)
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["problemCodes"], [])
        self.assertTrue(report["checksumMatch"])
        self.assertEqual(report["listedSha256"], report["contractSha256"])
        manifest = report["checksumManifest"]
        self.assertTrue(manifest["ok"], manifest["problems"])
        self.assertTrue(manifest["rootRelative"] is False)
        self.assertEqual(manifest["unlisted"], [])
        self.assertEqual(manifest["missing"], [])
        self.assertEqual(manifest["mismatched"], [])
        builder = report["builder"]
        self.assertEqual(builder["generatorParams"], fi.A09C_GENERATOR_PARAMS)
        self.assertTrue(builder["syntheticOnly"])
        self.assertTrue(builder["notRealEvidence"])
        self.assertTrue(builder["notRealOof"])
        self.assertEqual(
            builder["evidenceKind"], "synthetic_fixture_only_not_real_oof")
        self.assertEqual(builder["schemaVersion"],
                         "a09c-synthetic-fold-contract-1")
        self.assertEqual(builder["builderContentSha256"],
                         builder["recomputedBuilderContentSha256"])
        self.assertEqual(builder["exposureFixturesContentSha256"],
                         builder["recomputedExposureFixturesContentSha256"])
        self.assertEqual(builder["fixtureMetadataSeed"], 9090)
        self.assertEqual(builder["counts"]["caseCount"], 186)
        self.assertEqual(builder["counts"]["outcomeCount"], 62)
        # Persisted bytes exactly equal deterministic builder output.
        self.assertEqual(report["contractSha256"],
                         builder["expectedContractSha256"])

    def test_project_manifests_sidecars_and_historical_exclusions(self):
        report = fi.verify_project(ROOT)
        self.assertTrue(report["ok"], report["problems"])
        self.assertTrue(report["a09c"]["ok"])
        self.assertGreaterEqual(report["counts"]["sha256sumManifests"], 16)
        self.assertTrue(all(item["ok"] for item in report["sha256sumManifests"]))
        self.assertGreaterEqual(report["counts"]["sidecars"], 15)
        self.assertTrue(all(item["ok"] for item in report["sidecars"]))
        canonical = [
            item for item in report["sidecars"]
            if item["relativePath"] in fi.CANONICAL_SIDECARS]
        self.assertEqual(len(canonical), 1)
        self.assertEqual(canonical[0]["mode"], "canonical")
        self.assertTrue(canonical[0]["ok"])
        self.assertTrue(all(item["ok"] for item in report["jsonManifests"]))
        excluded_paths = {
            item["path"] for item in report["historicalExclusions"]}
        for historical in fi.HISTORICAL_SOURCE_MANIFESTS:
            if (ROOT / historical).exists():
                self.assertIn(historical, excluded_paths)
        for item in report["historicalExclusions"]:
            self.assertIn("liveSourceComparison", item)
            self.assertIn("context", item)
            self.assertTrue(
                item["liveSourceComparison"].startswith("excluded"))
        root_relative = [
            item for item in report["sha256sumManifests"]
            if item["rootRelative"]]
        for item in root_relative:
            self.assertEqual(
                item["rootBasis"]["kind"], "documented_root_relative")
            self.assertTrue(item["rootBasis"]["documentedIn"])
        a03a = next(
            item for item in report["jsonManifests"]
            if item["manifestPath"].endswith("export_manifest.json"))
        self.assertEqual(len(a03a["historicalReferences"]), 3)
        for reference in a03a["historicalReferences"]:
            self.assertEqual(
                reference["liveSourceComparison"],
                "excluded_historical_archive_context")
            self.assertIn("inventory.json", reference["archiveContext"])


class A09cRegenerationTests(unittest.TestCase):
    def test_stale_checksum_fails_explicitly_and_regeneration_repairs_manifest(self):
        with tempfile.TemporaryDirectory(prefix="c07-a09c-stale-") as tmp:
            root, fixture_dir = _copy_a09c_project(tmp)
            contract_path = fixture_dir / fi.A09C_CONTRACT_NAME
            original_contract = contract_path.read_bytes()
            original_readme = (fixture_dir / fi.A09C_README_NAME).read_bytes()
            _rewrite_checksum(
                fixture_dir, fi.A09C_CONTRACT_NAME, OLD_STALE_CONTRACT_DIGEST)
            stale_manifest = (fixture_dir / "SHA256SUMS").read_bytes()

            report = fi.verify_a09c_fixture(root, validate_builder=False)
            self.assertFalse(report["ok"])
            self.assertIn("stale_fixture_checksum", report["problemCodes"])
            self.assertFalse(report["checksumMatch"])
            self.assertEqual(report["listedSha256"], OLD_STALE_CONTRACT_DIGEST)
            self.assertEqual(report["contractSha256"], _sha(contract_path))

            dry = fi.regenerate_a09c_fixture(root, write=False)
            self.assertFalse(dry["ok"])
            self.assertTrue(dry["needsRegeneration"])
            self.assertFalse(dry["contractBytesChanged"])
            self.assertTrue(dry["checksumChanged"])
            self.assertEqual(contract_path.read_bytes(), original_contract)
            self.assertEqual((fixture_dir / "SHA256SUMS").read_bytes(),
                             stale_manifest)

            written = fi.regenerate_a09c_fixture(root, write=True)
            self.assertTrue(written["ok"], written["problems"])
            self.assertTrue(written["after"]["ok"])
            self.assertFalse(written["contractBytesChanged"])
            self.assertTrue(written["checksumChanged"])
            self.assertEqual(written["changedFiles"], ["SHA256SUMS"])
            self.assertEqual(
                written["oldListedSha256"], OLD_STALE_CONTRACT_DIGEST)
            self.assertEqual(
                written["newListedSha256"], written["newContractSha256"])
            self.assertEqual(contract_path.read_bytes(), original_contract)
            self.assertEqual(
                (fixture_dir / fi.A09C_README_NAME).read_bytes(),
                original_readme)
            # README entry preserved exactly, only the contract digest changed.
            old_lines = stale_manifest.decode("utf-8").splitlines()
            new_lines = (fixture_dir / "SHA256SUMS").read_text(
                encoding="utf-8").splitlines()
            self.assertEqual(len(old_lines), len(new_lines))
            for old_line, new_line in zip(old_lines, new_lines):
                if old_line.endswith("  " + fi.A09C_CONTRACT_NAME):
                    self.assertEqual(
                        new_line, f"{written['newContractSha256']}  "
                        f"{fi.A09C_CONTRACT_NAME}")
                else:
                    self.assertEqual(old_line, new_line)
            checked = fi.verify_a09c_fixture(root)
            self.assertTrue(checked["ok"], checked["problems"])

    def test_builder_stale_fixture_content_is_replaced_not_blessed(self):
        with tempfile.TemporaryDirectory(prefix="c07-a09c-builder-") as tmp:
            root, fixture_dir = _copy_a09c_project(tmp)
            contract_path = fixture_dir / fi.A09C_CONTRACT_NAME
            tampered = json.loads(contract_path.read_text(encoding="utf-8"))
            tampered["builderContentSha256"] = "0" * 64
            tampered["warning"] = "tampered stale contract bytes"
            tampered["syntheticOnly"] = False
            tampered_bytes = (json.dumps(
                tampered, ensure_ascii=False, sort_keys=True, indent=2)
                + "\n").encode("utf-8")
            contract_path.write_bytes(tampered_bytes)
            _rewrite_checksum(
                fixture_dir, fi.A09C_CONTRACT_NAME,
                hashlib.sha256(tampered_bytes).hexdigest())

            report = fi.verify_a09c_fixture(root)
            self.assertFalse(report["ok"])
            self.assertTrue(report["checksumMatch"])  # checksum matches tamper,
            # but semantic/builder validation must still fail explicitly.
            self.assertIn(
                "fixture_builder_content_mismatch", report["problemCodes"])
            self.assertIn(
                "fixture_bytes_not_canonical_builder_output",
                report["problemCodes"])
            self.assertIn("fixture_semantic_mismatch", report["problemCodes"])

            written = fi.regenerate_a09c_fixture(root, write=True)
            self.assertTrue(written["ok"], written["problems"])
            self.assertTrue(written["contractBytesChanged"])
            self.assertTrue(written["checksumChanged"])
            self.assertEqual(
                sorted(written["changedFiles"]),
                sorted([fi.A09C_CONTRACT_NAME, "SHA256SUMS"]))
            self.assertEqual(
                written["oldContractSha256"],
                hashlib.sha256(tampered_bytes).hexdigest())
            self.assertEqual(
                written["newContractSha256"],
                _sha(contract_path))
            checked = fi.verify_a09c_fixture(root)
            self.assertTrue(checked["ok"], checked["problems"])
            self.assertTrue(checked["checksumMatch"])
            self.assertEqual(checked["listedSha256"], checked["contractSha256"])

    def test_unlisted_and_missing_fixture_files_fail_explicitly(self):
        with tempfile.TemporaryDirectory(prefix="c07-a09c-files-") as tmp:
            root, fixture_dir = _copy_a09c_project(tmp)
            (fixture_dir / "unexpected.txt").write_text("extra\n")
            report = fi.verify_a09c_fixture(root, validate_builder=False)
            self.assertFalse(report["ok"])
            self.assertIn("unlisted_fixture_file", report["problemCodes"])
            self.assertEqual(report["checksumManifest"]["unlisted"],
                             ["unexpected.txt"])
            (fixture_dir / "unexpected.txt").unlink()

            # Remove README: missing listed file and missing package file.
            (fixture_dir / fi.A09C_README_NAME).unlink()
            report = fi.verify_a09c_fixture(root, validate_builder=False)
            self.assertFalse(report["ok"])
            self.assertIn("manifest_entry_missing", report["problemCodes"])
            self.assertIn("fixture_readme_missing", report["problemCodes"])
            self.assertIn("README.md",
                          report["checksumManifest"]["missing"])

            # Manifest missing a required file entry also fails explicitly.
            (fixture_dir / fi.A09C_README_NAME).write_text(
                "republished\n", encoding="utf-8")
            _rewrite_checksum(
                fixture_dir, fi.A09C_README_NAME,
                hashlib.sha256(
                    (fixture_dir / fi.A09C_README_NAME).read_bytes()
                ).hexdigest())
            manifest_lines = (fixture_dir / "SHA256SUMS").read_text(
                encoding="utf-8").splitlines()
            (fixture_dir / "SHA256SUMS").write_text(
                "\n".join(line for line in manifest_lines
                          if not line.endswith("  README.md")) + "\n",
                encoding="utf-8")
            report = fi.verify_a09c_fixture(root, validate_builder=False)
            self.assertFalse(report["ok"])
            self.assertIn("required_manifest_entry_absent",
                          report["problemCodes"])
            self.assertIn("unlisted_fixture_file", report["problemCodes"])

    def test_regeneration_refuses_when_other_manifest_entry_is_stale(self):
        with tempfile.TemporaryDirectory(prefix="c07-a09c-other-") as tmp:
            root, fixture_dir = _copy_a09c_project(tmp)
            readme = fixture_dir / fi.A09C_README_NAME
            readme.write_text(readme.read_text(encoding="utf-8") + "\nchanged\n",
                              encoding="utf-8")
            before_manifest = (fixture_dir / "SHA256SUMS").read_bytes()
            report = fi.regenerate_a09c_fixture(root, write=True)
            self.assertFalse(report["ok"])
            self.assertIn("other_manifest_entry_mismatch",
                          report["problemCodes"])
            self.assertEqual((fixture_dir / "SHA256SUMS").read_bytes(),
                             before_manifest)


class ManifestParserAndRootTests(unittest.TestCase):
    def test_sha256sums_parser_and_verifier_detects_bad_entries(self):
        with tempfile.TemporaryDirectory(prefix="c07-sums-") as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("alpha\n", encoding="utf-8")
            (root / "sub").mkdir()
            (root / "sub" / "b.txt").write_text("beta\n", encoding="utf-8")
            good_a = _sha(root / "a.txt")
            good_b = _sha(root / "sub" / "b.txt")
            sums = root / "SHA256SUMS"
            sums.write_text(
                f"{good_a}  a.txt\n{good_b}  *sub/b.txt\n", encoding="utf-8")
            ok = fi.verify_sha256sums(sums, root=root)
            self.assertTrue(ok["ok"], ok["problems"])
            self.assertEqual(ok["verified"], 2)

            sums.write_text(
                f"{'0' * 64}  a.txt\n"
                f"{good_b}  sub/b.txt\n{good_b}  sub/b.txt\n"
                "not-a-line\n"
                f"{'g' * 64}  a.txt\n"
                f"{good_b}  ../escape.txt\n"
                f"{good_a}  sub/missing.txt\n",
                encoding="utf-8")
            bad = fi.verify_sha256sums(sums, root=root)
            self.assertFalse(bad["ok"])
            codes = [item["code"] for item in bad["problems"]]
            self.assertIn("manifest_entry_mismatch", codes)
            self.assertIn("manifest_entry_missing", codes)
            self.assertIn("malformed_checksum_line", codes)
            self.assertIn("duplicate_checksum_entry", codes)
            self.assertIn("invalid_checksum_digest", codes)
            self.assertIn("invalid_checksum_path", codes)

            sums.write_text(
                f"{good_a}  a.txt\n{good_a}  a.txt\n", encoding="utf-8")
            parsed = fi.parse_sha256sums(sums)
            self.assertEqual(
                [e["code"] for e in parsed["errors"]],
                ["duplicate_checksum_entry"])

            # Absolute paths and traversal are never accepted.
            for bad_name in ("/etc/passwd", "../x", "sub/../../x", ""):
                with self.assertRaises(ValueError):
                    fi._normalize_relative_path(bad_name)

    def test_root_relative_manifest_verifies_from_documented_shared_root(self):
        with tempfile.TemporaryDirectory(prefix="c07-rootrel-") as tmp:
            root = Path(tmp)
            shared = root / (
                "implementation/goal-corrective-b-shared-20261223-041941")
            fixture_dir = shared / "fixtures" / "b03a"
            manifest_dir = shared / "manifest"
            fixture_dir.mkdir(parents=True)
            manifest_dir.mkdir(parents=True)
            (fixture_dir / "a.json").write_text('{"a": 1}\n')
            (manifest_dir / "m.json").write_text('{"m": 1}\n')
            digest_a = _sha(fixture_dir / "a.json")
            digest_m = _sha(manifest_dir / "m.json")
            sums = fixture_dir / "SHA256SUMS"
            sums.write_text(
                f"{digest_a}  fixtures/b03a/a.json\n"
                f"{digest_m}  manifest/m.json\n", encoding="utf-8")
            resolved_root, basis, root_relative = fi.resolve_manifest_root(
                sums, root, fi.parse_sha256sums(sums)["entries"])
            self.assertEqual(resolved_root, shared.resolve())
            self.assertTrue(root_relative)
            self.assertEqual(basis["kind"], "documented_root_relative")
            self.assertTrue(basis["documentedIn"])
            report = fi.verify_sha256sums(
                sums, root=resolved_root, root_basis=basis,
                classification="shared_support")
            self.assertTrue(report["ok"], report["problems"])
            self.assertTrue(report["rootRelative"])
            # Tampering a file at the shared root fails explicitly.
            (fixture_dir / "a.json").write_text('{"a": 2}\n')
            bad = fi.verify_sha256sums(
                sums, root=resolved_root, root_basis=basis,
                classification="shared_support")
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["mismatched"], ["fixtures/b03a/a.json"])

    def test_inferred_shared_root_relative_manifest(self):
        with tempfile.TemporaryDirectory(prefix="c07-rootrel-infer-") as tmp:
            root = Path(tmp)
            shared = root / (
                "implementation/goal-corrective-c-shared-20261223-000000")
            fixture_dir = shared / "fixtures" / "c07"
            fixture_dir.mkdir(parents=True)
            (fixture_dir / "policy.json").write_text('{"c07": true}\n')
            digest = _sha(fixture_dir / "policy.json")
            sums = fixture_dir / "SHA256SUMS"
            sums.write_text(
                f"{digest}  fixtures/c07/policy.json\n", encoding="utf-8")
            resolved_root, basis, root_relative = fi.resolve_manifest_root(
                sums, root, fi.parse_sha256sums(sums)["entries"])
            self.assertEqual(resolved_root, shared.resolve())
            self.assertTrue(root_relative)
            self.assertEqual(basis["kind"],
                             "shared_root_relative_fixture_manifest")
            report = fi.verify_sha256sums(
                sums, root=resolved_root, root_basis=basis,
                classification="shared_support")
            self.assertTrue(report["ok"], report["problems"])

    def test_sidecar_verification_respects_explicit_semantics(self):
        with tempfile.TemporaryDirectory(prefix="c07-sidecars-") as tmp:
            root = Path(tmp)
            impl = root / "implementation"
            impl.mkdir()
            canonical_target = impl / (
                "part-1-task-5-replay-audit-predeclaration-"
                "20261220-043607.json")
            value = {"b": [1, 2], "a": "text"}
            canonical_target.write_text(
                json.dumps(value, indent=2) + "\n", encoding="utf-8")
            canonical = checksums.canonical_file_sha256(canonical_target)
            self.assertNotEqual(canonical, _sha(canonical_target))
            (impl / (canonical_target.name + ".sha256")).write_text(
                canonical + "\n", encoding="utf-8")

            raw_target = impl / "demo.json"
            raw_target.write_text('{"demo": 1}\n', encoding="utf-8")
            raw_digest = _sha(raw_target)
            (impl / "demo.json.sha256").write_text(
                f"{raw_digest}  demo.json\n", encoding="utf-8")

            reports = fi.verify_sidecars(root)
            self.assertEqual(len(reports), 2)
            by_path = {item["relativePath"]: item for item in reports}
            canonical_report = by_path[
                "implementation/" + canonical_target.name + ".sha256"]
            raw_report = by_path["implementation/demo.json.sha256"]
            self.assertTrue(canonical_report["ok"])
            self.assertEqual(canonical_report["mode"], "canonical")
            self.assertTrue(raw_report["ok"])
            self.assertEqual(raw_report["mode"], "raw")

            # Canonical target changed -> fails; raw sidecar would also not hide
            # the mismatch or accept wrong semantics silently.
            canonical_target.write_text(
                json.dumps({"b": [1, 2], "a": "changed"}, indent=2) + "\n",
                encoding="utf-8")
            demo_canonical = checksums.canonical_file_sha256(raw_target)
            self.assertNotEqual(demo_canonical, _sha(raw_target))
            (impl / "demo.json.sha256").write_text(
                demo_canonical + "  demo.json\n", encoding="utf-8")
            reports = {item["relativePath"]: item
                       for item in fi.verify_sidecars(root)}
            self.assertFalse(reports[
                "implementation/" + canonical_target.name + ".sha256"]["ok"])
            self.assertFalse(reports[
                "implementation/demo.json.sha256"]["ok"])
            # Wrong-semantics raw sidecar is diagnosed, not silently accepted.
            self.assertEqual(
                reports["implementation/demo.json.sha256"]["reason"],
                "MISMATCH_WRONG_SEMANTICS")


class SourceManifestVerificationTests(unittest.TestCase):
    def test_verify_live_source_manifest_and_detect_tamper_missing(self):
        with tempfile.TemporaryDirectory(prefix="c07-srcmanifest-") as tmp:
            root = Path(tmp)
            (root / "fantasy_projections").mkdir()
            source = root / "fantasy_projections" / "mod.py"
            source.write_text("VALUE = 1\n", encoding="utf-8")
            support = root / "implementation" / "note.txt"
            support.parent.mkdir()
            support.write_text("support\n", encoding="utf-8")
            source_map = {
                "fantasy_projections/mod.py": {
                    "bytes": source.stat().st_size,
                    "sha256": _sha(source),
                }
            }
            support_map = {
                "implementation/note.txt": {
                    "bytes": support.stat().st_size,
                    "sha256": _sha(support),
                }
            }
            manifest = {
                "schemaVersion": "goal-corrective-integration-source-manifest-1",
                "integration": {
                    "sourceFileCount": 1,
                    "sourceFiles": source_map,
                    "sourceTreeHash": checksums.canonical_json_sha256(
                        source_map),
                    "supportFileCount": 1,
                    "supportFiles": support_map,
                    "supportTreeHash": checksums.canonical_json_sha256(
                        support_map),
                },
            }
            report = fi.verify_source_manifest(manifest, root)
            self.assertTrue(report["ok"], report["problems"])
            self.assertEqual(report["verified"], 2)

            source.write_text("VALUE = 2\n", encoding="utf-8")
            report = fi.verify_source_manifest(manifest, root)
            self.assertFalse(report["ok"])
            self.assertEqual(report["mismatched"],
                             ["fantasy_projections/mod.py"])
            self.assertIn("source_manifest_entry_mismatch",
                          [item["code"] for item in report["problems"]])

            support.unlink()
            report = fi.verify_source_manifest(manifest, root)
            self.assertEqual(report["missing"], ["implementation/note.txt"])
            self.assertIn("source_manifest_entry_missing",
                          [item["code"] for item in report["problems"]])

    def test_live_source_manifest_discovery_skips_history_and_checks_new(self):
        with tempfile.TemporaryDirectory(prefix="c07-live-source-") as tmp:
            root = Path(tmp)
            impl = root / "implementation"
            impl.mkdir()
            source = root / "README.md"
            source.write_text("live readme\n", encoding="utf-8")
            source_map = {
                "README.md": {
                    "bytes": source.stat().st_size,
                    "sha256": _sha(source),
                }
            }
            manifest = {
                "schemaVersion":
                    "goal-corrective-integration-source-manifest-1",
                "integration": {
                    "sourceFileCount": 1,
                    "sourceFiles": source_map,
                    "sourceTreeHash": checksums.canonical_json_sha256(
                        source_map),
                    "supportFileCount": 0,
                    "supportFiles": {},
                    "supportTreeHash": checksums.canonical_json_sha256({}),
                },
            }
            new_manifest = impl / "integration-source-manifest-new.json"
            new_manifest.write_text(json.dumps(manifest), encoding="utf-8")
            # Known historical manifest is skipped from live comparison.
            historical_name = next(iter(fi.HISTORICAL_SOURCE_MANIFESTS))
            historical = root / historical_name
            historical.parent.mkdir(parents=True, exist_ok=True)
            historical.write_text(json.dumps({
                "schemaVersion":
                    "goal-corrective-integration-source-manifest-1",
                "integration": {
                    "sourceFiles": {"deleted_old_file.py": {
                        "bytes": 1, "sha256": "0" * 64}},
                    "supportFiles": {},
                },
            }), encoding="utf-8")
            reports = fi.verify_live_source_manifests(root)
            self.assertEqual([item["manifestPath"] for item in reports],
                             ["implementation/"
                              "integration-source-manifest-new.json"])
            self.assertTrue(reports[0]["ok"], reports[0]["problems"])
            source.write_text("changed\n", encoding="utf-8")
            reports = fi.verify_live_source_manifests(root)
            self.assertFalse(reports[0]["ok"])
            self.assertEqual(reports[0]["mismatched"], ["README.md"])

    def test_new_c07_manifest_writes_json_and_raw_sidecar(self):
        with tempfile.TemporaryDirectory(prefix="c07-manifest-") as tmp:
            root, _fixture_dir = _copy_a09c_project(tmp)
            # Minimal project tree: only the A09c fixture package and no
            # support sidecars is enough for manifest generation.
            output = Path(tmp) / "manifest" / "c07-test.json"
            manifest = fi.build_c07_manifest(
                root,
                generated_at_utc="2026-12-23T00:00:00Z",
                changed_files=[
                    "fantasy_projections/fixtures/a09c/SHA256SUMS"])
            self.assertEqual(manifest["schemaVersion"], fi.MANIFEST_VERSION)
            self.assertTrue(manifest["verification"]["ok"],
                            manifest["verification"]["problems"])
            self.assertEqual(manifest["changedFiles"][0]["path"],
                             "fantasy_projections/fixtures/a09c/SHA256SUMS")
            written = fi._write_json_with_sidecar(output, manifest)
            chain = checksums.parse_sidecar_file(
                Path(written["sidecarPath"]))
            self.assertEqual(chain["digest"], written["sha256"])
            self.assertEqual(chain["filename"], output.name)
            self.assertTrue(checksums.verify_file_checksum(
                output, mode="raw", sidecar=Path(written["sidecarPath"]))[
                    "ok"])


class CliTests(unittest.TestCase):
    def _run(self, *args, cwd=ROOT):
        env = os.environ.copy()
        env.update({
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
        })
        return subprocess.run(
            [sys.executable, "-m", "fantasy_projections.fixture_integrity",
             *args],
            cwd=str(cwd), env=env, capture_output=True, text=True,
            timeout=120)

    def test_cli_verify_regenerate_and_manifest_exit_codes(self):
        proc = self._run("verify-a09c", "--root", str(ROOT))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["ok"])
        proc = self._run("verify", "--root", str(ROOT), "--no-builder")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["ok"])

        with tempfile.TemporaryDirectory(prefix="c07-cli-") as tmp:
            root, fixture_dir = _copy_a09c_project(tmp)
            _rewrite_checksum(
                fixture_dir, fi.A09C_CONTRACT_NAME, OLD_STALE_CONTRACT_DIGEST)
            proc = self._run("verify-a09c", "--root", str(root))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            stale = json.loads(proc.stdout)
            self.assertFalse(stale["ok"])
            self.assertIn("stale_fixture_checksum", stale["problemCodes"])

            proc = self._run("regenerate-a09c", "--root", str(root), "--check")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(json.loads(proc.stdout)["needsRegeneration"])
            proc = self._run("regenerate-a09c", "--root", str(root), "--write")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json.loads(proc.stdout)["ok"])
            proc = self._run("verify-a09c", "--root", str(root))
            self.assertEqual(proc.returncode, 0, proc.stderr)

            output = Path(tmp) / "manifest" / "c07-cli.json"
            proc = self._run(
                "manifest", "--root", str(root), "--output", str(output),
                "--generated-at", "2026-12-23T00:00:00Z",
                "--changed-file", "fantasy_projections/fixtures/a09c/SHA256SUMS")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(output.is_file())
            sidecar = Path(str(output) + ".sha256")
            self.assertTrue(sidecar.is_file())
            self.assertTrue(checksums.verify_file_checksum(
                output, mode="raw", sidecar=sidecar)["ok"])
            # Malformed invocation exits 2 with JSON error on stderr.
            proc = self._run("verify-source-manifest",
                             str(Path(tmp) / "missing.json"), "--root", str(root))
            self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
