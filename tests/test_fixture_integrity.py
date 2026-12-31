"""Regression tests for fixture integrity."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from . import checksums
from . import fixture_integrity as fi
from . import replay_origin


def _load_frozen_contract_tests(module_name):
    """Import a frozen fixture contract test module unchanged.

    The ``model/fixtures/pit_*`` packages are checksummed frozen bytes and
    still use the pre-rename package name in their import statements.  Map
    the legacy top-level package name to the live ``model`` modules only for
    the duration of the import, then remove the alias so live code cannot
    rely on the old name.
    """
    import importlib

    model_package = importlib.import_module("model")
    aliases = {"fantasy_projections": model_package}
    for submodule in ("ml_ensemble", "ml_features", "ml_replay",
                      "replay_origin"):
        module = importlib.import_module(f"model.{submodule}")
        aliases[f"fantasy_projections.{submodule}"] = module
    previous = {name: sys.modules.get(name) for name in aliases}
    sys.modules.update(aliases)
    try:
        return importlib.import_module(module_name)
    finally:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


PitCutoffContractTest = _load_frozen_contract_tests(
    "model.fixtures.pit_cutoff.test_contract").PitCutoffContractTest
PitRevisionContractTest = _load_frozen_contract_tests(
    "model.fixtures.pit_revision.test_contract").PitRevisionContractTest


# Fixture integrity

ROOT = Path(__file__).resolve().parent.parent
A09C_SOURCE = ROOT / "model" / "fixtures" / "a09c"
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

            run = impl / "run"
            run.mkdir()
            report_target = run / "summary.md"
            report_target.write_text("Evaluation summary\n", encoding="utf-8")
            (run / "summary.md.sha256").write_text(
                f"{_sha(report_target)}  implementation/run/summary.md\n",
                encoding="utf-8")

            reports = fi.verify_sidecars(root)
            self.assertEqual(len(reports), 3)
            by_path = {item["relativePath"]: item for item in reports}
            canonical_report = by_path[
                "implementation/" + canonical_target.name + ".sha256"]
            raw_report = by_path["implementation/demo.json.sha256"]
            self.assertTrue(canonical_report["ok"])
            self.assertEqual(canonical_report["mode"], "canonical")
            self.assertTrue(raw_report["ok"])
            self.assertEqual(raw_report["mode"], "raw")
            root_relative_report = by_path["implementation/run/summary.md.sha256"]
            self.assertTrue(root_relative_report["ok"])
            self.assertEqual(Path(root_relative_report["targetPath"]), report_target)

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
            (root / "model").mkdir()
            source = root / "model" / "mod.py"
            source.write_text("VALUE = 1\n", encoding="utf-8")
            support = root / "implementation" / "note.txt"
            support.parent.mkdir()
            support.write_text("support\n", encoding="utf-8")
            source_map = {
                "model/mod.py": {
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
                             ["model/mod.py"])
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
                    "model/fixtures/a09c/SHA256SUMS"])
            self.assertEqual(manifest["schemaVersion"], fi.MANIFEST_VERSION)
            self.assertTrue(manifest["verification"]["ok"],
                            manifest["verification"]["problems"])
            self.assertEqual(manifest["changedFiles"][0]["path"],
                             "model/fixtures/a09c/SHA256SUMS")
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
            [sys.executable, "-m", "model.fixture_integrity",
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
                "--changed-file", "model/fixtures/a09c/SHA256SUMS")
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


# Checksum modes and CLI validation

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


def _run_cli(*args, cwd=None):
    repo_root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-m", "model.checksums", *args],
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
             "import sys; import model.checksums; "
             "loaded = sorted(m for m in sys.modules "
             "if m.startswith('model.ml')); "
             "assert not loaded, loaded; print('ok')"],
            cwd=str(repo_root), capture_output=True, text=True,
            env=os.environ.copy())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()
