"""Tests for the portable A06a task 7/task 8 replay manifest and preflight."""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from . import ml_replay_runner as mrr

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "implementation" / "fixtures" / "a06a_portable_replay_bundle"
BUILDER = (ROOT / "implementation" / "fixtures" / "a06a_portable_replay" /
           "build_fixture_bundle.py")
SCRIPT7 = ROOT / "implementation" / "scripts" / "eval_task7_real_heads.py"
SCRIPT8 = ROOT / "implementation" / "scripts" / "eval_task8_real_components.py"
BANNER = "A06A FIXTURE PLACEHOLDER - NOT REAL"
THREAD_ENV = {
    "OMP_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "NUMEXPR_NUM_THREADS": "2",
}


def _error_codes(report):
    return {item["code"] for item in report.get("errors") or []}


def _tree_state(root):
    """Return relative path -> SHA-256 for every file under root."""
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): mrr.sha256_file(path)
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class ReplayRunnerTestBase(unittest.TestCase):
    def copy_bundle(self, parent, name="bundle"):
        destination = Path(parent) / name
        shutil.copytree(BUNDLE, destination)
        return destination

    def load_manifest(self, root):
        return json.loads(
            (Path(root) / "run-manifest.json").read_text(encoding="utf-8"))

    def write_manifest(self, payload, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        return path

    def variant_manifest(self, root, mutate, filename="variant-manifest.json"):
        payload = self.load_manifest(root)
        mutate(payload)
        return self.write_manifest(payload, Path(root) / filename)

    def preflight(self, manifest, runner="task7-real-heads", **kwargs):
        kwargs.setdefault("check_only", True)
        return mrr.build_preflight(
            runner, manifest=manifest, fallback_project_root=ROOT, **kwargs)

    def run_cli(self, *args, cwd=None, timeout=120):
        env = {**os.environ, **THREAD_ENV, "PYTHONPATH": str(ROOT)}
        return subprocess.run(
            [sys.executable, "-m", "fantasy_projections", *args],
            cwd=str(cwd or ROOT), env=env, capture_output=True, text=True,
            timeout=timeout)

    def run_script(self, script, *args, cwd=None, timeout=180):
        env = {**os.environ, **THREAD_ENV, "PYTHONPATH": str(ROOT)}
        return subprocess.run(
            [sys.executable, str(script), *args],
            cwd=str(cwd or ROOT), env=env, capture_output=True, text=True,
            timeout=timeout)

    def assert_ok(self, report):
        self.assertTrue(
            report["ok"],
            [(item["code"], item["message"]) for item in report["errors"]])
        self.assertEqual(report["errors"], [])


class FixtureBundleAndPortabilityTest(ReplayRunnerTestBase):
    def test_fixture_bundle_is_labeled_text_placeholder_and_reproducible(self):
        manifest = self.load_manifest(BUNDLE)
        self.assertEqual(manifest["runManifestVersion"],
                         mrr.RUN_MANIFEST_VERSION)
        self.assertEqual(manifest["manifestKind"], "fixture-placeholder")
        self.assertEqual(manifest["evidenceKind"], "fixture")
        self.assertIs(manifest["fixturePlaceholder"], True)
        self.assertIn(BANNER, manifest["description"])
        self.assertEqual(manifest["supportedRunners"],
                         list(mrr.SUPPORTED_RUNNERS))
        self.assertIs(manifest["expected"]["fitArtifacts"]
                      ["task7CandidateFit"]["payload"]["realHeadsPresent"],
                      False)
        self.assertIs(manifest["expected"]["componentPredictions"]
                      ["task7RealHeads"]["realHeadsPresent"], False)
        semantics = manifest["checksumSemantics"]
        self.assertEqual(semantics["sidecarModeField"],
                         "expected.predeclaration.sidecarHashMode")
        self.assertTrue(semantics["raw-file-sha256"])
        self.assertTrue(semantics["canonical-json-sha256"])
        self.assertTrue(any("manifestFileSha256" in item
                            for item in semantics["raw-file-sha256"]))
        self.assertTrue(any("manifestSha256" in item
                            for item in semantics["canonical-json-sha256"]))

        files = sorted(path for path in BUNDLE.rglob("*") if path.is_file())
        self.assertGreater(len(files), 25)
        for path in files:
            data = path.read_bytes()
            self.assertNotIn(b"\x00", data, path)
            text = data.decode("utf-8")
            if path.name in ("cases.jsonl.gz", "outcomes.jsonl.gz",
                             "features.npz", "arrays.npz", "models.pkl",
                             "predictions.npz", "development_lines.npz"):
                self.assertTrue(text.startswith(BANNER), path)
                self.assertNotIn("PK\x03\x04", text)
            if path.name == "SHA256SUMS":
                continue
        checksum_lines = (BUNDLE / "SHA256SUMS").read_text(
            encoding="utf-8").splitlines()
        recorded = {}
        for line in checksum_lines:
            digest, relative = line.split("  ", 1)
            recorded[relative] = digest
        expected_relatives = {
            path.relative_to(BUNDLE).as_posix()
            for path in files if path.name != "SHA256SUMS"}
        self.assertEqual(set(recorded), expected_relatives)
        for relative, digest in recorded.items():
            self.assertEqual(
                mrr.sha256_file(BUNDLE / relative), digest, relative)

        with tempfile.TemporaryDirectory(prefix="a06a-builder-") as tmp:
            rebuilt = Path(tmp) / "rebuilt"
            env = {**os.environ, **THREAD_ENV, "PYTHONPATH": str(ROOT)}
            proc = subprocess.run(
                [sys.executable, str(BUILDER), "--output", str(rebuilt)],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
                timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["manifestId"], manifest["manifestId"])
            rebuilt_files = sorted(
                path.relative_to(rebuilt).as_posix()
                for path in rebuilt.rglob("*") if path.is_file())
            original_files = sorted(
                path.relative_to(BUNDLE).as_posix() for path in files)
            self.assertEqual(rebuilt_files, original_files)
            for relative in original_files:
                self.assertEqual(
                    (rebuilt / relative).read_bytes(),
                    (BUNDLE / relative).read_bytes(), relative)
            self.assertEqual(
                summary["manifestRawSha256"],
                mrr.sha256_file(BUNDLE / "run-manifest.json"))

    def test_preflight_both_runners_and_two_root_identity(self):
        with tempfile.TemporaryDirectory(prefix="a06a-two-roots-") as tmp:
            root_a = self.copy_bundle(tmp, "root-one")
            root_b = self.copy_bundle(
                Path(tmp) / "nested" / "deeper", "root-two")
            for runner in mrr.SUPPORTED_RUNNERS:
                report_a = self.preflight(root_a / "run-manifest.json", runner)
                report_b = self.preflight(root_b / "run-manifest.json", runner)
                self.assert_ok(report_a)
                self.assert_ok(report_b)
                for key in ("identitySha256", "identity"):
                    self.assertEqual(report_a[key], report_b[key])
                self.assertEqual(
                    report_a["identity"]["inputDigest"],
                    report_b["identity"]["inputDigest"])
                self.assertEqual(
                    report_a["identity"]["bundleIdentity"],
                    report_b["identity"]["bundleIdentity"])
                self.assertEqual(
                    report_a["identity"]["outputRelativePath"],
                    report_b["identity"]["outputRelativePath"])
                self.assertEqual(
                    report_a["identity"]["scratchRelativePath"],
                    report_b["identity"]["scratchRelativePath"])
                self.assertNotEqual(report_a["projectRoot"],
                                    report_b["projectRoot"])
                self.assertNotIn(str(root_a), json.dumps(report_a["identity"]))
                self.assertNotIn(str(root_b), json.dumps(report_b["identity"]))
                self.assertEqual(report_a["manifest"]["rawFileSha256"],
                                 report_b["manifest"]["rawFileSha256"])
                self.assertEqual(report_a["runner"], runner)
                self.assertEqual(
                    report_a["inputs"]["sharedDataset"]["cutoff"],
                    "2026-12-15")
                self.assertEqual(
                    report_a["inputs"]["sharedDataset"]["frozenThresholds"],
                    list(mrr.FROZEN_THRESHOLDS))
                predecl = report_a["inputs"]["predeclaration"]
                self.assertEqual(predecl["sidecarHashMode"], "raw")
                self.assertEqual(predecl["rawSha256"],
                                 predecl["sidecarHashValue"])
                self.assertEqual(
                    predecl["canonicalSha256"],
                    mrr.canonical_sha256(json.loads(
                        (root_a / "implementation" /
                         "part-2-task-8-predeclaration-fixture.json").read_text(
                             encoding="utf-8"))))
                self.assertFalse((root_a / "implementation" / "artifacts" /
                                  "replay-runs").exists())
                self.assertFalse((root_a / "implementation" / "artifacts" /
                                  "replay-scratch").exists())
            report7 = self.preflight(root_a / "run-manifest.json", "task7-real-heads")
            self.assertEqual(report7["runnerSettings"], {
                "drawCount": 320,
                "bootstrapReplicates": 2000,
                "bootstrapSeed": 20261220,
                "limit": 0,
                "skipExport": False,
            })
            report8 = self.preflight(
                root_a / "run-manifest.json", "task8-real-components")
            self.assertEqual(report8["runnerSettings"], {"drawCount": 320})
            for role in ("task2DevDraws", "task3ForestExport",
                         "task7RealHeads"):
                info = report8["inputs"]["componentPredictions"][role]
                self.assertEqual(info["drawCount"], 320)
            self.assertEqual(
                report8["inputs"]["componentPredictions"]["task3ForestExport"]
                ["foldCutoffs"],
                {"5": "2026-09-30", "6": "2026-10-28"})

    def test_main_vs_integration_layout_pathbase_and_project_root(self):
        with tempfile.TemporaryDirectory(prefix="a06a-layouts-") as tmp:
            root_a = self.copy_bundle(tmp, "main-layout")
            root_b = self.copy_bundle(tmp, "integration-layout")
            baseline = {
                runner: self.preflight(root_a / "run-manifest.json", runner)
                for runner in mrr.SUPPORTED_RUNNERS}
            for report in baseline.values():
                self.assert_ok(report)

            # Integration layout: manifest stored under implementation/config/
            # with projectRoot pointing back to the project root.
            payload = self.load_manifest(root_a)
            payload["pathBase"] = "projectRoot"
            payload["projectRoot"] = "../.."
            integration_manifest = self.write_manifest(
                payload, root_a / "implementation" / "config" /
                "run-manifest.json")
            for runner in mrr.SUPPORTED_RUNNERS:
                report = self.preflight(integration_manifest, runner)
                self.assert_ok(report)
                self.assertEqual(report["identitySha256"],
                                 baseline[runner]["identitySha256"])
                self.assertEqual(
                    report["resolvedPaths"]["artifactRoot"],
                    str((root_a / "implementation" / "artifacts" /
                         "part2").resolve()))
            self.assertNotEqual(
                mrr.sha256_file(integration_manifest),
                baseline["task7-real-heads"]["manifest"]["rawFileSha256"])

            # pathBase="manifest" with the manifest at the bundle root resolves
            # identically while changing only the manifest raw hash.
            payload = self.load_manifest(root_a)
            payload["pathBase"] = "manifest"
            payload.pop("projectRoot", None)
            manifest_base = self.write_manifest(
                payload, root_a / "manifest-base.json")
            for runner in mrr.SUPPORTED_RUNNERS:
                report = self.preflight(manifest_base, runner)
                self.assert_ok(report)
                self.assertEqual(report["identitySha256"],
                                 baseline[runner]["identitySha256"])

            # --project-root conflicts with pathBase="manifest" unless it
            # names the manifest directory itself.
            conflict = self.preflight(
                manifest_base, "task7-real-heads", project_root=root_b)
            self.assertFalse(conflict["ok"])
            self.assertIn("conflicting_argument", _error_codes(conflict))
            same = self.preflight(
                manifest_base, "task7-real-heads", project_root=root_a)
            self.assert_ok(same)

            # A projectRoot field can be overridden explicitly to point at a
            # copied bundle root (main/integration root override).
            payload = self.load_manifest(root_a)
            payload["projectRoot"] = "does-not-exist"
            overridable = self.write_manifest(
                payload, root_a / "overridable-manifest.json")
            without_override = self.preflight(overridable, "task7-real-heads")
            self.assertFalse(without_override["ok"])
            self.assertIn("missing_file", _error_codes(without_override))
            with_override = self.preflight(
                overridable, "task7-real-heads", project_root=root_b)
            self.assert_ok(with_override)
            self.assertEqual(with_override["identitySha256"],
                             baseline["task7-real-heads"]["identitySha256"])
            self.assertEqual(
                with_override["resolvedPaths"]["sharedDatasetDir"],
                str((root_b / "shared" / "dataset" /
                     "full_prepared").resolve()))

    def test_explicit_arguments_and_consistent_overrides(self):
        with tempfile.TemporaryDirectory(prefix="a06a-explicit-") as tmp:
            root = self.copy_bundle(tmp)
            shared = "shared"
            predecl = "implementation/part-2-task-8-predeclaration-fixture.json"
            scratch = "implementation/artifacts/replay-scratch"
            report7 = mrr.build_preflight(
                "task7-real-heads",
                project_root=root,
                overrides={
                    "shared_dataset_root": shared,
                    "predeclaration": predecl,
                    "scratch_dir": scratch,
                },
                check_only=True,
                fallback_project_root=ROOT,
            )
            self.assert_ok(report7)
            resolved7 = report7["resolvedPaths"]
            self.assertEqual(
                resolved7["artifactRoot"],
                str((root / "implementation" / "artifacts" / "part2").resolve()))
            self.assertEqual(
                resolved7["task2Reference"],
                str((root / "implementation" / "artifacts" / "part2" /
                     "task2-direct" / "summaries" /
                     "simulator-comparison.json").resolve()))
            self.assertEqual(
                resolved7["sharedDatasetDir"],
                str((root / "shared" / "dataset" / "full_prepared").resolve()))
            self.assertEqual(
                resolved7["sharedReportsDir"],
                str((root / "shared" / "reports").resolve()))
            self.assertEqual(
                resolved7["outputDir"],
                str((root / "implementation" / "artifacts" / "replay-runs" /
                     "task7-real-heads").resolve()))
            self.assertEqual(
                resolved7["predeclarationSidecar"],
                str((root / predecl).resolve()) + ".sha256")
            self.assertFalse(Path(resolved7["outputDir"]).exists())
            self.assertFalse(Path(resolved7["scratchDir"]).exists())

            report8 = mrr.build_preflight(
                "task8-real-components",
                project_root=root,
                overrides={
                    "shared_dataset_root": shared,
                    "task2_dir": "implementation/artifacts/part2/task2-direct/dev-draws",
                    "task3_dir": "implementation/artifacts/part2/task3-forest/task8-export",
                    "task7_dir": "implementation/artifacts/part2/task7-real-heads",
                    "predeclaration": predecl,
                    "scratch_dir": scratch,
                },
                check_only=True,
                fallback_project_root=ROOT,
            )
            self.assert_ok(report8)
            self.assertEqual(
                report8["resolvedPaths"]["outputDir"],
                str((root / "implementation" / "artifacts" / "replay-runs" /
                     "task8-real-diagnostic").resolve()))

            # A manifest can be combined with explicit consistent overrides.
            manifest_path = root / "run-manifest.json"
            base = self.preflight(manifest_path, "task7-real-heads")
            self.assert_ok(base)
            allowed = self.preflight(
                manifest_path, "task7-real-heads",
                overrides={
                    "shared_dataset_root": str(root / "shared"),
                    "shared_dir": str(root / "shared" / "dataset" /
                                      "full_prepared"),
                    "output_root": str(Path(tmp) / "alt-output"),
                    "scratch_dir": str(Path(tmp) / "alt-scratch"),
                })
            self.assert_ok(allowed)
            self.assertEqual(
                allowed["resolvedPaths"]["outputDir"],
                str((Path(tmp) / "alt-output" / "task7-real-heads").resolve()))
            self.assertEqual(
                allowed["resolvedPaths"]["scratchDir"],
                str((Path(tmp) / "alt-scratch").resolve()))
            self.assertNotEqual(allowed["identitySha256"],
                                base["identitySha256"])
            self.assertEqual(
                allowed["identity"]["inputDigest"],
                base["identity"]["inputDigest"])
            fixture_kind = self.preflight(
                manifest_path, "task7-real-heads",
                require_evidence_kind="fixture")
            self.assert_ok(fixture_kind)

    def test_cli_and_script_check_inputs_entrypoints(self):
        with tempfile.TemporaryDirectory(prefix="a06a-entrypoints-") as tmp:
            root = self.copy_bundle(tmp)
            manifest_path = root / "run-manifest.json"
            for runner in mrr.SUPPORTED_RUNNERS:
                expected = self.preflight(manifest_path, runner)
                self.assert_ok(expected)
                proc = self.run_cli(
                    "ml", "replay-check-inputs", "--runner", runner,
                    "--manifest", str(manifest_path), "--check-inputs",
                    cwd=Path(tmp))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                payload = json.loads(proc.stdout)
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["identitySha256"],
                                 expected["identitySha256"])
                self.assertEqual(payload["runner"], runner)
                self.assertFalse((root / "implementation" / "artifacts" /
                                  "replay-runs").exists())
                self.assertFalse((root / "implementation" / "artifacts" /
                                  "replay-scratch").exists())

            dry_run = self.run_cli(
                "ml", "replay-check-inputs", "--runner",
                "task8-real-components", "--manifest", str(manifest_path),
                "--dry-run", cwd=Path(tmp))
            self.assertEqual(dry_run.returncode, 0, dry_run.stderr)
            self.assertTrue(json.loads(dry_run.stdout)["ok"])

            for script, runner in ((SCRIPT7, "task7-real-heads"),
                                   (SCRIPT8, "task8-real-components")):
                expected = self.preflight(manifest_path, runner)
                proc = self.run_script(
                    script, "--manifest", str(manifest_path),
                    "--check-inputs", "--allow-existing-output",
                    cwd=Path(tmp))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                payload = json.loads(proc.stdout)
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["identitySha256"],
                                 expected["identitySha256"])
                self.assertEqual(payload["runner"], runner)
                self.assertFalse((root / "implementation" / "artifacts" /
                                  "replay-runs").exists())
                self.assertFalse((root / "implementation" / "artifacts" /
                                  "replay-scratch").exists())

    def test_two_root_entrypoints_identity_and_write_boundary(self):
        with tempfile.TemporaryDirectory(prefix="a06a-two-root-cli-") as tmp:
            root_a = self.copy_bundle(tmp, "alpha-root")
            root_b = self.copy_bundle(
                Path(tmp) / "different" / "nested" / "beta-root")
            before_a = _tree_state(root_a)
            before_b = _tree_state(root_b)
            reports = {}
            for label, root in (("a", root_a), ("b", root_b)):
                reports[label] = {}
                for runner in mrr.SUPPORTED_RUNNERS:
                    proc = self.run_cli(
                        "ml", "replay-check-inputs", "--runner", runner,
                        "--manifest", "run-manifest.json", "--check-inputs",
                        cwd=root)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    reports[label][f"cli:{runner}"] = json.loads(proc.stdout)
                for script, runner in ((SCRIPT7, "task7-real-heads"),
                                       (SCRIPT8, "task8-real-components")):
                    proc = self.run_script(
                        script, "--manifest", "run-manifest.json",
                        "--check-inputs", "--allow-existing-output", cwd=root)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    reports[label][f"script:{runner}"] = json.loads(
                        proc.stdout)
            for entry in reports["a"]:
                first = reports["a"][entry]
                second = reports["b"][entry]
                self.assertTrue(first["ok"], entry)
                self.assertTrue(second["ok"], entry)
                for key in ("identitySha256", "identity", "runnerSettings"):
                    self.assertEqual(first[key], second[key], (entry, key))
                self.assertEqual(
                    first["inputs"]["predeclaration"]["rawSha256"],
                    second["inputs"]["predeclaration"]["rawSha256"], entry)
                self.assertEqual(
                    first["inputs"]["sharedDataset"]["files"],
                    second["inputs"]["sharedDataset"]["files"], entry)
                self.assertEqual(first["manifest"]["rawFileSha256"],
                                 second["manifest"]["rawFileSha256"], entry)
                self.assertEqual(
                    first["identity"]["outputRelativePath"],
                    second["identity"]["outputRelativePath"], entry)
                self.assertEqual(
                    first["resolvedPaths"]["outputDir"].split("/")[-1],
                    second["resolvedPaths"]["outputDir"].split("/")[-1],
                    entry)
                self.assertNotEqual(first["projectRoot"],
                                    second["projectRoot"], entry)
                self.assertNotIn(str(root_a), json.dumps(first["identity"]))
                self.assertNotIn(str(root_b), json.dumps(second["identity"]))
            # CLI and runner-script entry points agree for each runner.
            for runner in mrr.SUPPORTED_RUNNERS:
                cli = reports["a"][f"cli:{runner}"]
                script = reports["a"][f"script:{runner}"]
                self.assertEqual(cli["identitySha256"],
                                 script["identitySha256"])
                self.assertEqual(cli["identity"], script["identity"])
            # No files were created or modified by the read-only entry points.
            self.assertEqual(_tree_state(root_a), before_a)
            self.assertEqual(_tree_state(root_b), before_b)

            # The only permitted write is an explicit report inside the
            # designated output root; scratch and all other files stay absent.
            report_relative = (
                "implementation/artifacts/replay-runs/task7-real-heads/"
                "preflight.json")
            proc = self.run_script(
                SCRIPT7, "--manifest", "run-manifest.json", "--check-inputs",
                "--report-output", report_relative, cwd=root_a)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            output = json.loads(proc.stdout)
            self.assertTrue(output["ok"])
            self.assertIsNotNone(output["reportWritten"])
            after_a = _tree_state(root_a)
            self.assertEqual(set(after_a) - set(before_a), {report_relative})
            for relative, digest in before_a.items():
                self.assertEqual(after_a[relative], digest, relative)
            report_payload = json.loads(
                (root_a / report_relative).read_text(encoding="utf-8"))
            self.assertEqual(report_payload["identitySha256"],
                             output["identitySha256"])
            self.assertFalse(
                (root_a / "implementation" / "artifacts" /
                 "replay-scratch").exists())
            self.assertEqual(
                sorted(path.name for path in
                       (root_a / "implementation" / "artifacts" /
                        "replay-runs" / "task7-real-heads").iterdir()),
                ["preflight.json"])
            # The copied root B remains untouched.
            self.assertEqual(_tree_state(root_b), before_b)


class ValidationAndBoundaryTest(ReplayRunnerTestBase):
    def test_missing_inputs_fail_before_any_write(self):
        with tempfile.TemporaryDirectory(prefix="a06a-missing-") as tmp:
            root = self.copy_bundle(tmp)
            manifest_path = root / "run-manifest.json"
            output_report = (
                root / "implementation" / "artifacts" / "replay-runs" /
                "task7-real-heads" / "preflight.json")
            (root / "shared" / "dataset" / "full_prepared" /
             "outcomes.jsonl.gz").unlink()
            report = self.preflight(manifest_path, "task7-real-heads")
            self.assertFalse(report["ok"])
            self.assertIn("missing_file", _error_codes(report))
            self.assertFalse(output_report.parent.exists())
            with self.assertRaises(mrr.ReplayPreflightError):
                mrr.finish_check_inputs(report, str(output_report))
            self.assertFalse(output_report.exists())
            self.assertFalse(
                (root / "implementation" / "artifacts" / "replay-scratch").exists())

            proc = self.run_cli(
                "ml", "replay-check-inputs", "--runner", "task7-real-heads",
                "--manifest", str(manifest_path), "--check-inputs",
                "--report-output", str(output_report), cwd=Path(tmp))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("replay preflight failed", proc.stderr)
            self.assertFalse(output_report.exists())
            self.assertFalse(output_report.parent.exists())

            missing_manifest = self.preflight(
                root / "does-not-exist-manifest.json", "task7-real-heads")
            self.assertFalse(missing_manifest["ok"])
            self.assertIn("missing_manifest", _error_codes(missing_manifest))

            # Missing artifact file is also reported explicitly.
            root2 = self.copy_bundle(tmp, "bundle-missing-artifact")
            (root2 / "implementation" / "artifacts" / "part2" /
             "task7-real-heads" / "candidate_fit" / "payload.json").unlink()
            report2 = self.preflight(root2 / "run-manifest.json",
                                     "task7-real-heads")
            self.assertFalse(report2["ok"])
            self.assertIn("missing_file", _error_codes(report2))

    def test_wrong_hashes_canonical_sidecar_and_stale_versions(self):
        with tempfile.TemporaryDirectory(prefix="a06a-hashes-") as tmp:
            # Raw content hash mismatch.
            root = self.copy_bundle(tmp, "wrong-content")
            cases = (root / "shared" / "dataset" / "full_prepared" /
                     "cases.jsonl.gz")
            cases.write_text(cases.read_text(encoding="utf-8") + "tampered\n",
                             encoding="utf-8")
            report = self.preflight(root / "run-manifest.json")
            self.assertFalse(report["ok"])
            self.assertIn("hash_mismatch", _error_codes(report))

            # Wrong sidecar hash (sidecar content no longer matches raw file).
            root = self.copy_bundle(tmp, "wrong-sidecar")
            manifest_path = root / "run-manifest.json"
            payload = self.load_manifest(root)
            sidecar = (root / "implementation" /
                       "part-2-task-8-predeclaration-fixture.json.sha256")
            raw_sha = payload["expected"]["predeclaration"]["rawSha256"]
            sidecar.write_text(
                "0" * 64 + "  part-2-task-8-predeclaration-fixture.json\n",
                encoding="utf-8")
            self.write_manifest(payload, manifest_path)
            report = self.preflight(manifest_path)
            self.assertFalse(report["ok"])
            self.assertIn("sidecar_hash_mismatch", _error_codes(report))
            self.assertNotEqual(raw_sha, "0" * 64)

            # Canonical sidecar hash mode is supported.
            root = self.copy_bundle(tmp, "canonical-sidecar")
            manifest_path = root / "run-manifest.json"
            payload = self.load_manifest(root)
            predecl_rel = "implementation/part-2-task-8-predeclaration-fixture.json"
            predecl_path = root / predecl_rel
            canonical_sha = payload["expected"]["predeclaration"][
                "canonicalSha256"]
            sidecar_path = Path(str(predecl_path) + ".sha256")
            sidecar_path.write_text(
                f"{canonical_sha}  {predecl_path.name}\n", encoding="utf-8")
            sidecar_bytes = sidecar_path.read_bytes()
            payload["expected"]["predeclaration"].update({
                "sidecarHashMode": "canonical",
                "sidecarExpectedHash": canonical_sha,
                "sidecarFileSha256": mrr.sha256_file(sidecar_path),
                "sidecarFileBytes": len(sidecar_bytes),
            })
            self.write_manifest(payload, manifest_path)
            report = self.preflight(manifest_path)
            self.assert_ok(report)
            info = report["inputs"]["predeclaration"]
            self.assertEqual(info["sidecarHashMode"], "canonical")
            self.assertEqual(info["sidecarHashValue"], canonical_sha)
            self.assertEqual(info["rawSha256"],
                             payload["expected"]["predeclaration"]["rawSha256"])
            # In canonical mode, a raw-hash sidecar must fail.
            raw_sha = payload["expected"]["predeclaration"]["rawSha256"]
            sidecar_path.write_text(
                f"{raw_sha}  {predecl_path.name}\n", encoding="utf-8")
            payload["expected"]["predeclaration"]["sidecarFileSha256"] = (
                mrr.sha256_file(sidecar_path))
            payload["expected"]["predeclaration"]["sidecarFileBytes"] = (
                sidecar_path.stat().st_size)
            self.write_manifest(payload, manifest_path)
            report = self.preflight(manifest_path)
            self.assertFalse(report["ok"])
            self.assertIn("sidecar_hash_mismatch", _error_codes(report))

            # Checksum semantics labels are required and must distinguish
            # raw-file and canonical-JSON hash fields explicitly.
            for label, mutate, code in (
                    ("missing-semantics",
                     lambda payload: payload.pop("checksumSemantics"),
                     "missing_checksum_semantics"),
                    ("bad-semantics",
                     lambda payload: payload["checksumSemantics"].__setitem__(
                         "raw-file-sha256", []),
                     "invalid_checksum_semantics"),
                    ("bad-sidecar-mode",
                     lambda payload: payload["checksumSemantics"].__setitem__(
                         "sidecarModeField", "guessed"),
                     "invalid_checksum_semantics")):
                root_sem = self.copy_bundle(tmp, label)
                manifest_path = root_sem / "run-manifest.json"
                payload = self.load_manifest(root_sem)
                mutate(payload)
                self.write_manifest(payload, manifest_path)
                report = self.preflight(manifest_path)
                self.assertFalse(report["ok"], label)
                self.assertIn(code, _error_codes(report), label)

            # Deliberate invalid raw and canonical hash pins must each fail.
            root = self.copy_bundle(tmp, "wrong-raw-pin")
            manifest_path = root / "run-manifest.json"
            payload = self.load_manifest(root)
            payload["expected"]["predeclaration"]["rawSha256"] = "0" * 64
            self.write_manifest(payload, manifest_path)
            report = self.preflight(manifest_path)
            self.assertFalse(report["ok"])
            self.assertIn("hash_mismatch", _error_codes(report))

            root = self.copy_bundle(tmp, "wrong-canonical-pin")
            manifest_path = root / "run-manifest.json"
            payload = self.load_manifest(root)
            payload["expected"]["predeclaration"]["canonicalSha256"] = "f" * 64
            self.write_manifest(payload, manifest_path)
            report = self.preflight(manifest_path)
            self.assertFalse(report["ok"])
            self.assertIn("canonical_hash_mismatch", _error_codes(report))

            # Stale/wrong versions and cutoffs in the expected contract.
            root = self.copy_bundle(tmp, "stale")
            manifest_path = root / "run-manifest.json"
            payload = self.load_manifest(root)
            payload["expected"]["sharedDataset"]["datasetVersion"] = "stale-dataset"
            payload["expected"]["sharedDataset"]["cutoff"] = "2026-12-01"
            payload["expected"]["fitArtifacts"]["task7CandidateFit"][
                "trainingCutoff"] = "2026-10-01"
            payload["expected"]["fitArtifacts"]["task4Minutes"][
                "candidateVersion"] = "stale-minutes"
            payload["expected"]["predeclaration"]["cutoff"] = "2026-11-01"
            self.write_manifest(payload, manifest_path)
            report = self.preflight(manifest_path)
            self.assertFalse(report["ok"])
            codes = _error_codes(report)
            self.assertIn("version_mismatch", codes)
            self.assertIn("cutoff_mismatch", codes)
            self.assertIn("predeclaration", json.dumps(report["errors"]).lower())

            # Wrong manifest version and unsupported runner.
            payload = self.load_manifest(root)
            payload["runManifestVersion"] = "part2-replay-run-manifest-0"
            payload["supportedRunners"] = ["task8-real-components"]
            bad_manifest = self.write_manifest(
                payload, root / "bad-version-manifest.json")
            report = self.preflight(bad_manifest, "task7-real-heads")
            self.assertFalse(report["ok"])
            codes = _error_codes(report)
            self.assertIn("manifest_version_mismatch", codes)
            self.assertIn("runner_not_supported", codes)

    def test_conflicting_arguments_manifest_sections_and_output_boundary(self):
        with tempfile.TemporaryDirectory(prefix="a06a-conflicts-") as tmp:
            root = self.copy_bundle(tmp)
            manifest_path = root / "run-manifest.json"
            base = self.preflight(manifest_path)
            self.assert_ok(base)

            conflict = self.preflight(
                manifest_path, overrides={
                    "shared_dataset_root": str(root / "shared"),
                    "shared_dir": str(root / "other" / "full_prepared"),
                })
            self.assertIn("conflicting_argument", _error_codes(conflict))

            conflict = self.preflight(
                manifest_path, overrides={
                    "scratch_dir": str(Path(tmp) / "s1"),
                    "temp_dir": str(Path(tmp) / "s2"),
                })
            self.assertIn("conflicting_argument", _error_codes(conflict))

            conflict = self.preflight(
                manifest_path, overrides={
                    "output_root": str(Path(tmp) / "out"),
                    "output_dir": str(Path(tmp) / "out" / "wrong"),
                })
            self.assertIn("conflicting_argument", _error_codes(conflict))

            conflict = self.preflight(
                manifest_path, "task7-real-heads",
                require_evidence_kind="real")
            self.assertIn("evidence_kind_mismatch", _error_codes(conflict))

            bad = self.variant_manifest(
                root,
                lambda payload: payload["paths"].update({
                    "sharedDatasetDir": "other/full_prepared",
                    "task7OutputDir": "elsewhere/task7",
                }),
                filename="bad-paths-manifest.json")
            report = self.preflight(bad)
            codes = _error_codes(report)
            self.assertIn("conflicting_argument", codes)

            # A predictions manifest cannot point candidate_fit outside its
            # own directory.
            root_fit = self.copy_bundle(tmp, "bad-fit-dir")
            predictions_path = (root_fit / "implementation" / "artifacts" /
                                "part2" / "task7-real-heads" /
                                "predictions_manifest.json")
            predictions = json.loads(predictions_path.read_text(
                encoding="utf-8"))
            predictions["candidateFitArtifact"]["directory"] = "../shared"
            predictions_path.write_text(
                json.dumps(predictions, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            report = self.preflight(root_fit / "run-manifest.json",
                                    "task8-real-components")
            self.assertFalse(report["ok"])
            self.assertIn("invalid_artifact_manifest", _error_codes(report))
            self.assertIn(
                "candidateFitArtifact.directory",
                json.dumps(report["errors"]))

            bad = self.variant_manifest(
                root,
                lambda payload: (
                    payload.__setitem__("unknownTop", True),
                    payload["paths"].__setitem__("unknownRole", "x"),
                    payload["expected"].__setitem__("unknownSection", {}),
                    payload["runnerDefaults"]["task7-real-heads"].__setitem__(
                        "unknownSetting", 1),
                    payload["runnerDefaults"]["task7-real-heads"].__setitem__(
                        "drawCount", 0),
                ),
                filename="bad-sections-manifest.json")
            report = self.preflight(bad)
            codes = _error_codes(report)
            self.assertIn("unknown_manifest_field", codes)
            self.assertIn("unknown_manifest_path_role", codes)
            self.assertIn("unknown_expected_field", codes)
            self.assertIn("invalid_manifest", codes)
            self.assertIn("invalid_runner_setting", codes)

            with self.assertRaises(ValueError):
                mrr.build_preflight("unknown-runner",
                                    manifest=manifest_path, check_only=True)

            # Output collision and override flags (check-only and direct
            # actual-run boundary helper).
            output_dir = (root / "implementation" / "artifacts" /
                          "replay-runs" / "task7-real-heads")
            output_dir.mkdir(parents=True)
            (output_dir / "stale.txt").write_text("stale\n", encoding="utf-8")
            report = self.preflight(manifest_path, "task7-real-heads")
            self.assertFalse(report["ok"])
            self.assertIn("output_collision", _error_codes(report))
            report = self.preflight(
                manifest_path, "task7-real-heads", allow_existing_output=True)
            self.assert_ok(report)
            self.assertTrue(report["output"]["collisionOverridden"])
            self.assert_ok(self.preflight(
                manifest_path, "task7-real-heads", overwrite=True))
            self.assert_ok(self.preflight(
                manifest_path, "task7-real-heads", resume=True))

            task8_output = (root / "implementation" / "artifacts" /
                            "replay-runs" / "task8-real-diagnostic")
            task8_output.mkdir(parents=True)
            (task8_output / "stale.txt").write_text("stale\n", encoding="utf-8")
            report = self.preflight(manifest_path, "task8-real-components")
            self.assertIn("output_collision", _error_codes(report))
            self.assert_ok(self.preflight(
                manifest_path, "task8-real-components", overwrite=True))
            self.assertIn("output_collision", _error_codes(self.preflight(
                manifest_path, "task8-real-components", resume=True)))

            # Actual-run collision/resume semantics in the boundary helper.
            helper_output = Path(tmp) / "helper-output"
            helper_scratch = Path(tmp) / "helper-scratch"
            helper_output.mkdir()
            (helper_output / "stale.txt").write_text("stale\n",
                                                     encoding="utf-8")
            helper_paths = {
                "outputDir": str(helper_output),
                "scratchDir": str(helper_scratch),
                "_projectRoot": str(tmp),
            }
            errors = mrr._Errors()
            mrr._validate_output_and_boundaries(
                helper_paths, runner="task7-real-heads", check_only=False,
                overwrite=False, resume=False, allow_existing_output=False,
                report_output=None, errors=errors)
            self.assertIn("output_collision",
                          {item["code"] for item in errors.items})
            for kwargs in ({"overwrite": True}, {"resume": True}):
                errors = mrr._Errors()
                mrr._validate_output_and_boundaries(
                    helper_paths, runner="task7-real-heads", check_only=False,
                    overwrite=kwargs.get("overwrite", False),
                    resume=kwargs.get("resume", False),
                    allow_existing_output=False, report_output=None,
                    errors=errors)
                self.assertEqual(errors.items, [])
            errors = mrr._Errors()
            mrr._validate_output_and_boundaries(
                helper_paths, runner="task8-real-components",
                check_only=False, overwrite=False, resume=True,
                allow_existing_output=False, report_output=None,
                errors=errors)
            self.assertIn("output_collision",
                          {item["code"] for item in errors.items})
            errors = mrr._Errors()
            mrr._validate_output_and_boundaries(
                helper_paths, runner="task8-real-components",
                check_only=False, overwrite=True, resume=False,
                allow_existing_output=False, report_output=None,
                errors=errors)
            self.assertEqual(errors.items, [])

            # Output path that is a file always collides.
            file_output = Path(tmp) / "file-output"
            file_output.write_text("not a dir\n", encoding="utf-8")
            errors = mrr._Errors()
            mrr._validate_output_and_boundaries(
                {"outputDir": str(file_output), "scratchDir":
                 str(helper_scratch), "_projectRoot": str(tmp)},
                runner="task7-real-heads", check_only=False, overwrite=True,
                resume=True, allow_existing_output=True, report_output=None,
                errors=errors)
            self.assertIn("output_collision",
                          {item["code"] for item in errors.items})

            # Output overlapping input and scratch overlapping output.
            root2 = self.copy_bundle(tmp, "overlaps")
            manifest2 = root2 / "run-manifest.json"
            overlap = self.preflight(
                manifest2, overrides={
                    "output_root": str(root2 / "shared"),
                })
            self.assertIn("write_path_overlaps_input",
                          _error_codes(overlap))
            overlap = self.preflight(
                manifest2, overrides={
                    "scratch_dir": str(
                        root2 / "implementation" / "artifacts" /
                        "replay-runs" / "task7-real-heads"),
                })
            self.assertIn("write_path_overlap", _error_codes(overlap))

            # Report output must stay inside designated output/scratch roots
            # and is written only on success.
            root3 = self.copy_bundle(tmp, "report-boundary")
            manifest3 = root3 / "run-manifest.json"
            relative_report = (
                "implementation/artifacts/replay-runs/task7-real-heads/"
                "preflight.json")
            outside = self.preflight(
                manifest3, report_output="evil-report.json")
            self.assertIn("report_output_outside_designated_paths",
                          _error_codes(outside))
            self.assertFalse((root3 / "evil-report.json").exists())
            with self.assertRaises(mrr.ReplayPreflightError):
                mrr.finish_check_inputs(outside, "evil-report.json")
            self.assertFalse((root3 / "evil-report.json").exists())

            inside = self.preflight(
                manifest3, report_output=relative_report)
            self.assert_ok(inside)
            report_path = root3 / relative_report
            self.assertFalse(report_path.exists())
            written = mrr.finish_check_inputs(inside, relative_report)
            self.assertTrue(report_path.is_file())
            self.assertIsNotNone(written["reportWritten"])
            written_payload = json.loads(
                report_path.read_text(encoding="utf-8"))
            self.assertTrue(written_payload["ok"])
            self.assertEqual(written_payload["identitySha256"],
                             inside["identitySha256"])
            self.assertFalse(
                (root3 / "implementation" / "artifacts" /
                 "replay-scratch").exists())
            self.assertEqual([p.name for p in report_path.parent.iterdir()],
                             ["preflight.json"])
            # The report now makes the output directory non-empty.
            collision = self.preflight(
                manifest3, report_output=relative_report)
            self.assertIn("output_collision", _error_codes(collision))
            allowed = self.preflight(
                manifest3, report_output=relative_report,
                allow_existing_output=True)
            self.assert_ok(allowed)

    def test_fixture_rejected_for_actual_runs_and_real_evidence_required(self):
        with tempfile.TemporaryDirectory(prefix="a06a-actual-") as tmp:
            root = self.copy_bundle(tmp)
            manifest_path = root / "run-manifest.json"
            for runner in mrr.SUPPORTED_RUNNERS:
                report = mrr.build_preflight(
                    runner, manifest=manifest_path, project_root=None,
                    fallback_project_root=ROOT, check_only=False)
                self.assertFalse(report["ok"])
                codes = _error_codes(report)
                self.assertIn("fixture_manifest_not_runnable", codes)
                self.assertIn("evidence_kind_mismatch", codes)
                self.assertFalse((root / "implementation" / "artifacts" /
                                  "replay-runs").exists())
                self.assertFalse((root / "implementation" / "artifacts" /
                                  "replay-scratch").exists())

            # A manifest claiming real evidence while pointing at the fixture
            # artifacts is rejected.
            payload = self.load_manifest(root)
            payload["manifestKind"] = "real"
            payload["evidenceKind"] = "real"
            payload.pop("fixturePlaceholder", None)
            fake_real = self.write_manifest(
                payload, root / "fake-real-manifest.json")
            report = self.preflight(fake_real)
            self.assertFalse(report["ok"])
            self.assertIn("evidence_kind_mismatch", _error_codes(report))

            # Running the task 7 script without --check-inputs fails before
            # creating output or scratch directories.
            proc = self.run_script(
                SCRIPT7, "--manifest", str(manifest_path), cwd=Path(tmp))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("replay preflight failed", proc.stderr)
            self.assertFalse((root / "implementation" / "artifacts" /
                              "replay-runs").exists())
            self.assertFalse((root / "implementation" / "artifacts" /
                              "replay-scratch").exists())

    def test_no_legacy_track_dependencies_and_optional_ml_independence(self):
        banned = (
            "fantasy-projections-p2-shared-20261220-073300",
            "fantasy-projections-track-p2-t2-20261220-073300",
            "fantasy-projections-track-p2-t3-20261220-073300",
            "fantasy-projections-track-p2-t4",
            "/tmp/opencode/p2-int-task7",
            "SUBAGENT",
            "/home/aether",
        )
        sources = {
            "replay_runner": (
                ROOT / "fantasy_projections" / "ml_replay_runner.py").read_text(
                    encoding="utf-8"),
            "script7": SCRIPT7.read_text(encoding="utf-8"),
            "script8": SCRIPT8.read_text(encoding="utf-8"),
        }
        for label, source in sources.items():
            for text in banned:
                self.assertNotIn(text, source, f"{label} contains {text!r}")
        self.assertNotIn("DEFAULT_OUTPUT", sources["script8"])
        self.assertNotIn("TASK8_PREDECLARATION_SHA256", sources["script7"])

        # The runner module imports only standard-library modules.
        tree = ast.parse(sources["replay_runner"])
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported <= set(sys.stdlib_module_names), imported)

        env = {**os.environ, **THREAD_ENV, "PYTHONPATH": str(ROOT)}
        pure = subprocess.run(
            [sys.executable, "-c",
             "import sys; from fantasy_projections import ml_replay_runner; "
             "bad = [name for name in ('numpy', 'sklearn', 'pandas', "
             "'scipy', 'fantasy_projections.ml_replay', "
             "'fantasy_projections.ml_features', "
             "'fantasy_projections.ml_components_real') "
             "if name in sys.modules]; "
             "assert not bad, bad; print('pure-stdlib')"],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            timeout=60)
        self.assertEqual(pure.returncode, 0, pure.stderr)
        self.assertEqual(pure.stdout.strip(), "pure-stdlib")

        lazy = subprocess.run(
            [sys.executable, "-c",
             "import sys; from fantasy_projections import model, "
             "replay_origin, __main__; "
             "bad = [name for name in ('fantasy_projections.ml_replay_runner', "
             "'fantasy_projections.ml_replay', "
             "'fantasy_projections.ml_features') if name in sys.modules]; "
             "assert not bad, bad; print('lazy')"],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            timeout=60)
        self.assertEqual(lazy.returncode, 0, lazy.stderr)
        self.assertEqual(lazy.stdout.strip(), "lazy")


if __name__ == "__main__":
    unittest.main()
