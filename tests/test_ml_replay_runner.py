"""Regression tests for ml replay runner."""
from __future__ import annotations

from pathlib import Path
import ast
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from . import ml_components as mc
from . import ml_components_real as mcr
from . import ml_counts
from . import ml_direct as md
from . import ml_ensemble as me
from . import ml_features as mf
from . import ml_forest as ff
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import ml_replay_runner as mrr
from . import ml_shooting as ms
from . import model
from . import scoring_line as sl
from . import test_ml_components as tc
from . import test_ml_counts as tcnt
from . import test_ml_direct as td
from . import test_ml_prediction_contract as tp
from . import test_ml_replay as tr
from . import test_ml_shooting as tshoot


# Ml replay runner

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


# Ml candidate fallbacks

FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" /
                "part2_task1" / "feature_fixture.json")


def _assert_outcome(test, output, *, expected_status=None, expected_reason=None):
    outcome = output.get("predictionOutcome")
    test.assertIsInstance(outcome, dict)
    if expected_status is not None:
        test.assertEqual(outcome["status"], expected_status)
    if expected_reason is not None:
        test.assertIn(expected_reason, outcome.get("reasons") or [])
    mpc.validate_prediction_outcome(
        outcome, output=output,
        expected_draw_count=(None if outcome["status"] == mpc.STATUS_EXCLUDED
                             else outcome["usableDrawCount"]))
    return outcome


def _assert_box_output(test, output, testcase, *, weights, draw_count, seed,
                       allow_rescore=False):
    outcome = _assert_outcome(test, output)
    validation = mr.validate_candidate_output(
        output, testcase, draw_count=draw_count, scoring_weights=weights,
        expected_seed=int(seed), allow_rescore=allow_rescore)
    test.assertTrue(validation["valid"])
    status = mpc.classify_output(output)
    if status == mpc.STATUS_EXCLUDED:
        test.assertEqual(validation["drawCount"], 0)
        test.assertIsNone(validation["scoreDraws"])
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            test.assertNotIn(key, output)
        return None
    test.assertEqual(validation["contractStatus"], status)
    box = output.get("boxScoreDraws")
    test.assertIsInstance(box, dict)
    resolved = sl.resolve_box_arrays(box, context="test candidate box")
    test.assertEqual(resolved["drawCount"], int(draw_count))
    minutes = sl.validate_minutes_array(
        output["minutesDraws"], label="candidate minutesDraws",
        length=int(draw_count), allow_zero=True)
    rescored = sl.score_box_arrays(
        resolved["fields"], weights, minutes=minutes,
        context="test candidate rescore")
    np.testing.assert_allclose(
        np.asarray(output["scoreDraws"], dtype=float), rescored,
        atol=1e-9, rtol=0)
    if status == mpc.STATUS_FALLBACK:
        meta = output.get("fallbackMetadata") or outcome.get("fallbackMetadata")
        test.assertIsInstance(meta, dict)
        test.assertEqual(meta["source"], meta["source"].strip())
        test.assertTrue(meta["version"])
        test.assertTrue(meta["reason"])
        test.assertGreater(meta["usableDrawCount"], 0)
        test.assertEqual(meta["scoringVersion"],
                         model.scoring_version(weights))
        test.assertEqual(meta["scoringWeightsSha256"],
                         mpc.scoring_identity(
                             model.scoring_version(weights),
                             weights)["scoringWeightsSha256"])
        test.assertEqual(meta["independentEvidence"],
                         not meta["delegatedToReleased"])
        if outcome.get("delegatedToReleased"):
            test.assertFalse(meta["independentEvidence"])
    else:
        test.assertIsNone(output.get("fallbackMetadata"))
    return validation


class DirectFallbackRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = mf.read_feature_dataset(td.FIXTURE_DATASET)
        cls.cases = cls.dataset["cases"]
        cls.outcomes = cls.dataset["outcomes"]
        cls.candidate = td.tiny_fit(
            cls.cases, cls.outcomes, cutoff="2027-01-15",
            feature_matrix=cls.dataset["features"])
        cls.base_case = copy.deepcopy(cls.cases[0])
        cls.base_case["targetDate"] = "2027-01-17"
        cls.base_case["origin"] = "2027-01-16T12:00:00+00:00"
        cls.base_case["informationCutoff"] = cls.base_case["origin"]
        cls.base_case["knownDateBound"] = cls.base_case["origin"]
        cls.base_case["outcomeId"] = mf.outcome_id(
            cls.base_case["targetDate"], cls.base_case["gameId"],
            cls.base_case["playerId"])
        cls.base_case["caseId"] = mr.replay.case_id(
            cls.base_case["origin"], cls.base_case["targetDate"],
            cls.base_case["playerId"], cls.base_case["gameId"])
        cls.base_case["seed"] = mf.case_seed(
            cls.base_case["origin"], cls.base_case["targetDate"],
            cls.base_case["gameId"], cls.base_case["playerId"],
            cls.base_case.get("scoringVersion", mr.PRIMARY_SCORING_VERSION),
            cls.base_case["featureVersion"])
        cls.seed = int(cls.base_case["seed"])
        cls.weights = dict(mr.PRIMARY_WEIGHTS)

    def test_unfitted_invalid_features_cutoff_scoring_and_official_zero(self):
        unfitted = md.DirectQuantileCandidate()
        output = unfitted.predict(
            self.base_case, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        outcome = _assert_outcome(self, output, expected_status="excluded")
        self.assertEqual(outcome["rawStatus"], "unavailable")
        self.assertIn("not_fitted", outcome["reasons"])
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertNotIn(key, output)
        validation = mr.validate_candidate_output(
            output, self.base_case, draw_count=6, scoring_weights=self.weights,
            expected_seed=self.seed, allow_rescore=False)
        self.assertEqual(validation["contractStatus"], "excluded")

        override = copy.deepcopy(self.base_case)
        override["coverage"]["statusOverride"] = True
        override_output = unfitted.predict(
            override, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        override_outcome = _assert_outcome(
            self, override_output, expected_status="official_status_zero")
        self.assertTrue(override_outcome["officialStatusZero"])
        self.assertEqual(override_output["scoreDraws"], [0.0] * 6)
        self.assertNotIn("boxScoreDraws", override_output)
        self.assertNotIn("minutesDraws", override_output)
        self.assertEqual(mr.validate_candidate_output(
            override_output, override, draw_count=6,
            scoring_weights=self.weights, expected_seed=self.seed,
            allow_rescore=False)["contractStatus"], "official_status_zero")

        wrong_case = copy.deepcopy(self.base_case)
        wrong_case["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        with self.assertRaises(ValueError):
            self.candidate.predict(
                wrong_case, draw_count=6, seed=self.seed,
                scoring_weights=self.weights)
        with self.assertRaisesRegex(ValueError, "cannot be rescored"):
            self.candidate.predict(
                self.base_case, draw_count=6, seed=self.seed,
                scoring_weights=mr.ALTERNATE_WEIGHTS)
        stale_case = copy.deepcopy(self.base_case)
        stale_case["targetDate"] = "2027-01-15"
        stale_output = self.candidate.predict(
            stale_case, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        self.assertIn("target_date_not_after_training_cutoff",
                      _assert_outcome(self, stale_output)["reasons"])
        bad_features = copy.deepcopy(self.base_case)
        bad_features["features"] = [None] * len(bad_features["features"])
        bad_output = self.candidate.predict(
            bad_features, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        self.assertIn("no_valid_features",
                      _assert_outcome(self, bad_output)["reasons"])
        truncated = copy.deepcopy(self.base_case)
        truncated["features"] = truncated["features"][:100]
        truncated["featureVectorLength"] = 100
        truncated_output = self.candidate.predict(
            truncated, draw_count=6, seed=self.seed,
            scoring_weights=self.weights)
        self.assertIn("missing_feature_columns",
                      _assert_outcome(self, truncated_output)["reasons"])

    def test_replayed_played_zero_and_official_override_remain_distinct(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        zero_line = tr.fixed_box_line(
            pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0,
            oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0, tf=0, ff=0)
        cases, outcomes = [], {}
        played_case = tr.make_case(
            "2027-01-10", "pz", "gzero", split="reserved_diagnostic",
            origin="2027-01-09T12:00:00+00:00")
        override_case = tr.make_case(
            "2027-01-12", "po", "gover", split="reserved_diagnostic",
            origin="2027-01-11T12:00:00+00:00", override=True)
        for case in (played_case, override_case):
            cases.append(case)
            outcome = tr.make_outcome(
                case["targetDate"], case["playerId"], case["gameId"],
                line=zero_line, minutes=18.0)
            outcomes[case["outcomeId"]] = outcome
        candidate = tp._SegmentedCandidate({}, draw_value=10.0)
        result = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights, fit=False,
            thresholds=[5.0, 10.0], bootstrap_replicates=3,
            include_case_lists=True)
        counts = result["caseCounts"]
        # Legacy usable metrics include the valid official override, while
        # the contract keeps official_status_zero separate from native usable.
        self.assertEqual(counts["usableScoredCases"], 2)
        self.assertEqual(counts["officialStatusZeroScoredCases"], 1)
        self.assertEqual(counts["contractUsablePredictionCases"], 1)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        statuses = {entry["caseId"]: entry
                    for entry in result["casePredictionStatuses"]}
        played = statuses[played_case["caseId"]]
        self.assertEqual(played["contractStatus"], "usable")
        self.assertEqual(played["predictionStatus"], "usable")
        override = statuses[override_case["caseId"]]
        self.assertEqual(override["contractStatus"], "official_status_zero")
        self.assertTrue(override["overrideApplied"])
        # Actual played zero is scored as zero, not an excluded/DNP outcome.
        self.assertEqual(result["metrics"]["usable"]["cases"], 2)
        self.assertIsNotNone(result["metrics"]["usable"]["metrics"])
        self.assertIsNotNone(result["metrics"]["usable"]["metrics"])
        self.assertIsNotNone(
            result["metrics"]["usable"]["metrics"]["strictBeatBrier"])


class ForestAdapterFallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidate, cls.outcomes, cls.donors = \
            ff.build_synthetic_audit_candidate()
        cls.weights = dict(mr.PRIMARY_WEIGHTS)
        cls.first_col = cls.candidate._selected_columns[0]
        cls.second_col = cls.candidate._selected_columns[1]

    def _thin_case(self, *, target_date="2026-02-01", player="pThin",
                   game="gThin", origin=None):
        case = ff._audit_case(
            "forest_thin", feature_values={self.first_col: 10.0,
                                           self.second_col: 0.0},
            target_date=target_date, origin=origin, player=player,
            team="T1", game=game)
        case["split"] = "forest_eval"
        return case

    def _early_cutoff_candidate(self):
        candidate = copy.deepcopy(self.candidate)
        candidate.training_cutoff = "2025-11-29"
        candidate.fit_manifest = mr.make_consumer_fit_manifest(
            model_version=candidate.candidateVersion,
            training_cutoff="2025-11-29",
            training_outcome_ids=["2025-11-28|gOld|pOld"],
            training_outcome_date_range={"from": "2025-11-28",
                                         "to": "2025-11-28"},
            feature_version=mf.FEATURE_VERSION,
            preprocessing_version="forest_growth_median_flag_preprocessing_1",
            execution_timestamp="2025-11-28T00:00:00+00:00")
        return candidate

    def _append_outcome(self, case):
        outcome = ff._audit_outcome(
            case["targetDate"], case["gameId"], case["playerId"],
            case["team"], 30.0,
            tr.fixed_box_line(pts=16, fgm=6, fga=12, fg3m=1, fg3a=3,
                              ftm=3, fta=4, oreb=1, dreb=4, ast=3, stl=1,
                              blk=1, tov=2, pf=2, tf=0, ff=0))
        self.outcomes[outcome["outcomeId"]] = outcome
        return outcome

    def test_thin_support_missing_features_and_coherent_lines(self):
        thin = self._thin_case()
        output = self.candidate.predict(
            thin, draw_count=10, seed=int(thin["seed"]),
            scoring_weights=self.weights)
        outcome = _assert_outcome(
            self, output, expected_status="fallback",
            expected_reason="thin_support_mixed_raw_simulator")
        meta = output["fallbackMetadata"]
        self.assertEqual(outcome["fallbackMetadata"], meta)
        self.assertEqual(meta["source"], self.candidate.candidateId)
        self.assertEqual(meta["version"], self.candidate.candidateVersion)
        self.assertEqual(meta["reason"], "thin_support_mixed_raw_simulator")
        self.assertEqual(meta["usableDrawCount"], 10)
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        self.assertEqual(meta["provenance"]["boxLinePolicy"],
                         "complete_16_field_observed_donor_box_lines_with_"
                         "aligned_minutes")
        _assert_box_output(self, output, thin, weights=self.weights,
                           draw_count=10, seed=int(thin["seed"]))
        self.assertEqual(output["outputKind"], "rescoreable_box")
        self.assertEqual(output["coverage"]["status"], "fallback")
        self.assertEqual(output["coverage"]["fallbackReason"],
                         "thin_support_mixed_raw_simulator")
        # Forest-only thin support remains a genuine whole-line fallback.
        early_thin = self._thin_case(
            target_date="2025-12-01", player="pOldThin", game="gOldThin",
            origin="2025-11-30T12:00:00+00:00")
        forest_only = self._early_cutoff_candidate().predict(
            early_thin, draw_count=8, seed=int(early_thin["seed"]),
            scoring_weights=self.weights)
        forest_meta = _assert_outcome(
            self, forest_only, expected_status="fallback")["fallbackMetadata"]
        self.assertEqual(forest_meta["reason"],
                         "thin_support_raw_unavailable_forest_only")
        _assert_box_output(self, forest_only, early_thin,
                           weights=self.weights, draw_count=8,
                           seed=int(early_thin["seed"]))
        # Missing/invalid feature rows route to explicit whole-line raw
        # fallback (or exclusion) and never fabricate zero draws.
        missing_features = self._thin_case(player="pMissingFeat",
                                           game="gMissingFeat")
        missing_features["features"] = None
        missing_out = self.candidate.predict(
            missing_features, draw_count=8, seed=int(missing_features["seed"]),
            scoring_weights=self.weights)
        missing_outcome = _assert_outcome(
            self, missing_out, expected_status="fallback")
        self.assertIn("missing_or_invalid_target_features",
                      missing_outcome["reasons"])
        self.assertFalse(missing_out["fallbackMetadata"]["delegatedToReleased"])
        _assert_box_output(self, missing_out, missing_features,
                           weights=self.weights, draw_count=8,
                           seed=int(missing_features["seed"]))
        invalid_features = self._thin_case(
            target_date="2025-12-01", player="pInvalidFeat",
            game="gInvalidFeat", origin="2025-11-30T12:00:00+00:00")
        invalid_features["features"] = ["not-a-number"] * \
            len(invalid_features["features"])
        invalid_out = self._early_cutoff_candidate().predict(
            invalid_features, draw_count=8, seed=int(invalid_features["seed"]),
            scoring_weights=self.weights)
        invalid_outcome = _assert_outcome(
            self, invalid_out, expected_status="excluded")
        self.assertEqual(invalid_outcome["rawStatus"], "unavailable")
        self.assertIn("missing_or_invalid_target_features",
                      invalid_outcome["reasons"])
        self.assertIn("no_forest_or_raw_donors_available",
                      invalid_outcome["reasons"])
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertNotIn(key, invalid_out)

    def test_absent_donor_central_provider_and_official_zero(self):
        no_raw = ff._audit_case(
            "forest_no_raw",
            feature_values={self.first_col: 10.0, self.second_col: 10.0},
            target_date="2025-12-01",
            origin="2025-11-30T12:00:00+00:00",
            player="pNoRaw", team="T1", game="gNoRaw")
        no_raw["split"] = "forest_eval"
        replay_candidate = self._early_cutoff_candidate()
        sim = replay_candidate.simulate_case(
            no_raw, draw_count=10, seed=int(no_raw["seed"]),
            scoring_weights=self.weights)
        self.assertTrue(sim["unavailable"])
        output = sim["output"]
        outcome = _assert_outcome(
            self, output, expected_status="excluded",
            expected_reason="no_forest_or_raw_donors_available")
        self.assertEqual(outcome["rawStatus"], "unavailable")
        self.assertEqual(outcome["usableDrawCount"], 0)
        self.assertIsNone(outcome["fallbackMetadata"])
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertNotIn(key, output)
        validated = mr.validate_candidate_output(
            output, no_raw, draw_count=10, scoring_weights=self.weights,
            expected_seed=int(no_raw["seed"]), allow_rescore=True)
        self.assertEqual(validated["contractStatus"], "excluded")
        self.assertIsNone(validated["scoreDraws"])

        thin = self._thin_case(player="pThinReplay", game="gThinReplay")
        self._append_outcome(thin)
        outcome_no_raw = self._append_outcome(no_raw)
        weights = self.weights
        provider = mpc.StubReleasedProvider(
            base_score=17.0, spread=8.0, seed_salt=5)
        replay = mr.run_replay(
            replay_candidate, cases=copy.deepcopy([thin, no_raw]),
            outcomes=dict(self.outcomes),
            evaluation_split="forest_eval",
            training_split="forest_training", draw_count=10,
            scoring_weights=weights, fit=False,
            released_provider=provider, thresholds=[5.0, 10.0],
            bootstrap_replicates=3, include_case_lists=True)
        counts = replay["caseCounts"]
        self.assertEqual(counts["fallbackPredictionCases"], 2)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        self.assertEqual(counts["releasedFallbackPredictionCases"], 1)
        self.assertEqual(replay["releasedFallback"]
                         ["exactReferenceDistributionMatches"], 1)
        statuses = {entry["caseId"]: entry
                    for entry in replay["casePredictionStatuses"]}
        thin_entry = statuses[thin["caseId"]]
        self.assertFalse(thin_entry["releasedFallback"])
        self.assertEqual(thin_entry["fallbackMetadata"]["reason"],
                         "thin_support_mixed_raw_simulator")
        released_entry = statuses[no_raw["caseId"]]
        self.assertTrue(released_entry["releasedFallback"])
        meta = released_entry["fallbackMetadata"]
        self.assertEqual(meta["source"], "stub_released_simulator")
        self.assertEqual(meta["version"], "stub-released-simulator-1")
        self.assertEqual(meta["reason"], "no_forest_or_raw_donors_available")
        self.assertEqual(meta["usableDrawCount"], 10)
        self.assertTrue(meta["delegatedToReleased"])
        self.assertFalse(meta["independentEvidence"])
        self.assertEqual(meta["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(
            meta["scoringWeightsSha256"],
            mpc.scoring_identity(mr.PRIMARY_SCORING_VERSION,
                                 weights)["scoringWeightsSha256"])
        self.assertFalse(released_entry["releasedFallback"] is False)
        # Score-only released fallback must never invent boxes or minutes.
        reference = mr._released_reference_predict(
            provider, no_raw, 10, int(no_raw["seed"]), weights,
            mr.PRIMARY_SCORING_VERSION)
        provider_draws = provider.predict(
            no_raw, draw_count=10, seed=int(no_raw["seed"]),
            scoring_weights=weights)["scoreDraws"]
        self.assertEqual(reference["scoreDraws"].tolist(),
                         [float(value) for value in provider_draws])
        fallback_output = mr._released_fallback_output(
            replay_candidate, no_raw, reference, 10, int(no_raw["seed"]),
            weights, mr.PRIMARY_SCORING_VERSION, "2025-11-29",
            "no_forest_or_raw_donors_available")
        self.assertEqual(fallback_output["scoreDraws"], provider_draws)
        self.assertNotIn("boxScoreDraws", fallback_output)
        self.assertNotIn("minutesDraws", fallback_output)
        self.assertEqual(fallback_output["coverage"]["boxLinePolicy"],
                         "score_only_no_boxes_or_minutes_invented")
        # Coherent raw-box provider fallback carries whole lines + minutes.
        box_provider = tp._BoxReleasedProvider(minutes=27.5)
        box_reference = mr._released_reference_predict(
            box_provider, no_raw, 10, int(no_raw["seed"]), weights,
            mr.PRIMARY_SCORING_VERSION)
        box_fallback = mr._released_fallback_output(
            replay_candidate, no_raw, box_reference, 10, int(no_raw["seed"]),
            weights, mr.PRIMARY_SCORING_VERSION, "2025-11-29",
            "no_forest_or_raw_donors_available")
        box_validation = _assert_box_output(
            self, box_fallback, no_raw, weights=weights, draw_count=10,
            seed=int(no_raw["seed"]))
        self.assertEqual(box_validation["contractStatus"], "fallback")
        self.assertEqual(box_fallback["coverage"]["boxLinePolicy"],
                         "coherent_whole_released_box_lines")
        self.assertEqual(box_fallback["minutesDraws"], [27.5] * 10)
        self.assertEqual(
            box_fallback["boxScoreDraws"],
            {field: [int(box_provider.line[field])] * 10
             for field in model.COUNTS})
        # Incompatible/incomplete box lines are rejected, never patched.
        incomplete = tp._BoxReleasedProvider(minutes=27.5)
        incomplete.line.pop("tf")
        incomplete_replay = mr.run_replay(
            replay_candidate, cases=copy.deepcopy([no_raw]),
            outcomes={outcome_no_raw["outcomeId"]:
                      outcome_no_raw},
            evaluation_split="forest_eval",
            training_split="forest_training", draw_count=10,
            scoring_weights=weights, fit=False,
            released_provider=incomplete, thresholds=[5.0, 10.0],
            bootstrap_replicates=2, include_case_lists=True)
        self.assertEqual(incomplete_replay["caseCounts"]
                         ["fallbackPredictionCases"], 0)
        self.assertEqual(incomplete_replay["caseCounts"]
                         ["excludedPredictionCases"], 1)
        self.assertTrue(any(
            "released_provider_invalid_box_lines" in key
            for key in incomplete_replay["excludedReasons"]))

        override = copy.deepcopy(thin)
        override["coverage"]["statusOverride"] = True
        override["playerId"] = "pOverride"
        override["gameId"] = "gOverride"
        override["caseId"] = "override-forest-case"
        override_out = self.candidate.predict(
            override, draw_count=6, seed=7, scoring_weights=weights)
        override_outcome = _assert_outcome(
            self, override_out, expected_status="official_status_zero")
        self.assertTrue(override_outcome["officialStatusZero"])
        self.assertEqual(override_out["scoreDraws"], [0.0] * 6)
        self.assertEqual(override_out["minutesDraws"], [0.0] * 6)
        for field in model.COUNTS:
            self.assertEqual(override_out["boxScoreDraws"][field], [0] * 6)
        self.assertFalse(override_out["fallback"])
        validated_override = mr.validate_candidate_output(
            override_out, override, draw_count=6,
            scoring_weights=weights, expected_seed=7,
            allow_rescore=False)
        self.assertEqual(validated_override["contractStatus"],
                         "official_status_zero")


class ComponentsAdapterFallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)
        cls.weights = dict(mr.PRIMARY_WEIGHTS)

    def candidate(self, **overrides):
        options = dict(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=self.donors, evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        options.update(overrides)
        return mc.ComponentsCandidate(**options)

    def test_usable_fixture_component_contract_and_coherent_lines(self):
        output = self.candidate().predict(
            self.case, draw_count=8, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        outcome = _assert_outcome(self, output, expected_status="usable")
        self.assertFalse(outcome["officialStatusZero"])
        self.assertIsNone(outcome["fallbackMetadata"])
        self.assertEqual(output["outputKind"], "rescoreable_box")
        self.assertFalse(output["delegatedToReleased"])
        self.assertFalse(output["provenance"]["delegatedToReleased"])
        self.assertTrue(output["provenance"]["independentEvidence"])
        _assert_box_output(self, output, self.case, weights=self.weights,
                           draw_count=8, seed=int(self.case["seed"]))

    def test_missing_head_baseline_minutes_and_features_policies(self):
        missing_shooting = self.candidate(shooting_head=None,
                                          fallback_mode="exclude")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            missing_shooting.predict(
                self.case, draw_count=6, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "SHOOTING_UNAVAILABLE")
        empirical = self.candidate(shooting_head=None,
                                   fallback_mode="empirical_donor")
        emp_out = empirical.predict(
            self.case, draw_count=6, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        emp_outcome = _assert_outcome(
            self, emp_out, expected_status="fallback",
            expected_reason="all_empirical_donor_fallback")
        meta = emp_out["fallbackMetadata"]
        self.assertEqual(outcome_reason(emp_outcome), "all_empirical_donor_fallback")
        self.assertEqual(meta["source"], mc.CANDIDATE_ID)
        self.assertEqual(meta["version"], mc.COMPOSER_VERSION)
        self.assertEqual(meta["reason"], "all_empirical_donor_fallback")
        self.assertEqual(meta["usableDrawCount"], 6)
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        _assert_box_output(self, emp_out, self.case, weights=self.weights,
                           draw_count=6, seed=int(self.case["seed"]))

        class NoneExposureHead:
            def expose(self, *args, **kwargs):
                return None

        missing_baseline = self.candidate(
            baseline_exposure_provider=NoneExposureHead(),
            ablation="shooting_only", fallback_mode="exclude")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            missing_baseline.predict(
                self.case, draw_count=6, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        self.assertIn(caught.exception.code,
                      ("EXPOSURE_UNAVAILABLE", "BASELINE_EXPOSURE_UNAVAILABLE"))
        missing_baseline_fallback = self.candidate(
            baseline_exposure_provider=NoneExposureHead(),
            ablation="shooting_only", fallback_mode="empirical_donor")
        baseline_out = missing_baseline_fallback.predict(
            self.case, draw_count=6, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        _assert_outcome(self, baseline_out, expected_status="fallback")
        _assert_box_output(self, baseline_out, self.case, weights=self.weights,
                           draw_count=6, seed=int(self.case["seed"]))

        missing_minutes = self.candidate(minutes_head=None,
                                         fallback_mode="exclude")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            missing_minutes.predict(
                self.case, draw_count=6, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "MINUTES_UNAVAILABLE")
        bad_shape = self.candidate(
            minutes_head=tc.BrokenExposureHead("draw_count"),
            fallback_mode="exclude")
        with self.assertRaises(ValueError):
            bad_shape.predict(
                self.case, draw_count=6, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        bad_shape_fallback = self.candidate(
            minutes_head=tc.BrokenExposureHead("draw_count"),
            fallback_mode="empirical_donor")
        shape_out = bad_shape_fallback.predict(
            self.case, draw_count=6, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        _assert_outcome(self, shape_out, expected_status="fallback")
        _assert_box_output(self, shape_out, self.case, weights=self.weights,
                           draw_count=6, seed=int(self.case["seed"]))

        missing_features = copy.deepcopy(self.case)
        missing_features["features"] = None
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            self.candidate(fallback_mode="exclude").predict(
                missing_features, draw_count=6,
                seed=int(missing_features["seed"]),
                scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "INVALID_FEATURES")
        feature_fallback = self.candidate(
            fallback_mode="empirical_donor").predict(
                missing_features, draw_count=6,
                seed=int(missing_features["seed"]),
                scoring_weights=self.weights)
        _assert_outcome(self, feature_fallback, expected_status="fallback")
        _assert_box_output(self, feature_fallback, missing_features,
                           weights=self.weights, draw_count=6,
                           seed=int(missing_features["seed"]))

        stale = copy.deepcopy(self.case)
        stale_candidate = self.candidate(
            training_cutoff="2099-01-01", fallback_mode="exclude")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            stale_candidate.predict(
                stale, draw_count=6, seed=int(stale["seed"]),
                scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "STALE_FIT_CUTOFF")
        stale_fallback = self.candidate(
            training_cutoff="2099-01-01",
            fallback_mode="empirical_donor").predict(
                stale, draw_count=6, seed=int(stale["seed"]),
                scoring_weights=self.weights)
        stale_outcome = _assert_outcome(
            self, stale_fallback, expected_status="excluded")
        self.assertEqual(stale_fallback["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertNotIn("boxScoreDraws", stale_fallback)
        self.assertNotIn("scoreDraws", stale_fallback)

    def test_required_discipline_policy_and_coherent_substitution(self):
        incomplete_line = tc.base_line(pf=2, tf=0, ff=0)
        incomplete_line.pop("pf")
        complete_line = tc.base_line(pf=4, tf=0, ff=1)
        missing_donor = tc.outcome_record(
            "2026-12-20", player_id="p-missing", game_id="g-missing",
            minutes=28.0, starter=False, line=incomplete_line)
        complete_donor = tc.outcome_record(
            "2026-12-20", player_id="p-complete", game_id="g-complete",
            minutes=28.0, starter=False, line=complete_line)
        donors = mc.donor_pool_from_outcomes([missing_donor, complete_donor])
        output = self.candidate(
            minutes_head=tc.ConstantMinutesHead(28.0), donors=donors,
            training_cutoff="2026-12-20").predict(
                self.case, draw_count=32, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        outcome = _assert_outcome(
            self, output, expected_status="fallback",
            expected_reason="discipline_missing_substituted")
        meta = output["fallbackMetadata"]
        self.assertEqual(meta["source"], mc.CANDIDATE_ID)
        self.assertEqual(meta["version"], mc.COMPOSER_VERSION)
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        self.assertIn("DISCIPLINE_FIELDS_MISSING_SKIPPED",
                      output["provenance"]["discipline"]["reasons"])
        self.assertTrue(any(output["fallbackFlags"]))
        self.assertEqual(output["boxScoreDraws"]["pf"], [4] * 32)
        _assert_box_output(self, output, self.case, weights=self.weights,
                           draw_count=32, seed=int(self.case["seed"]))
        # Unverified complete numeric discipline stays tagged, not zeroed.
        unverified = tc.outcome_record(
            "2026-12-20", player_id="p-unverified", minutes=28.0,
            starter=False, line=complete_line, discipline_verified=False)
        unverified_output = self.candidate(
            minutes_head=tc.ConstantMinutesHead(28.0),
            donors=mc.donor_pool_from_outcomes([unverified]),
            training_cutoff="2026-12-20").predict(
                self.case, draw_count=8, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        unverified_outcome = _assert_outcome(
            self, unverified_output, expected_status="usable")
        self.assertIn("DISCIPLINE_PARTIALLY_VERIFIED",
                      unverified_output["provenance"]["discipline"]["reasons"])
        _assert_box_output(self, unverified_output, self.case,
                           weights=self.weights, draw_count=8,
                           seed=int(self.case["seed"]))
        only_missing = mc.donor_pool_from_outcomes([missing_donor])
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            self.candidate(
                minutes_head=tc.ConstantMinutesHead(28.0),
                donors=only_missing, fallback_mode="exclude",
                training_cutoff="2026-12-20").predict(
                    self.case, draw_count=4, seed=int(self.case["seed"]),
                    scoring_weights=self.weights)
        self.assertEqual(caught.exception.code, "NO_COMPLETE_DISCIPLINE_DONOR")
        with self.assertRaises(mc.ComponentUnavailableError) as caught:
            self.candidate(
                minutes_head=tc.ConstantMinutesHead(28.0),
                donors=only_missing, fallback_mode="empirical_donor",
                training_cutoff="2026-12-20").predict(
                    self.case, draw_count=4, seed=int(self.case["seed"]),
                    scoring_weights=self.weights)
        self.assertEqual(caught.exception.code,
                         "ALL_EMPIRICAL_FALLBACK_UNAVAILABLE")

    def test_head_fallback_and_delegated_released_propagation(self):
        fixture_shooting = mc.FixtureShootingHead()

        class FallbackShootingHead:
            source_version = "fallback-shooting-test-1"

            def predict_fragment(self, case, exposure, *, seed=None,
                                 feature_context=None, metadata=None,
                                 **kwargs):
                fields = fixture_shooting.predict_fragment(
                    case, exposure, seed=seed,
                    feature_context=feature_context, metadata=metadata)
                n = len(exposure["gameMinutes"])
                fallback_flags = [True] * n
                return {
                    "shooting": fields,
                    "coverage": {"status": "fallback",
                                 "reason": "shooting_head_fallback"},
                    "fallbackFlags": fallback_flags,
                    "forecastBasis": "fallback_shooting_fixture",
                }

        fallback_output = self.candidate(
            shooting_head=FallbackShootingHead()).predict(
                self.case, draw_count=8, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        fallback_outcome = _assert_outcome(
            self, fallback_output, expected_status="fallback",
            expected_reason="shooting_head_fallback")
        self.assertFalse(fallback_output["fallbackMetadata"]["delegatedToReleased"])
        self.assertTrue(fallback_output["fallbackMetadata"]["independentEvidence"])
        self.assertTrue(any(fallback_output["fallbackFlags"]))
        self.assertTrue(fallback_output["coverage"]["headFallbacks"])
        _assert_box_output(self, fallback_output, self.case,
                           weights=self.weights, draw_count=8,
                           seed=int(self.case["seed"]))

        class DelegatedShootingHead:
            source_version = "delegated-shooting-test-1"

            def predict_fragment(self, case, exposure, *, seed=None,
                                 scoring_weights=None, feature_context=None,
                                 metadata=None, **kwargs):
                fields = fixture_shooting.predict_fragment(
                    case, exposure, seed=seed, feature_context=feature_context,
                    metadata=metadata)
                n = len(exposure["gameMinutes"])
                weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
                sv = model.scoring_version(weights)
                meta = mpc.build_fallback_metadata(
                    source="released_baseline_model", version="released-1",
                    reason="released_baseline_head", usable_draw_count=n,
                    scoring_version=sv, scoring_weights=weights,
                    delegated_to_released=True)
                return {
                    "shooting": fields,
                    "coverage": {"status": "fallback",
                                 "reason": "released_baseline_head"},
                    "fallbackMetadata": copy.deepcopy(meta),
                    "delegatedToReleased": True,
                    "forecastBasis": "released_model_fallback",
                    "fallbackFlags": [True] * n,
                }

        delegated_output = self.candidate(
            shooting_head=DelegatedShootingHead()).predict(
                self.case, draw_count=8, seed=int(self.case["seed"]),
                scoring_weights=self.weights)
        delegated_outcome = _assert_outcome(
            self, delegated_output, expected_status="fallback",
            expected_reason="released_baseline_head")
        meta = delegated_output["fallbackMetadata"]
        self.assertTrue(meta["delegatedToReleased"])
        self.assertFalse(meta["independentEvidence"])
        self.assertTrue(delegated_outcome["delegatedToReleased"])
        self.assertTrue(delegated_output["delegatedToReleased"])
        head_fallbacks = meta["provenance"]["headFallbacks"]
        self.assertTrue(head_fallbacks)
        self.assertEqual(head_fallbacks[0]["source"],
                         "released_baseline_model")
        self.assertEqual(head_fallbacks[0]["reason"],
                         "released_baseline_head")
        self.assertTrue(head_fallbacks[0]["delegatedToReleased"])
        _assert_box_output(self, delegated_output, self.case,
                           weights=self.weights, draw_count=8,
                           seed=int(self.case["seed"]))
        validated = me.validate_component_prediction(
            delegated_output,
            target_scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=self.weights)
        self.assertEqual(validated["contractStatus"], "fallback")
        self.assertTrue(validated["delegatedToReleased"])
        self.assertFalse(validated["independentEvidence"])
        self.assertFalse(validated["independence"]["independentEvidence"])
        fit_case = {
            "caseId": self.case["caseId"], "outcomeId": self.case["outcomeId"],
            "actual": 12.0, "caseWeight": 1.0, "playedEligible": True,
            "officialZeroOverride": False,
            "components": {},
        }
        fit_case["components"] = {
            "composer": {
                "available": True, "status": "fallback",
                "explicitFallback": True,
                "scoreDraws": np.asarray(delegated_output["scoreDraws"]),
            }
        }
        self.assertIsNone(me._case_fit_draws(fit_case, ["composer"]))
        with self.assertRaises(ValueError):
            me.fit_case_terms([fit_case], ["composer"])

    def test_replay_provider_fallback_exact_and_box_policy(self):
        missing = self.candidate(shooting_head=None, fallback_mode="exclude")
        replay_kwargs = dict(
            cases=copy.deepcopy(self.dataset["cases"]),
            outcomes=self.dataset["outcomes"],
            evaluation_split="fixture_validation", training_split="training",
            draw_count=6, scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", bootstrap_replicates=2,
            include_case_lists=True)
        provider = mpc.StubReleasedProvider(
            base_score=19.0, spread=9.0, seed_salt=4)
        with_provider = mr.run_replay(
            missing, released_provider=provider, **replay_kwargs)
        counts = with_provider["caseCounts"]
        self.assertEqual(counts["fallbackPredictionCases"], 14)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        self.assertEqual(counts["releasedFallbackPredictionCases"], 14)
        self.assertEqual(counts["releasedFallbackScoredCases"], 11)
        self.assertEqual(with_provider["releasedFallback"]
                         ["exactReferenceDistributionMatches"], 14)
        entry = next(item for item in with_provider["casePredictionStatuses"]
                     if item["predictionStatus"] == "fallback")
        meta = entry["fallbackMetadata"]
        self.assertEqual(meta["source"], "stub_released_simulator")
        self.assertEqual(meta["version"], "stub-released-simulator-1")
        self.assertEqual(meta["usableDrawCount"], 6)
        self.assertTrue(meta["delegatedToReleased"])
        self.assertFalse(meta["independentEvidence"])
        self.assertEqual(with_provider["metrics"]["fallback"]["cases"], 11)
        self.assertEqual(
            with_provider["metrics"]["fallback"]["componentMetrics"], {})
        self.assertIsNone(with_provider["metrics"]["fallback"]["minutesMetrics"])
        # Box-capable released provider supplies coherent whole lines/minutes.
        box_provider = tp._BoxReleasedProvider(minutes=27.5)
        box_replay = mr.run_replay(
            missing, released_provider=box_provider, **replay_kwargs)
        box_entry = next(
            item for item in box_replay["casePredictionStatuses"]
            if item["predictionStatus"] == "fallback")
        self.assertTrue(box_entry["releasedFallback"])
        self.assertGreaterEqual(
            box_replay["releasedFallback"]["exactReferenceDistributionMatches"],
            1)
        self.assertIsNotNone(
            box_replay["metrics"]["fallback"]["minutesMetrics"])


def outcome_reason(outcome):
    return outcome.get("reason") if isinstance(outcome, dict) else None


class HeadShootingCountsAndRealSeamTests(unittest.TestCase):
    def test_shooting_and_counts_contract_outputs(self):
        dataset = tshoot.fixture_dataset()
        exposure = tshoot.exposure_fixture()
        case = next(c for c in dataset["cases"]
                    if c["caseId"] == exposure["caseId"])
        fitted = tshoot.fitted_candidate()
        usable = fitted.predict(
            case, draw_count=exposure["drawCount"], seed=exposure["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS, metadata={"exposure": exposure})
        _assert_box_output(self, usable, case, weights=mr.PRIMARY_WEIGHTS,
                           draw_count=exposure["drawCount"],
                           seed=exposure["seed"])
        self.assertEqual(usable["predictionOutcome"]["status"], "usable")
        empty = ms.ShootingHeads().fit([], {}, training_cutoff="2027-01-12")
        fallback_case = copy.deepcopy(case)
        fallback_case["features"] = [0.0] * len(mf.FEATURE_COLUMNS)
        exposure8 = mr.build_deterministic_exposure_fixture(
            fallback_case, draw_count=8)
        fallback = empty.predict(
            fallback_case, draw_count=8, seed=int(fallback_case["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure8})
        fallback_outcome = _assert_outcome(
            self, fallback, expected_status="fallback",
            expected_reason="head_fallback")
        self.assertEqual(fallback_outcome["fallbackMetadata"]["source"],
                         empty.candidateId)
        self.assertEqual(fallback_outcome["fallbackMetadata"]["version"],
                         empty.candidateVersion)
        self.assertEqual(fallback_outcome["fallbackMetadata"]
                         ["usableDrawCount"], 8)
        _assert_box_output(self, fallback, fallback_case,
                           weights=mr.PRIMARY_WEIGHTS, draw_count=8,
                           seed=int(fallback_case["seed"]))
        override_case = next(
            c for c in dataset["cases"]
            if (c.get("knownStatus") or {}).get("category") == "out")
        override = ms.ShootingHeads().predict(
            override_case, draw_count=8, seed=override_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        override_outcome = _assert_outcome(
            self, override, expected_status="official_status_zero")
        self.assertTrue(override_outcome["officialStatusZero"])
        self.assertEqual(override["scoreDraws"], [0.0] * 8)
        self.assertEqual(override["minutesDraws"], [0.0] * 8)
        for field in model.COUNTS:
            self.assertEqual(override["boxScoreDraws"][field], [0] * 8)
        self.assertEqual(mr.validate_candidate_output(
            override, override_case, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(override_case["seed"]),
            allow_rescore=False)["contractStatus"], "official_status_zero")

        cases, outcomes = tcnt.synthetic_training_set()
        counts_model = tcnt.fit_small(cases, outcomes)
        missing_case = tcnt.make_case(
            "2026-01-15", player="PX", game="GX", features=None, seed=555)
        missing_case["features"] = None
        counts_out = counts_model.predict(
            missing_case, draw_count=16, seed=555)
        counts_outcome = _assert_outcome(
            self, counts_out, expected_status="fallback",
            expected_reason="missing_case_features_role_pooled_prior")
        self.assertEqual(counts_outcome["fallbackMetadata"]["source"],
                         counts_model.candidateId)
        self.assertEqual(counts_outcome["fallbackMetadata"]["version"],
                         counts_model.candidateVersion)
        self.assertEqual(counts_outcome["fallbackMetadata"]
                         ["usableDrawCount"], 16)
        _assert_box_output(self, counts_out, missing_case,
                           weights=mr.PRIMARY_WEIGHTS, draw_count=16,
                           seed=555, allow_rescore=True)
        counts_override = copy.deepcopy(cases[0])
        counts_override["coverage"] = {
            **counts_override.get("coverage", {}), "statusOverride": True}
        counts_override_out = ml_counts.CountHeadModel().predict(
            counts_override, draw_count=6, seed=999,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        override_outcome = _assert_outcome(
            self, counts_override_out, expected_status="official_status_zero")
        self.assertTrue(override_outcome["officialStatusZero"])
        self.assertEqual(counts_override_out["scoreDraws"], [0.0] * 6)
        for field in model.COUNTS:
            self.assertEqual(counts_override_out["boxScoreDraws"][field],
                             [0] * 6)
        self.assertEqual(mr.validate_candidate_output(
            counts_override_out, counts_override, draw_count=6,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=999,
            allow_rescore=False)["contractStatus"], "official_status_zero")

    def test_components_real_override_and_real_head_metadata_propagation(self):
        class DummyCandidate:
            candidateId = mc.CANDIDATE_ID
            candidateVersion = mcr.REAL_HEADS_CANDIDATE_VERSION
            outputKind = mc.ComponentsCandidate.outputKind
            arm = "independent_heads"
            ablation = "combined"
            training_cutoff = "2026-09-30"

        case = tcnt.make_case("2026-11-10", player="P1", game="G1",
                              split="development", seed=4242)
        override_out = mcr._status_override_output(
            DummyCandidate(), case, 6, 4242, dict(mr.PRIMARY_WEIGHTS))
        outcome = _assert_outcome(
            self, override_out, expected_status="official_status_zero")
        self.assertTrue(outcome["officialStatusZero"])
        self.assertEqual(override_out["scoreDraws"], [0.0] * 6)
        self.assertEqual(override_out["minutesDraws"], [0.0] * 6)
        for field in model.COUNTS:
            self.assertEqual(override_out["boxScoreDraws"][field], [0] * 6)
        self.assertEqual(mr.validate_candidate_output(
            override_out, case, draw_count=6,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=4242,
            allow_rescore=False)["contractStatus"], "official_status_zero")

        exposure = mr.build_deterministic_exposure_fixture(case, draw_count=6)
        fixture_fields = mc.FixtureShootingHead().predict_fragment(
            case, exposure, seed=4242)
        meta = mpc.build_fallback_metadata(
            source="released_shooting_baseline", version="released-1",
            reason="real_head_fallback", usable_draw_count=6,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=mr.PRIMARY_WEIGHTS, delegated_to_released=True)

        class StubShootingHeads:
            candidateVersion = "stub-shooting-1"

            def predict(self, case, *, draw_count=320, seed=None,
                        scoring_weights=None, metadata=None):
                n = int(draw_count)
                return {
                    "boxScoreDraws": {
                        field: [int(values[i % len(values)]) for i in range(n)]
                        for field, values in fixture_fields.items()},
                    "coverage": {"status": "fallback",
                                 "reason": "real_head_fallback"},
                    "fallbackMetadata": copy.deepcopy(meta),
                    "delegatedToReleased": True,
                    "forecastBasis": "released_model_fallback",
                    "provenance": {"source": "released_shooting_baseline",
                                   "version": "released-1"},
                }

        adapter = mcr.RealShootingHead(StubShootingHeads())
        fragment = adapter.predict_fragment(
            case, exposure, draw_count=6, seed=4242,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertIn("shooting", fragment)
        self.assertEqual(fragment["coverage"]["status"], "fallback")
        self.assertTrue(fragment["delegatedToReleased"])
        self.assertEqual(fragment["fallbackMetadata"]["source"],
                         "released_shooting_baseline")

        class StubCountsModel:
            candidateVersion = "stub-counts-1"

            def predict_counts(self, case, exposure, *, seed=None,
                               scoring_weights=None):
                counts = {stat: np.zeros(6, dtype=np.int64)
                          for stat in mc.COUNT_FIELDS}
                component = {
                    "coverage": {"status": "fallback",
                                 "reason": "counts_head_fallback"},
                    "fallbackMetadata": copy.deepcopy(meta),
                    "delegatedToReleased": True,
                    "forecastBasis": "released_model_fallback",
                    "provenance": {"source": "released_counts_baseline",
                                   "version": "released-1"},
                }
                return {"counts": counts, "metadata": {"coverage": component["coverage"]},
                        "componentOutput": component}

        counts_fragment = mcr.RealCountsHead(StubCountsModel()).predict_fragment(
            case, exposure, draw_count=6, seed=4242,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertIn("counts", counts_fragment)
        self.assertEqual(counts_fragment["coverage"]["status"], "fallback")
        self.assertTrue(counts_fragment["delegatedToReleased"])
        self.assertEqual(counts_fragment["fallbackMetadata"]["source"],
                         "released_shooting_baseline")


class EnsembleComposerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)
        cls.weights = dict(mr.PRIMARY_WEIGHTS)
        cls.composer = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=cls.donors, evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)

    def _direct_component(self, value=11.0, draw_count=8):
        return {
            "candidateId": "direct_component", "candidateVersion": "1",
            "league": self.case["league"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "featureVersion": self.case["featureVersion"],
            "origin": self.case["origin"], "gameId": self.case["gameId"],
            "playerId": self.case["playerId"],
            "outputKind": "score_only",
            "forecastBasis": "direct_component",
            "coverage": {"status": "usable", "reason": "direct_component"},
            "trainingCutoff": "2027-01-05",
            "sourceVersions": {"direct": "1"},
            "seed": int(self.case["seed"]),
            "scoreDraws": [float(value)] * draw_count,
            "provenance": {"source": "direct_component", "version": "1"},
        }

    def test_score_only_cannot_enter_box_mixture_and_weights_reporting(self):
        composer_out = self.composer.predict(
            self.case, draw_count=8, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        direct = self._direct_component(11.0, 8)
        with self.assertRaisesRegex(ValueError, "rescoreable|score_only"):
            me.sample_ensemble_case(
                self.case, {"composer": composer_out, "direct": direct},
                {"composer": 0.5, "direct": 0.5},
                ensemble_kind="rescoreable_box",
                scoring_weights=self.weights,
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                draw_count=8, seed=int(self.case["seed"]),
                training_cutoff="2027-01-05")
        # A rescoreable component can enter a score-only mixture without
        # exposing boxes/minutes; effective weights and frozen state report.
        score_mix = me.sample_ensemble_case(
            self.case, {"composer": composer_out, "direct": direct},
            {"composer": 0.6, "direct": 0.4},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(self.case["seed"]), training_cutoff="2027-01-05")
        self.assertNotIn("boxScoreDraws", score_mix)
        self.assertNotIn("minutesDraws", score_mix)
        self.assertEqual(score_mix["effectiveWeights"],
                         {"composer": 0.6, "direct": 0.4})
        self.assertTrue(score_mix["coverage"]["frozen"])
        self.assertFalse(score_mix["coverage"]["renormalized"])
        self.assertEqual(
            score_mix["coverage"]["componentRescoring"]["rescoredComponents"],
            ["composer"])
        self.assertEqual(
            score_mix["coverage"]["componentRescoring"]
            ["directScoreComponents"], ["direct"])
        _assert_outcome(self, score_mix, expected_status="usable")
        # Missing component under frozen renormalization: effective weights
        # sum to one and the fallback basis/reason is reported.
        renormalized = me.sample_ensemble_case(
            self.case, {"composer": composer_out},
            {"composer": 0.6, "absent": 0.4},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(self.case["seed"]), training_cutoff="2027-01-05")
        self.assertEqual(renormalized["effectiveWeights"], {"composer": 1.0})
        self.assertTrue(renormalized["coverage"]["renormalized"])
        self.assertTrue(renormalized["coverage"]["frozenRenormalization"])
        self.assertEqual(renormalized["coverage"]["configuredWeights"],
                         {"composer": 0.6, "absent": 0.4})
        self.assertTrue(renormalized["coverage"]["fallbackPolicy"]
                        in ("renormalize",))
        meta = _assert_outcome(
            self, renormalized, expected_status="fallback",
            expected_reason="missing_component_renormalized")["fallbackMetadata"]
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        self.assertEqual(meta["provenance"]["effectiveWeights"],
                         {"composer": 1.0})
        # baseline_fallback policy uses the baseline component only.
        baseline = self._direct_component(9.0, 8)
        baseline["candidateId"] = "baseline"
        baseline["provenance"] = {"source": "baseline", "version": "1"}
        baseline_only = me.sample_ensemble_case(
            self.case, {"baseline": baseline},
            {"composer": 0.5, "baseline": 0.5},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(self.case["seed"]), training_cutoff="2027-01-05",
            fallback_policy="baseline_fallback",
            baseline_component_id="baseline")
        self.assertEqual(baseline_only["effectiveWeights"], {"baseline": 1.0})
        self.assertEqual(baseline_only["coverage"]["fallbackPolicy"],
                         "baseline_fallback")
        self.assertEqual(baseline_only["coverage"]["reason"],
                         "missing_component_baseline_fallback")
        _assert_outcome(self, baseline_only, expected_status="fallback",
                        expected_reason="missing_component_baseline_fallback")
        no_baseline = me.sample_ensemble_case(
            self.case, {}, {"composer": 0.5, "baseline": 0.5},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(self.case["seed"]), training_cutoff="2027-01-05",
            fallback_policy="baseline_fallback",
            baseline_component_id="baseline")
        excluded = _assert_outcome(
            self, no_baseline, expected_status="excluded",
            expected_reason="missing_component_and_baseline_unavailable")
        self.assertEqual(excluded["usableDrawCount"], 0)
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertTrue(no_baseline.get(key) is None)

    def test_all_eligible_vs_common_usable_denominators_with_adapters(self):
        eligible_cases = []
        seen_players = set()
        for case in self.dataset["cases"]:
            if (case.get("coverage") or {}).get("statusOverride"):
                continue
            if not (self.dataset["outcomes"].get(case["outcomeId"]) or {}).get(
                    "playedVerified"):
                continue
            if case["playerId"] in seen_players:
                continue
            seen_players.add(case["playerId"])
            eligible_cases.append(case)
        self.assertGreaterEqual(len(eligible_cases), 3)
        usable_case, fallback_case, excluded_case = [
            copy.deepcopy(case) for case in eligible_cases[:3]]
        fixture_shooting = mc.FixtureShootingHead()
        fallback_player = fallback_case["playerId"]
        excluded_player = excluded_case["playerId"]

        class SelectiveShootingHead:
            source_version = "selective-shooting-test-1"

            def predict_fragment(self, case, exposure, *, seed=None,
                                 feature_context=None, metadata=None,
                                 scoring_weights=None, draw_count=None):
                fields = fixture_shooting.predict_fragment(
                    case, exposure, seed=seed,
                    feature_context=feature_context, metadata=metadata)
                if case.get("playerId") == fallback_player:
                    n = len(exposure["gameMinutes"])
                    return {
                        "shooting": fields,
                        "coverage": {"status": "fallback",
                                     "reason": "selective_head_fallback"},
                        "fallbackFlags": [True] * n,
                    }
                if case.get("playerId") == excluded_player:
                    raise mc.ComponentUnavailableError(
                        "selective shooting head unavailable",
                        code="SHOOTING_UNAVAILABLE")
                return fields

        candidate = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=SelectiveShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=self.donors, evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF,
            fallback_mode="exclude")
        cases = [usable_case, fallback_case, excluded_case]
        outcomes = {
            case["outcomeId"]: copy.deepcopy(
                self.dataset["outcomes"][case["outcomeId"]])
            for case in cases}
        # Add one strictly earlier played outcome so the default empirical
        # paired diagnostic reference is available for every evaluation case.
        prior_day = "2027-01-01"
        prior_case = tr.make_case(
            prior_day, "prior", "gprior", split="training")
        prior_outcome = tr.make_outcome(
            prior_day, "prior", "gprior",
            line=tr.fixed_box_line(pts=12),
            minutes=24.0)
        outcomes[prior_outcome["outcomeId"]] = prior_outcome
        result = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="fixture_validation", training_split="training",
            draw_count=4, scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", fit=False,
            thresholds=[5.0, 10.0], bootstrap_replicates=2,
            include_case_lists=True)
        counts = result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 3)
        self.assertEqual(counts["eligiblePlayedCases"], 3)
        self.assertEqual(counts["usableScoredCases"], 1)
        self.assertEqual(counts["fallbackScoredCases"], 1)
        self.assertEqual(counts["allEligibleScoredCases"], 2)
        self.assertEqual(counts["commonUsableScoredCases"], 1)
        self.assertEqual(counts["excludedPredictionCases"], 1)
        self.assertEqual(result["excludedReasons"], {
            "selective shooting head unavailable|no_origin_valid_released_"
            "comparator:not_configured": 1})
        coverage = result["coverageContract"]
        self.assertEqual(coverage["counts"]["allEligibleScoredCases"], 2)
        self.assertEqual(coverage["counts"]["commonUsableScoredCases"], 1)
        self.assertEqual(coverage["counts"]["fallbackScoredCases"], 1)
        self.assertEqual(coverage["counts"]["excludedEligibleCases"], 1)
        self.assertEqual(coverage["counts"]["eligibleStatusCounts"],
                         {"usable": 1, "fallback": 1, "excluded": 1,
                          "officialStatusZero": 0})
        self.assertEqual(result["baselineComparison"]["commonScoredCases"], 2)
        strata = coverage["strata"]
        for dimension in ("roleBucket", "historyBucket", "leadBucket"):
            self.assertTrue(strata[dimension])
            self.assertEqual(
                sum(item["allEligibleScoredCases"]
                    for item in strata[dimension].values()), 2)
            self.assertEqual(
                sum(item["commonUsableScoredCases"]
                    for item in strata[dimension].values()), 1)
            self.assertEqual(
                sum(item["eligibleStatusCounts"]["excluded"]
                    for item in strata[dimension].values()), 1)
        statuses = {entry["caseId"]: entry
                    for entry in result["casePredictionStatuses"]}
        self.assertEqual(statuses[usable_case["caseId"]]["predictionStatus"],
                         "usable")
        self.assertEqual(statuses[fallback_case["caseId"]]["predictionStatus"],
                         "fallback")
        self.assertEqual(statuses[fallback_case["caseId"]]["fallbackMetadata"]
                         ["reason"], "selective_head_fallback")
        self.assertEqual(statuses[excluded_case["caseId"]]["predictionStatus"],
                         "excluded")

    def test_composer_predictions_flow_into_ensemble_and_forest_replay(self):
        composer_out = self.composer.predict(
            self.case, draw_count=8, seed=int(self.case["seed"]),
            scoring_weights=self.weights)
        forest_candidate, _outcomes, _donors = \
            ff.build_synthetic_audit_candidate()
        thin_case = ff._audit_case(
            "forest_thin_ensemble",
            feature_values={forest_candidate._selected_columns[0]: 10.0,
                            forest_candidate._selected_columns[1]: 0.0},
            target_date="2027-02-01", player="pThin", team="T1",
            game="gThin")
        thin_case["split"] = "forest_eval"
        forest_out = forest_candidate.predict(
            thin_case, draw_count=8, seed=int(thin_case["seed"]),
            scoring_weights=self.weights)
        mixture = me.sample_ensemble_case(
            thin_case, {"composer": composer_out, "forest": forest_out},
            {"composer": 0.5, "forest": 0.5},
            ensemble_kind="score_only", scoring_weights=self.weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION, draw_count=8,
            seed=int(thin_case["seed"]), training_cutoff="2027-01-03")
        self.assertNotIn("boxScoreDraws", mixture)
        self.assertEqual(mixture["coverage"]["componentStatuses"],
                         {"composer": "usable", "forest": "fallback"})
        self.assertTrue(mixture["coverage"]["renormalized"] is False)
        self.assertEqual(mixture["effectiveWeights"],
                         {"composer": 0.5, "forest": 0.5})
        meta = _assert_outcome(
            self, mixture, expected_status="fallback",
            expected_reason="component_explicit_fallback")["fallbackMetadata"]
        self.assertFalse(meta["delegatedToReleased"])
        self.assertTrue(meta["independentEvidence"])
        self.assertEqual(
            mixture["coverage"]["componentFallbackMetadata"]["forest"]
            ["reason"], "thin_support_mixed_raw_simulator")
        # Every fallback component is non-independent for weight fitting;
        # the forest fallback itself is a genuine non-delegated fallback.
        self.assertFalse(mixture["coverage"]["componentIndependence"]
                         ["forest"]["independentEvidence"])
        self.assertFalse(mixture["coverage"]["componentIndependence"]
                         ["forest"]["delegatedToReleased"])
        self.assertTrue(mixture["coverage"]["componentFallbackMetadata"]
                        ["forest"]["independentEvidence"])
        # Rescoreable box mixture pairs whole lines with aligned minutes under
        # the minute-weighted rule for both real adapter components.
        box_mix = me.sample_ensemble_case(
            thin_case, {"composer": composer_out, "forest": forest_out},
            {"composer": 0.5, "forest": 0.5},
            ensemble_kind="rescoreable_box",
            scoring_weights=mr.MINUTE_WEIGHTS,
            scoring_version=mr.MINUTE_SCORING_VERSION, draw_count=8,
            seed=int(thin_case["seed"]), training_cutoff="2027-01-03")
        self.assertIn("boxScoreDraws", box_mix)
        self.assertEqual(len(box_mix["minutesDraws"]), 8)
        _assert_box_output(self, box_mix, thin_case,
                           weights=mr.MINUTE_WEIGHTS, draw_count=8,
                           seed=int(thin_case["seed"]))
        # Passing the same forest/composer outputs through replay validates
        # both the fallback and usable cases without zero fabrication.
        outcomes = {}
        for case in (thin_case,):
            outcome = tr.make_outcome(
                case["targetDate"], case["playerId"], case["gameId"],
                line=tr.fixed_box_line(pts=16, fgm=6, fga=12, fg3m=1, fg3a=3,
                                       ftm=3, fta=4, oreb=1, dreb=4, ast=3,
                                       stl=1, blk=1, tov=2, pf=2, tf=0, ff=0))
            outcomes[outcome["outcomeId"]] = outcome
        replay = mr.run_replay(
            forest_candidate, cases=[thin_case], outcomes=outcomes,
            evaluation_split="forest_eval", training_split="forest_training",
            draw_count=8, scoring_weights=self.weights, fit=False,
            thresholds=[5.0, 10.0], bootstrap_replicates=2,
            include_case_lists=True)
        self.assertEqual(replay["caseCounts"]["fallbackScoredCases"], 1)
        entry = replay["casePredictionStatuses"][0]
        self.assertFalse(entry["releasedFallback"])
        self.assertEqual(entry["fallbackMetadata"]["reason"],
                         "thin_support_mixed_raw_simulator")


if __name__ == "__main__":
    unittest.main()
