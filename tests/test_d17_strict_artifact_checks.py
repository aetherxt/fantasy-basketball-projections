"""D17 regression tests: strict artifact checks without an explicit origin."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from . import ml_replay as mr
from . import replay_origin as replay


def _authoritative_inputs():
    return [
        {"source": "appearance_revisions", "revisionId": "rev-100",
         "availableAt": "2026-10-27T22:00:00+00:00",
         "evidenceQuality": "recorded_observation"},
        {"source": "official_box_publication", "revisionId": "box-100",
         "availableAt": "2026-10-28T01:30:00+00:00",
         "evidenceQuality": "verified_publication"},
    ]


def _save_modern(directory, *, authoritative=True, cutoff="2026-10-28",
                 outcome_ids=("2026-10-27|g1|p1",),
                 available_at="2026-10-28T04:00:00+00:00",
                 **overrides):
    kwargs = dict(
        candidate_id="d17-candidate", candidate_version="d17-1",
        training_cutoff=cutoff,
        scoring_version=mr.PRIMARY_SCORING_VERSION,
        source_versions={"source": "synthetic_d17_unit_test"},
        training_outcome_ids=list(outcome_ids),
        training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
        model_version="d17-model-1", calibration_version="d17-cal-1",
        preprocessing_version="d17-prep-1",
        fit_type="retrospective_reconstruction",
        execution_timestamp="2026-12-20T12:00:00+00:00",
        inputs=_authoritative_inputs() if authoritative else None,
        available_at=available_at,
    )
    kwargs.update(overrides)
    return mr.save_artifact(directory, {"weights": [0.25, 0.75]}, **kwargs)


def _save_legacy_unbound(directory):
    """Create a v1 legacy diagnostic artifact (non-authoritative, no outcomes)."""
    mr.save_artifact(
        directory, {"weights": [0.5]}, candidate_id="legacy-candidate",
        candidate_version="legacy-1", training_cutoff="2026-10-28",
        model_version="legacy-model", preprocessing_version="legacy-prep",
        execution_timestamp="2026-12-20T12:00:00+00:00")
    manifest_path = directory / "artifact_manifest.json"
    body = json.loads(manifest_path.read_text(encoding="utf-8"))
    body["artifactContractVersion"] = mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
    body["manifestSha256"] = mr.canonical_sha256(
        {key: value for key, value in body.items()
         if key != "manifestSha256"})
    manifest_path.write_text(json.dumps(body), encoding="utf-8")
    return directory


class StrictArtifactWithoutOriginTest(unittest.TestCase):
    def test_placeholder_strict_loading_without_origin_vs_diagnostic(self):
        with tempfile.TemporaryDirectory(prefix="d17-placeholder-") as tmp:
            placeholder = Path(tmp) / "placeholder"
            mr.save_artifact(
                placeholder, {"fixture": True}, candidate_id="fixture-mock",
                candidate_version="fixture-mock-v1",
                training_cutoff="unspecified",
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                source_versions={"source": "synthetic_d17_unit_test"})
            # Intentional diagnostic/historical inspection remains readable.
            loaded = mr.load_artifact(placeholder, read_only=True)
            self.assertEqual(
                loaded["manifest"]["fitManifest"]["fitManifestStatus"],
                replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
            loaded_diag = mr.load_artifact(placeholder, strict=False)
            self.assertEqual(
                loaded_diag["manifest"]["fitManifest"]["fitManifestStatus"],
                replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
            # Strict requests reject placeholders even with origin omitted.
            for kwargs in (
                    {"require_authoritative": True},
                    {"strict": True},
                    {"origin": "2026-10-29T12:00:00+00:00"},
                    {"origin": "2026-10-29T12:00:00+00:00",
                     "require_authoritative": True}):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                        mr.load_artifact(placeholder, **kwargs)
                    self.assertEqual(ctx.exception.reason, "placeholder_artifact")
                    self.assertIn("not valid point-in-time", str(ctx.exception))
            # Strict cannot be disabled while strict requirements are supplied.
            with self.assertRaisesRegex(
                    ValueError, "diagnostic artifact loading"):
                mr.load_artifact(
                    placeholder, strict=False, require_authoritative=True)

    def test_authority_request_without_origin_validates_fit_and_authority(self):
        with tempfile.TemporaryDirectory(prefix="d17-authority-") as tmp:
            modern = Path(tmp) / "modern"
            saved = _save_modern(modern, authoritative=True)
            self.assertTrue(saved["fitManifest"]["authoritative"])
            # Matching modern authoritative evidence loads with no origin.
            loaded = mr.load_artifact(modern, require_authoritative=True)
            self.assertEqual(loaded["manifest"]["candidateId"], "d17-candidate")
            self.assertTrue(
                loaded["manifest"]["fitManifest"]["authoritative"])
            loaded_strict = mr.load_artifact(modern, strict=True)
            self.assertEqual(loaded_strict["manifest"]["manifestSha256"],
                             saved["manifestSha256"])
            # A non-authoritative modern fit is rejected by an omitted-origin
            # authority request and accepted only for diagnostic reading.
            weak = Path(tmp) / "weak"
            _save_modern(weak, authoritative=False)
            mr.load_artifact(weak, read_only=True)
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mr.load_artifact(weak, require_authoritative=True)
            self.assertEqual(ctx.exception.reason, "non_authoritative_fit")
            self.assertIn("non-authoritative fit evidence", str(ctx.exception))

    def test_explicit_origin_valid_invalid_and_exact_cutoff_equality(self):
        with tempfile.TemporaryDirectory(prefix="d17-origin-") as tmp:
            modern = Path(tmp) / "modern"
            _save_modern(modern, authoritative=True)
            accepted = mr.load_artifact(
                modern, origin="2026-10-29T08:00:00-04:00",
                target_date="2026-10-29", require_authoritative=True)
            self.assertEqual(
                accepted["manifest"]["fitManifest"]["fitInformationCutoff"],
                "2026-10-28")
            # Invalid origin timestamp fails closed.
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mr.load_artifact(modern, origin="not-a-timestamp")
            self.assertEqual(ctx.exception.reason, "invalid_origin")
            # Origin before fit cutoff boundary rejects.
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mr.load_artifact(
                    modern, origin="2026-10-24T12:00:00+00:00",
                    target_date="2026-10-29")
            # Exact timestamp cutoff equality (including UTC-offset spelling)
            # is ineligible.
            exact = Path(tmp) / "exact"
            _save_modern(
                exact, authoritative=True,
                cutoff="2026-10-28T17:00:00+00:00",
                outcome_ids=("2026-10-27|g1|p1",),
                available_at="2026-10-28T16:00:00+00:00")
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mr.load_artifact(
                    exact, origin="2026-10-28T13:00:00-04:00")
            mr.load_artifact(
                exact, origin="2026-10-28T17:00:01+00:00")
            # Artifact availability after origin rejects even without authority.
            late = Path(tmp) / "late"
            _save_modern(late, authoritative=True,
                         available_at="2026-10-29T12:00:01+00:00")
            with self.assertRaisesRegex(ValueError, "availableAt.*after origin"):
                mr.load_artifact(
                    late, origin="2026-10-29T12:00:00+00:00")

    def test_fold_and_evaluation_only_arguments_without_origin(self):
        with tempfile.TemporaryDirectory(prefix="d17-folds-") as tmp:
            modern = Path(tmp) / "modern"
            _save_modern(modern, authoritative=True)

            # Fold-only (no origin) still validates the fold window.
            loaded = mr.load_artifact(modern, fold=6)
            self.assertEqual(loaded["manifest"]["candidateId"], "d17-candidate")
            with self.assertRaisesRegex(ValueError, "exceeds fold 5 trainEnd"):
                mr.load_artifact(modern, fold=5)
            # Target date within/without the requested fold window.
            mr.load_artifact(modern, fold=6, target_date="2026-10-29")
            with self.assertRaisesRegex(ValueError, "outside fold 6"):
                mr.load_artifact(modern, fold=6, target_date="2026-12-15")
            # Evaluation-start-only acts as the earliest evaluation time.
            mr.load_artifact(modern, evaluation_start="2026-10-29")
            with self.assertRaisesRegex(
                    ValueError, "evaluation block start"):
                mr.load_artifact(modern, evaluation_start="2026-10-28")
            # A target-date-only case-time check has no time anchor and must
            # demand an explicit origin or earliest evaluation time.
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mr.load_artifact(
                    modern, require_authoritative=True,
                    target_date="2026-10-29")
            self.assertEqual(ctx.exception.reason, "missing_origin")
            self.assertRegex(
                str(ctx.exception),
                "explicit origin or evaluation_start \\(earliest evaluation time\\)")
            # Supplying evaluation_start satisfies the anchor requirement while
            # still validating the target date constraint.
            mr.load_artifact(
                modern, require_authoritative=True, target_date="2026-10-29",
                evaluation_start="2026-10-29")
            with self.assertRaisesRegex(
                    ValueError, "not strictly before targetDate"):
                mr.load_artifact(
                    modern, target_date="2026-10-28",
                    evaluation_start="2026-10-29")

    def test_outcome_membership_overlap_without_origin(self):
        with tempfile.TemporaryDirectory(prefix="d17-outcomes-") as tmp:
            modern = Path(tmp) / "modern"
            _save_modern(modern, authoritative=True)
            with self.assertRaisesRegex(ValueError, "evaluated outcome"):
                mr.load_artifact(
                    modern, evaluated_outcome_ids=["2026-10-27|g1|p1"])
            loaded = mr.load_artifact(
                modern, evaluated_outcome_ids=["2026-10-29|g9|p9"])
            self.assertEqual(loaded["manifest"]["candidateId"], "d17-candidate")
            # Authority plus membership validates both fit authority and
            # outcome disjointness without an origin.
            mr.load_artifact(
                modern, require_authoritative=True,
                evaluated_outcome_ids=["2026-10-29|g9|p9"])

    def test_old_metadata_rejected_in_strict_access_but_inspectable(self):
        with tempfile.TemporaryDirectory(prefix="d17-legacy-") as tmp:
            legacy = _save_legacy_unbound(Path(tmp) / "legacy")
            # Intentional historical diagnostics remain readable without strict
            # requirements.
            loaded = mr.load_artifact(legacy, read_only=True)
            self.assertEqual(
                loaded["manifest"]["artifactContractVersion"],
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0])
            for kwargs in (
                    {"require_authoritative": True},
                    {"strict": True},
                    {"origin": "2026-10-29T12:00:00+00:00"},
                    {"evaluated_outcome_ids": ["2026-10-29|g9|p9"]},
                    {"fold": 6}):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaisesRegex(
                            ValueError, "legacy artifact contract version"):
                        mr.load_artifact(legacy, **kwargs)

    def test_validate_artifact_origin_and_cutoff_helpers_without_origin(self):
        with tempfile.TemporaryDirectory(prefix="d17-direct-") as tmp:
            modern = Path(tmp) / "modern"
            manifest = _save_modern(modern, authoritative=True)
            validated = mr.validate_artifact_origin(
                manifest, require_authoritative=True)
            self.assertTrue(validated["authoritative"])
            with self.assertRaisesRegex(
                    ValueError, "explicit origin or evaluation_start"):
                mr.validate_artifact_origin(manifest, target_date="2026-10-29")
            with self.assertRaisesRegex(ValueError, "evaluation block start"):
                mr.validate_artifact_origin(
                    manifest, evaluation_start="2026-10-28")
            mr.validate_artifact_origin(
                manifest, fold=6, target_date="2026-10-29")
            weak = Path(tmp) / "weak"
            weak_manifest = _save_modern(weak, authoritative=False)
            with self.assertRaisesRegex(
                    ValueError, "non-authoritative fit evidence"):
                mr.validate_artifact_origin(
                    weak_manifest, require_authoritative=True)
            # Shared cutoff validator requires a time anchor when called
            # without an origin or evaluation_start/fold constraint.
            with self.assertRaisesRegex(
                    ValueError, "explicit origin or evaluation_start"):
                replay.validate_information_cutoff(
                    "2026-10-28", origin=None, target_date="2026-10-29")
            self.assertEqual(
                replay.validate_information_cutoff(
                    "2026-10-28", origin=None,
                    evaluation_start="2026-10-29"),
                "2026-10-28")

    def test_normal_candidate_class_rejects_weak_artifact_without_origin(self):
        from . import ml_counts as mc
        from . import test_ml_counts as tmc

        model = tmc.fit_small()
        with tempfile.TemporaryDirectory(prefix="d17-class-") as tmp:
            path = Path(tmp) / "counts"
            saved = model.save_artifact(path)
            self.assertFalse(saved["fitManifest"]["authoritative"])
            # Ordinary diagnostic load remains available.
            loaded, manifest = mc.CountHeadModel.load_artifact(path)
            self.assertEqual(manifest["manifestSha256"],
                             saved["manifestSha256"])
            # Omitted-origin strict load through a normal candidate class must
            # fail closed on the non-authoritative fit evidence.
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mc.CountHeadModel.load_artifact(
                    path, require_authoritative=True)
            self.assertEqual(ctx.exception.reason, "non_authoritative_fit")
            self.assertIn("non-authoritative fit evidence", str(ctx.exception))
            # Legacy contract metadata is rejected even without strict args by
            # prediction loaders, while remaining inspectable via the shared
            # diagnostic loader.
            legacy = Path(tmp) / "legacy_counts"
            legacy.mkdir()
            for name in saved["files"]:
                (legacy / name).write_bytes((path / name).read_bytes())
            manifest_path = legacy / "artifact_manifest.json"
            body = json.loads(
                (path / "artifact_manifest.json").read_text(encoding="utf-8"))
            body["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            body["manifestSha256"] = mr.canonical_sha256(
                {key: value for key, value in body.items()
                 if key != "manifestSha256"})
            manifest_path.write_text(json.dumps(body), encoding="utf-8")
            with self.assertRaisesRegex(
                    ValueError, "legacy artifact contract version"):
                mc.CountHeadModel.load_artifact(legacy)
            # The shared diagnostic loader still permits legacy manifests for
            # intentional historical inspection (covered by the minimal legacy
            # artifact in the previous test).
            loaded_legacy = mr.load_artifact(
                _save_legacy_unbound(Path(tmp) / "legacy_diag"),
                read_only=True)
            self.assertEqual(
                loaded_legacy["manifest"]["artifactContractVersion"],
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0])


if __name__ == "__main__":
    unittest.main()
