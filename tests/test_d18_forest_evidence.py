"""D18 focused regressions: verify earlier forest predictions and labels.

All fixtures are synthetic contract-only data.  No real evidence, fit or
candidate activation is produced.
"""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import ml_features as mf
from . import ml_forest as ff
from . import ml_forest_oof as fo
from . import ml_replay as mr
from . import replay_origin as replay

ORIGIN = "2026-01-04T12:00:00+00:00"
TARGET_DATE = "2026-01-05"
FIT_CUTOFF = "2025-12-29T11:59:59.999999+00:00"
FIT_MAX_INPUT = "2025-12-29T11:59:00+00:00"
SELECT_CUTOFF = "2026-01-28T23:59:59.999999+00:00"
SELECT_ORIGIN = "2026-01-29T12:00:00+00:00"
TRAINING_OUTCOME_ID = "2025-12-01|g0|p0"


def _configs():
    return [
        {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 1,
         "minSamplesLeaf": 1},
        {**fo.PREDECLARED_DEFAULT_CONFIG, "maxDepth": 2,
         "minSamplesLeaf": 1},
    ]


def _valid_fit_manifest(*, fit_cutoff=FIT_CUTOFF, max_input=FIT_MAX_INPUT,
                        training_outcome_ids=(TRAINING_OUTCOME_ID,),
                        authoritative=True, execution_timestamp=(
                            "2026-12-21T00:00:00+00:00")):
    input_available = max_input or "2025-12-29T11:59:00+00:00"
    if authoritative:
        inputs = [{
            "source": "appearance_revisions",
            "revisionId": "appearance_revisions:contract-1",
            "bodySha256": "a" * 64,
            "availableAt": input_available,
            "evidenceQuality": "recorded_observation",
            "authoritative": True,
        }]
        quality = "recorded_observation"
    else:
        inputs = [{
            "source": "appearance_revisions",
            "revisionId": "appearance_revisions:contract-1",
            "bodySha256": "a" * 64,
            "availableAt": input_available,
            "evidenceQuality": "unknown",
            "authoritative": False,
        }]
        quality = "unknown"
    manifest = replay.make_fit_manifest(
        fit_information_cutoff=fit_cutoff,
        max_input_availability=max_input,
        training_outcome_ids=list(training_outcome_ids),
        training_outcome_date_range={
            "from": "2025-12-01",
            "to": str(fit_cutoff)[:10],
        },
        model_version=ff.FOREST_CANDIDATE_VERSION,
        calibration_version="none",
        preprocessing_version=fo.FOREST_COMPONENT_PREPROCESSING_VERSION,
        feature_version=mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        retrospective=True,
        execution_timestamp=execution_timestamp,
        inputs=inputs,
        max_input_availability_quality=quality,
        max_input_availability_source="computed_from_inputs",
    )
    return manifest


def _pred_row(case_id, outcome_id, draws, *, target_date=TARGET_DATE,
              origin=ORIGIN, game_id=None, player_id=None,
              case_weight=1.0, usable=True, seed=7, draws_present=True):
    draws_array = (np.asarray(draws, dtype=np.float64)
                   if draws is not None else None)
    return {
        "caseId": str(case_id),
        "outcomeId": str(outcome_id),
        "origin": origin,
        "targetDate": target_date,
        "gameId": game_id if game_id is not None else f"g-{case_id}",
        "playerId": player_id if player_id is not None else f"p-{case_id}",
        "caseWeight": float(case_weight),
        "seed": int(seed),
        "featureDigest": "f" * 64,
        "status": "usable" if usable else "excluded",
        "reason": None if usable else "test_missing_prediction",
        "overrideApplied": False,
        "support": {},
        "scoreDraws": draws_array if draws_present else None,
        "scoreDrawsDigest": (
            ff._array_sha256(draws_array, np.float64)
            if draws_array is not None and draws_present else None),
        "usableForScoring": bool(usable),
        "captureStatus": (
            "captured" if usable and draws_present
            else ("missing_score_draws" if usable else "excluded_or_unavailable")),
    }


def _authoritative_disposition():
    return {
        "evidenceKind": "real",
        "declaredEvidenceKind": "real",
        "requestedEvidenceKind": "real",
        "syntheticOnly": False,
        "notRealEvidence": False,
        "fixtureOnly": False,
        "diagnosticOnly": False,
        "sourceIdentityVerified": True,
        "authoritativeEligible": True,
        "realEvidenceBound": True,
        "activationAllowed": False,
        "blockerCodes": [],
        "markerNames": [],
    }


def _synthetic_disposition():
    return fo.forest_evidence_disposition(
        None, {}, evidence_kind="synthetic_fixture", synthetic_only=True)


def _verifier(expected_type, calls=None, verified=True, errors=None):
    calls = calls if calls is not None else []

    def verifier(binding, context=None):
        calls.append({
            "evidenceType": binding.get("evidenceType"),
            "context": context,
            "bindingSha256": fo._canonical_sha256(binding),
        })
        if binding.get("evidenceType") != expected_type:
            return {"verified": False,
                    "errors": ["unexpected_evidence_type"]}
        return {
            "verified": bool(verified),
            "verifier": f"test_{expected_type}_resolver",
            "sourceId": f"contract-source:{expected_type}",
            "errors": list(errors or ([] if verified else ["not_verified"])),
        }
    return verifier


def _label_resolver(row, cutoff, **kwargs):
    return {
        "labelStatus": "authoritative",
        "labelEligibility": "authoritative",
        "eligibleForTuning": True,
        "labelValue": 20.0,
        "labelRevisionId": f"appearance_revisions:rev-{row['caseId']}",
        "labelRevisionHash": "b" * 64,
        "labelRevisionSource": "appearance_revisions",
        "labelAvailableAt": "2026-01-06T12:00:00+00:00",
    }


def _build_tuning(configs, fold_rows, *, fit_manifest=None,
                  label_resolver=_label_resolver, revision_store=None,
                  outcomes=None, prediction_cache_root=None,
                  fold=1, descriptor_overrides=None):
    fit_manifest = fit_manifest or _valid_fit_manifest()
    overrides = descriptor_overrides or {}
    descriptor = {
        "blockId": f"fold_{fold}",
        "fitFold": int(fold),
        "validationStart": "2026-01-01",
        "validationEnd": "2026-01-12",
        "fitCutoff": FIT_CUTOFF,
        "earliestValidationOrigin": "2025-12-29T12:00:00+00:00",
        "thresholds": [10.0],
    }
    descriptor.update(overrides)
    tuning = {
        "tuningEvidenceVersion": fo.FOREST_TUNING_EVIDENCE_VERSION,
        "cutoffBoundLedger": True,
        "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
        "evidenceDisposition": _synthetic_disposition(),
        "_configs": [dict(config) for config in configs],
        "_predictionsByConfigFold": {},
        "_foldContexts": {
            int(fold): {
                "descriptor": descriptor,
                "validationCases": [],
                "outcomes": outcomes,
                "revisionStore": revision_store,
                "labelResolver": label_resolver,
                "completionCheck": None,
                "evidenceDisposition": _synthetic_disposition(),
                "requireAuthoritative": False,
                "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
                "validationStart": descriptor["validationStart"],
                "validationEnd": descriptor["validationEnd"],
                "thresholds": list(descriptor["thresholds"]),
            },
        },
        "_gradeCache": {},
        "_cacheStats": {
            "gradeCacheHits": 0, "gradeCacheMisses": 0,
            "regradesWithoutRefitCount": 0},
    }
    for config in configs:
        cfg_key = fo._config_key(config)
        rows = [dict(row) for row in fold_rows[cfg_key]]
        candidate = SimpleNamespace(
            fit_id=f"fit-{cfg_key[0]}-{cfg_key[1]}-fold-{fold}",
            training_cutoff=(
                fit_manifest.get("fitInformationCutoff")
                or descriptor["fitCutoff"]),
            fit_manifest=copy.deepcopy(fit_manifest))
        meta = fo._prediction_artifact_metadata(
            candidate, rows, config=config, fold=fold,
            block_id=descriptor["blockId"],
            draw_count=(len(rows[0]["scoreDraws"])
                        if rows and rows[0].get("scoreDraws") is not None
                        else 2),
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        if prediction_cache_root is not None:
            meta = fo._persist_prediction_cache_entry(
                meta, rows, prediction_cache_root)
        tuning["_predictionsByConfigFold"][(cfg_key, int(fold))] = {
            "metadata": meta, "rows": rows}
    return tuning


def _select(tuning, *, earlier=(1,), target_block="fold_2", target_fold=2,
            cutoff=SELECT_CUTOFF, origin=SELECT_ORIGIN,
            require_authoritative=False, **kwargs):
    kwargs.setdefault("target_evaluated_outcome_ids", [])
    kwargs.setdefault("target_validation_start", "2026-01-29")
    kwargs.setdefault("target_validation_end", "2026-02-12")
    return fo.select_frozen_config_for_block(
        tuning, earlier_fold_numbers=list(earlier),
        target_block_id=target_block, target_fit_fold=target_fold,
        target_block_cutoff=cutoff, target_validation_origin=origin,
        require_authoritative=require_authoritative, **kwargs)


def _standard_rows():
    configs = _configs()
    cfg_a, cfg_b = [fo._config_key(config) for config in configs]
    rows = {
        cfg_a: [_pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0])],
        cfg_b: [_pred_row("c1", "2026-01-05|g1|p1", [40.0, 40.0])],
    }
    return configs, cfg_a, cfg_b, rows


def _select_positive(tuning, *, root=None, with_verifiers=True,
                     disposition=None):
    fit_verifier = _verifier("producing_fit") if with_verifiers else None
    prediction_verifier = (
        _verifier("cached_prediction_distribution")
        if with_verifiers and root is None else None)
    label_verifier = _verifier("tuning_label_revision") if with_verifiers \
        else None
    return _select(
        tuning, require_authoritative=True,
        evidence_disposition=(
            disposition if disposition is not None
            else _authoritative_disposition()),
        prediction_artifact_root=root, fit_verifier=fit_verifier,
        prediction_verifier=prediction_verifier,
        label_verifier=label_verifier)


class D18ForestEvidenceTests(unittest.TestCase):
    def test_boolean_caller_assertion_never_verifies_source(self):
        disposition = fo.forest_evidence_disposition(
            {"provenanceBinding": {"source": "caller"}},
            {"o1": {"revisionProvenance": {"source": "caller"}}},
            evidence_kind="real", require_authoritative=True,
            source_verified=True)
        self.assertFalse(disposition["sourceIdentityVerified"])
        self.assertFalse(disposition["authoritativeEligible"])
        self.assertFalse(disposition["realEvidenceBound"])
        self.assertEqual(disposition["evidenceKind"], "unverified_real_claim")
        self.assertIn("source_verified",
                      disposition["ignoredCallerBooleanAssertions"])
        self.assertIn("argument_boolean_authority_assertion_ignored",
                      disposition["blockerCodes"])

    def test_jan4_prediction_from_feb1_fit_with_jan30_input_rejected(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        future_manifest = _valid_fit_manifest(
            fit_cutoff="2026-02-01T12:00:00+00:00",
            max_input="2026-01-30T12:00:00+00:00",
            authoritative=True)
        tuning = _build_tuning(configs, rows, fit_manifest=future_manifest)
        with self.assertRaisesRegex(
                ValueError, "not strictly before evaluated pregame origin|"
                "after the selecting block cutoff"):
            _select_positive(tuning)
        with self.assertRaisesRegex(
                ValueError, "not strictly before evaluated pregame origin|"
                "after the selecting block cutoff"):
            _select(tuning, evidence_disposition=_authoritative_disposition())

    def test_non_authoritative_fit_valid_ordering_never_authoritative(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        manifest = _valid_fit_manifest(authoritative=False)
        tuning = _build_tuning(configs, rows, fit_manifest=manifest)
        selection = _select(
            tuning, require_authoritative=False,
            evidence_disposition=_authoritative_disposition(),
            fit_verifier=_verifier("producing_fit"),
            prediction_verifier=_verifier("cached_prediction_distribution"),
            label_verifier=_verifier("tuning_label_revision"))
        self.assertFalse(selection["authoritativeEligible"])
        self.assertFalse(selection["authoritativeTuningEvidence"])
        self.assertTrue(selection["diagnosticOnly"])
        self.assertEqual(selection["evidenceKind"], "unverified_real_claim")
        self.assertIn("producing_fit_not_authoritative",
                      selection["authorityBlockers"])
        # Diagnostic grading still selects on the earlier fold where labeled.
        self.assertEqual(selection["selectionSource"],
                         "grid_selected_on_earlier_folds")
        with self.assertRaisesRegex(
                ValueError, "authoritative forest tuning selection rejected"):
            _select_positive(tuning)

    def test_unresolved_injected_label_revision_never_authoritative(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        tuning = _build_tuning(configs, rows)
        # Fit and cached distributions are independently verified, but the
        # injected label ID/digest has no resolving source or label verifier.
        with self.assertRaisesRegex(
                ValueError, "authoritative forest tuning selection rejected"):
            _select(
                tuning, require_authoritative=True,
                evidence_disposition=_authoritative_disposition(),
                fit_verifier=_verifier("producing_fit"),
                prediction_verifier=_verifier(
                    "cached_prediction_distribution"))
        diagnostic = _select(
            tuning, require_authoritative=False,
            evidence_disposition=_authoritative_disposition(),
            fit_verifier=_verifier("producing_fit"),
            prediction_verifier=_verifier("cached_prediction_distribution"))
        self.assertFalse(diagnostic["authoritativeEligible"])
        self.assertFalse(diagnostic["realEvidenceBound"])
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertIn("label_revision_unverified",
                      diagnostic["authorityBlockers"])
        failed_verifier = _select(
            tuning, require_authoritative=False,
            evidence_disposition=_authoritative_disposition(),
            fit_verifier=_verifier("producing_fit"),
            prediction_verifier=_verifier("cached_prediction_distribution"),
            label_verifier=_verifier(
                "tuning_label_revision", verified=False,
                errors=["unresolved_revision"]))
        self.assertFalse(failed_verifier["authoritativeEligible"])
        self.assertIn("label_revision_verification_failed",
                      failed_verifier["authorityBlockers"])

    def test_known_valid_earlier_fit_and_label_pair_authoritative_in_memory(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        manifest = _valid_fit_manifest()
        tuning = _build_tuning(configs, rows, fit_manifest=manifest)
        selection = _select_positive(tuning)
        self.assertEqual(selection["selectionSource"],
                         "grid_selected_on_earlier_folds")
        self.assertEqual(fo._config_key(selection["selectedConfig"]),
                         (1, 1))
        self.assertTrue(selection["authoritativeEligible"])
        self.assertTrue(selection["authoritativeTuningEvidence"])
        self.assertTrue(selection["realEvidenceBound"])
        self.assertFalse(selection["diagnosticOnly"])
        self.assertEqual(selection["evidenceKind"], "real")
        self.assertEqual(selection["authorityBlockers"], [])
        self.assertTrue(selection["allProducingFitsValidated"])
        self.assertTrue(selection["allCachedDistributionsVerified"])
        self.assertTrue(selection["allLabelsAuthoritative"])
        evidence = selection["labelEvidence"]
        self.assertEqual(evidence["fitEvidence"][0]["trainingOutcomeIds"],
                         [TRAINING_OUTCOME_ID])
        self.assertEqual(
            evidence["fitEvidence"][0]["fitMaxInputAvailability"],
            FIT_MAX_INPUT)
        artifact = evidence["predictionArtifacts"][0]
        self.assertEqual(artifact["fitManifest"], manifest)
        self.assertEqual(artifact["fitManifestSha256"],
                         fo._canonical_sha256(manifest))
        record = evidence["byFold"]["1"]["selectedLabelRecords"][0]
        self.assertTrue(record["labelAuthoritative"])
        self.assertTrue(record["authoritativeEligible"])
        self.assertEqual(record["labelRevisionId"],
                         "appearance_revisions:rev-c1")
        # Consumer validation accepts the recorded independent verification.
        validation = fo.validate_forest_tuning_evidence(
            selection, require_authoritative=True,
            target_block_id="fold_2", target_fit_fold=2)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["producingFitsVerified"])
        self.assertTrue(validation["cachedDistributionsVerified"])

    def test_persisted_and_in_memory_cache_paths_and_path_mismatch(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        with tempfile.TemporaryDirectory(prefix="d18-cache-") as tmp:
            root = Path(tmp) / "artifacts"
            tuning = _build_tuning(
                configs, rows, prediction_cache_root=root)
            selection = _select_positive(tuning, root=root)
            self.assertTrue(selection["authoritativeEligible"])
            for artifact in selection["labelEvidence"]["predictionArtifacts"]:
                self.assertEqual(artifact["pathValidation"],
                                 "verified_against_root")
                self.assertEqual(
                    (artifact["predictionVerification"] or {})["basis"],
                    "persisted_cache_files_verified_against_root")
            # Tampered persisted file fails exact path hash verification.
            artifact = selection["labelEvidence"]["predictionArtifacts"][0]
            target = root / artifact["path"] / "scoreDraws.npy"
            original = target.read_bytes()
            target.write_bytes(original + b"tamper")
            with self.assertRaisesRegex(ValueError, "hash mismatch|size mismatch"):
                _select_positive(tuning, root=root)
            target.write_bytes(original)
            # Wrong cache root fails path resolution for the exact artifact.
            with self.assertRaises(FileNotFoundError):
                _select_positive(tuning, root=Path(tmp) / "wrong-root")
            # In-memory path without verifier cannot qualify authoritative.
            in_memory = _build_tuning(configs, rows)
            with self.assertRaisesRegex(
                    ValueError, "authoritative forest tuning selection rejected"):
                _select(
                    in_memory, require_authoritative=True,
                    evidence_disposition=_authoritative_disposition(),
                    fit_verifier=_verifier("producing_fit"),
                    label_verifier=_verifier("tuning_label_revision"))

    def test_exact_fit_manifest_hash_mismatch_rejected(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        tuning = _build_tuning(configs, rows)
        key = (cfg_a, 1)
        pack = tuning["_predictionsByConfigFold"][key]
        pack["metadata"]["fitManifest"]["executionTimestamp"] = (
            "2026-12-22T00:00:00+00:00")
        with self.assertRaisesRegex(
                ValueError, "fit manifest hash mismatch"):
            _select(tuning)
        # Exact fit identity field mismatch (availability) is also rejected.
        tuning2 = _build_tuning(configs, rows)
        meta2 = tuning2["_predictionsByConfigFold"][key]["metadata"]
        meta2["fitMaxInputAvailability"] = "2025-12-28T00:00:00+00:00"
        meta2["predictionDigest"] = fo._canonical_sha256(
            fo._prediction_digest_payload(
                meta2, tuning2["_predictionsByConfigFold"][key]["rows"]))
        meta2["predictionArtifactId"] = (
            f"{fo.FOREST_TUNING_PREDICTION_VERSION}:"
            f"{meta2['predictionDigest'][:32]}")
        with self.assertRaisesRegex(
                ValueError, "fit identity mismatch"):
            _select(tuning2)

    def test_missing_or_malformed_availability_blocks_authority(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        for bad_value, expected in (
                (None, "availability_missing_or_malformed"),
                ("not-a-timestamp", "availability_missing_or_malformed")):
            manifest = _valid_fit_manifest()
            manifest["maxInputAvailability"] = bad_value
            tuning = _build_tuning(configs, rows, fit_manifest=manifest)
            with self.assertRaisesRegex(
                    ValueError, "authoritative forest tuning selection rejected"):
                _select_positive(tuning)
            diagnostic = _select(
                tuning, require_authoritative=False,
                evidence_disposition=_authoritative_disposition(),
                fit_verifier=_verifier("producing_fit"),
                prediction_verifier=_verifier(
                    "cached_prediction_distribution"),
                label_verifier=_verifier("tuning_label_revision"))
            self.assertFalse(diagnostic["authoritativeEligible"])
            self.assertTrue(any(expected in blocker for blocker in
                                diagnostic["authorityBlockers"]))

    def test_same_instant_fit_cutoff_equals_origin_rejected(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        manifest = _valid_fit_manifest(
            fit_cutoff=ORIGIN, max_input="2026-01-04T11:00:00+00:00")
        tuning = _build_tuning(configs, rows, fit_manifest=manifest)
        with self.assertRaisesRegex(
                ValueError, "not strictly before evaluated pregame origin"):
            _select(tuning)

    def test_held_out_outcome_in_fit_training_outcomes_rejected(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        manifest = _valid_fit_manifest(
            training_outcome_ids=(TRAINING_OUTCOME_ID,
                                  "2026-01-05|g1|p1"))
        tuning = _build_tuning(configs, rows, fit_manifest=manifest)
        with self.assertRaisesRegex(
                ValueError, "held-out evaluated outcome"):
            _select(tuning)

    def test_missing_raw_scores_reported_and_excluded_diagnostically(self):
        configs = _configs()
        cfg_a, cfg_b = [fo._config_key(config) for config in configs]
        rows = {
            cfg_a: [
                _pred_row("c1", "2026-01-05|g1|p1", [20.0, 20.0]),
                _pred_row("c2", "2026-01-06|g2|p2", [20.0, 20.0],
                          target_date="2026-01-06", usable=True,
                          draws_present=False),
            ],
            cfg_b: [
                _pred_row("c1", "2026-01-05|g1|p1", [40.0, 40.0]),
                _pred_row("c2", "2026-01-06|g2|p2", [40.0, 40.0],
                          target_date="2026-01-06", usable=True,
                          draws_present=False),
            ],
        }
        tuning = _build_tuning(configs, rows)
        selection = _select(
            tuning, require_authoritative=False,
            evidence_disposition=_synthetic_disposition())
        cohort = selection["labelEvidence"]["byFold"]["1"]
        self.assertEqual(cohort["matchedCaseIds"], ["c1"])
        self.assertIn("prediction_missing_raw_score_draws",
                      cohort["excludedReasonCounts"])
        self.assertIn("prediction_missing_raw_score_draws",
                      selection["invalidPredictionReasons"])

    def test_repeated_outcomes_normalized_weights(self):
        configs = _configs()
        cfg_a, cfg_b = [fo._config_key(config) for config in configs]
        rows = {
            cfg_a: [
                _pred_row("c1", "O1", [20.0, 20.0], case_weight=0.3),
                _pred_row("c2", "O1", [20.0, 20.0], case_weight=0.7,
                          origin="2026-01-03T12:00:00+00:00"),
            ],
            cfg_b: [
                _pred_row("c1", "O1", [40.0, 40.0], case_weight=0.3),
                _pred_row("c2", "O1", [40.0, 40.0], case_weight=0.7,
                          origin="2026-01-03T12:00:00+00:00"),
            ],
        }
        tuning = _build_tuning(configs, rows)
        selection = _select(
            tuning, require_authoritative=False,
            evidence_disposition=_synthetic_disposition())
        cohort = selection["labelEvidence"]["byFold"]["1"]
        self.assertEqual(cohort["matchedCaseIds"], ["c1", "c2"])
        self.assertEqual(cohort["outcomeCount"], 1)
        self.assertAlmostEqual(cohort["weightSum"], 1.0)
        self.assertAlmostEqual(cohort["normalizedWeights"]["c1"], 0.3)
        self.assertAlmostEqual(cohort["normalizedWeights"]["c2"], 0.7)
        self.assertEqual(selection["selectedConfig"]["maxDepth"], 1)

    def test_legacy_c21b_metadata_readable_diagnostic_only(self):
        configs, cfg_a, cfg_b, rows = _standard_rows()
        tuning = _build_tuning(configs, rows)
        for (cfg_key, fold), pack in tuning["_predictionsByConfigFold"].items():
            meta = pack["metadata"]
            for key in (
                    "predictionEvidenceVersion", "fitManifest",
                    "fitInformationCutoff", "fitTrainingOutcomeIds",
                    "fitTrainingOutcomeIdsSha256", "fitTrainingCaseIds"):
                meta.pop(key, None)
            meta["predictionDigest"] = fo._canonical_sha256(
                fo._prediction_digest_payload(meta, pack["rows"]))
            meta["predictionArtifactId"] = (
                f"{fo.FOREST_TUNING_PREDICTION_VERSION}:"
                f"{meta['predictionDigest'][:32]}")
        selection = _select(
            tuning, require_authoritative=False,
            evidence_disposition=_synthetic_disposition())
        self.assertEqual(selection["selectionSource"],
                         "grid_selected_on_earlier_folds")
        self.assertFalse(selection["authoritativeEligible"])
        self.assertTrue(selection["diagnosticOnly"])
        self.assertIn("prediction_fit_manifest_missing",
                      selection["authorityBlockers"])
        with self.assertRaises(ValueError):
            _select_positive(tuning)

    def test_partial_label_mapping_is_diagnostic_only_not_authoritative(self):
        class StubCandidate:
            fit_id = "stub-fit"
            training_cutoff = FIT_CUTOFF
            fit_manifest = _valid_fit_manifest()

            def simulate_case(self, case, draw_count=160, seed=0,
                              scoring_weights=None, metadata=None):
                del case, seed, scoring_weights, metadata
                return {
                    "status": "usable",
                    "support": {},
                    "output": {"scoreDraws": [20.0] * int(draw_count)},
                }
        case = {
            "caseId": "c1", "outcomeId": "2026-01-05|g1|p1",
            "origin": ORIGIN, "targetDate": TARGET_DATE,
            "gameId": "g1", "playerId": "p1", "caseWeight": 1.0,
            "seed": 7, "features": [1.0, 2.0],
        }
        partial = {"c1": {"eligible": True, "labelValue": 20.0}}
        diagnostic = ff._evaluate_candidate_draws_for_tuning(
            StubCandidate(), [case], {}, dict(mr.PRIMARY_WEIGHTS),
            [10.0], 2, mr.PRIMARY_SCORING_VERSION,
            label_evidence=partial,
            evidence_disposition=_synthetic_disposition(),
            require_authoritative=False)
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertFalse(diagnostic["authoritativeEligible"])
        self.assertTrue(diagnostic["partialLabelMapping"])
        self.assertFalse(diagnostic["labelCutoffEnforced"])
        self.assertEqual(diagnostic["labelEvidenceMode"],
                         "supplied_partial_label_mapping_diagnostic")
        self.assertEqual(diagnostic["scoredCases"], 1)
        self.assertAlmostEqual(diagnostic["metrics"]["crps"], 0.0)
        with self.assertRaisesRegex(ValueError, "partial label mapping"):
            ff._evaluate_candidate_draws_for_tuning(
                StubCandidate(), [case], {}, dict(mr.PRIMARY_WEIGHTS),
                [10.0], 2, mr.PRIMARY_SCORING_VERSION,
                label_evidence=partial,
                evidence_disposition=_authoritative_disposition(),
                require_authoritative=True)
        # Missing raw score draws are reported explicitly by the grader.
        rows = [_pred_row("c1", "2026-01-05|g1|p1", None,
                          usable=True, draws_present=False)]
        graded = ff.grade_tuning_predictions(
            rows, {"c1": {"eligible": True, "labelValue": 20.0}},
            thresholds=[10.0])
        self.assertEqual(graded["scoredCases"], 0)
        self.assertEqual(
            graded["excludedByReason"],
            {"prediction_missing_raw_score_draws": 1})


    def test_oof_exporter_validator_and_released_comparator_parity(self):
        """D18 integration through the public OOF exporter and validators.

        Runs the corrected forest OOF runner on the synthetic contract
        fixture, verifies the export/extension validators, checks that the
        frozen producing-fit evidence is present in exported manifests, case
        rows and the target block's tuning selection, and that released
        fixture-comparator grading parity is unchanged.
        """
        import gzip
        import json
        from . import test_ml_forest_oof as oof_tests

        fixture = oof_tests._build_fixture()
        with tempfile.TemporaryDirectory(prefix="d18-oof-integration-") as tmp:
            tmp = Path(tmp)
            result = fo.run_corrected_forest_oof(
                fixture["cases"], fixture["outcomes"],
                corrected_manifest=fixture["manifest"],
                revision_store=fixture["store"],
                target_blocks=("fold_1", "split_development"),
                grid=((1, 1),),
                base_config={"nEstimators": 2, "maxFeatures": 1.0,
                             "nJobs": 1},
                tuning_draw_count=4, export_draw_count=8,
                artifact_dir=tmp / "artifacts", export_dir=tmp / "export",
                evidence_kind="synthetic_fixture", synthetic_only=True,
                require_authoritative=True,
                execution_timestamp="2026-12-21T00:00:00+00:00",
                created_at_utc="2026-12-21T00:00:00Z",
                sample_limit_per_block=0)
            export_dir = tmp / "export"
            verification = ff.verify_development_export(export_dir)
            self.assertTrue(verification["verified"])
            extensions = fo.verify_oof_export_extensions(export_dir)
            self.assertTrue(extensions["applicable"])
            self.assertEqual(extensions["blockCount"], 2)
            self.assertTrue(extensions["allRowCutoffsBeforeOrigins"])
            self.assertTrue(
                extensions["allRowFitManifestsDisjointFromEvaluatedOutcomes"])
            self.assertTrue(extensions["tuningEvidenceValidated"])
            self.assertTrue(extensions["canonicalEligibilityVerified"])
            manifest = json.loads(
                (export_dir / "manifest.json").read_text(encoding="utf-8"))
            folds = {fold["blockId"]: fold for fold in manifest["folds"]}
            for fold in manifest["folds"]:
                self.assertIn("fitMaxInputAvailability", fold)
                self.assertIn("fitTrainingOutcomeIds", fold)
                self.assertEqual(
                    fold["fitTrainingOutcomeIdsSha256"],
                    fo._canonical_sha256(fold["fitTrainingOutcomeIds"]))
                self.assertEqual(
                    fold["fitTrainingOutcomeIdsSha256"],
                    fo._canonical_sha256(
                        fo._fit_manifest_training_ids(fold["fitManifest"])))
                self.assertEqual(
                    fold["fitManifestAuthoritative"],
                    bool(fold["fitManifest"].get("authoritative")))
                self.assertEqual(
                    fold["fitMaxInputAvailability"],
                    fold["fitManifest"].get("maxInputAvailability"))
            with gzip.open(export_dir / "cases.jsonl.gz", "rt",
                           encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(len(rows), result["export"]["caseCount"])
            for row in rows:
                block = folds[row["blockId"]]
                self.assertEqual(row["fitMaxInputAvailability"],
                                 block["fitMaxInputAvailability"])
                self.assertEqual(row["fitTrainingOutcomeIdsSha256"],
                                 block["fitTrainingOutcomeIdsSha256"])
                self.assertEqual(row["fitManifestAuthoritative"],
                                 block["fitManifestAuthoritative"])
            selection = folds["split_development"]["tuningSelection"]
            self.assertEqual(selection["selectionSource"],
                             "grid_selected_on_earlier_folds")
            self.assertFalse(selection["authoritativeEligible"])
            self.assertTrue(selection["diagnosticOnly"])
            self.assertEqual(selection["evidenceKind"], "synthetic_fixture")
            artifacts = selection["labelEvidence"]["predictionArtifacts"]
            self.assertTrue(artifacts)
            for artifact in artifacts:
                self.assertIsInstance(artifact["fitManifest"], dict)
                self.assertEqual(
                    artifact["fitManifestSha256"],
                    fo._canonical_sha256(artifact["fitManifest"]))
                self.assertEqual(
                    (artifact["predictionVerification"] or {}).get("basis"),
                    "persisted_cache_files_verified_against_root")
                self.assertIn("producing_fit_source_unverified",
                              artifact["authorityReasons"])
                self.assertIn("producing_fit_not_authoritative",
                              artifact["authorityReasons"])
            provider = oof_tests._make_released_fixture_provider(
                export_dir, fixture["cases"], 8)
            grade = fo.grade_forest_oof_export(
                export_dir, cases=fixture["cases"],
                outcomes=fixture["outcomes"],
                released_provider=provider, bootstrap_replicates=5)
            self.assertFalse(grade["productionComparator"])
            self.assertTrue(grade["fixtureStubComparator"])
            self.assertEqual(grade["cohort"]["commonScoredCases"],
                             result["export"]["caseCount"])
            self.assertEqual(set(grade["byBlock"]),
                             {"fold_1", "split_development"})
            paired = grade["pairedComparisons"]["forest_minus_released"]
            self.assertEqual(paired["commonCases"],
                             result["export"]["caseCount"])
            case_by_id = {
                str(case["caseId"]): case for case in fixture["cases"]}
            released_export = replay.build_comparator_export(
                [case_by_id[str(row["caseId"])] for row in rows], provider,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS), draw_count=8,
                alternate_scoring_weights=dict(mr.ALTERNATE_WEIGHTS))
            grade_alt = fo.grade_forest_oof_export(
                export_dir, cases=fixture["cases"],
                outcomes=fixture["outcomes"],
                released_export=released_export, bootstrap_replicates=5)
            self.assertAlmostEqual(
                grade_alt["metrics"]["forest"]["metrics"]["crps"],
                grade["metrics"]["forest"]["metrics"]["crps"], places=9)
            self.assertAlmostEqual(
                grade_alt["metrics"]["released"]["metrics"]["crps"],
                grade["metrics"]["released"]["metrics"]["crps"], places=9)


if __name__ == "__main__":
    unittest.main()
