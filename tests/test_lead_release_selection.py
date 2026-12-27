"""C14 regression tests: lead artifact release selection and default fallback."""
from __future__ import annotations

import copy
import json
import sqlite3
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import lead_calibration as lc
from . import model, service, sources
from .model import forecast, scoring_version
from .service import connect, pack
from .test_lead_calibration import (
    fit_cases_for, fit_valid_artifact, make_release_record,
    release_artifact_in_db, release_evidence_for,
)
from .test_replay_origin import make_row



def tempdir():
    return TemporaryDirectory(prefix="c14-test-")


def audit_fixture():
    weights = {"pts": 1.0}
    score_ver = scoring_version(weights)
    start = date(2026, 11, 1)
    rows = [
        make_row((start + timedelta(days=index)).isoformat(),
                 game=f"g{index}", player="p1")
        for index in range(20)
    ]
    player = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
    game = {"id": "game-dec2", "week": 9, "date": "2026-12-02",
            "home": "DEN", "away": "LAL",
            "tipoff": "2026-12-02T15:00:00Z"}
    return {
        "weights": weights,
        "scoreVersion": score_ver,
        "rows": rows,
        "player": player,
        "game": game,
        "issued": "2026-12-02T12:00:00Z",
    }


def matching_fit_cases(fixture, *, buckets=None, timings=None):
    cases = fit_cases_for(
        48, buckets=buckets or ("nearTip", "twoToFourDays", "fivePlusDays"),
        timings=timings)
    return [
        {**case, "modelVersion": model.VERSION,
         "scoringVersion": fixture["scoreVersion"]}
        for case in cases
    ]


def matching_artifact(fixture, *, active=True, **kwargs):
    cases = kwargs.pop("cases", None) or matching_fit_cases(
        fixture, buckets=kwargs.pop("buckets", None),
        timings=kwargs.pop("timings", None))
    artifact = fit_valid_artifact(
        cases=cases,
        model_version=model.VERSION,
        scoring_version=fixture["scoreVersion"],
        active=active, **kwargs)
    return artifact, cases


class InactiveArtifactDefaultForecastTest(unittest.TestCase):
    def test_audit_repro_inactive_artifact_and_no_artifact_identical(self):
        fixture = audit_fixture()
        artifact, cases = matching_artifact(fixture, active=False)
        self.assertTrue(artifact["pooledCdf"])
        baseline = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None)
        with_inactive = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None,
            lead_calibration=artifact)
        self.assertEqual(baseline["projectedFpts"],
                         {"p10": 10.0, "p25": 14.0, "p50": 18.0,
                          "p75": 23.0, "p90": 29.0})
        self.assertEqual(with_inactive["projectedFpts"],
                         baseline["projectedFpts"])
        self.assertEqual(with_inactive["_draws"], baseline["_draws"])
        self.assertFalse(with_inactive["leadCalibration"]["candidateApplied"])
        self.assertFalse(with_inactive["leadCalibration"]["appliedToProjection"])
        self.assertFalse(with_inactive["leadCalibration"]["candidateActive"])
        self.assertEqual(with_inactive["leadCalibration"]["candidateVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(
            with_inactive["leadCalibration"]["candidateRejectionReason"],
            lc.FALLBACK_CANDIDATE_INACTIVE)
        self.assertEqual(with_inactive["calibrationFallbackReason"],
                         lc.FALLBACK_NO_POOLED_MAP)
        self.assertEqual(with_inactive["leadCalibration"]["appliedMapSource"],
                         "none")
        self.assertIsNone(with_inactive["leadCalibration"]["appliedMapVersion"])
        self.assertIsNone(with_inactive["calibrationVersion"])
        # The artifact alone stores a non-empty pooled map but it is not used.
        tampered = copy.deepcopy(artifact)
        tampered["pooledCdf"][5] += 0.01
        invalid = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None,
            lead_calibration=tampered)
        self.assertEqual(invalid["projectedFpts"], baseline["projectedFpts"])
        self.assertEqual(invalid["_draws"], baseline["_draws"])
        self.assertEqual(invalid["calibrationFallbackReason"],
                         lc.FALLBACK_ARTIFACT_KEY)

    def test_external_pooled_present_same_draws_and_active_flag_no_activation(self):
        fixture = audit_fixture()
        active_artifact, cases = matching_artifact(fixture, active=True)
        inactive_artifact = fit_valid_artifact(
            cases=cases, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"], active=False)
        pooled_calibration = {
            "modelVersion": model.VERSION, "through": "2026-11-30",
            "method": "rank", "cdf": active_artifact["pooledCdf"],
        }
        pooled_version = lc.pooled_calibration_version(pooled_calibration)
        pooled_baseline = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=pooled_calibration)
        with_inactive = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=pooled_calibration,
            lead_calibration=inactive_artifact)
        self.assertEqual(with_inactive["_draws"], pooled_baseline["_draws"])
        self.assertEqual(with_inactive["projectedFpts"],
                         pooled_baseline["projectedFpts"])
        self.assertFalse(with_inactive["leadCalibration"]["candidateApplied"])
        self.assertFalse(with_inactive["leadCalibration"]["candidateActive"])
        self.assertEqual(with_inactive["calibrationFallbackReason"],
                         lc.FALLBACK_CANDIDATE_INACTIVE)
        self.assertTrue(with_inactive["leadCalibration"]["appliedToProjection"])
        self.assertEqual(with_inactive["calibrationVersion"], pooled_version)
        self.assertEqual(with_inactive["leadCalibration"]["appliedMapSource"],
                         "released_pooled")
        self.assertEqual(with_inactive["leadCalibration"]["appliedMapVersion"],
                         pooled_version)
        self.assertEqual(with_inactive["leadCalibration"]["candidateVersion"],
                         inactive_artifact["calibrationVersion"])
        with_active = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=pooled_calibration,
            lead_calibration=active_artifact)
        self.assertEqual(with_active["_draws"], pooled_baseline["_draws"])
        self.assertEqual(with_active["projectedFpts"],
                         pooled_baseline["projectedFpts"])
        self.assertFalse(with_active["leadCalibration"]["candidateApplied"])
        self.assertEqual(with_active["calibrationFallbackReason"],
                         lc.FALLBACK_RELEASE_REQUIRED)
        self.assertEqual(with_active["calibrationVersion"], pooled_version)
        self.assertTrue(with_active["leadCalibration"]["appliedToProjection"])
        # Direct production selector ignores active=True without release proof
        # and never substitutes the artifact's own pooled map.
        selected = lc.select_calibration(
            active_artifact, lead_hours_value=24.0,
            pooled_cdf=active_artifact["pooledCdf"],
            model_version=model.VERSION, scoring_version=fixture["scoreVersion"],
            issued_at="2026-12-17T00:00:00Z", target_date="2026-12-18",
            active=True)
        self.assertFalse(selected["metadata"]["candidateApplied"])
        self.assertEqual(selected["metadata"]["fallbackReason"],
                         lc.FALLBACK_RELEASE_REQUIRED)
        self.assertEqual(selected["cdf"], active_artifact["pooledCdf"])
        no_external = lc.select_calibration(
            active_artifact, lead_hours_value=24.0, pooled_cdf=None,
            model_version=model.VERSION, scoring_version=fixture["scoreVersion"],
            issued_at="2026-12-17T00:00:00Z", target_date="2026-12-18",
            active=True)
        self.assertIsNone(no_external["cdf"])
        self.assertFalse(no_external["metadata"]["candidateApplied"])

    def test_invalid_future_unsupported_legacy_and_research_override(self):
        fixture = audit_fixture()
        baseline = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None)
        artifact, cases = matching_artifact(fixture, active=True)
        pooled_calibration = {
            "modelVersion": model.VERSION, "through": "2026-11-30",
            "method": "rank", "cdf": artifact["pooledCdf"],
        }
        pooled_baseline = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=pooled_calibration)
        # Future artifact availability cannot apply and does not substitute its
        # own pooledCdf.
        future_artifact = fit_valid_artifact(
            cases=cases, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"], active=True,
            available_at="2026-12-03T00:00:00Z")
        future = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None,
            lead_calibration=future_artifact)
        self.assertEqual(future["projectedFpts"], baseline["projectedFpts"])
        self.assertEqual(future["_draws"], baseline["_draws"])
        self.assertEqual(future["calibrationFallbackReason"],
                         lc.FALLBACK_ARTIFACT_FUTURE)
        self.assertFalse(future["leadCalibration"]["candidateApplied"])
        # Unsupported bucket with external pooled uses that external map only.
        unsupported_cases = matching_fit_cases(
            fixture, timings={"fivePlusDays": "scheduled_fallback"})
        unsupported_artifact, _ = matching_artifact(
            fixture, cases=unsupported_cases,
            timings={"fivePlusDays": "scheduled_fallback"}, active=True)
        unsupported_release = make_release_record(
            unsupported_artifact, unsupported_cases)
        far_game = dict(fixture["game"], date="2026-12-24",
                        tipoff="2026-12-24T12:00:00Z")
        post_release_issue = "2026-12-17T00:00:00Z"
        unsupported_pooled = {
            **pooled_calibration, "cdf": unsupported_artifact["pooledCdf"],
        }
        unsupported_baseline = forecast(
            fixture["player"], far_game, fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=post_release_issue, calibration=unsupported_pooled)
        unsupported = forecast(
            fixture["player"], far_game, fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=post_release_issue, calibration=unsupported_pooled,
            lead_calibration=unsupported_artifact,
            lead_release=unsupported_release)
        self.assertEqual(unsupported["_draws"], unsupported_baseline["_draws"])
        self.assertEqual(unsupported["projectedFpts"],
                         unsupported_baseline["projectedFpts"])
        self.assertFalse(unsupported["leadCalibration"]["candidateApplied"])
        self.assertEqual(unsupported["calibrationFallbackReason"],
                         lc.FALLBACK_UNVERIFIED_TIMING)
        self.assertEqual(unsupported["calibrationVersion"],
                         lc.pooled_calibration_version(unsupported_pooled))
        self.assertEqual(unsupported["leadCalibration"]["appliedMapSource"],
                         "released_pooled")
        unsupported_default = forecast(
            fixture["player"], far_game, fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=post_release_issue, calibration=None,
            lead_calibration=unsupported_artifact,
            lead_release=unsupported_release)
        self.assertFalse(unsupported_default["leadCalibration"]["candidateApplied"])
        self.assertFalse(unsupported_default["leadCalibration"]["appliedToProjection"])
        self.assertEqual(unsupported_default["calibrationFallbackReason"],
                         lc.FALLBACK_UNVERIFIED_TIMING)
        self.assertIsNone(unsupported_default["calibrationVersion"])
        # Diagnostic-only research artifact metadata never enters production.
        diagnostic_cases = matching_fit_cases(fixture)
        diagnostic_artifact = fit_valid_artifact(
            cases=diagnostic_cases, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"], active=True,
            metadata={"diagnosticOnly": True})
        diagnostic_forecast = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None,
            lead_calibration=diagnostic_artifact)
        self.assertEqual(diagnostic_forecast["projectedFpts"],
                         baseline["projectedFpts"])
        self.assertEqual(diagnostic_forecast["_draws"], baseline["_draws"])
        self.assertEqual(diagnostic_forecast["calibrationFallbackReason"],
                         lc.FALLBACK_DIAGNOSTIC_ARTIFACT)
        self.assertFalse(
            diagnostic_forecast["leadCalibration"]["candidateApplied"])
        # Explicit diagnostic selector may inspect its own maps with explicit
        # diagnostic scope; activation stays false.
        diagnostic_selection = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=24.0,
            pooled_cdf=artifact["pooledCdf"], model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"],
            issued_at="2026-12-17T00:00:00Z", target_date="2026-12-18",
            active=True)
        self.assertTrue(diagnostic_selection["metadata"]["diagnosticOnly"])
        self.assertFalse(diagnostic_selection["metadata"]["activationAllowed"])
        self.assertFalse(diagnostic_selection["metadata"]["candidateActive"])
        self.assertTrue(diagnostic_selection["metadata"]["candidateApplied"])
        # Legacy unversioned pointers lack release proof and stay unavailable,
        # while preserving their original body bytes.
        with tempdir() as tmp:
            db = connect(Path(tmp) / "legacy.db")
            try:
                pointer_name = lc.artifact_input_name(
                    fixture["scoreVersion"], model.VERSION)
                legacy_body = pack(artifact)
                db.execute("INSERT INTO inputs VALUES (?,?)",
                           (pointer_name, legacy_body))
                db.commit()
                self.assertIsNone(lc.load_artifact(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-17T00:00:00Z"))
                selection = lc.load_release_selection(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertFalse(selection["available"])
                self.assertEqual(selection["reason"], lc.FALLBACK_LEGACY_POINTER)
                self.assertTrue(selection["legacyPointerPresent"])
                legacy_artifact = lc.load_latest_artifact(
                    db, fixture["scoreVersion"], model.VERSION)
                self.assertTrue(legacy_artifact.get("_legacyPointer"))
                self.assertEqual(
                    db.execute("SELECT body FROM inputs WHERE name=?",
                               (pointer_name,)).fetchone()[0], legacy_body)
                legacy_forecast = forecast(
                    fixture["player"], fixture["game"], fixture["rows"],
                    fixture["weights"], None, seed=7,
                    issued_at=fixture["issued"], calibration=None,
                    lead_calibration=legacy_artifact)
                self.assertEqual(legacy_forecast["projectedFpts"],
                                 baseline["projectedFpts"])
                self.assertEqual(legacy_forecast["_draws"],
                                 baseline["_draws"])
                self.assertEqual(legacy_forecast["calibrationFallbackReason"],
                                 lc.FALLBACK_LEGACY_POINTER)
                self.assertFalse(
                    legacy_forecast["leadCalibration"]["candidateApplied"])
                # Old style both versioned+unversioned pointer is also
                # unreleased and never activates from active=True.
                lc.store_artifact(db, artifact)
                old_style = lc.load_latest_artifact(
                    db, fixture["scoreVersion"], model.VERSION)
                old_forecast = forecast(
                    fixture["player"], fixture["game"], fixture["rows"],
                    fixture["weights"], None, seed=7,
                    issued_at=fixture["issued"], calibration=None,
                    lead_calibration=old_style)
                self.assertEqual(old_forecast["_draws"], baseline["_draws"])
                self.assertEqual(old_forecast["calibrationFallbackReason"],
                                 lc.FALLBACK_RELEASE_REQUIRED)
                # Storing a new research version leaves the legacy pointer bytes.
                inactive = fit_valid_artifact(
                    cases=cases, model_version=model.VERSION,
                    scoring_version=fixture["scoreVersion"], active=False)
                lc.store_artifact(db, inactive)
                self.assertEqual(
                    db.execute("SELECT body FROM inputs WHERE name=?",
                               (pointer_name,)).fetchone()[0], legacy_body)
            finally:
                db.close()


class LeadReleaseSelectionContractTest(unittest.TestCase):
    def test_release_requires_real_bound_fit_gate_source_and_reviewer(self):
        fixture = audit_fixture()
        artifact, cases = matching_artifact(fixture, active=False)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "release-contract.db")
            try:
                lc.store_artifact(db, artifact)
                params = release_evidence_for(artifact, cases)
                release_args = {
                    "scoring_version": fixture["scoreVersion"],
                    "model_version": model.VERSION,
                }
                # Positive structural release with an explicitly reviewer
                # selected, inactive-flag artifact.
                released = lc.release_artifact(
                    db, artifact["calibrationVersion"],
                    **release_args, **params)
                record = released["record"]
                self.assertTrue(released["selected"])
                self.assertTrue(released["liveSelectionUpdated"])
                self.assertTrue(record["releaseVersion"].startswith(
                    lc.RELEASE_PREFIX + ":"))
                self.assertEqual(record["artifactSha256"],
                                 lc.artifact_digest(artifact))
                self.assertEqual(record["modelVersion"], model.VERSION)
                self.assertEqual(record["scoringVersion"],
                                 fixture["scoreVersion"])
                self.assertEqual(record["reviewer"]["decision"],
                                 "release_approved")
                self.assertEqual(record["gate"]["passed"], True)
                self.assertEqual(
                    record["evidenceBinding"]["fitLedgerSha256"],
                    lc._digest(params["fit_ledger"]))
                self.assertEqual(
                    record["evidenceBinding"]["sourceEvidenceId"],
                    params["source_evidence"]["sourceId"])
                self.assertEqual(
                    record["evidenceBinding"]["sourceManifestSha256"],
                    params["source_evidence"]["sourceManifestSha256"])
                self.assertEqual(
                    record["evidenceBinding"]["supportedBuckets"],
                    [key for key in lc.BUCKET_BY_KEY
                     if artifact["buckets"][key]["supported"]])
                # Release applies the inactive-flag artifact map in production.
                selected = lc.select_calibration(
                    artifact, lead_hours_value=24.0,
                    pooled_cdf=artifact["pooledCdf"],
                    model_version=model.VERSION,
                    scoring_version=fixture["scoreVersion"],
                    issued_at="2026-12-17T00:00:00Z",
                    target_date="2026-12-18", release=record)
                self.assertTrue(selected["metadata"]["candidateApplied"])
                self.assertTrue(selected["metadata"]["candidateActive"])
                self.assertTrue(selected["metadata"]["releaseValid"])
                self.assertEqual(selected["metadata"]["releaseVersion"],
                                 record["releaseVersion"])
                self.assertEqual(selected["metadata"]["fallbackStatus"],
                                 "applied")
                self.assertEqual(selected["metadata"]["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(selected["cdf"],
                                 artifact["buckets"]["nearTip"]["cdf"])
                # Repeating the identical release is idempotent and never
                # rewrites the immutable record/pointer.
                repeat = lc.release_artifact(
                    db, artifact["calibrationVersion"],
                    **release_args, **params)
                self.assertEqual(repeat["releaseVersion"],
                                 record["releaseVersion"])
                self.assertFalse(repeat["liveSelectionUpdated"])
                # Tampered release proof record / private _release is rejected.
                tampered_record = copy.deepcopy(record)
                tampered_record["reviewer"]["id"] = "someone-else"
                tampered_sel = lc.select_calibration(
                    artifact, lead_hours_value=24.0,
                    pooled_cdf=artifact["pooledCdf"],
                    model_version=model.VERSION,
                    scoring_version=fixture["scoreVersion"],
                    issued_at="2026-12-17T00:00:00Z",
                    target_date="2026-12-18", release=tampered_record)
                self.assertFalse(tampered_sel["metadata"]["candidateApplied"])
                self.assertEqual(
                    tampered_sel["metadata"]["fallbackReason"],
                    lc.FALLBACK_RELEASE_MISMATCH)

                def assert_release_rejected(label, mutator, expected_fragment=None):
                    bad = copy.deepcopy(params)
                    mutator(bad)
                    with self.subTest(label):
                        with self.assertRaises(ValueError) as caught:
                            lc.release_artifact(
                                db, artifact["calibrationVersion"],
                                **{**release_args,
                                   **{k: bad[k] for k in (
                                       "fit_ledger", "holdout_gate",
                                       "source_evidence", "reviewer",
                                       "selected_at", "release_cutoff",
                                       "evidence_resolver")}},
                            )
                        if expected_fragment:
                            self.assertIn(expected_fragment,
                                          str(caught.exception))

                assert_release_rejected(
                    "missing_artifact_version",
                    lambda p: p["fit_ledger"].__setitem__(
                        "artifactVersion", "lead-rank-v1:0000000000000000"),
                    "artifact_version_unbound")
                assert_release_rejected(
                    "wrong_ledger_digest",
                    lambda p: p["fit_ledger"].__setitem__(
                        "artifactSha256", "0" * 64),
                    "artifact_digest_unbound")
                assert_release_rejected(
                    "wrong_ledger_model",
                    lambda p: p["fit_ledger"].__setitem__(
                        "modelVersion", "other-model"),
                    "model_mismatch")
                assert_release_rejected(
                    "wrong_ledger_scoring",
                    lambda p: p["fit_ledger"].__setitem__(
                        "scoringVersion", "other-scoring"),
                    "scoring_mismatch")
                assert_release_rejected(
                    "ledger_missing_cases",
                    lambda p: p["fit_ledger"].pop("cases"),
                    "fit_ledger_cases_missing")
                assert_release_rejected(
                    "ledger_case_identity_mismatch",
                    lambda p: p["fit_ledger"]["cases"][0].__setitem__(
                        "modelVersion", "other-model"),
                    "model_mismatch")
                assert_release_rejected(
                    "ledger_counts_not_backed",
                    lambda p: p["fit_ledger"]["cases"].pop(),
                    "not_backed_by_ledger")
                assert_release_rejected(
                    "ledger_input_after_release_cutoff",
                    lambda p: p["fit_ledger"].__setitem__(
                        "maxInputAvailability", "2026-12-20T00:00:00Z"),
                    "input_after_release_cutoff")
                assert_release_rejected(
                    "ledger_fixture_marker",
                    lambda p: p["fit_ledger"].__setitem__(
                        "syntheticOnly", True),
                    "fixture_or_diagnostic")
                assert_release_rejected(
                    "gate_wrong_digest",
                    lambda p: p["holdout_gate"].__setitem__(
                        "artifactSha256", "1" * 64),
                    "artifact_digest_unbound")
                assert_release_rejected(
                    "gate_provenance_not_untouched",
                    lambda p: p["holdout_gate"]["provenance"].__setitem__(
                        "untouchedHoldout", False),
                    "release_gate_failed")
                assert_release_rejected(
                    "gate_metrics_fail",
                    lambda p: p["holdout_gate"].__setitem__(
                        "candidateMetrics",
                        copy.deepcopy(
                            p["holdout_gate"]["pooledMetrics"])),
                    "release_gate_failed")
                assert_release_rejected(
                    "gate_sparse_coverage_wrong",
                    lambda p: p["holdout_gate"].__setitem__(
                        "supportedBuckets", ["nearTip"]),
                    "supported_buckets_not_artifact_support")
                assert_release_rejected(
                    "gate_fixture_marker",
                    lambda p: p["holdout_gate"].__setitem__(
                        "diagnosticOnly", True),
                    "fixture_or_diagnostic")
                assert_release_rejected(
                    "source_unverified",
                    lambda p: p["source_evidence"].__setitem__(
                        "verified", False),
                    "source_evidence_not_verified")
                assert_release_rejected(
                    "source_fixture_marker",
                    lambda p: p["source_evidence"].__setitem__(
                        "contractFixtureOnly", True),
                    "fixture_or_diagnostic")
                assert_release_rejected(
                    "source_fixture_kind",
                    lambda p: p["source_evidence"].__setitem__(
                        "evidenceKind", "synthetic_fixture"),
                    "fixture_or_diagnostic")
                assert_release_rejected(
                    "source_missing_manifest_hash",
                    lambda p: p["source_evidence"].pop(
                        "sourceManifestSha256"),
                    "manifest_sha256_required")
                assert_release_rejected(
                    "source_verified_after_cutoff",
                    lambda p: p["source_evidence"].__setitem__(
                        "verifiedAt", "2026-12-20T00:00:00Z"),
                    "verified_after_release_cutoff")
                assert_release_rejected(
                    "reviewer_not_approved",
                    lambda p: p["reviewer"].__setitem__(
                        "approved", False),
                    "explicit_reviewer_release_approval_required")
                def without_reviewer_identity(p):
                    for key in ("id", "reviewer", "reviewerId", "name", "role"):
                        p["reviewer"].pop(key, None)

                assert_release_rejected(
                    "reviewer_missing_identity",
                    without_reviewer_identity,
                    "reviewer_identity_required")
                assert_release_rejected(
                    "selected_before_release_cutoff",
                    lambda p: p.__setitem__(
                        "selected_at", "2026-12-15T00:00:00Z"),
                    "release_cutoff")
                assert_release_rejected(
                    "cutoff_invalid",
                    lambda p: p.__setitem__(
                        "release_cutoff", "not-a-time"),
                    "timestamp")
                # Self-asserted artifact support counts that disagree with the
                # actual ledger case membership cannot activate.
                inflated = copy.deepcopy(artifact)
                inflated["support"]["usableRows"] += 10
                identity = {
                    key: value for key, value in lc._artifact_view(inflated).items()
                    if key != "calibrationVersion"
                }
                inflated["calibrationVersion"] = (
                    f"{lc.VERSION_PREFIX}:{lc._digest(identity)[:16]}")
                lc.store_artifact(db, inflated)
                with self.assertRaises(ValueError) as caught:
                    lc.release_artifact(
                        db, inflated["calibrationVersion"],
                        **release_args, **release_evidence_for(inflated, cases))
                self.assertIn("not_backed_by_ledger", str(caught.exception))
                # Diagnostic artifact metadata cannot be released even with
                # otherwise complete evidence.
                diagnostic_artifact = fit_valid_artifact(
                    cases=cases, model_version=model.VERSION,
                    scoring_version=fixture["scoreVersion"], active=True,
                    metadata={"diagnosticOnly": True})
                lc.store_artifact(db, diagnostic_artifact)
                with self.assertRaises(ValueError) as caught:
                    lc.release_artifact(
                        db, diagnostic_artifact["calibrationVersion"],
                        **release_args,
                        **release_evidence_for(diagnostic_artifact, cases))
                self.assertIn("fixture/diagnostic", str(caught.exception))
                # Missing stored artifact version is rejected.
                with self.assertRaises(ValueError):
                    lc.release_artifact(
                        db, "lead-rank-v1:0000000000000000",
                        **release_args, **params)
                # No failed/extra release changed the earlier valid selection.
                chosen = lc.load_release_selection(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertTrue(chosen["available"])
                self.assertEqual(chosen["releaseVersion"],
                                 record["releaseVersion"])
            finally:
                db.close()

    def test_source_verifier_and_artifact_immutability(self):
        fixture = audit_fixture()
        artifact, cases = matching_artifact(fixture, active=True)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "immutability.db")
            try:
                lc.store_artifact(db, artifact)
                params = release_evidence_for(artifact, cases)
                # A failing independent source verifier rejects release.
                with self.assertRaises(ValueError) as caught:
                    lc.release_artifact(
                        db, artifact["calibrationVersion"],
                        scoring_version=fixture["scoreVersion"],
                        model_version=model.VERSION, **params,
                        source_verifier=lambda binding, context=None: {
                            "verified": False, "errors": ["fixture mismatch"]})
                self.assertIn("did not verify", str(caught.exception))
                # Positive verifier seam validates the exact artifact binding.
                verified_binding = {}

                def verifier(binding, context=None):
                    verified_binding.update(binding)
                    return {"verified": True, "sourceId": "fixture-verifier"}

                released = lc.release_artifact(
                    db, artifact["calibrationVersion"],
                    scoring_version=fixture["scoreVersion"],
                    model_version=model.VERSION, **params,
                    source_verifier=verifier)
                self.assertEqual(verified_binding["artifactSha256"],
                                 lc.artifact_digest(artifact))
                self.assertEqual(verified_binding["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(released["record"]["evidenceSummary"]
                                 ["sourceEvidence"]["verified"], True)
                # Corrupting an immutable version row makes selection reject
                # the stored artifact instead of applying a changed body.
                input_name = lc.artifact_input_name(
                    fixture["scoreVersion"], model.VERSION,
                    artifact["calibrationVersion"])
                original_body = db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (input_name,)).fetchone()[0]
                tampered = copy.deepcopy(artifact)
                tampered["metadata"] = {"changed": True}
                db.execute("UPDATE inputs SET body=? WHERE name=?",
                           (pack(tampered), input_name))
                db.commit()
                selection = lc.load_release_selection(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertFalse(selection["available"])
                self.assertEqual(selection["reason"],
                                 lc.FALLBACK_RELEASE_MISMATCH)
                # store_artifact refuses overwriting an existing version.
                db.execute("UPDATE inputs SET body=? WHERE name=?",
                           (original_body, input_name))
                db.commit()
                row = db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (input_name,)).fetchone()[0]
                db.execute("UPDATE inputs SET body=? WHERE name=?",
                           (pack({**artifact, "metadata": {"different": True}}),
                            input_name))
                db.commit()
                with self.assertRaises(ValueError) as caught:
                    lc.store_artifact(db, artifact)
                self.assertIn("immutable", str(caught.exception))
                db.execute("UPDATE inputs SET body=? WHERE name=?",
                           (row, input_name))
                db.commit()
            finally:
                db.close()

    def test_embedded_c12_selection_evidence_gates_release_pointer(self):
        fixture = audit_fixture()
        artifact, cases = matching_artifact(fixture, active=True)
        params = release_evidence_for(artifact, cases)
        fit_manifest = {
            "version": "c12-fit-manifest-1",
            "modelVersion": model.VERSION,
            "scoringVersion": fixture["scoreVersion"],
            "manifestSha256": "c" * 64,
        }
        release_check = {
            "version": "c12-release-gate-1",
            "gatePassed": True,
            "failedReasons": [],
            "retainedDefault": False,
            "evidenceClass": "predeclared_release_check",
            "syntheticFixture": False,
            "historicalRetrospective": False,
            "untouchedReleaseCheck": True,
            "realEvidence": True,
            "independentPerformanceEstimate": True,
            "frozenPredictionsPreserved": True,
            "releaseCheckOutcomesUsedInSelection": False,
            "releaseCheckOutcomesUsedInFrozenPredictions": False,
            "modelVersion": model.VERSION,
            "scoringVersion": fixture["scoreVersion"],
            "manifestSha256": fit_manifest["manifestSha256"],
            "predeclarationSha256": "d" * 64,
        }
        deployment_refit = {
            "performed": True,
            "usesReleaseCheckOutcomes": False,
            "releaseCheckMetricsDescribeDeploymentRefit": False,
            "performanceClaim": "none_requires_future_outcomes",
        }
        params["holdout_gate"].update({
            "releaseCheck": release_check,
            "fitManifest": fit_manifest,
            "deploymentRefit": deployment_refit,
        })
        with tempdir() as tmp:
            db = connect(Path(tmp) / "c12-binding.db")
            try:
                lc.store_artifact(db, artifact)
                release_args = {
                    "scoring_version": fixture["scoreVersion"],
                    "model_version": model.VERSION,
                }
                released = lc.release_artifact(
                    db, artifact["calibrationVersion"],
                    **release_args, **params)
                binding = released["record"]["evidenceBinding"][
                    "c12SelectionBinding"]["holdoutGate"]
                self.assertEqual(binding["c12FitManifestSha256"], "c" * 64)
                self.assertEqual(
                    binding["c12ReleaseCheckEvidenceClass"],
                    "predeclared_release_check")
                self.assertTrue(binding["c12ReleaseCheckGatePassed"])

                def rejects(label, mutate, fragment):
                    bad = copy.deepcopy(params)
                    mutate(bad)
                    with self.subTest(label):
                        with self.assertRaises(ValueError) as caught:
                            lc.release_artifact(
                                db, artifact["calibrationVersion"],
                                **release_args, **bad)
                        self.assertIn(fragment, str(caught.exception))

                rejects(
                    "c12_gate_failed",
                    lambda p: p["holdout_gate"]["releaseCheck"].__setitem__(
                        "gatePassed", False),
                    "c12_release_check_gate_not_passed")
                rejects(
                    "c12_default_retained",
                    lambda p: p["holdout_gate"]["releaseCheck"].__setitem__(
                        "retainedDefault", True),
                    "c12_release_check_default_retained")
                rejects(
                    "c12_synthetic_class",
                    lambda p: p["holdout_gate"]["releaseCheck"].__setitem__(
                        "evidenceClass", "synthetic_fixture_contract_only"),
                    "c12_release_check_evidence_class_invalid")
                rejects(
                    "c12_historical_class",
                    lambda p: p["holdout_gate"]["releaseCheck"].__setitem__(
                        "historicalRetrospective", True),
                    "c12_release_check_evidence_class_invalid")
                rejects(
                    "c12_no_real_evidence",
                    lambda p: p["holdout_gate"]["releaseCheck"].__setitem__(
                        "realEvidence", False),
                    "fixture_or_diagnostic")
                rejects(
                    "c12_manifest_mismatch",
                    lambda p: p["holdout_gate"]["releaseCheck"].__setitem__(
                        "manifestSha256", "e" * 64),
                    "c12_fit_manifest_identity_mismatch")
                rejects(
                    "c12_deployment_refit_claim",
                    lambda p: p["holdout_gate"]["deploymentRefit"].__setitem__(
                        "releaseCheckMetricsDescribeDeploymentRefit", True),
                    "c12_deployment_refit_claims_release_check_metrics")
                rejects(
                    "c12_model_mismatch",
                    lambda p: p["holdout_gate"]["fitManifest"].__setitem__(
                        "modelVersion", "other-model"),
                    "c12_model_mismatch")
                rejects(
                    "c12_missing_fit_manifest",
                    lambda p: p["holdout_gate"].pop("fitManifest"),
                    "c12_fit_manifest_mapping_required")
            finally:
                db.close()

    def test_previous_release_preserved_and_historical_release_isolation(self):
        fixture = audit_fixture()
        cases = matching_fit_cases(fixture)
        artifact_a = fit_valid_artifact(
            cases=cases, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"], active=True)
        artifact_b = fit_valid_artifact(
            cases=cases, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"], active=True,
            shrinkage=0.25)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "history.db")
            try:
                release_a = release_artifact_in_db(
                    db, artifact_a, cases,
                    selected_at="2026-12-16T12:00:00Z",
                    release_cutoff="2026-12-16T00:00:00Z")
                # Before the release selection time there is no deployed map.
                before = lc.load_artifact(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-16T00:00:00Z")
                self.assertIsNone(before)
                selection_before = lc.load_release_selection(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-16T00:00:00Z")
                self.assertFalse(selection_before["available"])
                self.assertEqual(selection_before["reason"],
                                 lc.FALLBACK_RELEASE_FUTURE)
                # A new inactive research artifact never changes the released
                # pointer.
                inactive = fit_valid_artifact(
                    cases=cases, model_version=model.VERSION,
                    scoring_version=fixture["scoreVersion"], active=False,
                    shrinkage=0.5, available_at="2026-12-16T13:00:00Z")
                lc.store_artifact(db, inactive)
                selected_17 = lc.load_artifact(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertEqual(selected_17["calibrationVersion"],
                                 artifact_a["calibrationVersion"])
                pointer = lc.load_selection_pointer(
                    db, fixture["scoreVersion"], model.VERSION)
                self.assertEqual(pointer["releaseVersion"],
                                 release_a["releaseVersion"])
                # Releasing a later artifact B at Dec18 cannot leak backwards
                # into Dec17 origins or erase release A.
                release_b = release_artifact_in_db(
                    db, artifact_b, cases,
                    selected_at="2026-12-18T12:00:00Z",
                    release_cutoff="2026-12-18T00:00:00Z")
                self.assertNotEqual(release_a["releaseVersion"],
                                    release_b["releaseVersion"])
                at_17 = lc.load_artifact(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertEqual(at_17["calibrationVersion"],
                                 artifact_a["calibrationVersion"])
                self.assertEqual(at_17["_release"]["releaseVersion"],
                                 release_a["releaseVersion"])
                at_19 = lc.load_artifact(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-19T00:00:00Z")
                self.assertEqual(at_19["calibrationVersion"],
                                 artifact_b["calibrationVersion"])
                self.assertEqual(at_19["_release"]["releaseVersion"],
                                 release_b["releaseVersion"])
                selection_17 = lc.load_release_selection(
                    db, fixture["scoreVersion"], model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertTrue(selection_17["available"])
                self.assertEqual(selection_17["releaseVersion"],
                                 release_a["releaseVersion"])
                future_candidates = [
                    entry for entry in selection_17["candidates"]
                    if entry["releaseVersion"] == release_b["releaseVersion"]]
                self.assertEqual(len(future_candidates), 1)
                self.assertFalse(future_candidates[0]["eligible"])
                self.assertEqual(future_candidates[0]["reason"],
                                 lc.FALLBACK_RELEASE_FUTURE)
                # Both immutable release records and both artifact versions
                # remain readable.
                self.assertEqual(
                    lc.load_artifact(db, fixture["scoreVersion"], model.VERSION,
                                     calibration_version=artifact_a[
                                         "calibrationVersion"])["calibrationVersion"],
                    artifact_a["calibrationVersion"])
                self.assertEqual(
                    lc.load_artifact(db, fixture["scoreVersion"], model.VERSION,
                                     calibration_version=artifact_b[
                                         "calibrationVersion"])["calibrationVersion"],
                    artifact_b["calibrationVersion"])
                self.assertEqual(
                    len(lc.list_release_records(
                        db, fixture["scoreVersion"], model.VERSION)), 2)
                # Wrong scoring/model lookup and selection are unavailable.
                self.assertIsNone(lc.load_artifact(
                    db, "wrong-scoring", model.VERSION,
                    origin="2026-12-19T00:00:00Z"))
                self.assertIsNone(lc.load_artifact(
                    db, fixture["scoreVersion"], "other-model",
                    origin="2026-12-19T00:00:00Z"))
                with self.assertRaises(ValueError):
                    lc.release_artifact(
                        db, artifact_a["calibrationVersion"],
                        scoring_version="wrong-scoring",
                        model_version=model.VERSION,
                        **release_evidence_for(artifact_a, cases))
                with self.assertRaises(ValueError):
                    lc.release_artifact(
                        db, artifact_a["calibrationVersion"],
                        scoring_version=fixture["scoreVersion"],
                        model_version="other-model",
                        **release_evidence_for(artifact_a, cases))
            finally:
                db.close()

    def test_wrong_model_and_scoring_artifacts_rejected_in_forecast(self):
        fixture = audit_fixture()
        baseline = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None)
        cases = matching_fit_cases(fixture)
        wrong_model = fit_valid_artifact(
            cases=cases, model_version="other-model",
            scoring_version=fixture["scoreVersion"], active=True)
        model_mismatch = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None,
            lead_calibration=wrong_model)
        self.assertEqual(model_mismatch["projectedFpts"],
                         baseline["projectedFpts"])
        self.assertEqual(model_mismatch["_draws"], baseline["_draws"])
        self.assertEqual(model_mismatch["calibrationFallbackReason"],
                         lc.FALLBACK_ARTIFACT_MODEL)
        self.assertFalse(model_mismatch["leadCalibration"]["candidateApplied"])
        wrong_scoring = fit_valid_artifact(
            cases=cases, model_version=model.VERSION,
            scoring_version="other-scoring", active=True)
        scoring_mismatch = forecast(
            fixture["player"], fixture["game"], fixture["rows"],
            fixture["weights"], None, seed=7,
            issued_at=fixture["issued"], calibration=None,
            lead_calibration=wrong_scoring)
        self.assertEqual(scoring_mismatch["projectedFpts"],
                         baseline["projectedFpts"])
        self.assertEqual(scoring_mismatch["_draws"], baseline["_draws"])
        self.assertEqual(scoring_mismatch["calibrationFallbackReason"],
                         lc.FALLBACK_ARTIFACT_SCORING)
        self.assertFalse(scoring_mismatch["leadCalibration"]["candidateApplied"])


class ServiceRefreshCandidateFixtureTest(unittest.TestCase):
    def _seed_fixture_db(self, db, *, with_candidates):
        league = "1411448359499075584"
        username = "aetherxt"
        settings, rosters, directory, owner = sources.saved_inputs(
            league, username)
        chosen = [row for row in rosters
                  if str(row["owner_id"]) == str(owner)
                  or str(owner) in (row.get("co_owners") or [])]
        if not chosen:
            chosen = rosters[:1]
        roster = str(chosen[0]["roster_id"])
        all_names = sources.player_directory()
        name_lookup = {}
        for nba_id, name in all_names.items():
            name_lookup.setdefault(" ".join(name.lower().split()), []).append(nba_id)
        seeded_ids = set()
        rows = []
        start = date(2026, 10, 22)
        for sleeper_key in chosen[0]["players"][:6]:
            info = directory.get(str(sleeper_key)) or {}
            name = info.get("full_name")
            matches = name_lookup.get(" ".join(name.lower().split())) if name else None
            if not matches:
                continue
            nba_id = matches[0]
            seeded_ids.add(nba_id)
            team = info.get("team") or "DEN"
            for index in range(20):
                row = make_row(
                    (start + timedelta(days=index * 2)).isoformat(),
                    game=f"hist-{nba_id}-{index}", player=nba_id,
                    team=team, opponent="LAL" if team != "LAL" else "DEN")
                row["disciplineVerified"] = True
                rows.append(row)
        self.assertTrue(rows)
        service._save_appearances(db, rows, "2026-12-01T00:00:00+00:00")
        fixture_names = {nba_id: all_names[nba_id] for nba_id in seeded_ids}
        fixture_directory = {
            key: value for key, value in directory.items()
            if " ".join((value.get("full_name") or "").lower().split())
            in {" ".join(all_names[nba_id].lower().split())
                for nba_id in seeded_ids}
        }
        weights = {key: float(value)
                   for key, value in settings["scoring_settings"].items()}
        score_ver = scoring_version(weights)
        candidates = []
        if with_candidates:
            cases = matching_fit_cases(
                {"scoreVersion": score_ver},
                timings={"fivePlusDays": "scheduled_fallback"})
            first = fit_valid_artifact(
                cases=cases, timings={"fivePlusDays": "scheduled_fallback"},
                model_version=model.VERSION, scoring_version=score_ver,
                active=True, scoring_weights=weights)
            second = fit_valid_artifact(
                cases=cases, timings={"fivePlusDays": "scheduled_fallback"},
                model_version=model.VERSION, scoring_version=score_ver,
                active=False, shrinkage=0.25, scoring_weights=weights,
                available_at="2026-12-01T12:00:00Z")
            lc.store_artifact(db, first)
            lc.store_artifact(db, second)
            candidates = [first["calibrationVersion"],
                          second["calibrationVersion"]]
        return {
            "league": league,
            "username": username,
            "roster": roster,
            "owner": owner,
            "settings": settings,
            "rosters": rosters,
            "directory": fixture_directory,
            "names": fixture_names,
            "candidates": candidates,
        }

    def _run_refresh(self, db, fixture):
        with mock.patch.object(sources, "player_directory",
                               return_value=fixture["names"]), \
                mock.patch.object(
                    sources, "league_inputs",
                    return_value=(fixture["settings"], fixture["rosters"],
                                  fixture["directory"], fixture["owner"])):
            service.refresh(
                db, fixture["league"], fixture["username"], offline=True,
                roster=fixture["roster"],
                now=datetime(2026, 12, 2, 12, tzinfo=timezone.utc))
            return service.snapshot(
                db, fixture["league"], fixture["roster"])

    def test_normal_refresh_fixture_loads_candidates_default_unchanged(self):
        with tempdir() as tmp:
            baseline_db = connect(Path(tmp) / "baseline.db")
            candidate_db = connect(Path(tmp) / "candidate.db")
            try:
                baseline_fixture = self._seed_fixture_db(
                    baseline_db, with_candidates=False)
                candidate_fixture = self._seed_fixture_db(
                    candidate_db, with_candidates=True)
                baseline = self._run_refresh(baseline_db, baseline_fixture)
                candidates = self._run_refresh(
                    candidate_db, candidate_fixture)
                self.assertEqual(
                    baseline["leadCalibration"]["candidateVersionsLoaded"], [])
                self.assertEqual(
                    sorted(candidates["leadCalibration"]
                           ["candidateVersionsLoaded"]),
                    sorted(candidate_fixture["candidates"]))
                self.assertFalse(candidates["leadCalibration"]["active"])
                self.assertFalse(
                    candidates["leadCalibration"]["releaseValid"])
                self.assertIn(
                    candidates["leadCalibration"]["fallbackReason"],
                    {lc.FALLBACK_RELEASE_REQUIRED,
                     lc.FALLBACK_CANDIDATE_INACTIVE})
                self.assertEqual(
                    candidates["leadCalibration"]["calibrationVersion"],
                    baseline["leadCalibration"]["calibrationVersion"])
                compared = 0
                for pid, rows in baseline["forecasts"].items():
                    candidate_rows = {
                        row["gameId"]: row
                        for row in candidates["forecasts"].get(pid, [])}
                    for row in rows:
                        other = candidate_rows.get(row["gameId"])
                        self.assertIsNotNone(other)
                        self.assertEqual(row["gameId"], other["gameId"])
                        self.assertEqual(row["forecastId"], other["forecastId"])
                        self.assertEqual(row["projectedFpts"],
                                         other["projectedFpts"])
                        self.assertEqual(row["_draws"], other["_draws"])
                        self.assertEqual(
                            other["leadCalibration"]["candidateApplied"], False)
                        self.assertEqual(
                            other["leadCalibration"]["candidateActive"], False)
                        self.assertIn(
                            other["leadCalibration"]["appliedMapSource"],
                            {"released_pooled", "none"})
                        self.assertEqual(
                            other["calibrationFallbackStatus"],
                            row["calibrationFallbackStatus"])
                        self.assertEqual(other["calibrationVersion"],
                                         row["calibrationVersion"])
                        compared += 1
                self.assertGreater(compared, 0)
                self.assertFalse(
                    candidate_db.execute(
                        "SELECT 1 FROM inputs WHERE name LIKE ?",
                        (lc.SELECTION_INPUT_PREFIX + "%",)).fetchone())
            finally:
                baseline_db.close()
                candidate_db.close()


if __name__ == "__main__":
    unittest.main()
