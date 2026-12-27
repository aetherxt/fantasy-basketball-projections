"""D01b focused regression: unapproved calibration never enters serving.

All fixtures here are synthetic contract-only payloads.  They exercise the
D01b consumer of D01a's release/diagnostic/fallback disposition contract on
temporary SQLite databases; they are not real evidence and confer no model
activation or performance claim.
"""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import (calibration, lead_calibration, replay_origin, revision_store,
               scorecard, service, sources, weekly_validation)
from .model import VERSION, scoring_version
from .replay_origin import unpack
from .test_replay_origin import (
    STANDARD_WEIGHTS, build_refresh_fixture, deployable_calibration_payload,
    run_refresh)


def _scope(roster="7", *, season="2026", league="L"):
    weights = {str(key): float(value)
               for key, value in STANDARD_WEIGHTS.items()}
    return {
        "requestedLeague": league,
        "requestedSeason": str(season),
        "requestedRoster": roster,
        "scoringSource": "sleeper_league_inputs_at_refresh",
        "scoringStrictPointInTime": True,
        "scoringWeightsSha256": replay_origin._scope_digest(weights),
    }


def _deployable(through, *, scope=None, issued=None, cdf=None,
                count_stats=(), box_stats=(), source="refresh_fit_at_origin",
                **overrides):
    return deployable_calibration_payload(
        through, cdf=cdf, count_stats=count_stats, box_stats=box_stats,
        scope=scope or _scope(),
        fit_information_cutoff=issued or "2026-12-02T00:00:00+00:00",
        source=source, **overrides)


def _seed_prior(db, fixture, *, through="2026-11-20", cdf=None,
                count_stats=(), box_stats=(), available_at=None,
                source="prior_eligible_seed"):
    weights = {str(key): float(value)
               for key, value in STANDARD_WEIGHTS.items()}
    score_version = scoring_version(weights)
    payload = _deployable(
        through, scope=_scope(), cdf=cdf, count_stats=count_stats,
        box_stats=box_stats, source=source,
        issued=available_at or "2026-12-02T00:00:00+00:00")
    stored = replay_origin.store_artifact(
        db, "calibration", payload, fit_cutoff=through,
        available_at=available_at or "2026-12-02T00:00:00+00:00",
        model_version=VERSION, scoring_version_value=score_version,
        version=VERSION, source="seed_prior", strict_prospective=True,
        legacy_key=f"validation:{score_version}:{VERSION}",
        legacy_payload=payload)
    db.commit()
    return payload, stored["key"]


def _serving_rows(db):
    return dict(db.execute(
        "SELECT name,body FROM inputs WHERE name LIKE 'artifact:%' "
        "OR name LIKE 'validation:%' ORDER BY name"))


def _calibration_artifact_keys(db):
    return sorted(name for (name,) in db.execute(
        "SELECT name FROM inputs WHERE name LIKE 'artifact:calibration:%'"))


def _diagnostic_keys(db):
    return sorted(name for (name,) in db.execute(
        "SELECT name FROM inputs WHERE name LIKE "
        "'calibration_diagnostic:%'"))


def _snapshot(db, issued):
    row = db.execute(
        "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
        "AND issued=?", (issued,)).fetchone()
    if row is None:
        return None
    return unpack(row[0])


def _forecast_row(snapshot, game_id="0022600902"):
    for rows in (snapshot.get("forecasts") or {}).values():
        for row in rows:
            if row.get("gameId") == game_id:
                return row
    return None


def _run_public_refresh(db, fixture, fit_mock, issued=None):
    stamp = issued or fixture["issued"]
    with mock.patch.object(
            sources, "league_inputs",
            return_value=(fixture["settings"], fixture["rosters"],
                          fixture["directory"], "owner1")), \
            mock.patch.object(sources, "player_directory",
                              return_value={"12345": "Test Player"}), \
            mock.patch.object(sources, "build_identity",
                              return_value=(fixture["people"],
                                            fixture["bySleeper"])), \
            mock.patch.object(calibration, "fit_release", fit_mock):
        return service.refresh(
            db, "L", "tester", offline=True, archive_dir=None,
            roster="7", now=replay_origin.parse_timestamp(stamp))


class D01bRefreshServingTest(unittest.TestCase):
    def _conflicting_bad_payload(self, fixture, issued):
        bad = _deployable(
            "2026-12-01",
            cdf=[0.0] * 5 + list(np.linspace(0.1, 0.9, 15)) + [1.0],
            count_stats=["ast"], box_stats=["ast"],
            issued=issued, source="deliberately_different_rejected_fit")
        bad["diagnosticOnly"] = True
        bad["releasedFallbackRetained"] = True
        bad["deploymentDisposition"] = {
            "version": "d01b-calibration-serving-disposition-1",
            "deployable": False,
            "status": "diagnostic",
            "diagnosticOnly": True,
            "releasedFallbackRetained": True,
            "reason": "DIAGNOSTIC_FIT",
        }
        bad["releaseCheck"] = dict(bad["releaseCheck"])
        bad["releaseCheck"].update({
            "gatePassed": False,
            "gateStatus": "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED",
            "retainedDefault": True,
            "historicalRetrospective": True,
            "syntheticFixture": True,
            "untouchedReleaseCheck": False,
            "evidenceClass": "synthetic_fixture_contract_only",
            "failedReasons": ["COMBINED_COUNT_ARM_WORSE"],
        })
        bad["fitMetadata"] = dict(bad["fitMetadata"])
        # Conflicting nested origin metadata says the opposite of top-level.
        bad["fitMetadata"]["diagnosticOnly"] = False
        return bad

    def test_refresh_rejects_conflicting_failed_fit_and_keeps_prior_serving(self):
        with TemporaryDirectory(prefix="d01b-refresh-reject-") as tmp:
            db = service.connect(Path(tmp) / "refresh-reject.db")
            try:
                fixture = build_refresh_fixture(db)
                old_cdf = np.linspace(0.0, 1.0, 21).tolist()
                prior, prior_key = _seed_prior(
                    db, fixture, through="2026-11-20", cdf=old_cdf)
                weights = {str(key): float(value)
                           for key, value in STANDARD_WEIGHTS.items()}
                score_version = scoring_version(weights)
                legacy_key = f"validation:{score_version}:{VERSION}"
                prior_pooled_version = (
                    lead_calibration.pooled_calibration_version(prior))

                first_issued = "2026-12-10T18:00:00+00:00"
                _run_public_refresh(
                    db, fixture, mock.Mock(return_value=None),
                    issued=first_issued)
                snapshot0 = _snapshot(db, first_issued)
                self.assertIsNotNone(snapshot0)
                snapshot0_bytes = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (first_issued,)).fetchone()[0]
                row0 = _forecast_row(snapshot0)
                self.assertIsNotNone(row0)
                self.assertEqual(row0["calibrationVersion"],
                                 prior_pooled_version)

                before_serving = _serving_rows(db)
                before_prior_bytes = before_serving[prior_key]
                before_legacy_bytes = before_serving[legacy_key]
                before_diagnostics = _diagnostic_keys(db)

                second_issued = "2026-12-10T20:00:00+00:00"
                bad = self._conflicting_bad_payload(fixture, second_issued)
                bad_pooled_version = (
                    lead_calibration.pooled_calibration_version(bad))
                self.assertNotEqual(bad_pooled_version, prior_pooled_version)
                fit_mock = mock.Mock(return_value=bad)
                _run_public_refresh(
                    db, fixture, fit_mock, issued=second_issued)
                self.assertEqual(fit_mock.call_count, 1)

                snapshot0_after = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (first_issued,)).fetchone()[0]
                self.assertEqual(snapshot0_after, snapshot0_bytes)

                snapshot1 = _snapshot(db, second_issued)
                validation = snapshot1["validation"]
                self.assertEqual(validation["source"], "prior_eligible_seed")
                self.assertEqual(validation["through"], "2026-11-20")
                self.assertEqual(validation["countStats"], [])
                self.assertEqual(validation["boxScoreCountStats"], [])
                self.assertEqual(validation["_artifact"]["key"], prior_key)
                self.assertTrue(validation["refitPending"])
                self.assertIn("CALIBRATION_DISPOSITION_CONFLICT:",
                              validation["fitRejectedReason"])
                self.assertIs(snapshot1["calibrationFitAttempt"]["fitRejected"],
                              True)
                diagnostic_key = snapshot1["calibrationDiagnosticKey"]
                self.assertTrue(diagnostic_key.startswith(
                    "calibration_diagnostic:"))
                self.assertEqual(_diagnostic_keys(db),
                                 sorted(before_diagnostics + [diagnostic_key]))
                self.assertIsNone(replay_origin.parse_artifact_record(
                    diagnostic_key, db.execute(
                        "SELECT body FROM inputs WHERE name=?",
                        (diagnostic_key,)).fetchone()[0]))

                after_serving = _serving_rows(db)
                self.assertEqual(after_serving[prior_key], before_prior_bytes)
                self.assertEqual(after_serving[legacy_key],
                                 before_legacy_bytes)
                self.assertEqual(_calibration_artifact_keys(db), [prior_key])
                legacy_payload = unpack(after_serving[legacy_key])
                self.assertEqual(legacy_payload["source"],
                                 "prior_eligible_seed")
                self.assertEqual(legacy_payload["through"], "2026-11-20")
                self.assertNotIn(
                    "deliberately_different_rejected_fit",
                    json.dumps([unpack(body) for name, body in
                                after_serving.items()
                                if name.startswith(("artifact:", "validation:"))],
                               default=str))
                diagnostic_payload = unpack(db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (diagnostic_key,)).fetchone()[0])
                self.assertEqual(
                    diagnostic_payload["kind"],
                    "calibration_diagnostic_attempt")
                self.assertEqual(
                    diagnostic_payload["attempt"]["fitRejectedReason"],
                    validation["fitRejectedReason"])

                row1 = _forecast_row(snapshot1)
                self.assertIsNotNone(row1)
                self.assertEqual(row1["projectedFpts"], row0["projectedFpts"])
                self.assertEqual(row1["_draws"], row0["_draws"])
                self.assertEqual(row1["calibrationVersion"],
                                 prior_pooled_version)
                self.assertNotEqual(row1["calibrationVersion"],
                                    bad_pooled_version)
                self.assertEqual(row1["calibrationFallbackStatus"],
                                 row0["calibrationFallbackStatus"])
                self.assertEqual(row1["calibrationFallbackReason"],
                                 row0["calibrationFallbackReason"])
                # Rollback metadata still links the new forecast to the
                # previous immutable forecast/snapshot.
                self.assertEqual(row1["supersedesForecastId"],
                                 row0["forecastId"])
                self.assertIsNone(row1.get("prefinalForecastId"))

                # Scorecard source labels persisted from the snapshot use the
                # prior eligible calibration, never the rejected fit.
                scorecard.update_scorecard(
                    db, "L", roster="7",
                    now=replay_origin.parse_timestamp(second_issued))
                metadata_rows = [
                    json.loads(raw) for (raw,) in db.execute(
                        "SELECT calibration_metadata FROM scorecard_inputs "
                        "WHERE league='L' AND calibration_metadata IS NOT NULL")]
                versions = {row.get("calibrationVersion")
                            for row in metadata_rows}
                self.assertIn(prior_pooled_version, versions)
                self.assertNotIn(bad_pooled_version, versions)

                # Subsequent lookup and evidence/artifact selection keep using
                # the prior eligible configuration.
                looked_up = service.snapshot(
                    db, "L", "7", as_of=second_issued)
                self.assertEqual(looked_up["validation"]["_artifact"]["key"],
                                 prior_key)
                self.assertEqual(looked_up["validation"]["through"],
                                 "2026-11-20")
                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    second_issued, target_date="2026-12-11",
                    policy="refresh", scoring_weights=weights,
                    scoring_provenance="test_explicit",
                    model_version=VERSION,
                    scoring_version_value=score_version,
                    calibration_mode="artifact_then_uncalibrated",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False,
                    league="L", season="2026", roster="7")
                self.assertTrue(evidence["calibrationSelection"]["available"])
                self.assertEqual(evidence["calibrationSelection"]["key"],
                                 prior_key)
                self.assertEqual(evidence["calibration"]["source"],
                                 "prior_eligible_seed")

                # A later refresh that again fails to produce an eligible fit
                # adds only a separate diagnostic attempt.
                third_issued = "2026-12-10T20:05:00+00:00"
                _run_public_refresh(
                    db, fixture, mock.Mock(return_value=None),
                    issued=third_issued)
                snapshot2 = _snapshot(db, third_issued)
                self.assertEqual(
                    snapshot2["validation"]["_artifact"]["key"], prior_key)
                self.assertEqual(
                    _calibration_artifact_keys(db), [prior_key])
                self.assertEqual(len(_diagnostic_keys(db)),
                                 len(before_diagnostics) + 2)
            finally:
                db.close()

    def test_no_prior_artifact_retains_uncalibrated_fallback_with_reason(self):
        with TemporaryDirectory(prefix="d01b-no-prior-") as tmp:
            db = service.connect(Path(tmp) / "no-prior.db")
            try:
                fixture = build_refresh_fixture(db)
                issued = fixture["issued"]
                bad = self._conflicting_bad_payload(fixture, issued)
                fit_mock = mock.Mock(return_value=bad)
                run_refresh(db, fixture, fit_mock)
                self.assertEqual(fit_mock.call_count, 1)
                snapshot = _snapshot(db, issued)
                validation = snapshot["validation"]
                self.assertEqual(validation["source"], "uncalibrated_fallback")
                self.assertFalse(validation["calibrated"])
                self.assertTrue(validation["replayBaselineOnly"])
                self.assertEqual(validation["artifact"]["reason"],
                                 "NO_ELIGIBLE_CALIBRATION_ARTIFACT")
                self.assertIn("CALIBRATION_DISPOSITION_CONFLICT:",
                              validation["fitRejectedReason"])
                self.assertIs(
                    validation["deploymentValidation"]["deployable"], False)
                self.assertEqual(_calibration_artifact_keys(db), [])
                self.assertEqual(list(db.execute(
                    "SELECT name FROM inputs WHERE name LIKE 'validation:%'")),
                    [])
                diagnostics = _diagnostic_keys(db)
                self.assertEqual(len(diagnostics), 1)
                diagnostic_key = snapshot["calibrationDiagnosticKey"]
                self.assertEqual(diagnostic_key, diagnostics[0])
                payload = unpack(db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (diagnostic_key,)).fetchone()[0])
                self.assertFalse(
                    payload["attempt"]["deploymentValidation"]["deployable"])
                row = _forecast_row(snapshot)
                self.assertIsNotNone(row)
                self.assertEqual(row["forecastBasis"], "assumes_playing")
                self.assertEqual(row["calibrationFallbackStatus"],
                                 "pooled_baseline")
                # Subsequent lookup still returns the explicit fallback.
                looked_up = service.snapshot(db, "L", "7", as_of=issued)
                self.assertEqual(looked_up["validation"]["source"],
                                 "uncalibrated_fallback")
            finally:
                db.close()

    def test_stale_valid_artifact_replaced_only_by_eligible_success(self):
        with TemporaryDirectory(prefix="d01b-success-") as tmp:
            db = service.connect(Path(tmp) / "success.db")
            try:
                fixture = build_refresh_fixture(db)
                old_cdf = np.linspace(0.0, 1.0, 21).tolist()
                prior, prior_key = _seed_prior(
                    db, fixture, through="2026-11-20", cdf=old_cdf)
                weights = {str(key): float(value)
                           for key, value in STANDARD_WEIGHTS.items()}
                score_version = scoring_version(weights)
                legacy_key = f"validation:{score_version}:{VERSION}"
                prior_bytes = _serving_rows(db)[prior_key]

                # Control: stale prior retained when no deployable fit exists.
                with TemporaryDirectory(prefix="d01b-control-") as ctmp:
                    control_db = service.connect(Path(ctmp) / "control.db")
                    try:
                        cfixture = build_refresh_fixture(control_db)
                        _seed_prior(control_db, cfixture, through="2026-11-20",
                                    cdf=old_cdf)
                        run_refresh(control_db, cfixture,
                                    mock.Mock(return_value=None))
                        control_row = _forecast_row(_snapshot(
                            control_db, cfixture["issued"]))
                    finally:
                        control_db.close()

                good = _deployable(
                    "2026-12-01",
                    cdf=[0.0] * 5 + list(np.linspace(0.1, 0.9, 15)) + [1.0],
                    count_stats=["ast"], box_stats=["ast"],
                    issued=fixture["issued"], source="refresh_fit_at_origin")
                fit_mock = mock.Mock(return_value=good)
                run_refresh(db, fixture, fit_mock)
                self.assertEqual(fit_mock.call_count, 1)
                snapshot = _snapshot(db, fixture["issued"])
                validation = snapshot["validation"]
                self.assertEqual(validation["source"], "refresh_fit_at_origin")
                self.assertEqual(validation["through"], "2026-12-01")
                self.assertEqual(validation["countStats"], ["ast"])
                self.assertEqual(validation["boxScoreCountStats"], ["ast"])
                new_key = validation["_artifact"]["key"]
                self.assertNotEqual(new_key, prior_key)
                self.assertTrue(new_key.startswith("artifact:calibration:"))
                self.assertTrue(validation["_artifact"]["strictProspective"])
                self.assertEqual(validation["deploymentValidation"]["deployable"],
                                 True)
                self.assertNotIn("calibrationFitAttempt", snapshot)
                self.assertEqual(_diagnostic_keys(db), [])
                self.assertEqual(_calibration_artifact_keys(db),
                                 sorted([prior_key, new_key]))
                serving = _serving_rows(db)
                self.assertEqual(serving[prior_key], prior_bytes)
                new_legacy = unpack(serving[legacy_key])
                self.assertEqual(new_legacy["source"], "refresh_fit_at_origin")
                self.assertEqual(new_legacy["through"], "2026-12-01")
                self.assertEqual(new_legacy["countStats"], ["ast"])
                row = _forecast_row(snapshot)
                self.assertIsNotNone(row)
                self.assertNotEqual(row["projectedFpts"],
                                    control_row["projectedFpts"])
                # Subsequent lookup selects the new eligible artifact.
                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    fixture["issued"], target_date="2026-12-11",
                    policy="refresh", scoring_weights=weights,
                    scoring_provenance="test_explicit",
                    model_version=VERSION,
                    scoring_version_value=score_version,
                    calibration_mode="artifact_then_uncalibrated",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False,
                    league="L", season="2026", roster="7")
                self.assertTrue(evidence["calibrationSelection"]["available"])
                self.assertEqual(evidence["calibrationSelection"]["key"],
                                 new_key)
                # Re-running at the same origin consumes the fresh artifact
                # and does not fit again or rewrite the active pointers.
                fit_again = mock.Mock(side_effect=AssertionError("refit"))
                run_refresh(db, fixture, fit_again)
                self.assertFalse(fit_again.called)
                self.assertEqual(
                    [row[0] for row in db.execute(
                        "SELECT issued FROM snapshots ORDER BY issued")],
                    [fixture["issued"]])
                self.assertEqual(revision_store.publication_conflicts(db), [])
                snapshot2 = _snapshot(db, fixture["issued"])
                self.assertEqual(snapshot2["validation"]["_artifact"]["key"],
                                 new_key)
                self.assertEqual(unpack(_serving_rows(db)[legacy_key]),
                                 new_legacy)
            finally:
                db.close()

    def test_malformed_or_truthy_fit_never_installs_or_authorizes(self):
        cases = {
            "empty_list": [],
            "string": "truthy",
            "bare_authoritative_payload": {
                "through": "2026-12-01", "modelVersion": VERSION,
                "calibrated": True, "matchupEnabled": False,
                "historicalWeight": 0.0, "cdf": np.linspace(0, 1, 21).tolist(),
                "countStats": [], "boxScoreCountStats": [],
                "fitMetadata": {
                    "authoritativeFitEligible": True,
                    "diagnosticOnly": False,
                    "fitInformationCutoff": "2026-12-10T18:00:00+00:00",
                    "fitStatus": "fit_authoritative_labels",
                    "scoringVersion": scoring_version(STANDARD_WEIGHTS),
                    "modelVersion": VERSION,
                    "approximationLabels": [],
                },
                "strictProspective": True,
            },
        }
        for label, payload in cases.items():
            with self.subTest(case=label), TemporaryDirectory(
                    prefix="d01b-malformed-") as tmp:
                db = service.connect(Path(tmp) / f"{label}.db")
                try:
                    fixture = build_refresh_fixture(db)
                    run_refresh(db, fixture, mock.Mock(return_value=payload))
                    snapshot = _snapshot(db, fixture["issued"])
                    validation = snapshot["validation"]
                    self.assertEqual(validation["source"],
                                     "uncalibrated_fallback")
                    self.assertEqual(_calibration_artifact_keys(db), [])
                    self.assertEqual(list(db.execute(
                        "SELECT name FROM inputs WHERE name LIKE "
                        "'validation:%'")), [])
                    self.assertFalse(
                        validation["deploymentValidation"]["deployable"])
                    self.assertIn(
                        validation["fitRejectedReason"],
                        {"CALIBRATION_RESULT_MISSING_OR_MALFORMED",
                         "CALIBRATION_DISPOSITION_NOT_EXPLICITLY_DEPLOYABLE",
                         "CALIBRATION_GATE_MISSING",
                         "CALIBRATION_PROVENANCE_MISSING",
                         "CALIBRATION_SCOPE_MISSING"})
                    self.assertEqual(len(_diagnostic_keys(db)), 1)
                finally:
                    db.close()

    def test_legacy_diagnostic_cache_excluded_but_readable_for_reporting(self):
        with TemporaryDirectory(prefix="d01b-legacy-cache-") as tmp:
            db = service.connect(Path(tmp) / "legacy-cache.db")
            try:
                fixture = build_refresh_fixture(db)
                weights = {str(key): float(value)
                           for key, value in STANDARD_WEIGHTS.items()}
                score_version = scoring_version(weights)
                legacy_payload = {
                    "through": "2026-12-01", "modelVersion": VERSION,
                    "calibrated": True, "matchupEnabled": False,
                    "historicalWeight": 0.0, "cdf": None,
                    "countStats": ["ast"], "boxScoreCountStats": [],
                    "source": "legacy_diagnostic_cache",
                    "diagnosticOnly": True,
                    "releasedFallbackRetained": True,
                }
                legacy_key = f"validation:{score_version}:{VERSION}"
                db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                           (legacy_key, service.pack(legacy_payload)))
                db.commit()
                legacy_bytes = db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (legacy_key,)).fetchone()[0]

                records = replay_origin.list_artifact_records(db)
                calibration_records = [record for record in records
                                       if record["kind"] == "calibration"]
                self.assertEqual(len(calibration_records), 1)
                self.assertTrue(calibration_records[0]["legacy"])
                self.assertEqual(
                    calibration_records[0]["payload"]["source"],
                    "legacy_diagnostic_cache")
                disposition = replay_origin.calibration_result_disposition(
                    legacy_payload, model_version=VERSION,
                    scoring_version_value=score_version,
                    scope={"league": "L", "season": "2026", "roster": "7",
                           "scoring_weights_sha256":
                               replay_origin._scope_digest(weights)},
                    record=calibration_records[0],
                    context="reporting_probe")
                self.assertFalse(disposition["deployable"])

                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    fixture["issued"], target_date="2026-12-11",
                    policy="refresh", scoring_weights=weights,
                    scoring_provenance="test_explicit",
                    model_version=VERSION,
                    scoring_version_value=score_version,
                    calibration_mode="artifact_then_uncalibrated",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False,
                    league="L", season="2026", roster="7")
                selection = evidence["calibrationSelection"]
                self.assertFalse(selection["available"])
                self.assertEqual(selection["reason"], "NO_ELIGIBLE_ARTIFACT")
                candidate_reasons = [row["reason"]
                                     for row in selection["candidates"]]
                self.assertTrue(any(
                    reason in {
                        "CALIBRATION_DIAGNOSTIC_ONLY",
                        "CALIBRATION_DISPOSITION_NOT_EXPLICITLY_DEPLOYABLE",
                    } for reason in candidate_reasons), candidate_reasons)
                self.assertEqual(evidence["calibration"]["source"],
                                 "uncalibrated_fallback")

                # Refresh does not convert the unqualified legacy row into a
                # versioned serving artifact and leaves its bytes untouched.
                fit_mock = mock.Mock(return_value=None)
                run_refresh(db, fixture, fit_mock)
                self.assertTrue(fit_mock.called)
                self.assertEqual(_calibration_artifact_keys(db), [])
                self.assertEqual(
                    db.execute("SELECT body FROM inputs WHERE name=?",
                               (legacy_key,)).fetchone()[0],
                    legacy_bytes)
                self.assertEqual(
                    _snapshot(db, fixture["issued"])["validation"]["source"],
                    "uncalibrated_fallback")

                # Historical reporting still reads the legacy artifact as an
                # explicitly labelled reference.
                historical = replay_origin.select_historical_calibration_reference(
                    calibration_records,
                    origin="2026-12-11T12:00:00+00:00",
                    target_date="2026-12-11",
                    scoring_version_value=score_version,
                    model_version="other-current-model")
                self.assertTrue(historical["available"])
                self.assertTrue(historical["historicalReference"])
                self.assertEqual(historical["key"], legacy_key)
                self.assertFalse(historical["strictProspective"])
                self.assertIn("HISTORICAL_RELEASED_ARTIFACT_REFERENCE",
                              historical["approximationLabels"])
            finally:
                db.close()


class D01bDispositionContractTest(unittest.TestCase):
    def _scope_dict(self, **changes):
        scope = {"league": "L", "season": "2026", "roster": "7",
                 "scoring_weights_sha256": replay_origin._scope_digest(
                     {str(key): float(value)
                      for key, value in STANDARD_WEIGHTS.items()})}
        scope.update(changes)
        return scope

    def _payload(self, **overrides):
        weights = {str(key): float(value)
                   for key, value in STANDARD_WEIGHTS.items()}
        return _deployable(
            "2026-12-01", issued="2026-12-10T18:00:00+00:00",
            **overrides)

    def _assert_rejects(self, payload, expected_reason, *, model_version=VERSION,
                        scoring_version_value=None, scope=None):
        weights = {str(key): float(value)
                   for key, value in STANDARD_WEIGHTS.items()}
        scoring_value = (scoring_version_value
                         if scoring_version_value is not None
                         else scoring_version(weights))
        disposition = replay_origin.calibration_result_disposition(
            payload, model_version=model_version,
            scoring_version_value=scoring_value,
            scope=scope or self._scope_dict())
        self.assertFalse(disposition["deployable"], disposition)
        self.assertIn(expected_reason, disposition["reasons"], disposition)

    def test_deployable_fixture_requires_every_contract_dimension(self):
        payload = self._payload()
        # The synthetic fixture mirrors D01a's produced result shape: it has
        # no D01b-only wrapper disposition key, only the explicit C12
        # release-gate / fitMetadata / replayProvenance / fitIdentity fields.
        self.assertNotIn("deploymentDisposition", payload)
        disposition = replay_origin.calibration_result_disposition(
            payload, model_version=VERSION,
            scoring_version_value=scoring_version(STANDARD_WEIGHTS),
            scope=self._scope_dict())
        self.assertTrue(disposition["deployable"], disposition)
        self.assertEqual(disposition["reason"],
                         "DEPLOYABLE_RELEASE_GATE_PASSED")
        self.assertTrue(disposition["checks"]["d01aContractSatisfied"])
        self.assertTrue(disposition["checks"]["explicitDeployable"])

        # Truthy/authoritative/strict fields alone never authorize.
        authoritative_only = {
            "calibrated": True, "strictProspective": True,
            "fitMetadata": {
                "authoritativeFitEligible": True, "diagnosticOnly": False,
                "fitInformationCutoff": "2026-12-10T18:00:00+00:00",
                "fitStatus": "fit_authoritative_labels",
                "modelVersion": VERSION,
                "scoringVersion": scoring_version(STANDARD_WEIGHTS),
                "approximationLabels": [],
            },
        }
        self._assert_rejects(
            authoritative_only,
            "CALIBRATION_DISPOSITION_NOT_EXPLICITLY_DEPLOYABLE")
        self._assert_rejects(authoritative_only, "CALIBRATION_GATE_MISSING")
        self._assert_rejects(authoritative_only, "CALIBRATION_PROVENANCE_MISSING")

        # Explicit deployable false is rejected even with passing gate fields.
        explicit_false = copy.deepcopy(payload)
        explicit_false["deploymentDisposition"] = {
            "deployable": False, "deploymentEligible": False,
            "status": "diagnostic"}
        self._assert_rejects(explicit_false,
                             "CALIBRATION_DISPOSITION_NOT_DEPLOYABLE")
        # Explicit positive wrappers agree with (don't replace) D01a fields.
        explicit_true = copy.deepcopy(payload)
        explicit_true["deploymentDisposition"] = {
            "deployable": True, "status": "deployable"}
        truthy = replay_origin.calibration_result_disposition(
            explicit_true, model_version=VERSION,
            scoring_version_value=scoring_version(STANDARD_WEIGHTS),
            scope=self._scope_dict())
        self.assertTrue(truthy["deployable"], truthy)

        # A production origin fit carries the retrospective prefix-fit
        # approximation label on replayProvenance; it is provenance, not a
        # reason to reject a result that otherwise satisfies the D01a gate.
        production_label = copy.deepcopy(payload)
        production_label["replayProvenance"]["approximationLabels"] = [
            "RETROSPECTIVE_BLOCK_START_PREFIX_FIT"]
        labelled = replay_origin.calibration_result_disposition(
            production_label, model_version=VERSION,
            scoring_version_value=scoring_version(STANDARD_WEIGHTS),
            scope=self._scope_dict())
        self.assertTrue(labelled["deployable"], labelled)

    def test_gate_failure_conflicts_and_diagnostic_labels_fail_closed(self):
        payload = self._payload()
        gate_false = copy.deepcopy(payload)
        gate_false["releaseCheck"]["gatePassed"] = False
        gate_false["releaseCheck"]["gateStatus"] = (
            "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED")
        gate_false["releaseCheck"]["retainedDefault"] = True
        gate_false["releaseCheck"]["failedReasons"] = [
            "COMBINED_COUNT_ARM_WORSE"]
        self._assert_rejects(gate_false, "CALIBRATION_GATE_FAILED")

        wrong_gate_status = copy.deepcopy(payload)
        wrong_gate_status["releaseCheck"]["gateStatus"] = (
            "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED")
        wrong_gate_status["fitMetadata"]["gateStatus"] = (
            "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED")
        self._assert_rejects(wrong_gate_status, "CALIBRATION_GATE_FAILED")

        not_independent = copy.deepcopy(payload)
        not_independent["releaseCheck"]["independentPerformanceEstimate"] = False
        self._assert_rejects(not_independent,
                             "CALIBRATION_NOT_INDEPENDENT_ESTIMATE")

        wrong_claim = copy.deepcopy(payload)
        wrong_claim["releaseCheck"]["accuracyClaimStatus"] = (
            "predeclared_release_check_no_real_evidence_declaration")
        self._assert_rejects(wrong_claim,
                             "CALIBRATION_ACCURACY_CLAIM_NOT_DEPLOYABLE")
        self._assert_rejects(wrong_claim,
                             "CALIBRATION_DISPOSITION_CONFLICT:"
                             "accuracyClaimStatus")

        inconsistent_config = copy.deepcopy(payload)
        inconsistent_config["releaseCheck"]["releasedConfig"][
            "countStats"] = ["ast"]
        self._assert_rejects(inconsistent_config,
                             "CALIBRATION_RELEASED_CONFIG_INCONSISTENT")

        retained = copy.deepcopy(payload)
        retained["releaseCheck"]["retainedDefault"] = True
        self._assert_rejects(retained, "CALIBRATION_RETAINED_DEFAULT")

        synthetic = copy.deepcopy(payload)
        synthetic["releaseCheck"]["syntheticFixture"] = True
        synthetic["releaseCheck"]["evidenceClass"] = (
            "synthetic_fixture_contract_only")
        self._assert_rejects(synthetic,
                             "CALIBRATION_DISPOSITION_CONFLICT:evidenceClass")

        not_real = copy.deepcopy(payload)
        not_real["releaseCheck"]["realEvidence"] = False
        not_real["replayProvenance"]["realEvidence"] = False
        self._assert_rejects(not_real, "CALIBRATION_EVIDENCE_NOT_REAL")

        # Conflicting top-level and nested dispositions fail closed.
        conflict = copy.deepcopy(payload)
        conflict["diagnosticOnly"] = True
        conflict["fitMetadata"]["diagnosticOnly"] = False
        conflict["releasedFallbackRetained"] = True
        conflict["releaseCheck"]["gatePassed"] = True
        self._assert_rejects(
            conflict, "CALIBRATION_DISPOSITION_CONFLICT:diagnosticOnly")

        # Conflicting gate claims top-level vs nested.
        gate_conflict = copy.deepcopy(payload)
        gate_conflict["gatePassed"] = False
        gate_conflict["releaseCheck"]["gatePassed"] = True
        self._assert_rejects(gate_conflict,
                             "CALIBRATION_DISPOSITION_CONFLICT:gatePassed")

        # Missing/failed applicable rules and failed reasons.
        rules_fail = copy.deepcopy(payload)
        rules_fail["releaseCheck"]["rules"] = [
            {"rule": "matchedReleaseCheckSample", "applicable": True,
             "passed": False}]
        self._assert_rejects(rules_fail, "CALIBRATION_GATE_FAILED")

        no_applicable_rules = copy.deepcopy(payload)
        no_applicable_rules["releaseCheck"]["rules"] = [
            {"rule": "cdfCalibration", "applicable": False, "passed": True}]
        self._assert_rejects(no_applicable_rules, "CALIBRATION_GATE_MISSING")

        selection_leakage = copy.deepcopy(payload)
        selection_leakage["releaseCheck"][
            "releaseCheckOutcomesUsedInSelection"] = True
        self._assert_rejects(selection_leakage,
                             "CALIBRATION_SELECTION_LEAKAGE")

        # Provenance hashes and fit cutoff are required and consistent.
        missing_manifest = copy.deepcopy(payload)
        missing_manifest["releaseCheck"].pop("manifestSha256")
        missing_manifest["fitMetadata"].pop("fitManifestSha256")
        missing_manifest["replayProvenance"].pop("fitManifestSha256")
        missing_manifest["fitManifest"].pop("manifestSha256")
        missing_manifest["selectionGate"]["fitManifest"].pop("manifestSha256")
        self._assert_rejects(missing_manifest,
                             "CALIBRATION_PROVENANCE_MISSING")

        conflict_manifest = copy.deepcopy(payload)
        conflict_manifest["fitMetadata"]["fitManifestSha256"] = "c" * 64
        self._assert_rejects(
            conflict_manifest,
            "CALIBRATION_DISPOSITION_CONFLICT:manifestSha256")

        conflict_predecl = copy.deepcopy(payload)
        conflict_predecl["replayProvenance"]["predeclarationSha256"] = "d" * 64
        self._assert_rejects(
            conflict_predecl,
            "CALIBRATION_DISPOSITION_CONFLICT:predeclarationSha256")

        not_authoritative = copy.deepcopy(payload)
        not_authoritative["fitMetadata"]["authoritativeFitEligible"] = False
        not_authoritative["fitMetadata"]["fitStatus"] = (
            "diagnostic_date_only_cutoff")
        not_authoritative["replayProvenance"][
            "fitInformationCutoffAuthoritative"] = False
        self._assert_rejects(not_authoritative,
                             "CALIBRATION_CUTOFF_NOT_AUTHORITATIVE")

        conflict_gate_metadata = copy.deepcopy(payload)
        conflict_gate_metadata["fitMetadata"]["gatePassed"] = False
        self._assert_rejects(conflict_gate_metadata,
                             "CALIBRATION_DISPOSITION_CONFLICT:gatePassed")

        missing_fit_metadata = copy.deepcopy(payload)
        missing_fit_metadata.pop("fitMetadata")
        self._assert_rejects(missing_fit_metadata,
                             "CALIBRATION_PROVENANCE_MISSING")

    def test_model_scoring_and_scope_mismatches_reject(self):
        payload = self._payload()
        weights = {str(key): float(value)
                   for key, value in STANDARD_WEIGHTS.items()}
        self._assert_rejects(
            payload, "CALIBRATION_MODEL_VERSION_MISMATCH",
            model_version="other-model")
        self._assert_rejects(
            payload, "CALIBRATION_SCORING_VERSION_MISMATCH",
            scoring_version_value="other-score")
        for change in (
                {"league": "OTHER"}, {"season": "2027"}, {"roster": "99"},
                {"scoring_weights_sha256": "0" * 64}):
            self._assert_rejects(
                payload, "CALIBRATION_SCOPE_MISMATCH",
                scope=self._scope_dict(**change))

        missing_scope = copy.deepcopy(payload)
        for path in (missing_scope, missing_scope["fitMetadata"],
                     missing_scope["replayProvenance"]):
            path.pop("evidenceScope", None)
            path.pop("scope", None)
        for identity in (
                missing_scope["fitIdentity"],
                missing_scope["fitMetadata"]["fitIdentity"],
                missing_scope["replayProvenance"]["fitIdentity"]):
            identity["config"].pop("scope", None)
        self._assert_rejects(missing_scope, "CALIBRATION_SCOPE_MISSING")

        # Current fitIdentity model/scoring/scope/cutoff must match the
        # frozen result and current request.
        wrong_identity_model = copy.deepcopy(payload)
        wrong_identity_model["fitIdentity"]["config"]["modelVersion"] = (
            "other-model")
        self._assert_rejects(wrong_identity_model,
                             "CALIBRATION_MODEL_VERSION_MISMATCH")

        wrong_identity_scoring = copy.deepcopy(payload)
        wrong_identity_scoring["fitIdentity"]["config"][
            "scoringWeightsDigest"] = "0" * 64
        self._assert_rejects(wrong_identity_scoring,
                             "CALIBRATION_SCOPE_MISMATCH")

        wrong_identity_scope = copy.deepcopy(payload)
        wrong_identity_scope["fitIdentity"]["config"]["scope"]["roster"] = "99"
        self._assert_rejects(wrong_identity_scope,
                             "CALIBRATION_SCOPE_MISMATCH")

        wrong_identity_cutoff = copy.deepcopy(payload)
        wrong_identity_cutoff["fitIdentity"]["fitCutoff"] = (
            "2026-12-02T00:00:00+00:00")
        wrong_identity_cutoff["fitIdentity"]["config"]["fitCutoff"] = (
            "2026-12-02T00:00:00+00:00")
        self._assert_rejects(
            wrong_identity_cutoff,
            "CALIBRATION_DISPOSITION_CONFLICT:fitInformationCutoff")

        missing_identity = copy.deepcopy(payload)
        missing_identity.pop("fitIdentity")
        missing_identity["fitMetadata"].pop("fitIdentity")
        missing_identity["replayProvenance"].pop("fitIdentity")
        self._assert_rejects(missing_identity,
                             "CALIBRATION_PROVENANCE_MISSING")

    def test_stored_artifact_serving_selection_requires_current_scope(self):
        weights = {str(key): float(value)
                   for key, value in STANDARD_WEIGHTS.items()}
        score_version = scoring_version(weights)
        payload = self._payload()
        envelope = replay_origin.make_artifact(
            "calibration", payload, fit_cutoff="2026-12-01",
            available_at="2026-12-02T00:00:00+00:00",
            model_version=VERSION, scoring_version_value=score_version,
            version=VERSION, source="test", strict_prospective=True)
        record = replay_origin.parse_artifact_record(
            replay_origin.artifact_key(envelope),
            replay_origin.pack(envelope))
        base_scope = self._scope_dict()
        kwargs = dict(
            records=[record], kind="calibration",
            origin="2026-12-10T18:00:00+00:00", target_date="2026-12-11",
            model_version=VERSION, scoring_version_value=score_version,
            version=VERSION)
        selected = replay_origin.select_artifact_from_records(
            scope=base_scope, **kwargs)
        self.assertTrue(selected["available"], selected)
        self.assertTrue(selected["deployable"])
        self.assertEqual(selected["deploymentDisposition"]["reason"],
                         "DEPLOYABLE_RELEASE_GATE_PASSED")
        for change, expected in (
                ({"roster": "99"}, "CALIBRATION_SCOPE_MISMATCH"),
                ({"season": "2027"}, "CALIBRATION_SCOPE_MISMATCH"),
                ({"league": "OTHER"}, "CALIBRATION_SCOPE_MISMATCH"),
                ({"scoring_weights_sha256": "0" * 64},
                 "CALIBRATION_SCOPE_MISMATCH")):
            rejected = replay_origin.select_artifact_from_records(
                scope=self._scope_dict(**change), **kwargs)
            self.assertFalse(rejected["available"], change)
            self.assertIn(expected, [row["reason"]
                                     for row in rejected["candidates"]])
        mismatch = replay_origin.select_artifact_from_records(
            scope=base_scope, **{**kwargs,
                                 "scoring_version_value": "other-score"})
        self.assertFalse(mismatch["available"])
        # Reporting can still read the record for historical analysis.
        records = replay_origin.list_artifact_records  # API exists
        self.assertTrue(callable(records))
        historical = replay_origin.select_historical_calibration_reference(
            [record], origin="2026-12-10T18:00:00+00:00",
            target_date="2026-12-11", scoring_version_value=score_version,
            model_version="other-model")
        self.assertTrue(historical["available"])

    def test_weekly_config_uses_scoped_disposition_checked_selection(self):
        with TemporaryDirectory(prefix="d01b-weekly-") as tmp:
            db = service.connect(Path(tmp) / "weekly.db")
            try:
                fixture = build_refresh_fixture(db)
                weights = {str(key): float(value)
                           for key, value in STANDARD_WEIGHTS.items()}
                score_version = scoring_version(weights)
                # No snapshot exists, so weekly falls back to default weights;
                # seed a snapshot matching the fixture weights/scope.
                body = {
                    "schemaVersion": 1, "modelVersion": VERSION,
                    "scoringVersion": score_version,
                    "issuedAt": "2026-12-06T12:00:00+00:00",
                    "leagueId": "L", "rosterId": "7", "season": "2026",
                    "scoringWeights": weights, "forecasts": {},
                    "people": {}, "roster": [], "results": {}, "forms": {},
                }
                db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                           ("L", "7", "2026-12-06T12:00:00+00:00",
                            service.pack(body)))
                db.commit()
                good = _deployable(
                    "2026-12-05", scope=_scope(), cdf=None,
                    issued="2026-12-06T00:00:00+00:00", source="weekly_good")
                replay_origin.store_artifact(
                    db, "calibration", good, fit_cutoff="2026-12-05",
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version=VERSION,
                    scoring_version_value=score_version, version=VERSION,
                    source="test")
                # Diagnostic legacy cache that must never enter serving.
                db.execute(
                    "INSERT OR REPLACE INTO inputs VALUES (?,?)",
                    (f"validation:{score_version}:{VERSION}",
                     service.pack({"through": "2026-12-05",
                                   "modelVersion": VERSION,
                                   "diagnosticOnly": True,
                                   "releasedFallbackRetained": True,
                                   "source": "legacy_diagnostic"})))
                db.commit()
                _s, config, _key, meta = weekly_validation._load_config(
                    db, origin="2026-12-10T18:00:00+00:00",
                    target_date="2026-12-11", league="L", season="2026",
                    roster="7")
                self.assertTrue(meta["calibrationAvailable"])
                self.assertEqual(config["source"], "weekly_good")
                self.assertEqual(meta["calibrationSelection"]["key"],
                                 next(iter(name for name in
                                           _calibration_artifact_keys(db))))
                reasons = {row["key"]: row["reason"]
                           for row in meta["calibrationSelection"]["candidates"]}
                self.assertIn(f"validation:{score_version}:{VERSION}", reasons)
                self.assertNotEqual(
                    reasons[f"validation:{score_version}:{VERSION}"],
                    "ELIGIBLE")
                wrong_scope = weekly_validation._load_config(
                    db, origin="2026-12-10T18:00:00+00:00",
                    target_date="2026-12-11", league="L", season="2026",
                    roster="99")
                self.assertFalse(wrong_scope[3]["calibrationAvailable"])
            finally:
                db.close()

    def test_read_only_lookup_triggers_no_fitting_or_writes(self):
        with TemporaryDirectory(prefix="d01b-readonly-") as tmp:
            db = service.connect(Path(tmp) / "readonly.db")
            try:
                fixture = build_refresh_fixture(db)
                prior, prior_key = _seed_prior(
                    db, fixture, through=fixture["coverage"], cdf=None)
                # Fresh (not stale) prior artifact means refresh performs no fit.
                run_refresh(db, fixture,
                            mock.Mock(side_effect=AssertionError("fit")))
                issued = fixture["issued"]
                snapshot_before = _snapshot(db, issued)
                snapshot_bytes = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (issued,)).fetchone()[0]
                serving_before = _serving_rows(db)
                diagnostics_before = _diagnostic_keys(db)
                changes_before = db.total_changes
                weights = {str(key): float(value)
                           for key, value in STANDARD_WEIGHTS.items()}
                score_version = scoring_version(weights)
                with mock.patch.object(
                        calibration, "fit_release",
                        side_effect=AssertionError("lookup fitted")) as fit:
                    looked_up = service.snapshot(db, "L", "7", as_of=issued)
                    view = service.roster_view(looked_up, db=db)
                    self.assertIn("players", view)
                    index = replay_origin.EvidenceIndex(db)
                    evidence = index.evidence(
                        issued, target_date="2026-12-11", policy="refresh",
                        scoring_weights=weights,
                        scoring_provenance="test_explicit",
                        model_version=VERSION,
                        scoring_version_value=score_version,
                        calibration_mode="artifact_then_uncalibrated",
                        include_team=False, include_role_events=False,
                        include_injuries=False, include_schedule=False,
                        league="L", season="2026", roster="7")
                    self.assertTrue(
                        evidence["calibrationSelection"]["available"])
                    self.assertEqual(
                        evidence["calibrationSelection"]["key"], prior_key)
                    missing = index.evidence(
                        issued, target_date="2026-12-11", policy="refresh",
                        scoring_weights=weights,
                        scoring_provenance="test_explicit",
                        model_version=VERSION,
                        scoring_version_value=score_version,
                        calibration_mode="artifact_then_uncalibrated",
                        calibration_artifact={
                            "available": True, "kind": "calibration",
                            "key": "provided", "payload": {
                                "source": "unapproved"},
                        },
                        include_team=False, include_role_events=False,
                        include_injuries=False, include_schedule=False,
                        league="L", season="2026", roster="7")
                    self.assertEqual(missing["calibration"]["source"],
                                     "uncalibrated_fallback")
                    self.assertFalse(fit.called)
                self.assertEqual(db.total_changes, changes_before)
                self.assertEqual(
                    db.execute("SELECT body FROM snapshots WHERE league='L' "
                               "AND roster='7' AND issued=?",
                               (issued,)).fetchone()[0],
                    snapshot_bytes)
                self.assertEqual(_serving_rows(db), serving_before)
                self.assertEqual(_diagnostic_keys(db), diagnostics_before)
                self.assertEqual(_snapshot(db, issued), snapshot_before)
                self.assertEqual(prior["source"], "prior_eligible_seed")
            finally:
                db.close()


class D49RefreshRetryIdempotencyTest(unittest.TestCase):
    """D49: fresh deployable calibration refresh retries stay idempotent.

    D01b attaches ``deploymentValidation`` to a fresh fit snapshot while D12/
    A13a require an identical same-origin retry to keep one immutable snapshot
    and allocate no publication conflict.  These controls exercise the normal
    deployable path, a differing-payload same-timestamp conflict, and the
    fail-closed non-deployable fallback.
    """

    def _deployable_fit(self, fixture, *, cdf=None, count_stats=(),
                        box_stats=()):
        return _deployable(
            fixture["coverage"], cdf=cdf, count_stats=count_stats,
            box_stats=box_stats, issued=fixture["issued"],
            source="refresh_fit_at_origin")

    def test_fresh_deployable_fit_identical_retry_is_idempotent(self):
        with TemporaryDirectory(prefix="d49-retry-idempotent-") as tmp:
            db = service.connect(Path(tmp) / "retry-idempotent.db")
            try:
                fixture = build_refresh_fixture(db)
                fitted = self._deployable_fit(
                    fixture,
                    cdf=[0.0] * 5 + list(np.linspace(0.1, 0.9, 15)) + [1.0],
                    count_stats=["ast"], box_stats=["ast"])
                fit_mock = mock.Mock(return_value=fitted)
                first = _run_public_refresh(db, fixture, fit_mock)
                stamp = fixture["issued"]
                self.assertEqual(first["issuedAt"], stamp)
                self.assertEqual(fit_mock.call_count, 1)
                snapshot0 = _snapshot(db, stamp)
                validation0 = snapshot0["validation"]
                self.assertEqual(validation0["source"],
                                 "refresh_fit_at_origin")
                self.assertTrue(
                    validation0["deploymentValidation"]["deployable"])
                artifact_key = validation0["_artifact"]["key"]
                self.assertTrue(artifact_key.startswith(
                    "artifact:calibration:"))

                # D49: deploymentValidation is persisted with the serving
                # artifact and legacy pointer, not only on the fresh snapshot.
                stored_artifact = unpack(db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (artifact_key,)).fetchone()[0])
                self.assertEqual(
                    stored_artifact["payload"]["deploymentValidation"],
                    validation0["deploymentValidation"])
                scoring = {str(key): float(value)
                           for key, value in STANDARD_WEIGHTS.items()}
                legacy_key = f"validation:{scoring_version(scoring)}:{VERSION}"
                legacy_payload = unpack(db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (legacy_key,)).fetchone()[0])
                self.assertEqual(
                    legacy_payload["deploymentValidation"],
                    validation0["deploymentValidation"])

                row0 = _forecast_row(snapshot0)
                self.assertIsNotNone(row0)
                first_body = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (stamp,)).fetchone()[0]
                serving_before = _serving_rows(db)
                diagnostics_before = _diagnostic_keys(db)

                # Identical same-origin retry: no refit, one immutable snapshot
                # at the original stamp, zero publication conflicts, and no
                # rewritten serving/cache pointers.
                fit_again = mock.Mock(side_effect=AssertionError("refit"))
                retry = _run_public_refresh(db, fixture, fit_again)
                self.assertFalse(fit_again.called)
                self.assertEqual(retry["issuedAt"], stamp)
                self.assertEqual(
                    [row[0] for row in db.execute(
                        "SELECT issued FROM snapshots ORDER BY issued")],
                    [stamp])
                self.assertEqual(
                    db.execute(
                        "SELECT body FROM snapshots WHERE league='L' "
                        "AND roster='7' AND issued=?", (stamp,)).fetchone()[0],
                    first_body)
                self.assertEqual(revision_store.publication_conflicts(db), [])
                self.assertEqual(
                    [row["issued"] for row in
                     revision_store.publication_identity_rows(
                         db, league="L", roster="7")],
                    [stamp])
                self.assertEqual(_serving_rows(db), serving_before)
                self.assertEqual(_diagnostic_keys(db), diagnostics_before)
                row1 = _forecast_row(_snapshot(db, stamp))
                self.assertEqual(row1["forecastId"], row0["forecastId"])
                self.assertEqual(row1["_draws"], row0["_draws"])
                self.assertEqual(row1["projectedFpts"],
                                 row0["projectedFpts"])
            finally:
                db.close()

    def test_fresh_deployable_fit_differing_same_timestamp_payload_conflicts(self):
        with TemporaryDirectory(prefix="d49-retry-conflict-") as tmp:
            db = service.connect(Path(tmp) / "retry-conflict.db")
            try:
                fixture = build_refresh_fixture(db)
                fitted = self._deployable_fit(fixture)
                fit_mock = mock.Mock(return_value=fitted)
                _run_public_refresh(db, fixture, fit_mock)
                stamp = fixture["issued"]
                old_body = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (stamp,)).fetchone()[0]
                old_payload = unpack(old_body)
                old_forecast_id = _forecast_row(old_payload)["forecastId"]
                old_validation = old_payload["validation"]
                old_artifact_key = old_validation["_artifact"]["key"]
                old_artifact_body = db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (old_artifact_key,)).fetchone()[0]
                self.assertEqual(fit_mock.call_count, 1)

                # A differing payload at the same issue timestamp must still
                # allocate a new immutable identity, preserve the old snapshot
                # and artifact, and record the publication conflict.
                fixture["settings"]["name"] = "Changed League"
                second = _run_public_refresh(db, fixture, fit_mock)
                allocated = "2026-12-10T18:00:00.000001+00:00"
                self.assertEqual(second["issuedAt"], allocated)
                self.assertEqual(fit_mock.call_count, 1)
                rows = db.execute(
                    "SELECT issued,body FROM snapshots WHERE league='L' "
                    "AND roster='7' ORDER BY issued").fetchall()
                self.assertEqual([row[0] for row in rows],
                                 [stamp, allocated])
                self.assertEqual(rows[0][1], old_body)
                new_payload = unpack(rows[1][1])
                new_forecast = _forecast_row(new_payload)
                self.assertEqual(new_forecast["issuedAt"], allocated)
                self.assertNotEqual(new_forecast["forecastId"],
                                    old_forecast_id)
                self.assertEqual(new_forecast["supersedesForecastId"],
                                 old_forecast_id)
                self.assertEqual(new_payload["leagueName"], "Changed League")
                new_validation = new_payload["validation"]
                self.assertEqual(new_validation["source"],
                                 "refresh_fit_at_origin")
                # The new issue preserves the prior eligible artifact's
                # identity and availability; deploymentValidation is identical
                # across both revisions.
                self.assertEqual(new_validation["_artifact"]["key"],
                                 old_artifact_key)
                self.assertEqual(new_validation["_artifact"]["availableAt"],
                                 stamp)
                self.assertEqual(new_validation["deploymentValidation"],
                                 old_validation["deploymentValidation"])
                self.assertEqual(
                    db.execute("SELECT body FROM inputs WHERE name=?",
                               (old_artifact_key,)).fetchone()[0],
                    old_artifact_body)
                conflicts = revision_store.publication_conflicts(db)
                self.assertEqual(len(conflicts), 1)
                self.assertEqual(conflicts[0]["candidateIssued"], stamp)
                self.assertEqual(conflicts[0]["allocatedIssued"], allocated)
                self.assertEqual(conflicts[0]["resolution"],
                                 "allocated_new_issue_identity")
                self.assertEqual(
                    [row["issued"] for row in
                     revision_store.publication_identity_rows(
                         db, league="L", roster="7")],
                    [stamp, allocated])
            finally:
                db.close()

    def test_non_deployable_fit_stays_fail_closed_and_retries_idempotently(self):
        with TemporaryDirectory(prefix="d49-retry-fallback-") as tmp:
            db = service.connect(Path(tmp) / "retry-fallback.db")
            try:
                fixture = build_refresh_fixture(db)
                # Gate-failed D01a-shaped payload: structurally complete but
                # not deployable, so D01b must never install or serve it.
                bad = _deployable(
                    fixture["coverage"], issued=fixture["issued"],
                    gate_passed=False,
                    source="rejected_refresh_fit")
                fit_mock = mock.Mock(return_value=bad)
                first = _run_public_refresh(db, fixture, fit_mock)
                stamp = fixture["issued"]
                self.assertEqual(first["issuedAt"], stamp)
                self.assertEqual(fit_mock.call_count, 1)
                snapshot = _snapshot(db, stamp)
                validation = snapshot["validation"]
                self.assertEqual(validation["source"],
                                 "uncalibrated_fallback")
                self.assertFalse(validation["calibrated"])
                self.assertTrue(validation["replayBaselineOnly"])
                self.assertFalse(
                    validation["deploymentValidation"]["deployable"])
                self.assertNotIn("_artifact", validation)
                self.assertNotIn("cdf", validation)
                self.assertEqual(_calibration_artifact_keys(db), [])
                self.assertEqual(list(db.execute(
                    "SELECT name FROM inputs WHERE name LIKE 'validation:%'")),
                    [])
                diagnostics = _diagnostic_keys(db)
                self.assertEqual(len(diagnostics), 1)
                self.assertEqual(snapshot["calibrationDiagnosticKey"],
                                 diagnostics[0])
                row0 = _forecast_row(snapshot)
                self.assertEqual(row0["calibrationFallbackStatus"],
                                 "pooled_baseline")
                first_body = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (stamp,)).fetchone()[0]
                inputs_before = db.execute(
                    "SELECT name,body FROM inputs ORDER BY name").fetchall()

                # Identical same-origin retry: the fallback still fails closed
                # and remains a single idempotent publication.
                retry = _run_public_refresh(db, fixture, fit_mock)
                self.assertEqual(retry["issuedAt"], stamp)
                self.assertEqual(
                    [row[0] for row in db.execute(
                        "SELECT issued FROM snapshots ORDER BY issued")],
                    [stamp])
                self.assertEqual(
                    db.execute(
                        "SELECT body FROM snapshots WHERE league='L' "
                        "AND roster='7' AND issued=?", (stamp,)).fetchone()[0],
                    first_body)
                self.assertEqual(revision_store.publication_conflicts(db), [])
                self.assertEqual(_calibration_artifact_keys(db), [])
                self.assertEqual(_diagnostic_keys(db), diagnostics)
                self.assertEqual(
                    db.execute("SELECT name,body FROM inputs ORDER BY name"
                               ).fetchall(), inputs_before)
                row1 = _forecast_row(_snapshot(db, stamp))
                self.assertEqual(row1["forecastId"], row0["forecastId"])
                self.assertEqual(row1["_draws"], row0["_draws"])
            finally:
                db.close()

    def test_fresh_deployable_fit_with_approximation_labels_retries_idempotently(self):
        with TemporaryDirectory(prefix="d49-retry-approx-") as tmp:
            db = service.connect(Path(tmp) / "retry-approx.db")
            try:
                fixture = build_refresh_fixture(db)
                fitted = self._deployable_fit(fixture)
                fitted["fitMetadata"] = dict(fitted["fitMetadata"])
                fitted["fitMetadata"]["approximationLabels"] = [
                    "SOME_FIT_APPROXIMATION"]
                fitted["replayProvenance"] = dict(
                    fitted["replayProvenance"])
                fitted["replayProvenance"]["approximationLabels"] = [
                    "SOME_FIT_APPROXIMATION"]
                _run_public_refresh(db, fixture, mock.Mock(return_value=fitted))
                stamp = fixture["issued"]
                snapshot = _snapshot(db, stamp)
                validation = snapshot["validation"]
                self.assertEqual(validation["source"],
                                 "refresh_fit_at_origin")
                # The fresh snapshot's selection block matches what selection
                # reconstructs from the non-strict stored artifact.
                self.assertFalse(
                    validation["_artifact"]["strictProspective"])
                self.assertEqual(
                    validation["_artifact"]["approximationLabels"],
                    ["RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE"])
                self.assertEqual(
                    validation["fitMetadata"]["approximationLabels"],
                    ["SOME_FIT_APPROXIMATION"])
                first_body = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (stamp,)).fetchone()[0]

                fit_again = mock.Mock(side_effect=AssertionError("refit"))
                retry = _run_public_refresh(db, fixture, fit_again)
                self.assertFalse(fit_again.called)
                self.assertEqual(retry["issuedAt"], stamp)
                self.assertEqual(
                    [row[0] for row in db.execute(
                        "SELECT issued FROM snapshots ORDER BY issued")],
                    [stamp])
                self.assertEqual(
                    db.execute(
                        "SELECT body FROM snapshots WHERE league='L' "
                        "AND roster='7' AND issued=?", (stamp,)).fetchone()[0],
                    first_body)
                self.assertEqual(revision_store.publication_conflicts(db), [])
            finally:
                db.close()


class D50LegacyCacheConversionRetryTest(unittest.TestCase):
    """D50: legacy calibration-cache conversion keeps provenance explicit and
    identical same-origin retries idempotent.

    A legacy unversioned ``validation:<scoring>:<version>`` row is converted to
    a versioned non-strict artifact on refresh.  The conversion snapshot and
    evidence selection of the stored converted artifact must reconstruct the
    same explicit legacy provenance labels so an identical retry keeps one
    immutable snapshot and allocates no publication conflict.
    """

    LEGACY_LABELS = [
        "ARTIFACT_AVAILABILITY_UNKNOWN",
        "LEGACY_UNVERSIONED_ARTIFACT",
        "RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE",
    ]

    def _seed_legacy_cache(self, db, fixture, *, source="legacy_calibration",
                           extra=None):
        payload = _deployable(
            fixture["coverage"], issued=fixture["issued"], source=source)
        if extra:
            payload.update(extra)
        scoring = {str(key): float(value)
                   for key, value in STANDARD_WEIGHTS.items()}
        score_version = scoring_version(scoring)
        legacy_key = f"validation:{score_version}:{VERSION}"
        db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                   (legacy_key, service.pack(payload)))
        db.commit()
        return payload, legacy_key, score_version

    def test_legacy_cache_conversion_first_refresh_and_identical_retry(self):
        with TemporaryDirectory(prefix="d50-legacy-idempotent-") as tmp:
            db = service.connect(Path(tmp) / "legacy-idempotent.db")
            try:
                fixture = build_refresh_fixture(db)
                legacy_payload, legacy_key, score_version = (
                    self._seed_legacy_cache(db, fixture))
                no_fit = mock.Mock(
                    side_effect=AssertionError(
                        "legacy conversion must not refit"))
                first = _run_public_refresh(db, fixture, no_fit)
                stamp = fixture["issued"]
                self.assertEqual(first["issuedAt"], stamp)
                self.assertFalse(no_fit.called)
                snapshot0 = _snapshot(db, stamp)
                validation0 = snapshot0["validation"]
                self.assertEqual(validation0["source"],
                                 "legacy_calibration")
                artifact0 = validation0["_artifact"]
                artifact_key = artifact0["key"]
                self.assertTrue(artifact_key.startswith(
                    "artifact:calibration:"))
                self.assertFalse(artifact0["legacy"])
                self.assertFalse(artifact0["strictProspective"])
                self.assertEqual(artifact0["fitCutoff"],
                                 fixture["coverage"])
                self.assertEqual(artifact0["availableAt"], stamp)
                self.assertEqual(artifact0["approximationLabels"],
                                 self.LEGACY_LABELS)
                # Conversion provenance is explicit on the stored artifact and
                # the legacy selection labels are persisted with it.
                stored_artifact = unpack(db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (artifact_key,)).fetchone()[0])
                self.assertEqual(stored_artifact["source"],
                                 "refresh_cached_legacy")
                self.assertFalse(stored_artifact["strictProspective"])
                self.assertEqual(stored_artifact["approximationLabels"],
                                 self.LEGACY_LABELS)
                self.assertEqual(stored_artifact["payload"]["source"],
                                 "legacy_calibration")
                record = replay_origin.parse_artifact_record(
                    artifact_key, service.pack(stored_artifact))
                self.assertEqual(record["approximationLabels"],
                                 self.LEGACY_LABELS)
                eligible, reason, labels = (
                    replay_origin.evaluate_artifact_eligibility(
                        record, origin=stamp, model_version=VERSION,
                        scoring_version_value=score_version, version=VERSION,
                        require_deployable_calibration=True, scope=_scope()))
                self.assertTrue(eligible, reason)
                self.assertEqual(labels, self.LEGACY_LABELS)
                # The original legacy cache row content is preserved.
                self.assertEqual(
                    unpack(db.execute(
                        "SELECT body FROM inputs WHERE name=?",
                        (legacy_key,)).fetchone()[0]), legacy_payload)

                first_body = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (stamp,)).fetchone()[0]
                serving_before = _serving_rows(db)
                inputs_before = db.execute(
                    "SELECT name,body FROM inputs ORDER BY name").fetchall()

                # Identical same-origin retry: selection reconstructs the same
                # labels, so the rebuild body matches and stays one snapshot.
                retry = _run_public_refresh(db, fixture, no_fit)
                self.assertFalse(no_fit.called)
                self.assertEqual(retry["issuedAt"], stamp)
                self.assertEqual(
                    [row[0] for row in db.execute(
                        "SELECT issued FROM snapshots ORDER BY issued")],
                    [stamp])
                self.assertEqual(
                    db.execute(
                        "SELECT body FROM snapshots WHERE league='L' "
                        "AND roster='7' AND issued=?", (stamp,)).fetchone()[0],
                    first_body)
                self.assertEqual(revision_store.publication_conflicts(db), [])
                self.assertEqual(
                    [row["issued"] for row in
                     revision_store.publication_identity_rows(
                         db, league="L", roster="7")],
                    [stamp])
                self.assertEqual(_serving_rows(db), serving_before)
                self.assertEqual(
                    db.execute("SELECT name,body FROM inputs ORDER BY name"
                               ).fetchall(), inputs_before)
            finally:
                db.close()

    def test_legacy_cache_conversion_differing_same_timestamp_payload_conflicts(self):
        with TemporaryDirectory(prefix="d50-legacy-conflict-") as tmp:
            db = service.connect(Path(tmp) / "legacy-conflict.db")
            try:
                fixture = build_refresh_fixture(db)
                self._seed_legacy_cache(db, fixture)
                no_fit = mock.Mock(
                    side_effect=AssertionError(
                        "legacy conversion must not refit"))
                _run_public_refresh(db, fixture, no_fit)
                stamp = fixture["issued"]
                old_body = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (stamp,)).fetchone()[0]
                old_payload = unpack(old_body)
                old_forecast_id = _forecast_row(old_payload)["forecastId"]
                old_validation = old_payload["validation"]
                old_artifact_key = old_validation["_artifact"]["key"]
                old_artifact_body = db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (old_artifact_key,)).fetchone()[0]
                self.assertFalse(no_fit.called)

                # Genuinely differing payload at the same issue timestamp must
                # still allocate a new identity and preserve the old revision.
                fixture["settings"]["name"] = "Changed League"
                second = _run_public_refresh(db, fixture, no_fit)
                allocated = "2026-12-10T18:00:00.000001+00:00"
                self.assertEqual(second["issuedAt"], allocated)
                self.assertFalse(no_fit.called)
                rows = db.execute(
                    "SELECT issued,body FROM snapshots WHERE league='L' "
                    "AND roster='7' ORDER BY issued").fetchall()
                self.assertEqual([row[0] for row in rows],
                                 [stamp, allocated])
                self.assertEqual(rows[0][1], old_body)
                new_payload = unpack(rows[1][1])
                new_forecast = _forecast_row(new_payload)
                self.assertEqual(new_forecast["issuedAt"], allocated)
                self.assertNotEqual(new_forecast["forecastId"],
                                    old_forecast_id)
                self.assertEqual(new_forecast["supersedesForecastId"],
                                 old_forecast_id)
                self.assertEqual(new_payload["leagueName"], "Changed League")
                new_validation = new_payload["validation"]
                self.assertEqual(new_validation["source"],
                                 "legacy_calibration")
                self.assertEqual(
                    new_validation["_artifact"]["key"], old_artifact_key)
                self.assertEqual(
                    new_validation["_artifact"]["availableAt"], stamp)
                self.assertEqual(
                    new_validation["_artifact"]["approximationLabels"],
                    self.LEGACY_LABELS)
                self.assertEqual(
                    db.execute("SELECT body FROM inputs WHERE name=?",
                               (old_artifact_key,)).fetchone()[0],
                    old_artifact_body)
                conflicts = revision_store.publication_conflicts(db)
                self.assertEqual(len(conflicts), 1)
                self.assertEqual(conflicts[0]["candidateIssued"], stamp)
                self.assertEqual(conflicts[0]["allocatedIssued"], allocated)
                self.assertEqual(conflicts[0]["resolution"],
                                 "allocated_new_issue_identity")
                self.assertEqual(
                    [row["issued"] for row in
                     revision_store.publication_identity_rows(
                         db, league="L", roster="7")],
                    [stamp, allocated])
            finally:
                db.close()

    def test_legacy_cache_conversion_keeps_explicit_availability_and_retrospective_label(self):
        with TemporaryDirectory(prefix="d50-legacy-strict-") as tmp:
            db = service.connect(Path(tmp) / "legacy-strict.db")
            try:
                fixture = build_refresh_fixture(db)
                legacy_available = "2026-12-10T17:00:00+00:00"
                self._seed_legacy_cache(
                    db, fixture,
                    extra={
                        "availableAt": legacy_available,
                        "strictProspective": True,
                    })
                no_fit = mock.Mock(
                    side_effect=AssertionError(
                        "legacy conversion must not refit"))
                _run_public_refresh(db, fixture, no_fit)
                stamp = fixture["issued"]
                snapshot = _snapshot(db, stamp)
                artifact = snapshot["validation"]["_artifact"]
                # Conversion keeps the legacy cache availability and appends
                # retrospective strictness because it stores a non-strict
                # versioned artifact.  Selection reconstructs the same labels.
                self.assertEqual(artifact["availableAt"], legacy_available)
                expected = [
                    "LEGACY_UNVERSIONED_ARTIFACT",
                    "RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE",
                ]
                self.assertEqual(artifact["approximationLabels"], expected)
                first_body = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (stamp,)).fetchone()[0]

                retry = _run_public_refresh(db, fixture, no_fit)
                self.assertFalse(no_fit.called)
                self.assertEqual(retry["issuedAt"], stamp)
                self.assertEqual(
                    [row[0] for row in db.execute(
                        "SELECT issued FROM snapshots ORDER BY issued")],
                    [stamp])
                self.assertEqual(
                    db.execute(
                        "SELECT body FROM snapshots WHERE league='L' "
                        "AND roster='7' AND issued=?", (stamp,)).fetchone()[0],
                    first_body)
                self.assertEqual(revision_store.publication_conflicts(db), [])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
