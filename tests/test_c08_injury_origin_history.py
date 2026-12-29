"""C08 durable origin-known injury edition history regression tests.

Covers failed live persistence separation, strict publication+observation
origin boundaries, retries/backfill, derived clears surviving legacy updates,
same-publication conflict/ambiguity, missing submissions, legacy-only rows,
future reports, absent durable history, ML input provenance and deterministic
content/cache identity.  Synthetic fixture data is contract-only, not real
evidence; no inventory/model candidate is activated.
"""
from __future__ import annotations

import hashlib
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import injury_report_history as history
from . import ml_features as mf
from . import model
from . import test_injury_report_history as injury_tests
from . import replay_origin
from . import service
from .test_injury_report_history import make_edition

GAME_ID = "0022600902"
PLAYER_ID = "12345"
TARGET_DATE = "2026-12-11"
GAME = {
    "id": GAME_ID, "gameId": GAME_ID, "week": 8, "date": TARGET_DATE,
    "home": "DEN", "away": "LAL", "tipoff": "2026-12-11T00:30:00+00:00",
    "weekAssignmentSource": "test", "weekAssignmentVerified": False,
}
TARGET = {"player": PLAYER_ID, "game": GAME_ID, "date": TARGET_DATE}


class C08InjuryOriginTest(unittest.TestCase):
    # Reuse the B08 refresh fixture wiring without re-inheriting its tests.
    _make_row = staticmethod(injury_tests.RefreshEntrypointTest._make_row)
    _seed_refresh_fixture = injury_tests.RefreshEntrypointTest._seed_refresh_fixture
    _layout = injury_tests.RefreshEntrypointTest._layout
    _layout_variant = injury_tests.RefreshEntrypointTest._layout_variant
    _refresh = injury_tests.RefreshEntrypointTest._refresh
    _forecast_for = injury_tests.RefreshEntrypointTest._forecast_for

    def _weights(self, fixture):
        return {key: float(value)
                for key, value in fixture["settings"]["scoring_settings"].items()}

    def _evidence(self, db, fixture, origin, *, target_date=TARGET_DATE):
        index = replay_origin.EvidenceIndex(db)
        evidence = index.evidence(
            origin, target_date=target_date, policy="strict",
            include_team=True, include_role_events=True, include_injuries=True,
            scoring_weights=self._weights(fixture),
            scoring_provenance="sleeper_league_inputs_at_refresh",
            model_version=service.VERSION, calibration_mode="none",
            include_schedule=True, league="L", season="2026")
        return index, evidence

    def _forecast(self, evidence, n=16):
        return replay_origin.production_forecast(
            evidence, player_id=PLAYER_ID, game=GAME, team="DEN",
            opponent="LAL", target_date=TARGET_DATE, n=n, seed=1,
            include_calibration=False)

    def _case(self, evidence):
        return mf.build_pregame_case(
            evidence, TARGET, league="L", season="2026", hmm_params=None,
            hmm_fit={"mode": "direct_test"}, revision_aware=True,
            include_optional=False)

    def _edition(self, db, published, status, *, observed=None,
                 title_time="01:00 PM"):
        edition = make_edition(
            published, observed=observed or published,
            game_id=GAME_ID, date=TARGET_DATE, home="DEN", away="LAL",
            matchup="LAL@DEN", home_name="Denver Nuggets",
            away_name="Los Angeles Lakers",
            tipoff="2026-12-11T00:30:00Z",
            statuses=([(GAME_ID, PLAYER_ID, status, "DEN")]
                      if status is not None else []),
            slots={"DEN": "submitted", "LAL": "submitted"},
            source="NBA_INJURY_REPORT")
        return history.ingest_edition(
            db, edition, source="NBA_INJURY_REPORT",
            observed_at=observed or published,
            recorded_at=observed or published)

    def _injury_inputs(self, case):
        return [entry for entry in case["inputProvenance"]["inputs"]
                if entry.get("source") == "injuries"]

    @staticmethod
    def _file_sha256(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def test_failed_persistence_live_only_never_strict_evidence_or_authoritative_ml(self):
        with TemporaryDirectory(prefix="c08-fail-") as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp_path / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                with mock.patch.object(
                        history, "ingest_edition",
                        side_effect=RuntimeError("persistence failed")):
                    response = self._refresh(
                        db, fixture, "2026-12-10T18:30:00+00:00",
                        layout=self._layout(), pdf_path=pdf_path)
                source = response["sources"]["injuries"]
                self.assertEqual(source["historyDisposition"],
                                 "transient_failure")
                self.assertFalse(source["historicalEvidenceVerified"])
                self.assertTrue(source["history"]["liveOnly"])
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(latest[(GAME_ID, PLAYER_ID)]["status"], "Out")
                # Live refresh snapshot keeps B08 live Out/Doubtful zero.
                forecast, _ = self._forecast_for(
                    db, "2026-12-10T18:30:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                # Strict origin evidence at 18:15 does not use the live-only
                # raw future_injuries input and is explicitly unknown.
                _, evidence = self._evidence(
                    db, fixture, "2026-12-10T18:15:00+00:00")
                self.assertNotIn((GAME_ID, PLAYER_ID), evidence["injuries"])
                prov = evidence["injuryProvenance"]
                self.assertEqual(prov["mode"], "durable_strict")
                self.assertEqual(prov["status"], "unavailable_no_report_editions")
                self.assertFalse(prov["strictPointInTime"])
                self.assertFalse(prov["authoritative"])
                self.assertTrue(prov["legacyInputsIgnored"])
                self.assertFalse(prov["latestOnlyInputsUsed"])
                self.assertFalse(prov["liveStatusUsed"])
                self.assertEqual(prov["rowsKnown"], 0)
                self.assertFalse(
                    evidence["sources"]["injuries"]["strictPointInTime"])
                # Durable adapter agrees.
                durable, durable_prov = history.replay_injuries_at(
                    db, "2026-12-10T18:15:00+00:00")
                self.assertEqual(durable, {})
                self.assertEqual(durable_prov["status"],
                                 "unavailable_no_report_editions")
                self.assertFalse(durable_prov["strictPointInTime"])
                snapshot = history.status_as_of(
                    db, "2026-12-10T18:15:00+00:00")
                self.assertEqual(snapshot["statuses"], [])
                self.assertFalse(snapshot["provenance"]["strictPointInTime"])
                # Full origin-builder forecast assumes play (no zero).
                result = self._forecast(evidence)
                self.assertEqual(result["forecastBasis"], "assumes_playing")
                self.assertEqual(result["availability"]["status"], "unknown")
                self.assertNotEqual(result["forecastBasis"],
                                    "official_status_zero")
                # ML provenance has no authoritative injury input and no
                # status override.
                case = self._case(evidence)
                self.assertFalse(case["knownStatus"]["reported"])
                self.assertFalse(case["knownStatus"]["override"])
                self.assertFalse(case["coverage"]["statusOverride"])
                self.assertEqual(
                    case["features"][mf.FEATURE_INDEX["status_override"]], 0.0)
                self.assertEqual(
                    case["features"][mf.FEATURE_INDEX["status_reported"]], 0.0)
                injury_source = case["inputProvenance"]["sources"]["injuries"]
                self.assertFalse(injury_source["strictPointInTime"])
                self.assertFalse(injury_source["authoritative"])
                self.assertEqual(injury_source["mode"], "durable_strict")
                self.assertEqual(self._injury_inputs(case), [])
                # Even at the refresh origin the raw live-only input is not
                # strict/authoritative evidence.
                _, live_origin_evidence = self._evidence(
                    db, fixture, "2026-12-10T18:30:00+00:00")
                self.assertNotIn(
                    (GAME_ID, PLAYER_ID), live_origin_evidence["injuries"])
                self.assertFalse(
                    live_origin_evidence["injuryProvenance"][
                        "strictPointInTime"])
            finally:
                db.close()

    def test_accepted_edition_observation_boundary_no_backfill_and_ml_provenance(self):
        with TemporaryDirectory(prefix="c08-accepted-") as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp_path / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                response = self._refresh(
                    db, fixture, "2026-12-10T18:30:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                self.assertEqual(
                    response["sources"]["injuries"]["historyDisposition"],
                    "accepted")
                edition = history._rows(
                    db, "SELECT * FROM injury_report_editions")[0]
                self.assertEqual(edition["published_at"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(edition["observed_at"],
                                 "2026-12-10T18:30:00+00:00")
                edition_id = edition["edition_id"]
                content_sha = history._rows(
                    db, "SELECT content_sha256 FROM injury_report_editions")[0][
                        "content_sha256"]
                # Before observation/publication boundary: no strict evidence.
                for origin in ("2026-12-10T17:59:59+00:00",
                               "2026-12-10T18:15:00+00:00",
                               "2026-12-10T18:29:59+00:00"):
                    _, evidence = self._evidence(db, fixture, origin)
                    self.assertNotIn((GAME_ID, PLAYER_ID),
                                     evidence["injuries"], origin)
                    self.assertFalse(
                        evidence["injuryProvenance"]["strictPointInTime"],
                        origin)
                    self.assertEqual(
                        self._forecast(evidence)["forecastBasis"],
                        "assumes_playing", origin)
                # Equality boundary: published and observed <= origin allowed.
                _, observed_evidence = self._evidence(
                    db, fixture, "2026-12-10T18:30:00+00:00")
                injury = observed_evidence["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(injury["status"], "out")
                self.assertEqual(injury["rawStatus"], "Out")
                self.assertEqual(injury["editionId"], edition_id)
                self.assertEqual(injury["publishedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(injury["observedAt"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(injury["selectedAvailability"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(injury["contentSha256"], content_sha)
                self.assertEqual(injury["source"], "NBA_INJURY_REPORT")
                self.assertEqual(injury["observationCount"], 1)
                self.assertFalse(injury["ambiguous"])
                self.assertFalse(injury["cleared"])
                self.assertFalse(injury["legacy"])
                self.assertEqual(injury["provenance"],
                                 "report_edition_listing")
                prov = observed_evidence["injuryProvenance"]
                self.assertTrue(prov["strictPointInTime"])
                self.assertTrue(prov["authoritative"])
                self.assertEqual(prov["selectedAvailability"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(prov["usableStatusRows"], 1)
                result = self._forecast(observed_evidence)
                self.assertEqual(result["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(result["availability"]["status"], "out")
                case = self._case(observed_evidence)
                self.assertTrue(case["knownStatus"]["reported"])
                self.assertEqual(case["knownStatus"]["category"], "out")
                self.assertTrue(case["coverage"]["statusOverride"])
                self.assertTrue(case["knownStatus"]["strictPointInTime"])
                self.assertEqual(case["knownStatus"]["editionId"], edition_id)
                self.assertEqual(case["knownStatus"]["observedAt"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(case["knownStatus"]["selectedAvailability"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(case["knownStatus"]["contentSha256"],
                                 content_sha)
                entries = self._injury_inputs(case)
                self.assertEqual(len(entries), 1)
                entry = entries[0]
                self.assertTrue(entry["authoritative"])
                self.assertFalse(entry["diagnosticOnly"])
                self.assertTrue(entry["strictPointInTime"])
                self.assertEqual(entry["evidenceQuality"],
                                 "recorded_observation")
                self.assertEqual(entry["availableAt"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(entry["injuryEditionId"], edition_id)
                self.assertEqual(entry["injuryPublishedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(entry["injuryObservedAt"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(entry["injurySelectedAvailability"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(entry["injuryContentSha256"], content_sha)
                self.assertFalse(entry["injuryAmbiguous"])
                self.assertFalse(entry["injuryLegacy"])
                evidence_detail = entry["injuryEvidence"]
                self.assertEqual(evidence_detail["mode"], "durable_strict")
                self.assertEqual(evidence_detail["editionId"], edition_id)
                self.assertEqual(evidence_detail["source"],
                                 "NBA_INJURY_REPORT")
                self.assertEqual(
                    evidence_detail["contentSha256"], content_sha)
                source = case["inputProvenance"]["sources"]["injuries"]
                self.assertTrue(source["strictPointInTime"])
                self.assertTrue(source["authoritative"])
                self.assertEqual(source["editionId"], edition_id)
                self.assertEqual(source["observedAt"],
                                 "2026-12-10T18:30:00+00:00")
                self.assertEqual(source["selectedAvailability"],
                                 "2026-12-10T18:30:00+00:00")
                # ML provenance validates canonically at a later origin
                # (existing ML strict cutoff requires availability strictly
                # before origin; EvidenceIndex permits origin equality).
                _, later_evidence = self._evidence(
                    db, fixture, "2026-12-10T18:45:00+00:00")
                later_case = self._case(later_evidence)
                validation = mf.validate_case_input_provenance(
                    later_case["inputProvenance"], origin=later_case["origin"],
                    require_authoritative=False, allow_diagnostic=True,
                    expected_identity={"playerId": PLAYER_ID,
                                       "gameId": GAME_ID,
                                       "targetDate": TARGET_DATE})
                self.assertFalse(validation["issues"], validation["issues"])
                self.assertEqual(validation["status"],
                                 "diagnostic_non_authoritative")
            finally:
                db.close()

    def test_retry_restores_strict_evidence_without_backfilling_failed_origin(self):
        with TemporaryDirectory(prefix="c08-retry-") as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp_path / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                with mock.patch.object(
                        history, "ingest_edition",
                        side_effect=RuntimeError("persistence failed")):
                    self._refresh(
                        db, fixture, "2026-12-10T18:30:00+00:00",
                        layout=self._layout(), pdf_path=pdf_path)
                retry = "2026-12-10T18:35:00+00:00"
                response = self._refresh(
                    db, fixture, retry, layout=self._layout(),
                    pdf_path=pdf_path)
                self.assertEqual(
                    response["sources"]["injuries"]["historyDisposition"],
                    "accepted")
                # Earlier failed/refresh origins never see the retry edition.
                for origin in ("2026-12-10T18:15:00+00:00",
                               "2026-12-10T18:30:00+00:00",
                               "2026-12-10T18:34:59+00:00"):
                    _, evidence = self._evidence(db, fixture, origin)
                    self.assertNotIn((GAME_ID, PLAYER_ID),
                                     evidence["injuries"], origin)
                    self.assertEqual(
                        self._forecast(evidence)["forecastBasis"],
                        "assumes_playing", origin)
                _, at_retry = self._evidence(db, fixture, retry)
                injury = at_retry["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(injury["status"], "out")
                self.assertEqual(injury["publishedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(injury["observedAt"], retry)
                self.assertEqual(injury["selectedAvailability"], retry)
                self.assertEqual(
                    self._forecast(at_retry)["forecastBasis"],
                    "official_status_zero")
            finally:
                db.close()

    def test_duplicate_observation_preserves_content_identity_and_availability(self):
        with TemporaryDirectory(prefix="c08-duplicate-") as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp_path / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                _, before = self._evidence(
                    db, fixture, "2026-12-10T18:30:00+00:00")
                case_before = self._case(before)
                entry_before = self._injury_inputs(case_before)[0]
                digest_before = before["injuryProvenance"]["revisionDigest"]
                injury_before = before["injuries"][(GAME_ID, PLAYER_ID)]
                edition_id = injury_before["editionId"]
                content_sha = injury_before["contentSha256"]
                # Identical semantic edition observed again at a later time
                # appends an observation only.
                second = self._refresh(
                    db, fixture, "2026-12-10T18:20:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                self.assertEqual(
                    second["sources"]["injuries"]["historyDisposition"],
                    "duplicate")
                self.assertEqual(history._count(
                    db, "injury_report_editions"), 1)
                self.assertEqual(history._count(
                    db, "injury_report_edition_observations"), 2)
                _, after = self._evidence(
                    db, fixture, "2026-12-10T18:30:00+00:00")
                injury_after = after["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(injury_after["editionId"], edition_id)
                self.assertEqual(injury_after["contentSha256"], content_sha)
                self.assertEqual(injury_after["observedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(injury_after["selectedAvailability"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(injury_after["observationCount"], 2)
                self.assertEqual(after["injuryProvenance"]["revisionDigest"],
                                 digest_before)
                entry_after = self._injury_inputs(self._case(after))[0]
                self.assertEqual(entry_after["revisionId"],
                                 entry_before["revisionId"])
                self.assertEqual(entry_after["availableAt"],
                                 "2026-12-10T18:00:00+00:00")
            finally:
                db.close()

    def test_newer_clear_preserves_historic_out_and_survives_legacy_live_update(self):
        with TemporaryDirectory(prefix="c08-clear-") as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp_path / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                first = self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                out_id = (first["sources"]["injuries"]["history"]
                          ["canonicalEditionId"])
                clear = self._refresh(
                    db, fixture, "2026-12-10T22:00:00+00:00",
                    layout=self._layout_variant(
                        title="12/10/26 04:00 PM", denver="no_injuries"),
                    pdf_path=pdf_path)
                clear_id = (clear["sources"]["injuries"]["history"]
                            ["canonicalEditionId"])
                self.assertNotEqual(clear_id, out_id)
                self.assertEqual(history._count(db, "injury_report_clears"), 1)
                # Historic origin still resolves the old Out edition.
                _, historic = self._evidence(
                    db, fixture, "2026-12-10T19:00:00+00:00")
                old = historic["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(old["status"], "out")
                self.assertEqual(old["editionId"], out_id)
                self.assertFalse(old["cleared"])
                self.assertEqual(
                    self._forecast(historic)["forecastBasis"],
                    "official_status_zero")
                # Current origin resolves the derived clear with full proof.
                _, current = self._evidence(
                    db, fixture, "2026-12-10T22:00:00+00:00")
                clear_entry = current["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(clear_entry["status"], "not_listed")
                self.assertEqual(clear_entry["rawStatus"], "not_listed")
                self.assertTrue(clear_entry["cleared"])
                self.assertTrue(clear_entry["derived"])
                self.assertEqual(clear_entry["derivedFrom"],
                                 history.CLEAR_BASIS)
                self.assertEqual(clear_entry["clearingEditionId"], clear_id)
                self.assertEqual(clear_entry["editionId"], clear_id)
                self.assertEqual(clear_entry["priorEditionId"], out_id)
                self.assertEqual(clear_entry["priorStatus"], "Out")
                self.assertEqual(clear_entry["priorPublishedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(clear_entry["submissionStatus"], "submitted")
                self.assertTrue(clear_entry["clearingEligibleSubmission"])
                self.assertEqual(clear_entry["publishedAt"],
                                 "2026-12-10T21:00:00+00:00")
                self.assertEqual(clear_entry["observedAt"],
                                 "2026-12-10T22:00:00+00:00")
                self.assertEqual(clear_entry["selectedAvailability"],
                                 "2026-12-10T22:00:00+00:00")
                self.assertTrue(clear_entry["contentSha256"])
                self.assertFalse(clear_entry["legacy"])
                result = self._forecast(current)
                self.assertEqual(result["forecastBasis"], "assumes_playing")
                case = self._case(current)
                self.assertFalse(case["coverage"]["statusOverride"])
                self.assertEqual(
                    case["features"][mf.FEATURE_INDEX["status_override"]], 0.0)
                self.assertTrue(case["knownStatus"]["cleared"])
                self.assertEqual(case["knownStatus"]["clearingEditionId"],
                                 clear_id)
                self.assertEqual(case["knownStatus"]["priorEditionId"],
                                 out_id)
                entry = self._injury_inputs(case)[0]
                self.assertTrue(entry["authoritative"])
                self.assertTrue(entry["injuryCleared"])
                self.assertEqual(entry["injuryClearingEditionId"], clear_id)
                self.assertEqual(entry["injuryPriorEditionId"], out_id)
                self.assertEqual(entry["injuryEvidence"]["derivedFrom"],
                                 history.CLEAR_BASIS)
                self.assertEqual(entry["injuryEvidence"]["submissionStatus"],
                                 "submitted")
                # Failed live persistence with a new latest-only Out report
                # cannot overwrite the durable clear in strict history; the
                # live refresh snapshot may still apply its live-only zero.
                with mock.patch.object(
                        history, "ingest_edition",
                        side_effect=RuntimeError("persistence failed")):
                    live = self._refresh(
                        db, fixture, "2026-12-10T23:00:00+00:00",
                        layout=self._layout_variant(
                            title="12/10/26 06:00 PM", status="Out"),
                        pdf_path=pdf_path)
                self.assertEqual(
                    live["sources"]["injuries"]["historyDisposition"],
                    "transient_failure")
                self.assertTrue(live["sources"]["injuries"]["history"]["liveOnly"])
                forecast, _ = self._forecast_for(
                    db, "2026-12-10T23:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                _, after_legacy = self._evidence(
                    db, fixture, "2026-12-10T23:00:00+00:00")
                preserved = after_legacy["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(preserved["status"], "not_listed")
                self.assertTrue(preserved["cleared"])
                self.assertEqual(preserved["clearingEditionId"], clear_id)
                self.assertEqual(
                    self._forecast(after_legacy)["forecastBasis"],
                    "assumes_playing")
                # Direct legacy input mutation also leaves historic and current
                # durable status intact.
                service._put(db, "future_injuries", [[
                    GAME_ID, PLAYER_ID, {
                        "status": "Out", "team": "DEN",
                        "statusSource": "NBA_INJURY_REPORT",
                        "statusPublishedAt": "2026-12-10T23:30:00+00:00"}]])
                _, after_direct = self._evidence(
                    db, fixture, "2026-12-10T23:45:00+00:00")
                self.assertEqual(
                    after_direct["injuries"][(GAME_ID, PLAYER_ID)]["status"],
                    "not_listed")
                _, before_clear = self._evidence(
                    db, fixture, "2026-12-10T19:00:00+00:00")
                self.assertEqual(
                    before_clear["injuries"][(GAME_ID, PLAYER_ID)]["status"],
                    "out")
            finally:
                db.close()

    def test_missing_team_submission_never_clears_previous_out(self):
        with TemporaryDirectory(prefix="c08-missing-slot-") as tmp:
            tmp_path = Path(tmp)
            db = service.connect(tmp_path / "slots.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                out = self._edition(db, "2026-12-10T18:00:00+00:00", "Out")
                out_id = out["canonicalEditionId"]
                for slot_status in ("not_yet_submitted", "missing",
                                    "conflict", "unknown"):
                    with self.subTest(slot_status=slot_status):
                        edition = make_edition(
                            "2026-12-10T20:00:00+00:00",
                            observed="2026-12-10T20:00:00+00:00",
                            game_id=GAME_ID, date=TARGET_DATE, home="DEN",
                            away="LAL", matchup="LAL@DEN",
                            statuses=[],
                            slots={"DEN": slot_status, "LAL": "submitted"},
                            source="NBA_INJURY_REPORT")
                        history.ingest_edition(
                            db, edition, source="NBA_INJURY_REPORT",
                            observed_at="2026-12-10T20:00:00+00:00",
                            recorded_at="2026-12-10T20:00:00+00:00",
                            on_conflict="record_and_keep")
                        _, evidence = self._evidence(
                            db, fixture, "2026-12-10T20:30:00+00:00")
                        injury = evidence["injuries"][(GAME_ID, PLAYER_ID)]
                        self.assertEqual(injury["status"], "out",
                                         slot_status)
                        self.assertEqual(injury["editionId"], out_id,
                                         slot_status)
                        self.assertFalse(injury["cleared"], slot_status)
                        self.assertEqual(
                            self._forecast(evidence)["forecastBasis"],
                            "official_status_zero", slot_status)
                self.assertEqual(history._count(db, "injury_report_clears"), 0)
            finally:
                db.close()

    def test_same_publication_conflict_keeps_accepted_and_ambiguity_is_unknown(self):
        with TemporaryDirectory(prefix="c08-conflict-") as tmp:
            tmp_path = Path(tmp)
            db = service.connect(tmp_path / "conflict.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                first = self._edition(
                    db, "2026-12-10T18:00:00+00:00", "Out", observed="2026-12-10T18:00:00+00:00")
                out_id = first["canonicalEditionId"]
                conflict = make_edition(
                    "2026-12-10T18:00:00+00:00",
                    observed="2026-12-10T18:05:00+00:00",
                    game_id=GAME_ID, date=TARGET_DATE, home="DEN",
                    away="LAL", matchup="LAL@DEN",
                    statuses=[(GAME_ID, PLAYER_ID, "Questionable", "DEN")],
                    source="NBA_INJURY_REPORT")
                result = history.ingest_edition(
                    db, conflict, source="NBA_INJURY_REPORT",
                    observed_at="2026-12-10T18:05:00+00:00",
                    recorded_at="2026-12-10T18:05:00+00:00",
                    on_conflict="record_and_keep")
                self.assertEqual(result["disposition"], "conflict")
                self.assertTrue(result["conflict"])
                self.assertEqual(history._count(
                    db, "injury_report_edition_conflicts"), 1)
                # Before the incoming conflict observation the accepted
                # edition is the only strict origin-known status.
                _, before = self._evidence(
                    db, fixture, "2026-12-10T18:04:00+00:00")
                injury = before["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(injury["status"], "out")
                self.assertEqual(injury["editionId"], out_id)
                self.assertFalse(injury["ambiguous"])
                self.assertTrue(before["injuryProvenance"]
                                ["strictPointInTime"])
                self.assertEqual(
                    self._forecast(before)["forecastBasis"],
                    "official_status_zero")
                # At/after the conflict observation the durable adapter
                # reports explicit same-publication ambiguity (unknown, no
                # Out zero solely on ambiguity) rather than an unverified Out.
                _, after = self._evidence(
                    db, fixture, "2026-12-10T18:10:00+00:00")
                ambiguous_entry = after["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertIsNone(ambiguous_entry["status"])
                self.assertTrue(ambiguous_entry["ambiguous"])
                self.assertTrue(ambiguous_entry["sameTimeConflict"])
                self.assertEqual(
                    {candidate["status"]
                     for candidate in ambiguous_entry["ambiguousStatuses"]},
                    {"out", "questionable"})
                self.assertEqual(
                    self._forecast(after)["forecastBasis"],
                    "assumes_playing")
                self.assertEqual(after["injuryProvenance"]
                                 ["ambiguousRows"], 1)
            finally:
                db.close()
        with TemporaryDirectory(prefix="c08-ambiguous-") as tmp:
            tmp_path = Path(tmp)
            db = service.connect(tmp_path / "ambiguous.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                a = make_edition(
                    "2026-12-10T18:00:00+00:00",
                    observed="2026-12-10T18:00:10+00:00",
                    game_id=GAME_ID, date=TARGET_DATE, home="DEN",
                    away="LAL", matchup="LAL@DEN",
                    statuses=[(GAME_ID, PLAYER_ID, "Out", "DEN")],
                    source="A")
                b = make_edition(
                    "2026-12-10T18:00:00+00:00",
                    observed="2026-12-10T18:00:20+00:00",
                    game_id=GAME_ID, date=TARGET_DATE, home="DEN",
                    away="LAL", matchup="LAL@DEN",
                    statuses=[(GAME_ID, PLAYER_ID, "Questionable", "DEN")],
                    source="B")
                history.ingest_edition(
                    db, a, source="A",
                    observed_at="2026-12-10T18:00:10+00:00",
                    recorded_at="2026-12-10T18:00:10+00:00")
                history.ingest_edition(
                    db, b, source="B",
                    observed_at="2026-12-10T18:00:20+00:00",
                    recorded_at="2026-12-10T18:00:20+00:00",
                    on_conflict="record_and_append")
                # Before observations only one/no edition is eligible.
                _, before = self._evidence(
                    db, fixture, "2026-12-10T18:00:05+00:00")
                self.assertNotIn((GAME_ID, PLAYER_ID), before["injuries"])
                _, one = self._evidence(
                    db, fixture, "2026-12-10T18:00:15+00:00")
                self.assertEqual(
                    one["injuries"][(GAME_ID, PLAYER_ID)]["status"], "out")
                self.assertEqual(
                    self._forecast(one)["forecastBasis"],
                    "official_status_zero")
                # After both observations the same-publication conflict is
                # explicit ambiguity: unknown status, no zero, no crash.
                _, ambiguous = self._evidence(
                    db, fixture, "2026-12-10T18:00:25+00:00")
                entry = ambiguous["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertIsNone(entry["status"])
                self.assertTrue(entry["ambiguous"])
                self.assertTrue(entry["sameTimeConflict"])
                self.assertEqual(len(entry["editionIds"]), 2)
                self.assertEqual(len(entry["ambiguousStatuses"]), 2)
                self.assertEqual(entry["selectedAvailability"],
                                 "2026-12-10T18:00:20+00:00")
                self.assertEqual(entry["observedAt"],
                                 "2026-12-10T18:00:10+00:00")
                self.assertEqual(ambiguous["injuryProvenance"]
                                 ["ambiguousRows"], 1)
                self.assertEqual(ambiguous["injuryProvenance"]
                                 ["usableStatusRows"], 0)
                result = self._forecast(ambiguous)
                self.assertEqual(result["forecastBasis"], "assumes_playing")
                self.assertEqual(result["availability"]["status"], "unknown")
                self.assertTrue(result["availability"]["ambiguous"])
                # Direct model.forecast also normalizes status=None safely.
                direct = model.forecast(
                    {"id": PLAYER_ID, "team": "DEN", "nbaTeamId": "DEN"},
                    {"id": GAME_ID, "week": 8, "date": TARGET_DATE,
                     "home": "DEN", "away": "LAL"},
                    ambiguous["histories"].get(PLAYER_ID, []),
                    self._weights(fixture), entry, n=8, seed=1)
                self.assertEqual(direct["forecastBasis"], "assumes_playing")
                self.assertEqual(direct["availability"]["status"], "unknown")
                case = self._case(ambiguous)
                self.assertFalse(case["knownStatus"]["reported"])
                self.assertFalse(case["coverage"]["statusOverride"])
                self.assertEqual(
                    case["features"][mf.FEATURE_INDEX["status_override"]], 0.0)
                self.assertTrue(case["knownStatus"]["ambiguous"])
                self.assertEqual(len(case["knownStatus"]["ambiguousStatuses"]), 2)
                entry_ml = self._injury_inputs(case)[0]
                self.assertEqual(entry_ml["reportedStatus"], None)
                self.assertTrue(entry_ml["injuryAmbiguous"])
                self.assertTrue(entry_ml["injuryEvidence"]["ambiguous"])
                self.assertEqual(
                    len(entry_ml["injuryEvidence"]["ambiguousStatuses"]), 2)
                self.assertEqual(entry_ml["evidenceQuality"],
                                 "recorded_observation")
            finally:
                db.close()

    def test_legacy_only_future_absent_and_from_data_diagnostic_provenance(self):
        with TemporaryDirectory(prefix="c08-legacy-") as tmp:
            tmp_path = Path(tmp)
            db = service.connect(tmp_path / "legacy.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                # Absent durable history with no legacy rows.
                _, empty = self._evidence(
                    db, fixture, "2026-12-10T18:15:00+00:00")
                self.assertEqual(empty["injuries"], {})
                self.assertEqual(empty["injuryProvenance"]["status"],
                                 "unavailable_no_report_editions")
                self.assertFalse(
                    empty["injuryProvenance"]["strictPointInTime"])
                empty_forecast = self._forecast(empty)
                self.assertEqual(empty_forecast["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(empty_forecast["availability"]["status"],
                                 "unknown")
                empty_case = self._case(empty)
                self.assertFalse(empty_case["knownStatus"]["reported"])
                self.assertEqual(self._injury_inputs(empty_case), [])
                # Legacy-only DB input is ignored by strict origin builder.
                service._put(db, "future_injuries", [[
                    GAME_ID, PLAYER_ID, {
                        "status": "Out", "team": "DEN",
                        "statusSource": "NBA_INJURY_REPORT",
                        "statusPublishedAt": "2026-12-10T18:00:00+00:00"}]])
                _, legacy = self._evidence(
                    db, fixture, "2026-12-10T18:15:00+00:00")
                self.assertNotIn((GAME_ID, PLAYER_ID), legacy["injuries"])
                self.assertTrue(legacy["injuryProvenance"]
                                ["legacyInputsIgnored"])
                self.assertFalse(legacy["injuryProvenance"]
                                 ["strictPointInTime"])
                self.assertEqual(
                    self._forecast(legacy)["forecastBasis"],
                    "assumes_playing")
                legacy_case = self._case(legacy)
                self.assertFalse(legacy_case["knownStatus"]["reported"])
                # Explicit diagnostic mode labels legacy rows and limitations.
                diagnostic = replay_origin.EvidenceIndex(db).evidence(
                    "2026-12-10T18:15:00+00:00",
                    target_date=TARGET_DATE, policy="strict",
                    include_team=True, include_role_events=True,
                    include_injuries=True,
                    scoring_weights=self._weights(fixture),
                    scoring_provenance="sleeper_league_inputs_at_refresh",
                    model_version=service.VERSION, calibration_mode="none",
                    include_schedule=True, league="L", season="2026",
                    injury_mode="legacy_retrospective_diagnostic")
                diag_entry = diagnostic["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertTrue(diag_entry["legacy"])
                self.assertTrue(diag_entry["diagnosticOnly"])
                self.assertIsNone(diag_entry["editionId"])
                diag_prov = diagnostic["injuryProvenance"]
                self.assertEqual(diag_prov["policy"],
                                 "legacy_retrospective_diagnostic")
                self.assertFalse(diag_prov["strictPointInTime"])
                self.assertFalse(diag_prov["authoritative"])
                self.assertTrue(diag_prov["diagnosticOnly"])
                diag_case = self._case(diagnostic)
                diag_entry_ml = self._injury_inputs(diag_case)[0]
                self.assertFalse(diag_entry_ml["authoritative"])
                self.assertTrue(diag_entry_ml["diagnosticOnly"])
                self.assertEqual(diag_entry_ml["evidenceQuality"], "unknown")
                self.assertFalse(
                    diag_case["inputProvenance"]["sources"]["injuries"]
                    ["authoritative"])
                self.assertFalse(
                    diag_case["knownStatus"]["strictPointInTime"])
            finally:
                db.close()
        # Pure from_data fixture legacy arrays are explicit diagnostic mode.
        index = replay_origin.EvidenceIndex.from_data(
            {}, [], injuries=[[GAME_ID, PLAYER_ID, {
                "status": "Out", "statusPublishedAt":
                "2026-12-10T18:00:00+00:00"}]])
        evidence = index.evidence(
            "2026-12-10T18:15:00+00:00", target_date=TARGET_DATE,
            policy="strict", scoring_weights={"pts": 1.0},
            scoring_provenance="fixture_explicit", calibration_mode="none",
            include_team=False, include_role_events=False,
            include_injuries=True, include_schedule=False)
        self.assertEqual(evidence["injuryProvenance"]["policy"],
                         "legacy_retrospective_diagnostic")
        self.assertFalse(evidence["injuryProvenance"]["strictPointInTime"])
        self.assertTrue(evidence["injuryProvenance"]["diagnosticOnly"])

    def test_future_and_later_observed_reports_are_excluded_at_historic_origins(self):
        with TemporaryDirectory(prefix="c08-future-") as tmp:
            tmp_path = Path(tmp)
            db = service.connect(tmp_path / "future.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                observed = self._edition(
                    db, "2026-12-10T18:00:00+00:00", "Out",
                    observed="2026-12-10T18:30:00+00:00")
                observed_id = observed["canonicalEditionId"]
                # Published at 18:00 but observed at 18:30: excluded earlier.
                _, early = self._evidence(
                    db, fixture, "2026-12-10T18:15:00+00:00")
                self.assertNotIn((GAME_ID, PLAYER_ID), early["injuries"])
                self.assertFalse(
                    early["injuryProvenance"]["strictPointInTime"])
                self.assertEqual(
                    early["injuryProvenance"]["excludedObservedAfterOrigin"], 1)
                # Future publication is excluded from a 18:30 origin.
                future = self._edition(
                    db, "2026-12-10T20:00:00+00:00", "Questionable",
                    observed="2026-12-10T20:00:00+00:00")
                _, at_1830 = self._evidence(
                    db, fixture, "2026-12-10T18:30:00+00:00")
                injury = at_1830["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(injury["status"], "out")
                self.assertEqual(injury["editionId"], observed_id)
                self.assertEqual(
                    at_1830["injuryProvenance"]["excludedFuturePublished"], 1)
                _, late = self._evidence(
                    db, fixture, "2026-12-10T20:00:00+00:00")
                self.assertEqual(
                    late["injuries"][(GAME_ID, PLAYER_ID)]["status"],
                    "questionable")
                self.assertEqual(
                    late["injuries"][(GAME_ID, PLAYER_ID)]["editionId"],
                    future["canonicalEditionId"])
            finally:
                db.close()

    def test_content_identity_and_cache_identity_change_with_edition_vintage(self):
        with TemporaryDirectory(prefix="c08-identity-") as tmp:
            tmp_path = Path(tmp)
            db = service.connect(tmp_path / "identity.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                first = self._edition(
                    db, "2026-12-10T18:00:00+00:00", "Out",
                    observed="2026-12-10T18:00:00+00:00")
                _, base = self._evidence(
                    db, fixture, "2026-12-10T18:30:00+00:00")
                _, base_again = self._evidence(
                    db, fixture, "2026-12-10T18:30:00+00:00")
                pid = base["injuryProvenance"]["revisionDigest"]
                self.assertEqual(
                    pid, base_again["injuryProvenance"]["revisionDigest"])
                cache_id = replay_origin.injury_cache_identity(base)
                self.assertEqual(cache_id["revisionDigest"], pid)
                self.assertTrue(cache_id["strictPointInTime"])
                case_base = self._case(base)
                entry_base = self._injury_inputs(case_base)[0]
                # Ingesting a newer publication changes status, digest and ML
                # revision identity.
                newer = self._edition(
                    db, "2026-12-10T19:00:00+00:00", "Questionable",
                    observed="2026-12-10T19:00:00+00:00")
                _, old_origin = self._evidence(
                    db, fixture, "2026-12-10T18:30:00+00:00")
                self.assertEqual(old_origin["injuryProvenance"]
                                 ["revisionDigest"], pid)
                self.assertEqual(
                    self._injury_inputs(self._case(old_origin))[0]
                    ["revisionId"], entry_base["revisionId"])
                _, newer_origin = self._evidence(
                    db, fixture, "2026-12-10T19:30:00+00:00")
                self.assertNotEqual(
                    newer_origin["injuryProvenance"]["revisionDigest"], pid)
                self.assertEqual(
                    newer_origin["injuries"][(GAME_ID, PLAYER_ID)]["status"],
                    "questionable")
                self.assertEqual(
                    newer_origin["injuries"][(GAME_ID, PLAYER_ID)]
                    ["editionId"], newer["canonicalEditionId"])
                case_newer = self._case(newer_origin)
                self.assertNotEqual(
                    self._injury_inputs(case_newer)[0]["revisionId"],
                    entry_base["revisionId"])
                self.assertEqual(
                    self._forecast(newer_origin)["forecastBasis"],
                    "assumes_playing")
                # Same selected vintage at a later origin with no change keeps
                # the same content digest (no origin in content identity).
                _, later_same = self._evidence(
                    db, fixture, "2026-12-10T19:45:00+00:00")
                self.assertEqual(
                    later_same["injuryProvenance"]["revisionDigest"],
                    newer_origin["injuryProvenance"]["revisionDigest"])
            finally:
                db.close()

    def test_read_only_main_database_probe_is_non_mutating(self):
        main_db = (Path(__file__).resolve().parent.parent / "data"
                   / "player-projections.sqlite3")
        if not main_db.is_file():
            self.skipTest("main database unavailable")
        before = self._file_sha256(main_db)
        uri = f"file:{main_db}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            # Probe real saved database read-only: strict replay must never
            # treat legacy future_injuries/input arrays as durable evidence.
            index = replay_origin.EvidenceIndex(connection)
            evidence = index.evidence(
                "2026-12-10T18:00:00+00:00", target_date="2026-12-11",
                policy="strict", scoring_weights={"pts": 1.0},
                scoring_provenance="read_only_probe", calibration_mode="none",
                include_team=False, include_role_events=False,
                include_injuries=True, include_schedule=False)
            self.assertEqual(evidence["injuryProvenance"]["mode"],
                             "durable_strict")
            self.assertTrue(evidence["injuryProvenance"]
                            ["legacyInputsIgnored"])
            self.assertFalse(evidence["injuryProvenance"]
                             ["latestOnlyInputsUsed"])
            # Old schema absence of durable rows is explicit unavailable.
            self.assertIn(evidence["injuryProvenance"]["status"],
                          ("available", "unavailable_no_report_editions",
                           "unavailable_replay_error"))
        finally:
            connection.close()
        self.assertEqual(before, self._file_sha256(main_db))


if __name__ == "__main__":
    unittest.main()
