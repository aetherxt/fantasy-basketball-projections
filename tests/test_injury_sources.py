"""Regression tests for injury sources."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import datetime as dt
import datetime as dt_mod
import hashlib
import sqlite3
import types
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from . import calibration
from . import injury_report_history as history
from . import model
from . import replay_origin
from . import service
from . import sources
from . import test_injury_report_history as _injury_history_tests


# Durable injury selection

GAME_ID = "0022600902"
PLAYER_ID = "12345"
TARGET_DATE = "2026-12-11"
GAME = {
    "id": GAME_ID, "gameId": GAME_ID, "week": 8, "date": TARGET_DATE,
    "home": "DEN", "away": "LAL", "tipoff": "2026-12-11T00:30:00+00:00",
    "weekAssignmentSource": "test", "weekAssignmentVerified": False,
}
DEN_TEAM_ID = "1610612743"
LAL_TEAM_ID = "1610612747"


def _archive_states():
    return [{
        "status": "ok", "season": "2027",
        "injuryHistory": {
            "status": "ok", "editions": 0, "ingested": 0,
            "duplicates": 0, "conflicts": 0,
            "dispositions": {}, "editionIds": [],
        },
    }]


class D15DurableInjurySelectionTest(unittest.TestCase):
    _make_row = staticmethod(
        _injury_history_tests.RefreshEntrypointTest._make_row)
    _seed_refresh_fixture = (
        _injury_history_tests.RefreshEntrypointTest._seed_refresh_fixture)
    _layout = _injury_history_tests.RefreshEntrypointTest._layout
    _layout_variant = (
        _injury_history_tests.RefreshEntrypointTest._layout_variant)

    # -- fixture helpers ---------------------------------------------------

    def _refresh_custom(self, db, fixture, now_text, *, offline=True,
                        layout=None, pdf_path=None, archive=None,
                        ingest_side_effect=None, latest_error=None,
                        latest_result=None):
        fitted = {
            "through": fixture["coverage"], "modelVersion": service.VERSION,
            "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
            "countStats": [], "boxScoreCountStats": [],
        }
        patches = [
            mock.patch.object(service, "clock_now", return_value=service.ts(now_text)),
            mock.patch.object(
                sources, "league_inputs",
                return_value=(fixture["settings"], fixture["rosters"],
                              fixture["directory"], "owner1")),
            mock.patch.object(
                sources, "player_directory",
                return_value={"12345": "Test Player"}),
            mock.patch.object(
                sources, "build_identity",
                return_value=(fixture["people"], fixture["bySleeper"])),
            mock.patch.object(
                calibration, "fit_release",
                mock.Mock(return_value=fitted)),
        ]
        if layout is not None:
            completed = mock.Mock(stdout=layout.encode("utf-8"))
            patches.append(mock.patch.object(
                sources.subprocess, "run", return_value=completed))
        if latest_error is not None:
            patches.append(mock.patch.object(
                sources, "latest_injuries", side_effect=latest_error))
        elif latest_result is not None:
            patches.append(mock.patch.object(
                sources, "latest_injuries", return_value=latest_result))
        if offline:
            if archive is not None:
                patches.append(mock.patch.object(
                    service, "_import_archive", return_value=archive))
        else:
            patches.append(mock.patch.object(
                sources, "http_json",
                side_effect=OSError("synthetic offline schedule")))
            patches.append(mock.patch.object(
                service, "_import_archive",
                return_value=archive or ({}, [])))
            patches.append(mock.patch.object(
                service, "_catch_up_finals",
                return_value={"status": "not_needed"}))
        if ingest_side_effect is not None:
            patches.append(mock.patch.object(
                history, "ingest_edition", side_effect=ingest_side_effect))
        with ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            return service._refresh(
                db, "L", "tester", offline=offline, archive_dir=None,
                pdf=(str(pdf_path) if pdf_path is not None else None),
                roster="7", now=service.ts(now_text), retention_days=None)

    def _ingest_edition(self, db, published, status, *, observed=None,
                        team="DEN", slots=None, source="NBA_INJURY_REPORT",
                        on_conflict="raise"):
        edition = _injury_history_tests.make_edition(
            published, observed=observed or published,
            game_id=GAME_ID, date=TARGET_DATE, home="DEN", away="LAL",
            matchup="LAL@DEN", home_name="Denver Nuggets",
            away_name="Los Angeles Lakers",
            tipoff="2026-12-11T00:30:00Z",
            statuses=([(GAME_ID, PLAYER_ID, status, team)]
                      if status is not None else []),
            slots=(slots if slots is not None
                   else {"DEN": "submitted", "LAL": "submitted"}),
            source=source)
        return history.ingest_edition(
            db, edition, source=source,
            observed_at=observed or published,
            recorded_at=observed or published, on_conflict=on_conflict)

    def _seed_durable_out(self, db, *, published="2026-12-10T18:00:00+00:00",
                          observed="2026-12-10T18:05:00+00:00"):
        return self._ingest_edition(
            db, published, "Out", observed=observed)

    @staticmethod
    def _cache_rows(db, rows):
        service._put(db, "future_injuries", [
            [game, player, payload] for game, player, payload in rows])
        db.commit()

    @staticmethod
    def _cache_out(game=GAME_ID, player=PLAYER_ID, team="DEN",
                   published="2026-12-10T17:00:00+00:00", status="Out",
                   **extra):
        payload = {
            "status": status, "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": published,
        }
        if team is not None:
            payload["team"] = team
        payload.update(extra)
        return (game, player, payload)

    def _forecast(self, db, issued, player_id=PLAYER_ID):
        row = db.execute(
            "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
            "AND issued=?", (issued,)).fetchone()
        self.assertIsNotNone(row, f"missing snapshot at {issued}")
        snapshot = service.unpack(row[0])
        forecasts = snapshot["forecasts"].get(player_id) or []
        self.assertTrue(forecasts)
        return forecasts[0], snapshot

    def _source(self, snapshot):
        return snapshot["sources"]["injuries"]

    def _archived_reports(self, payload):
        return {(GAME_ID, PLAYER_ID): payload}, _archive_states()

    def _strict_replay_forecast(self, db, fixture, origin):
        weights = {key: float(value)
                   for key, value in fixture["settings"][
                       "scoring_settings"].items()}
        index = replay_origin.EvidenceIndex(db)
        evidence = index.evidence(
            origin, target_date=TARGET_DATE, policy="strict",
            include_team=True, include_role_events=True,
            include_injuries=True, scoring_weights=weights,
            scoring_provenance="sleeper_league_inputs_at_refresh",
            model_version=service.VERSION, calibration_mode="none",
            include_schedule=True, league="L", season="2026")
        result = replay_origin.production_forecast(
            evidence, player_id=PLAYER_ID, game=GAME, team="DEN",
            opponent="LAL", target_date=TARGET_DATE, n=16, seed=1,
            include_calibration=False)
        return evidence, result

    # -- D15 core precedence ----------------------------------------------

    def test_offline_refresh_prefers_durable_out_over_stale_cache_and_parity(self):
        with TemporaryDirectory(prefix="d15-precedence-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                edition = self._seed_durable_out(db)
                edition_id = edition["canonicalEditionId"]
                self._cache_rows(db, [self._cache_out(
                    published="2026-12-10T17:00:00+00:00")])
                response = self._refresh_custom(
                    db, fixture, "2026-12-10T19:00:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(forecast["availability"]["editionId"],
                                 edition_id)
                source = self._source(snapshot)
                self.assertEqual(source["status"], "saved")
                self.assertTrue(source["historicalEvidenceVerified"])
                self.assertFalse(source["history"]["liveOnly"])
                selection = source["selection"]
                self.assertEqual(selection["policyVersion"],
                                 service.INJURY_REFRESH_SELECTION_POLICY)
                self.assertEqual(selection["durableSelectedRows"], 1)
                self.assertEqual(selection["legacySelectedRows"], 0)
                self.assertEqual(
                    selection["legacyCache"]["supersededByDurableCount"], 1)
                self.assertEqual(
                    selection["selected"][0]["source"],
                    "durable_edition_ledger")
                self.assertEqual(selection["selected"][0]["editionId"],
                                 edition_id)
                # Roster and individual lookup expose the same selected game.
                roster = service.roster_view(snapshot)
                roster_row = next(
                    row for row in roster["players"]
                    if row.get("playerId") == PLAYER_ID)
                lookup = service.player_view(snapshot, PLAYER_ID)
                self.assertEqual(
                    roster_row["games"][0]["availability"]["status"], "Out")
                self.assertEqual(
                    lookup["games"][0]["availability"],
                    roster_row["games"][0]["availability"])
                self.assertEqual(
                    lookup["games"][0]["availability"]["editionId"],
                    edition_id)
                # Strict replay at the same origin resolves the same edition.
                status = history.status_as_of(
                    db, "2026-12-10T19:00:00+00:00")[
                        "statusIndex"][f"{GAME_ID}|{PLAYER_ID}"]
                self.assertEqual(status["status"], "out")
                self.assertEqual(status["editionId"], edition_id)
                replay_map, _ = history.replay_injuries_at(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(
                    replay_map[(GAME_ID, PLAYER_ID)]["status"], "out")
                self.assertEqual(
                    replay_map[(GAME_ID, PLAYER_ID)]["editionId"],
                    edition_id)
                evidence, replay_forecast = self._strict_replay_forecast(
                    db, fixture, "2026-12-10T19:00:00+00:00")
                replay_injury = evidence["injuries"][(GAME_ID, PLAYER_ID)]
                self.assertEqual(replay_injury["status"], "out")
                self.assertEqual(replay_injury["editionId"], edition_id)
                self.assertEqual(replay_forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(
                    replay_forecast["availability"]["status"].casefold(),
                    forecast["availability"]["status"].casefold())
            finally:
                db.close()

    def test_failed_online_report_fetch_uses_durable_edition_over_stale_cache(self):
        with TemporaryDirectory(prefix="d15-onlinefail-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                edition = self._seed_durable_out(db)
                self._cache_rows(db, [self._cache_out(
                    published="2026-12-10T17:00:00+00:00")])
                self._refresh_custom(
                    db, fixture, "2026-12-10T19:00:00+00:00", offline=False,
                    latest_error=OSError("report fetch failed"))
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(
                    forecast["availability"]["editionId"],
                    edition["canonicalEditionId"])
                source = self._source(snapshot)
                self.assertEqual(source["historyDisposition"], "unavailable")
                self.assertEqual(source["historyFailureClass"],
                                 "source_fetch_or_parse_failed")
                self.assertTrue(source["historicalEvidenceVerified"])
                self.assertFalse(source["history"]["liveOnly"])
                self.assertIn("selected durable", source["history"]["coverage"]
                              ["note"])
                selection = source["selection"]
                self.assertEqual(selection["durableSelectedRows"], 1)
                self.assertEqual(
                    selection["legacyCache"]["supersededByDurableCount"], 1)
                self.assertEqual(
                    selection["durableEdition"]["rowsSelected"], 1)
            finally:
                db.close()

    def test_durable_confirmed_clear_supersedes_legacy_cache(self):
        with TemporaryDirectory(prefix="d15-clear-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                out = self._seed_durable_out(db)
                clear = self._ingest_edition(
                    db, "2026-12-10T21:00:00+00:00", None,
                    observed="2026-12-10T22:00:00+00:00",
                    slots={"DEN": "submitted", "LAL": "submitted"})
                clear_id = clear["canonicalEditionId"]
                self.assertEqual(history._count(db, "injury_report_clears"), 1)
                # Legacy cached Out is newer than the durable clear
                # publication but cannot replace a confirmed durable clear.
                self._cache_rows(db, [self._cache_out(
                    published="2026-12-10T22:15:00+00:00")])
                self._refresh_custom(
                    db, fixture, "2026-12-10T22:30:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T22:30:00+00:00")
                self.assertEqual(forecast["forecastBasis"], "assumes_playing")
                self.assertEqual(forecast["availability"]["status"],
                                 "not_listed")
                self.assertTrue(forecast["availability"]["cleared"])
                self.assertEqual(forecast["availability"]["clearingEditionId"],
                                 clear_id)
                source = self._source(snapshot)
                self.assertEqual(source["selection"]["durableSelectedRows"], 1)
                self.assertEqual(
                    source["selection"]["legacyCache"][
                        "supersededByDurableCount"], 1)
                current = history.status_as_of(
                    db, "2026-12-10T22:30:00+00:00")[
                        "statusIndex"][f"{GAME_ID}|{PLAYER_ID}"]
                self.assertTrue(current["cleared"])
                self.assertEqual(current["clearingEditionId"], clear_id)
                historic = history.status_as_of(
                    db, "2026-12-10T19:00:00+00:00")[
                        "statusIndex"][f"{GAME_ID}|{PLAYER_ID}"]
                self.assertEqual(historic["status"], "out")
                self.assertEqual(historic["editionId"],
                                 out["canonicalEditionId"])
            finally:
                db.close()

    def test_durable_ambiguity_not_replaced_by_legacy_cache(self):
        with TemporaryDirectory(prefix="d15-ambiguity-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                a = _injury_history_tests.make_edition(
                    "2026-12-10T18:00:00+00:00",
                    observed="2026-12-10T18:00:10+00:00",
                    game_id=GAME_ID, date=TARGET_DATE, home="DEN",
                    away="LAL", matchup="LAL@DEN",
                    home_name="Denver Nuggets",
                    away_name="Los Angeles Lakers",
                    tipoff="2026-12-11T00:30:00Z",
                    statuses=[(GAME_ID, PLAYER_ID, "Out", "DEN")],
                    source="A")
                b = _injury_history_tests.make_edition(
                    "2026-12-10T18:00:00+00:00",
                    observed="2026-12-10T18:00:20+00:00",
                    game_id=GAME_ID, date=TARGET_DATE, home="DEN",
                    away="LAL", matchup="LAL@DEN",
                    home_name="Denver Nuggets",
                    away_name="Los Angeles Lakers",
                    tipoff="2026-12-11T00:30:00Z",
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
                self._cache_rows(db, [self._cache_out(
                    published="2026-12-10T17:00:00+00:00")])
                self._refresh_custom(
                    db, fixture, "2026-12-10T18:30:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T18:30:00+00:00")
                self.assertEqual(forecast["forecastBasis"], "assumes_playing")
                self.assertEqual(forecast["availability"]["status"], "unknown")
                self.assertTrue(forecast["availability"]["ambiguous"])
                self.assertEqual(
                    len(forecast["availability"]["ambiguousStatuses"]), 2)
                source = self._source(snapshot)
                self.assertEqual(source["selection"]["durableSelectedRows"], 1)
                self.assertEqual(
                    source["selection"]["legacyCache"][
                        "supersededByDurableCount"], 1)
                self.assertTrue(source["historicalEvidenceVerified"])
                self.assertFalse(source["history"]["liveOnly"])
                resolved = history.status_as_of(
                    db, "2026-12-10T18:30:00+00:00")[
                        "statusIndex"][f"{GAME_ID}|{PLAYER_ID}"]
                self.assertTrue(resolved["ambiguous"])
                self.assertIsNone(resolved["status"])
            finally:
                db.close()

    def test_unobserved_and_future_durable_editions_not_selected(self):
        for label, published, observed, now_text, expected_excluded in (
                ("unobserved", "2026-12-10T18:00:00+00:00",
                 "2026-12-10T20:00:00+00:00",
                 "2026-12-10T19:00:00+00:00", "excludedObservedAfterOrigin"),
                ("future", "2026-12-10T20:00:00+00:00",
                 "2026-12-10T20:00:00+00:00",
                 "2026-12-10T19:00:00+00:00", "excludedFuturePublished")):
            with self.subTest(label=label):
                with TemporaryDirectory(prefix=f"d15-{label}-") as tmp:
                    db = service.connect(Path(tmp) / "d15.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        self._ingest_edition(
                            db, published, "Out", observed=observed)
                        self._refresh_custom(
                            db, fixture, now_text, offline=True,
                            layout=self._layout(), pdf_path=None)
                        forecast, snapshot = self._forecast(db, now_text)
                        self.assertEqual(forecast["forecastBasis"],
                                         "assumes_playing")
                        self.assertEqual(forecast["availability"]["status"],
                                         "unknown")
                        source = self._source(snapshot)
                        self.assertEqual(
                            source["selection"]["durableSelectedRows"], 0)
                        self.assertEqual(
                            source["selection"]["durableEdition"]
                            ["rowsSelected"], 0)
                        resolved = history.status_as_of(db, now_text)
                        self.assertEqual(
                            resolved["provenance"][expected_excluded], 1)
                    finally:
                        db.close()

    def test_missing_team_submission_never_clears_durable_out(self):
        for slot_status in ("missing", "submitted"):
            with self.subTest(slot_status=slot_status):
                with TemporaryDirectory(
                        prefix=f"d15-submit-{slot_status}-") as tmp:
                    db = service.connect(Path(tmp) / "d15.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        self._seed_durable_out(db)
                        self._ingest_edition(
                            db, "2026-12-10T21:00:00+00:00", None,
                            observed="2026-12-10T22:00:00+00:00",
                            slots={"DEN": slot_status, "LAL": "submitted"})
                        self._refresh_custom(
                            db, fixture, "2026-12-10T22:30:00+00:00",
                            offline=True, layout=self._layout(), pdf_path=None)
                        forecast, snapshot = self._forecast(
                            db, "2026-12-10T22:30:00+00:00")
                        resolved = history.status_as_of(
                            db, "2026-12-10T22:30:00+00:00")[
                                "statusIndex"][f"{GAME_ID}|{PLAYER_ID}"]
                        if slot_status == "submitted":
                            self.assertEqual(forecast["forecastBasis"],
                                             "assumes_playing")
                            self.assertEqual(
                                forecast["availability"]["status"],
                                "not_listed")
                            self.assertTrue(resolved["cleared"])
                        else:
                            self.assertEqual(forecast["forecastBasis"],
                                             "official_status_zero")
                            self.assertEqual(
                                forecast["availability"]["status"], "Out")
                            self.assertFalse(resolved["cleared"])
                            self.assertEqual(resolved["status"], "out")
                        self.assertEqual(
                            self._source(snapshot)["selection"]
                            ["durableSelectedRows"], 1)
                    finally:
                        db.close()

    # -- legacy metadata validation / selection ---------------------------

    def test_malformed_cached_row_does_not_abort_and_preserves_prior_snapshot(self):
        with TemporaryDirectory(prefix="d15-malformed-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                self._refresh_custom(
                    db, fixture, "2026-12-10T18:00:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                before = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                self.assertEqual(len(before), 1)
                prior_sha = hashlib.sha256(before[0][1]).hexdigest()
                self._cache_rows(db, [self._cache_out(
                    published="garbled")])
                self._refresh_custom(
                    db, fixture, "2026-12-10T19:00:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                after = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                self.assertEqual(len(after), 2)
                self.assertEqual(after[0][0], before[0][0])
                self.assertEqual(
                    hashlib.sha256(after[0][1]).hexdigest(), prior_sha)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"], "assumes_playing")
                self.assertEqual(forecast["availability"]["status"], "unknown")
                source = self._source(snapshot)
                self.assertEqual(source["historyDisposition"], "unavailable")
                excluded = source["selection"]["legacyCache"]["excludedRows"]
                self.assertEqual(len(excluded), 1)
                self.assertEqual(excluded[0]["reason"],
                                 "malformed_publication_time")
                self.assertEqual(excluded[0]["field"], "statusPublishedAt")
                self.assertEqual(excluded[0]["value"], "garbled")
                self.assertEqual(
                    source["selection"]["exclusionsByReason"][
                        "malformed_publication_time"], 1)
            finally:
                db.close()

    def test_legacy_time_metadata_variants_with_and_without_competing_report(self):
        variants = {
            "missing": ({}, "missing_publication_time", "unknown"),
            "null": ({"statusPublishedAt": None},
                     "missing_publication_time", "unknown"),
            "malformed": ({"statusPublishedAt": "garbled"},
                          "malformed_publication_time", "unknown"),
            "naive": ({"statusPublishedAt": "2026-12-10T18:00:00"},
                      "malformed_publication_time", "unknown"),
            "future": ({"statusPublishedAt": "2026-12-10T20:00:00+00:00"},
                       "future_publication", "unknown"),
            "valid_utc": (
                {"statusPublishedAt": "2026-12-10T18:00:00+00:00"},
                None, "Out"),
            "valid_offset": (
                {"statusPublishedAt": "2026-12-10T13:00:00-05:00"},
                None, "Out"),
        }
        for label, (time_fields, expected_reason, expected_status) in (
                variants.items()):
            for competing in (False, True):
                with self.subTest(label=label, competing=competing):
                    with TemporaryDirectory(prefix="d15-meta-") as tmp:
                        db = service.connect(Path(tmp) / "d15.sqlite3")
                        try:
                            fixture = self._seed_refresh_fixture(db)
                            row = {
                                "status": "Out", "team": "DEN",
                                "statusSource": "NBA_INJURY_REPORT",
                            }
                            row.update(time_fields)
                            self._cache_rows(db, [(GAME_ID, PLAYER_ID, row)])
                            archive = None
                            if competing:
                                archive = self._archived_reports({
                                    "status": "Available", "team": "DEN",
                                    "statusSource":
                                        "NBA_INJURY_REPORT_ARCHIVE",
                                    "statusPublishedAt":
                                        "2026-12-10T18:00:00+00:00"})
                            self._refresh_custom(
                                db, fixture, "2026-12-10T19:00:00+00:00",
                                offline=True, layout=self._layout(),
                                pdf_path=None, archive=archive)
                            forecast, snapshot = self._forecast(
                                db, "2026-12-10T19:00:00+00:00")
                            source = self._source(snapshot)
                            cache_sel = source["selection"]["legacyCache"]
                            if expected_reason is None:
                                self.assertEqual(cache_sel["rowsExcluded"], 0)
                                if competing:
                                    # Archive legacy competing row is selected
                                    # and gates as Available (non-zero).
                                    self.assertEqual(
                                        forecast["forecastBasis"],
                                        "assumes_playing")
                                    self.assertEqual(
                                        forecast["availability"]["status"],
                                        "Available")
                                else:
                                    self.assertEqual(
                                        forecast["forecastBasis"],
                                        "official_status_zero")
                                    self.assertEqual(
                                        forecast["availability"]["status"],
                                        "Out")
                            else:
                                self.assertEqual(cache_sel["rowsExcluded"], 1)
                                self.assertEqual(
                                    cache_sel["excludedRows"][0]["reason"],
                                    expected_reason)
                                if competing:
                                    self.assertEqual(
                                        forecast["forecastBasis"],
                                        "assumes_playing")
                                    self.assertEqual(
                                        forecast["availability"]["status"],
                                        "Available")
                                    self.assertEqual(
                                        source["selection"]["legacySelectedRows"],
                                        1)
                                else:
                                    self.assertEqual(
                                        forecast["forecastBasis"],
                                        "assumes_playing")
                                    self.assertEqual(
                                        forecast["availability"]["status"],
                                        "unknown")
                        finally:
                            db.close()

    def test_future_cache_excluded_before_selection_keeps_eligible_out(self):
        # Durable Out 18:00 with cached future Available 20:00.
        with TemporaryDirectory(prefix="d15-future-durable-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                edition = self._seed_durable_out(
                    db, observed="2026-12-10T18:00:10+00:00")
                self._cache_rows(db, [self._cache_out(
                    status="Available",
                    published="2026-12-10T20:00:00+00:00")])
                self._refresh_custom(
                    db, fixture, "2026-12-10T19:00:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(forecast["availability"]["editionId"],
                                 edition["canonicalEditionId"])
                source = self._source(snapshot)
                self.assertEqual(
                    source["selection"]["legacyCache"]["excludedRows"][0]
                    ["reason"], "future_publication")
                self.assertEqual(
                    source["selection"]["durableSelectedRows"], 1)
            finally:
                db.close()
        # Archive legacy Out 18:00 with cached future Available 20:00.
        with TemporaryDirectory(prefix="d15-future-archive-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                self._cache_rows(db, [self._cache_out(
                    status="Available",
                    published="2026-12-10T20:00:00+00:00")])
                archive = self._archived_reports({
                    "status": "Out", "team": "DEN",
                    "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
                    "statusPublishedAt": "2026-12-10T18:00:00+00:00"})
                self._refresh_custom(
                    db, fixture, "2026-12-10T19:00:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None, archive=archive)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(forecast["availability"]["legacySource"],
                                 "archive_reports")
                source = self._source(snapshot)
                self.assertEqual(
                    source["selection"]["legacyCache"]["excludedRows"][0]
                    ["reason"], "future_publication")
                self.assertEqual(source["selection"]["legacySelectedRows"], 1)
            finally:
                db.close()

    # -- live-only persistence failure and clearing -----------------------

    def test_live_only_official_out_with_failed_persistence_and_future_cache(self):
        for failed in (True, False):
            with self.subTest(failed=failed):
                with TemporaryDirectory(prefix="d15-liveonly-") as tmp:
                    tmp_path = Path(tmp)
                    pdf_path = tmp_path / "fake-report.pdf"
                    pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
                    db = service.connect(tmp_path / "d15.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        self._cache_rows(db, [self._cache_out(
                            status="Available",
                            published="2026-12-10T20:00:00+00:00")])
                        side_effect = (
                            RuntimeError("transient persistence failure")
                            if failed else None)
                        response = self._refresh_custom(
                            db, fixture, "2026-12-10T19:00:00+00:00",
                            offline=True, layout=self._layout(),
                            pdf_path=pdf_path,
                            ingest_side_effect=side_effect)
                        forecast, snapshot = self._forecast(
                            db, "2026-12-10T19:00:00+00:00")
                        self.assertEqual(forecast["forecastBasis"],
                                         "official_status_zero")
                        self.assertEqual(forecast["availability"]["status"],
                                         "Out")
                        availability = forecast["availability"]
                        self.assertEqual(availability["statusPublishedAt"],
                                         "2026-12-10T18:00:00+00:00")
                        self.assertEqual(availability["observedAt"],
                                         "2026-12-10T19:00:00+00:00")
                        self.assertLessEqual(
                            service.ts(availability["selectedAvailability"]),
                            service.ts("2026-12-10T19:00:00+00:00"))
                        source = self._source(snapshot)
                        selection = source["selection"]
                        self.assertEqual(
                            selection["legacyCache"]["excludedRows"][0]
                            ["reason"], "future_publication")
                        if failed:
                            self.assertEqual(
                                source["historyDisposition"],
                                "transient_failure")
                            self.assertEqual(source["historyFailureClass"],
                                             "persistence_failure")
                            self.assertFalse(
                                source["historicalEvidenceVerified"])
                            self.assertTrue(source["history"]["liveOnly"])
                            self.assertTrue(availability["liveOnly"])
                            self.assertEqual(
                                availability["provenance"],
                                "live_only_official_report_persistence_failed")
                            self.assertEqual(
                                selection["liveOfficial"]["rowsApplied"], 1)
                            self.assertTrue(selection["liveOfficial"]["liveOnly"])
                            self.assertEqual(
                                selection["liveOnlySelectedRows"], 1)
                            self.assertEqual(history._count(
                                db, "injury_report_editions"), 0)
                            strict = history.status_as_of(
                                db, "2026-12-10T19:00:00+00:00")
                            self.assertEqual(strict["statuses"], [])
                        else:
                            self.assertEqual(
                                source["historyDisposition"], "accepted")
                            self.assertTrue(
                                source["historicalEvidenceVerified"])
                            self.assertFalse(source["history"]["liveOnly"])
                            self.assertEqual(
                                selection["durableSelectedRows"], 1)
                            self.assertEqual(history._count(
                                db, "injury_report_editions"), 1)
                    finally:
                        db.close()

    def test_live_only_clearing_with_future_cached_out_matches_control(self):
        results = {}
        for cache_future in (True, False):
            with self.subTest(cache_future=cache_future):
                with TemporaryDirectory(prefix="d15-liveclear-") as tmp:
                    tmp_path = Path(tmp)
                    pdf_path = tmp_path / "fake-report.pdf"
                    pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
                    db = service.connect(tmp_path / "d15.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        out = self._seed_durable_out(db)
                        old_id = out["canonicalEditionId"]
                        if cache_future:
                            self._cache_rows(db, [self._cache_out(
                                published="2026-12-10T21:00:00+00:00")])
                        layout = self._layout_variant(
                            title="12/10/26 02:00 PM",
                            denver="no_injuries")

                        def fail_ingest(*args, **kwargs):
                            raise RuntimeError(
                                "transient persistence failure")

                        self._refresh_custom(
                            db, fixture, "2026-12-10T20:00:00+00:00",
                            offline=True, layout=layout,
                            pdf_path=pdf_path,
                            ingest_side_effect=fail_ingest)
                        forecast, snapshot = self._forecast(
                            db, "2026-12-10T20:00:00+00:00")
                        self.assertEqual(forecast["forecastBasis"],
                                         "assumes_playing")
                        availability = forecast["availability"]
                        self.assertEqual(availability["status"], "not_listed")
                        self.assertTrue(availability["cleared"])
                        self.assertTrue(availability["derived"])
                        self.assertTrue(availability["liveOnly"])
                        self.assertEqual(
                            availability["provenance"],
                            "live_only_derived_clear_newer_confirmed_team_submission")
                        self.assertEqual(availability["statusPublishedAt"],
                                         "2026-12-10T19:00:00+00:00")
                        self.assertEqual(availability["observedAt"],
                                         "2026-12-10T20:00:00+00:00")
                        source = self._source(snapshot)
                        self.assertEqual(source["historyDisposition"],
                                         "transient_failure")
                        self.assertFalse(
                            source["historicalEvidenceVerified"])
                        self.assertTrue(source["history"]["liveOnly"])
                        selection = source["selection"]
                        self.assertEqual(
                            selection["liveOfficial"]["derivedClears"], 1)
                        self.assertEqual(selection["liveOnlySelectedRows"], 1)
                        if cache_future:
                            self.assertEqual(
                                selection["legacyCache"]["excludedRows"][0]
                                ["reason"], "future_publication")
                        # Durable historical record remains the old 18:00 Out.
                        current = history.status_as_of(
                            db, "2026-12-10T20:00:00+00:00")[
                                "statusIndex"][f"{GAME_ID}|{PLAYER_ID}"]
                        self.assertEqual(current["status"], "out")
                        self.assertEqual(current["editionId"], old_id)
                        self.assertFalse(current["cleared"])
                        replay_map, _ = history.replay_injuries_at(
                            db, "2026-12-10T20:00:00+00:00")
                        self.assertEqual(
                            replay_map[(GAME_ID, PLAYER_ID)]["status"], "out")
                        self.assertEqual(
                            replay_map[(GAME_ID, PLAYER_ID)]["editionId"],
                            old_id)
                        cache = {
                            (g, p): item for g, p, item in
                            history._get_input_value(db, "future_injuries")}
                        self.assertEqual(
                            cache[(GAME_ID, PLAYER_ID)]["status"],
                            "not_listed")
                        results[cache_future] = forecast["forecastBasis"]
                    finally:
                        db.close()
        self.assertEqual(results[True], results[False])

    def test_cached_observation_and_selected_availability_cutoffs(self):
        cases = (
            ("observed_future", {
                "statusPublishedAt": "2026-12-10T18:00:00+00:00",
                "observedAt": "2026-12-10T20:00:00+00:00"},
             "observed_after_cutoff", "assumes_playing"),
            ("selected_future", {
                "statusPublishedAt": "2026-12-10T18:00:00+00:00",
                "selectedAvailability": "2026-12-10T20:00:00+00:00"},
             "selected_availability_after_cutoff", "assumes_playing"),
            ("observed_valid", {
                "statusPublishedAt": "2026-12-10T18:00:00+00:00",
                "observedAt": "2026-12-10T18:30:00+00:00"},
             None, "official_status_zero"),
        )
        for label, fields, expected_reason, expected_basis in cases:
            with self.subTest(label=label):
                with TemporaryDirectory(prefix="d15-observed-") as tmp:
                    db = service.connect(Path(tmp) / "d15.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        row = {"status": "Out", "team": "DEN",
                               "statusSource": "NBA_INJURY_REPORT"}
                        row.update(fields)
                        self._cache_rows(db, [(GAME_ID, PLAYER_ID, row)])
                        self._refresh_custom(
                            db, fixture, "2026-12-10T19:00:00+00:00",
                            offline=True, layout=self._layout(), pdf_path=None)
                        forecast, snapshot = self._forecast(
                            db, "2026-12-10T19:00:00+00:00")
                        self.assertEqual(forecast["forecastBasis"],
                                         expected_basis)
                        source = self._source(snapshot)
                        if expected_reason is not None:
                            self.assertEqual(
                                source["selection"]["legacyCache"]
                                ["excludedRows"][0]["reason"],
                                expected_reason)
                            self.assertEqual(
                                forecast["availability"]["status"], "unknown")
                        else:
                            availability = forecast["availability"]
                            self.assertEqual(availability["status"], "Out")
                            self.assertEqual(availability["observedAt"],
                                             "2026-12-10T18:30:00+00:00")
                            self.assertEqual(
                                availability["selectedAvailability"],
                                "2026-12-10T18:30:00+00:00")
                            self.assertLessEqual(
                                service.ts(availability["observedAt"]),
                                service.ts("2026-12-10T19:00:00+00:00"))
                            self.assertEqual(
                                availability["provenance"],
                                "legacy_cached_status_observed_at_declared")
                    finally:
                        db.close()

    # -- team attribution -------------------------------------------------

    def test_cached_team_attribution_eligibility_and_missing_fallback(self):
        cases = (
            ("DEN", True, None, "verified_game_side_and_player_team"),
            ("den", True, None, "verified_game_side_and_player_team"),
            (DEN_TEAM_ID, True, None, "verified_game_side_and_player_team"),
            ("BOS", False, "team_not_in_game_sides", None),
            ("LAL", False, "team_mismatch_effective_player_team", None),
            (None, True, None, "missing_fallback"),
        )
        for team, eligible, reason, attribution in cases:
            with self.subTest(team=team):
                with TemporaryDirectory(prefix="d15-team-") as tmp:
                    db = service.connect(Path(tmp) / "d15.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        self._cache_rows(db, [self._cache_out(
                            team=team,
                            published="2026-12-10T18:00:00+00:00")])
                        self._refresh_custom(
                            db, fixture, "2026-12-10T19:00:00+00:00",
                            offline=True, layout=self._layout(), pdf_path=None)
                        forecast, snapshot = self._forecast(
                            db, "2026-12-10T19:00:00+00:00")
                        source = self._source(snapshot)
                        if eligible:
                            self.assertEqual(forecast["forecastBasis"],
                                             "official_status_zero")
                            availability = forecast["availability"]
                            self.assertEqual(availability["status"], "Out")
                            self.assertEqual(availability["teamAttribution"],
                                             attribution)
                            if team is None:
                                self.assertEqual(
                                    availability[
                                        "teamAttributionProvenance"],
                                    "legacy_row_without_team_attribution_fallback")
                                self.assertEqual(
                                    source["selection"]["selected"][0]
                                    ["teamAttributionProvenance"],
                                    "legacy_row_without_team_attribution_fallback")
                        else:
                            self.assertEqual(forecast["forecastBasis"],
                                             "assumes_playing")
                            self.assertEqual(
                                forecast["availability"]["status"], "unknown")
                            excluded = source["selection"]["legacyCache"][
                                "excludedRows"]
                            self.assertEqual(len(excluded), 1)
                            self.assertEqual(excluded[0]["reason"],
                                             "team_attribution_mismatch")
                            self.assertEqual(
                                excluded[0]["attributionReason"], reason)
                    finally:
                        db.close()

    def test_traded_player_effective_team_and_archive_attribution(self):
        # Effective team evidence from the Sleeper directory overrides the old
        # roster/opponent-side tag.
        with TemporaryDirectory(prefix="d15-trade-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                fixture["people"]["12345"]["team"] = "DEN"
                fixture["people"]["12345"]["teamSource"] = (
                    "sleeper_player_directory")
                self._cache_rows(db, [self._cache_out(
                    team="DEN",
                    published="2026-12-10T18:00:00+00:00")])
                self._refresh_custom(
                    db, fixture, "2026-12-10T19:00:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(
                    forecast["availability"]["playerTeamSource"],
                    "sleeper_player_directory")
                self.assertEqual(
                    forecast["availability"]["teamAttribution"],
                    "verified_game_side_and_player_team")
            finally:
                db.close()
        with TemporaryDirectory(prefix="d15-trade-old-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                fixture["people"]["12345"]["team"] = "DEN"
                fixture["people"]["12345"]["teamSource"] = (
                    "sleeper_player_directory")
                self._cache_rows(db, [self._cache_out(
                    team="LAL",
                    published="2026-12-10T18:00:00+00:00")])
                self._refresh_custom(
                    db, fixture, "2026-12-10T19:00:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"], "assumes_playing")
                excluded = self._source(snapshot)["selection"]["legacyCache"][
                    "excludedRows"]
                self.assertEqual(excluded[0]["attributionReason"],
                                 "team_mismatch_effective_player_team")
            finally:
                db.close()
        # Same identity rule for legacy archive reports.
        for team, eligible in (("DEN", True), ("BOS", False), (None, True)):
            with self.subTest(archive_team=team):
                with TemporaryDirectory(prefix="d15-archive-team-") as tmp:
                    db = service.connect(Path(tmp) / "d15.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        payload = {
                            "status": "Out",
                            "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
                            "statusPublishedAt":
                                "2026-12-10T18:00:00+00:00"}
                        if team is not None:
                            payload["team"] = team
                        archive = self._archived_reports(payload)
                        self._refresh_custom(
                            db, fixture, "2026-12-10T19:00:00+00:00",
                            offline=True, layout=self._layout(),
                            pdf_path=None, archive=archive)
                        forecast, snapshot = self._forecast(
                            db, "2026-12-10T19:00:00+00:00")
                        if eligible:
                            self.assertEqual(forecast["forecastBasis"],
                                             "official_status_zero")
                            self.assertEqual(
                                forecast["availability"]["legacySource"],
                                "archive_reports")
                            if team is None:
                                self.assertEqual(
                                    forecast["availability"]
                                    ["teamAttributionProvenance"],
                                    "legacy_row_without_team_attribution_fallback")
                        else:
                            self.assertEqual(forecast["forecastBasis"],
                                             "assumes_playing")
                            excluded = self._source(snapshot)["selection"][
                                "archiveReports"]["excludedRows"]
                            self.assertEqual(
                                excluded[0]["attributionReason"],
                                "team_not_in_game_sides")
                    finally:
                        db.close()

    def test_live_report_team_mismatch_does_not_gate(self):
        for team, expect_zero in (("DEN", True), ("BOS", False),
                                  ("LAL", False)):
            with self.subTest(team=team):
                with TemporaryDirectory(prefix="d15-live-team-") as tmp:
                    db = service.connect(Path(tmp) / "d15.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        report_time = service.datetime(
                            2026, 12, 10, 13, 0, tzinfo=sources.ET)
                        official = {(GAME_ID, PLAYER_ID): {
                            "status": "Out", "team": team,
                            "statusSource": "NBA_INJURY_REPORT",
                            "statusPublishedAt": report_time.isoformat(),
                            "detail": "Ankle"}}
                        submitted = {(GAME_ID, "DEN"), (GAME_ID, "LAL")}
                        self._refresh_custom(
                            db, fixture, "2026-12-10T19:00:00+00:00",
                            offline=False,
                            latest_result=(report_time, official, submitted,
                                           {}),
                            ingest_side_effect=RuntimeError(
                                "transient persistence failure"))
                        forecast, snapshot = self._forecast(
                            db, "2026-12-10T19:00:00+00:00")
                        source = self._source(snapshot)
                        if expect_zero:
                            self.assertEqual(forecast["forecastBasis"],
                                             "official_status_zero")
                            self.assertTrue(
                                source["selection"]["liveOfficial"]["liveOnly"])
                            self.assertTrue(
                                forecast["availability"]["liveOnly"])
                        else:
                            self.assertEqual(forecast["forecastBasis"],
                                             "assumes_playing")
                            self.assertEqual(
                                forecast["availability"]["status"], "unknown")
                            excluded = source["selection"]["liveOfficial"][
                                "excludedRows"]
                            self.assertEqual(excluded[0]["reason"],
                                             "team_attribution_mismatch")
                            self.assertEqual(
                                excluded[0]["attributionReason"],
                                "team_not_in_game_sides"
                                if team == "BOS" else
                                "team_mismatch_effective_player_team")
                    finally:
                        db.close()

    # -- fallback when no durable edition eligible ------------------------

    def test_legacy_cache_fallback_when_no_eligible_durable_edition(self):
        with TemporaryDirectory(prefix="d15-fallback-") as tmp:
            db = service.connect(Path(tmp) / "d15.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                # An unobserved durable edition at 19:00 is not eligible.
                self._seed_durable_out(
                    db, observed="2026-12-10T20:00:00+00:00")
                self._cache_rows(db, [self._cache_out(
                    published="2026-12-10T18:00:00+00:00")])
                self._refresh_custom(
                    db, fixture, "2026-12-10T19:00:00+00:00", offline=True,
                    layout=self._layout(), pdf_path=None)
                forecast, snapshot = self._forecast(
                    db, "2026-12-10T19:00:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "Out")
                source = self._source(snapshot)
                self.assertEqual(source["selection"]["durableSelectedRows"], 0)
                self.assertEqual(source["selection"]["legacySelectedRows"], 1)
                self.assertEqual(
                    source["selection"]["selected"][0]["source"],
                    "future_injuries_cache")
                self.assertEqual(
                    source["selection"]["durableEdition"]
                    ["editionsAvailableAtOrigin"], 0)
                self.assertTrue(source["history"]["liveOnly"])
                self.assertFalse(source["historicalEvidenceVerified"])
            finally:
                db.close()


# Injury conflicts

UTC = dt_mod.timezone.utc
GAMES = [{
    "id": "g1", "date": "2026-12-11", "home": "DEN", "away": "LAL",
    "homeName": "Denver Nuggets", "awayName": "Los Angeles Lakers",
    "tipoff": "2026-12-11T00:30:00Z", "week": 8, "status": 1,
}]
NAMES = {"12345": "Test Player"}


def _slot(team, opponent, status):
    return {
        "team": team, "opponent": opponent, "status": status,
        "explicitNotYetSubmitted": status == "not_yet_submitted",
        "statusRowSeen": status == "submitted",
        "teamNamedInReport": status != "unknown",
    }


def make_edition(published, statuses=(), *, observed=None, slots=None,
                 games=None, unmatched=None, source=None):
    if observed is None:
        observed = (history._parse_ts(published) +
                    dt_mod.timedelta(minutes=5)).isoformat()
    if games is None:
        if slots is None:
            slots = {"LAL": "submitted", "DEN": "submitted"}
        slot_rows = [
            _slot(team, "DEN" if team == "LAL" else "LAL", status)
            for team, status in slots.items()
        ]
        games = [{
            "gameId": "g1", "date": "2026-12-11", "matchup": "LAL@DEN",
            "home": "DEN", "away": "LAL",
            "tipoff": "2026-12-11T00:30:00Z", "slots": slot_rows,
        }]
    normalized_statuses = []
    for item in statuses:
        if isinstance(item, dict):
            row = dict(item)
            row.setdefault("statusSource", "TEST_REPORT")
            row.setdefault("detail", "Ankle")
            row.setdefault("rawPlayer", "Player, Test")
            row.setdefault("team", "DEN")
            normalized_statuses.append(row)
        else:
            gid, pid, raw, team = item[:4]
            detail = item[4] if len(item) > 4 else "Ankle"
            normalized_statuses.append({
                "gameId": gid, "playerId": pid, "team": team,
                "status": raw, "detail": detail, "rawPlayer": "Player, Test",
                "statusSource": "TEST_REPORT",
            })
    payload = {
        "schemaVersion": "report-edition-a14b-1",
        "parserVersion": "test-parser-1",
        "issued": published,
        "issuedUtc": history._parse_ts(published).isoformat(),
        "reportDate": "2026-12-11",
        "reportDates": ["2026-12-11"],
        "games": games,
        "matchedReports": normalized_statuses,
        "unmatchedStatusRows": list(unmatched or []),
        "unreportedScheduleGames": [],
        "anomalies": [],
        "gaps": {},
        "observedAt": history._parse_ts(observed).isoformat(),
        "observedAtSource": "test_observation",
        "sourceFiles": {},
    }
    if source is not None:
        payload["source"] = source
    return payload


def layout(*lines, title="12/10/26 02:00 PM"):
    return (
        "                                         Injury Report: " + title + "\n"
        "Game Date    Game Time    Matchup   Team                        Player Name         Current Status   Reason\n"
        + "\n".join(lines) + "\n"
    )


def row_line(team_name, player, status, detail="Ankle",
             date="12/11/2026", matchup="LAL@DEN"):
    return (
        f"{date}   07:00 (ET)   {matchup}   {team_name:<26} "
        f"{player:<18} {status:<16} {detail}")


class _HistoryDbMixin:
    def open_db(self):
        tmp = TemporaryDirectory(prefix="d34b-test-")
        self.addCleanup(tmp.cleanup)
        db = sqlite3.connect(Path(tmp.name) / "store.sqlite3")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE inputs (name TEXT PRIMARY KEY, body BLOB)")
        history.migrate(db, now="2026-12-10T00:00:00+00:00")
        return db

    def ingest(self, db, edition, **kwargs):
        kwargs.setdefault("observed_at", edition["observedAt"])
        kwargs.setdefault("recorded_at", edition["observedAt"])
        return history.ingest_edition(db, edition, **kwargs)


class ArchiveInjuryConflictTest(unittest.TestCase, _HistoryDbMixin):
    def _parquet(self, tmp, rows, name="injury.parquet"):
        path = Path(tmp) / name
        pq.write_table(pa.Table.from_pylist(rows), path)
        return path

    def test_same_time_conflict_ambiguous_both_orders_archive_and_history(self):
        report_dt = dt_mod.datetime(2026, 12, 10, 19, 0, tzinfo=UTC)
        rows = [
            {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
             "status": "Out", "report_time": report_dt, "detail": "Ankle"},
            {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
             "status": "Available", "report_time": report_dt,
             "detail": "Ankle"},
        ]
        cutoff = dt_mod.datetime(2026, 12, 10, 20, 0, tzinfo=UTC)
        outcomes = []
        with TemporaryDirectory(prefix="d34b-archive-") as tmp:
            for label, ordered in (("out_first", rows),
                                   ("available_first", list(reversed(rows)))):
                path = self._parquet(tmp, ordered, f"injury-{label}.parquet")
                _, injuries, _ = sources.load_archive(
                    {"injury_report": path}, cutoff)
                injury = injuries[("g1", "12345")]
                self.assertIsNone(injury["status"])
                self.assertTrue(injury["ambiguous"])
                self.assertEqual(
                    {item["status"] for item in injury["ambiguousStatuses"]},
                    {"out", "available"})
                editions = sources.load_archive_report_editions(
                    {"injury_report": path}, cutoff=cutoff.isoformat(),
                    observed_at="2026-12-10T20:00:00+00:00",
                    games_by_id={})
                self.assertEqual(len(editions), 1)
                edition = editions[0]
                self.assertEqual(
                    [item["status"] for item in edition["matchedReports"]],
                    ["Available", "Out"])
                self.assertEqual(
                    {item["type"] for item in edition["anomalies"]},
                    {"conflicting_same_time_archive_injury_reports"})
                db = self.open_db()
                result = self.ingest(db, edition)
                snap = history.status_as_of(
                    db, "2026-12-10T20:30:00+00:00")
                resolved = snap["statusIndex"]["g1|12345"]
                self.assertTrue(resolved["ambiguous"])
                self.assertIsNone(resolved["status"])
                self.assertFalse(resolved["cleared"])
                self.assertEqual(
                    {item["status"] for item in resolved["ambiguousStatuses"]},
                    {"available", "out"})
                self.assertEqual(snap["provenance"]["ambiguousStatusRows"], 1)
                replay, provenance = history.replay_injuries_at(
                    db, "2026-12-10T20:30:00+00:00")
                self.assertTrue(replay[("g1", "12345")]["ambiguous"])
                self.assertIsNone(replay[("g1", "12345")]["status"])
                self.assertEqual(provenance["ambiguousRowsKnown"], 1)
                forecast = model.forecast(
                    {"id": "12345", "team": "DEN", "nbaTeamId": "DEN"},
                    GAMES[0], [], {"pts": 1.0}, injury, n=8, seed=1)
                self.assertNotEqual(forecast["forecastBasis"],
                                    "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "unknown")
                self.assertTrue(forecast["availability"]["ambiguous"])
                outcomes.append((result["editionId"],
                                 resolved["status"],
                                 [c["status"] for c in
                                  resolved["ambiguousStatuses"]]))
            self.assertEqual(outcomes[0], outcomes[1])

    def test_latest_visible_equivalence_correction_cutoff_and_invalid_times(self):
        t18 = dt_mod.datetime(2026, 12, 10, 18, 0, tzinfo=UTC)
        t19 = dt_mod.datetime(2026, 12, 10, 19, 0, tzinfo=UTC)
        t21 = dt_mod.datetime(2026, 12, 10, 21, 0, tzinfo=UTC)
        cutoff = dt_mod.datetime(2026, 12, 10, 20, 0, tzinfo=UTC)
        with TemporaryDirectory(prefix="d34b-archive2-") as tmp:
            # Equivalent duplicates collapse and later reports beyond the
            # cutoff are invisible.
            equivalent = [
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Out", "report_time": t18, "detail": "Ankle"},
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Out", "report_time": t18, "detail": "Ankle"},
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Available", "report_time": t21,
                 "detail": "Ankle"},
            ]
            for label, rows in (("a", equivalent),
                                ("b", list(reversed(equivalent)))):
                path = self._parquet(tmp, rows, f"equiv-{label}.parquet")
                _, injuries, _ = sources.load_archive(
                    {"injury_report": path}, cutoff)
                self.assertEqual(injuries[("g1", "12345")]["status"], "Out")
                self.assertFalse(injuries[("g1", "12345")].get("ambiguous"))
                editions = sources.load_archive_report_editions(
                    {"injury_report": path}, cutoff=cutoff.isoformat(),
                    observed_at="2026-12-10T20:00:00+00:00",
                    games_by_id={})
                self.assertEqual(len(editions), 1)
                self.assertEqual(
                    [item["status"] for item in editions[0]["matchedReports"]],
                    ["Out"])
                self.assertEqual(editions[0]["anomalies"], [])

            # Independently identified later correction wins in both orders.
            corrected = [
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Out", "report_time": t18, "detail": "Ankle"},
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Available", "report_time": t19,
                 "detail": "Ankle"},
            ]
            for label, rows in (("c", corrected),
                                ("d", list(reversed(corrected)))):
                path = self._parquet(tmp, rows, f"correct-{label}.parquet")
                _, injuries, _ = sources.load_archive(
                    {"injury_report": path}, cutoff)
                self.assertEqual(
                    injuries[("g1", "12345")]["status"], "Available")
                editions = sources.load_archive_report_editions(
                    {"injury_report": path}, cutoff=cutoff.isoformat(),
                    observed_at="2026-12-10T20:00:00+00:00",
                    games_by_id={})
                self.assertEqual(len(editions), 2)
                self.assertEqual(
                    [item["status"]
                     for item in editions[0]["matchedReports"]], ["Out"])
                self.assertEqual(
                    [item["status"]
                     for item in editions[-1]["matchedReports"]],
                    ["Available"])
                db = self.open_db()
                for index, edition in enumerate(editions):
                    self.ingest(db, edition,
                                observed_at=f"2026-12-10T20:0{index}:00+00:00")
                resolved = history.status_as_of(
                    db, "2026-12-10T20:30:00+00:00")[
                        "statusIndex"]["g1|12345"]
                self.assertEqual(resolved["status"], "available")
                self.assertFalse(resolved["ambiguous"])
                earlier = history.status_as_of(
                    db, "2026-12-10T18:30:00+00:00",
                    availability="published_only")[
                        "statusIndex"]["g1|12345"]
                self.assertEqual(earlier["status"], "out")

            # Invalid timestamp row is skipped without hiding valid neighbor.
            invalid = [
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Out", "report_time": "garbled",
                 "detail": "Ankle"},
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Doubtful", "report_time": t19.isoformat(),
                 "detail": "Knee"},
            ]
            path = self._parquet(tmp, invalid, "invalid-time.parquet")
            _, injuries, _ = sources.load_archive(
                {"injury_report": path}, cutoff)
            self.assertEqual(injuries[("g1", "12345")]["status"], "Doubtful")
            editions = sources.load_archive_report_editions(
                {"injury_report": path}, cutoff=cutoff.isoformat(),
                observed_at="2026-12-10T20:00:00+00:00", games_by_id={})
            self.assertEqual(len(editions), 1)
            self.assertEqual(
                [item["status"] for item in editions[0]["matchedReports"]],
                ["Doubtful"])
            self.assertIn("invalid_report_time",
                          {item["type"] for item in editions[0]["anomalies"]})

    def test_archive_valid_out_doubtful_zero_and_missing_distinct_from_conflict(self):
        t19 = dt_mod.datetime(2026, 12, 10, 19, 0, tzinfo=UTC)
        cutoff = dt_mod.datetime(2026, 12, 10, 20, 0, tzinfo=UTC)
        db = self.open_db()
        empty = history.status_as_of(db, "2026-12-10T20:00:00+00:00")
        self.assertEqual(empty["statuses"], [])
        self.assertEqual(empty["provenance"]["status"],
                         "unavailable_no_report_editions")
        self.assertEqual(empty["provenance"]["ambiguousStatusRows"], 0)
        with TemporaryDirectory(prefix="d34b-archive3-") as tmp:
            for status in ("Out", "Doubtful"):
                path = self._parquet(tmp, [{
                    "game_id": "g1", "player_id": "12345",
                    "team_id": "DEN", "status": status,
                    "report_time": t19, "detail": "Ankle"}],
                    f"{status}.parquet")
                _, injuries, _ = sources.load_archive(
                    {"injury_report": path}, cutoff)
                injury = injuries[("g1", "12345")]
                forecast = model.forecast(
                    {"id": "12345", "team": "DEN", "nbaTeamId": "DEN"},
                    GAMES[0], [], {"pts": 1.0}, injury, n=8, seed=1)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["reasonCodes"], [status.upper()])


class PdfReportConflictTest(unittest.TestCase, _HistoryDbMixin):
    def test_cross_team_conflict_resolution_requires_team_identity(self):
        lal_out = row_line("Los Angeles Lakers", "Player, Test", "Out")
        den_available = row_line(
            "Denver Nuggets", "Player, Test", "Available")
        for label, lines in (("lal_first", [lal_out, den_available]),
                             ("den_first", [den_available, lal_out])):
            with self.subTest(order=label, identity=False):
                text = layout(*lines)
                _, reports = sources.parse_report(text, NAMES, GAMES)
                row = reports[("g1", "12345")]
                self.assertIsNone(row["status"])
                self.assertTrue(row["ambiguous"])
                self.assertEqual(
                    {c["status"] for c in row["ambiguousStatuses"]},
                    {"out", "available"})
                edition = sources.parse_report_edition(
                    text, NAMES, GAMES,
                    observed_at="2026-12-10T19:30:00+00:00",
                    observed_at_source="test")
                self.assertEqual(
                    [(r["status"], r["team"])
                     for r in edition["matchedReports"]],
                    [("Available", "DEN"), ("Out", "LAL")])
                self.assertEqual(
                    edition["listingConflicts"][0]["resolution"], "ambiguous")
                db = self.open_db()
                self.ingest(db, edition)
                resolved = history.status_as_of(
                    db, "2026-12-10T20:00:00+00:00")[
                        "statusIndex"]["g1|12345"]
                self.assertIsNone(resolved["status"])
                self.assertTrue(resolved["ambiguous"])
                self.assertNotEqual((resolved["status"], resolved["team"]),
                                    ("out", "LAL"))
            with self.subTest(order=label, identity=True):
                teams = {"12345": "DEN"}
                text = layout(*lines)
                _, reports = sources.parse_report(
                    text, NAMES, GAMES, player_teams=teams)
                row = reports[("g1", "12345")]
                self.assertEqual(row["status"], "Available")
                self.assertEqual(row["team"], "DEN")
                edition = sources.parse_report_edition(
                    text, NAMES, GAMES,
                    observed_at="2026-12-10T19:30:00+00:00",
                    observed_at_source="test", player_teams=teams)
                self.assertEqual(
                    [(r["status"], r["team"])
                     for r in edition["matchedReports"]],
                    [("Available", "DEN")])
                self.assertEqual(
                    edition["listingConflicts"][0]["resolution"],
                    "resolved_by_team_identity")
                db = self.open_db()
                self.ingest(db, edition)
                resolved = history.status_as_of(
                    db, "2026-12-10T20:00:00+00:00")[
                        "statusIndex"]["g1|12345"]
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["team"], "DEN")
                self.assertFalse(resolved["ambiguous"])

    def test_same_team_conflict_is_ambiguous_in_both_orders(self):
        out = row_line("Denver Nuggets", "Player, Test", "Out")
        available = row_line("Denver Nuggets", "Player, Test", "Available")
        outcomes = []
        for label, lines in (("out_first", [out, available]),
                             ("avail_first", [available, out])):
            text = layout(*lines)
            teams = {"12345": "DEN"}
            _, reports = sources.parse_report(
                text, NAMES, GAMES, player_teams=teams)
            row = reports[("g1", "12345")]
            self.assertIsNone(row["status"])
            self.assertTrue(row["ambiguous"])
            edition = sources.parse_report_edition(
                text, NAMES, GAMES,
                observed_at="2026-12-10T19:30:00+00:00",
                observed_at_source="test", player_teams=teams)
            self.assertEqual(
                sorted(r["status"] for r in edition["matchedReports"]),
                ["Available", "Out"])
            self.assertEqual(
                edition["listingConflicts"][0]["resolution"], "ambiguous")
            db = self.open_db()
            result = self.ingest(db, edition)
            snap = history.status_as_of(db, "2026-12-10T20:00:00+00:00")
            resolved = snap["statusIndex"]["g1|12345"]
            self.assertIsNone(resolved["status"])
            self.assertTrue(resolved["ambiguous"])
            self.assertEqual(resolved["team"], "DEN")
            self.assertEqual(snap["provenance"]["ambiguousStatusRows"], 1)
            self.assertEqual(
                {c["status"] for c in resolved["ambiguousStatuses"]},
                {"available", "out"})
            # Historical report rows keep both ambiguous candidates rather
            # than choosing or discarding one.
            rows = history.report_rows_as_of(
                db, "2026-12-10T20:00:00+00:00")
            self.assertEqual(
                sorted((item["status"], item["ambiguous"], item["cleared"])
                       for item in rows),
                [("Available", True, False), ("Out", True, False)])
            forecast = model.forecast(
                {"id": "12345", "team": "DEN", "nbaTeamId": "DEN"},
                GAMES[0], [], {"pts": 1.0}, row, n=8, seed=1)
            self.assertNotEqual(forecast["forecastBasis"],
                                "official_status_zero")
            self.assertEqual(forecast["availability"]["status"], "unknown")
            self.assertTrue(forecast["availability"]["ambiguous"])
            outcomes.append((result["editionId"], resolved["status"],
                             sorted(c["status"] for c in
                                    resolved["ambiguousStatuses"])))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_exact_duplicate_and_valid_clear_controls(self):
        row = row_line("Denver Nuggets", "Player, Test", "Out")
        text = layout(row, row)
        _, reports = sources.parse_report(text, NAMES, GAMES)
        self.assertEqual(reports[("g1", "12345")]["status"], "Out")
        self.assertFalse(reports[("g1", "12345")].get("ambiguous"))
        edition = sources.parse_report_edition(
            text, NAMES, GAMES, observed_at="2026-12-10T19:30:00+00:00",
            observed_at_source="test")
        self.assertEqual(len(edition["matchedReports"]), 1)
        self.assertEqual(edition["listingConflicts"], [])
        single = sources.parse_report_edition(
            layout(row), NAMES, GAMES,
            observed_at="2026-12-10T19:30:00+00:00", observed_at_source="test")
        self.assertEqual(edition["matchedReports"], single["matchedReports"])
        db = self.open_db()
        first = self.ingest(db, edition)
        repeat = self.ingest(db, edition)
        self.assertEqual(first["editionId"], repeat["editionId"])
        self.assertEqual(repeat["disposition"], "duplicate")
        self.assertEqual(history._count(db, "injury_report_editions"), 1)
        resolved = history.status_as_of(
            db, "2026-12-10T20:00:00+00:00")["statusIndex"]["g1|12345"]
        self.assertEqual(resolved["status"], "out")
        self.assertFalse(resolved["ambiguous"])
        # Genuine later confirmed no-injury submission clears the listing.
        clear_layout = layout(
            row_line("Denver Nuggets", "No injuries to report.", "",
                     date="12/11/2026"),
            title="12/10/26 04:00 PM")
        # Construct the no-injury line in the parser's recognised layout.
        clear_layout = layout(
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "No injuries to report.",
            "12/11/2026   07:00 (ET)   LAL@DEN   Los Angeles Lakers      "
            "No injuries to report.",
            title="12/10/26 04:00 PM")
        issued, reports = sources.parse_report(clear_layout, NAMES, GAMES)
        self.assertEqual(reports, {})
        edition2 = sources.parse_report_edition(
            clear_layout, NAMES, GAMES,
            observed_at="2026-12-10T22:00:00+00:00",
            observed_at_source="test")
        self.assertEqual(
            set(tuple(p) for p in edition2["submittedPairs"]),
            {("g1", "DEN"), ("g1", "LAL")})
        self.ingest(db, edition2)
        resolved = history.status_as_of(
            db, "2026-12-10T22:30:00+00:00")["statusIndex"]["g1|12345"]
        self.assertTrue(resolved["cleared"])
        self.assertEqual(resolved["status"], "not_listed")
        self.assertEqual(history._count(db, "injury_report_clears"), 1)

    def test_submission_conflicts_no_injuries_not_yet_and_listing_preserved(self):
        no_injuries = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "No injuries to report.")
        not_yet = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "Not Yet Submitted")
        explicit = row_line("Denver Nuggets", "Player, Other", "Out", "Knee")
        names = {"12345": "Test Player", "22222": "Other Player"}
        for label, lines in (("noinj_first", [no_injuries, not_yet]),
                             ("notyet_first", [not_yet, no_injuries])):
            text = layout(*lines)
            _, reports, submitted = sources.parse_report(
                text, names, GAMES, include_coverage=True)
            self.assertNotIn(("g1", "DEN"), submitted)
            edition = sources.parse_report_edition(
                text, names, GAMES,
                observed_at="2026-12-10T19:30:00+00:00",
                observed_at_source="test")
            slot = {s["team"]: s for s in edition["games"][0]["slots"]}["DEN"]
            self.assertEqual(slot["status"], "conflict")
            self.assertEqual(
                slot["ambiguousSlotStatuses"],
                ["not_yet_submitted", "submitted"])
            self.assertIn("team_both_submitted_and_not_yet",
                          {a["type"] for a in edition["anomalies"]})
        for label, lines in (("noinj_first", [no_injuries, explicit]),
                             ("listing_first", [explicit, no_injuries])):
            text = layout(*lines)
            _, reports, submitted = sources.parse_report(
                text, names, GAMES, include_coverage=True)
            self.assertNotIn(("g1", "DEN"), submitted)
            self.assertEqual(reports[("g1", "22222")]["status"], "Out")
            self.assertEqual(reports[("g1", "22222")]["team"], "DEN")
            edition = sources.parse_report_edition(
                text, names, GAMES,
                observed_at="2026-12-10T19:30:00+00:00",
                observed_at_source="test")
            slot = {s["team"]: s for s in edition["games"][0]["slots"]}["DEN"]
            self.assertEqual(slot["status"], "conflict")
            self.assertEqual(
                slot["ambiguousSlotStatuses"],
                ["explicit_listing", "no_injuries_declaration"])
            self.assertEqual(
                [r["status"] for r in edition["matchedReports"]], ["Out"])
            self.assertIn("team_no_injuries_and_explicit_listing",
                          {a["type"] for a in edition["anomalies"]})

    def test_direct_ingest_duplicate_matched_reports_canonical_hash(self):
        for label, statuses in (
                ("out_first", [("g1", "12345", "Out", "DEN"),
                               ("g1", "12345", "Available", "DEN")]),
                ("available_first", [("g1", "12345", "Available", "DEN"),
                                     ("g1", "12345", "Out", "DEN")])):
            edition = make_edition(
                "2026-12-10T19:00:00+00:00", statuses)
            identity = history.edition_identity(
                edition, observed_at="2026-12-10T19:05:00+00:00")
            db = self.open_db()
            result = self.ingest(db, edition)
            self.assertEqual(result["editionId"], identity["editionId"])
            resolved = history.status_as_of(
                db, "2026-12-10T20:00:00+00:00")["statusIndex"]["g1|12345"]
            self.assertIsNone(resolved["status"])
            self.assertTrue(resolved["ambiguous"])
            self.assertEqual(
                {c["status"] for c in resolved["ambiguousStatuses"]},
                {"available", "out"})
            if label == "out_first":
                reference_id = identity["editionId"]
                reference_db = db
            else:
                self.assertEqual(identity["editionId"], reference_id)
        # Exact repeated row collapses to the single-row content identity.
        single = make_edition(
            "2026-12-10T19:00:00+00:00",
            [("g1", "12345", "Out", "DEN")])
        repeated = make_edition(
            "2026-12-10T19:00:00+00:00",
            [("g1", "12345", "Out", "DEN"),
             ("g1", "12345", "Out", "DEN")])
        single_id = history.edition_identity(
            single, observed_at="2026-12-10T19:05:00+00:00")["editionId"]
        repeat_id = history.edition_identity(
            repeated, observed_at="2026-12-10T19:05:00+00:00")["editionId"]
        self.assertEqual(single_id, repeat_id)
        # Team identity resolves cross-team direct conflicts only when
        # supplied; same-team conflicts stay ambiguous.
        cross = [("g1", "12345", "Out", "LAL"),
                 ("g1", "12345", "Available", "DEN")]
        edition = make_edition("2026-12-10T19:00:00+00:00", cross)
        resolved_identity = history.edition_identity(
            edition, observed_at="2026-12-10T19:05:00+00:00",
            player_teams={"12345": "DEN"})
        db = self.open_db()
        self.ingest(db, edition, player_teams={"12345": "DEN"})
        resolved = history.status_as_of(
            db, "2026-12-10T20:00:00+00:00")["statusIndex"]["g1|12345"]
        self.assertEqual(resolved["status"], "available")
        self.assertEqual(resolved["team"], "DEN")
        self.assertFalse(resolved["ambiguous"])
        self.assertEqual(resolved["editionId"],
                         resolved_identity["editionId"])

    def test_direct_ingest_conflicting_slots_single_and_duplicate_games(self):
        meta = GAMES[0]
        pub = "2026-12-10T19:00:00+00:00"

        def edition_with_games(games, statuses=()):
            payload = make_edition(pub, statuses)
            payload["games"] = games
            return payload

        single_game = {
            "gameId": "g1", "date": "2026-12-11",
            "matchup": "LAL@DEN", "home": "DEN", "away": "LAL",
            "tipoff": "2026-12-11T00:30:00Z",
            "slots": [_slot("DEN", "LAL", "submitted"),
                      _slot("DEN", "LAL", "not_yet_submitted"),
                      _slot("LAL", "DEN", "submitted")],
        }
        duplicate_games = [
            {**single_game, "slots": [_slot("DEN", "LAL", "submitted"),
                                      _slot("LAL", "DEN", "submitted")]},
            {**single_game, "slots": [_slot("DEN", "LAL",
                                            "not_yet_submitted")]},
        ]
        shapes = [
            edition_with_games([single_game]),
            edition_with_games([{
                **single_game,
                "slots": list(reversed(single_game["slots"])),
            }]),
            edition_with_games(duplicate_games),
            edition_with_games(list(reversed(duplicate_games))),
        ]
        identities = {
            history.edition_identity(
                shape, observed_at="2026-12-10T19:05:00+00:00")["editionId"]
            for shape in shapes}
        self.assertEqual(len(identities), 1)
        team_outcomes = []
        for shape in shapes:
            db = self.open_db()
            self.ingest(db, make_edition(
                "2026-12-10T18:00:00+00:00",
                [("g1", "12345", "Out", "DEN")]))
            before = history.status_as_of(
                db, "2026-12-10T18:30:00+00:00")["statusIndex"]["g1|12345"]
            self.assertEqual(before["status"], "out")
            self.ingest(db, shape)
            snap = history.status_as_of(db, "2026-12-10T19:30:00+00:00")
            slot = snap["teamSubmissions"]["g1|DEN"]
            self.assertEqual(slot["status"], "conflict")
            self.assertTrue(slot["ambiguous"])
            self.assertFalse(slot["clearingEligible"])
            self.assertEqual(slot["ambiguousSlotStatuses"],
                             ["not_yet_submitted", "submitted"])
            after = snap["statusIndex"]["g1|12345"]
            self.assertEqual(after["status"], "out")
            self.assertFalse(after["cleared"])
            self.assertEqual(history._count(db, "injury_report_clears"), 0)
            team_outcomes.append((slot["status"], slot["ambiguousSlotStatuses"],
                                  after["status"]))
        self.assertEqual(len(set(map(str, team_outcomes))), 1)
        # Exact duplicate slots/games are idempotent and match a single row.
        duplicate_identical = [
            {**single_game, "slots": [_slot("LAL", "DEN", "submitted"),
                                      _slot("DEN", "LAL", "submitted")]},
            {**single_game, "slots": [_slot("DEN", "LAL", "submitted"),
                                      _slot("LAL", "DEN", "submitted")]},
        ]
        single_clean = edition_with_games([{
            **single_game, "slots": [_slot("LAL", "DEN", "submitted"),
                                     _slot("DEN", "LAL", "submitted")],
        }])
        self.assertEqual(
            history.edition_identity(
                edition_with_games(duplicate_identical),
                observed_at="2026-12-10T19:05:00+00:00")["editionId"],
            history.edition_identity(
                single_clean,
                observed_at="2026-12-10T19:05:00+00:00")["editionId"])
        db = self.open_db()
        first = self.ingest(db, edition_with_games(duplicate_identical))
        second = self.ingest(db, edition_with_games(duplicate_identical))
        self.assertEqual(first["status"], "created")
        self.assertEqual(second["status"], "duplicate")
        slot = history.team_submission_as_of(
            db, "g1", "DEN", "2026-12-10T19:30:00+00:00")
        self.assertEqual(slot["status"], "submitted")
        self.assertTrue(slot["clearingEligible"])
        self.assertFalse(slot["ambiguous"])

    def test_direct_ingest_clearance_blocked_by_typo_and_ambiguous_candidates(self):
        db = self.open_db()
        prior = make_edition(
            "2026-12-10T18:00:00+00:00",
            [("g1", "12345", "Out", "DEN")])
        self.ingest(db, prior)
        before = history.status_as_of(
            db, "2026-12-10T18:30:00+00:00")["statusIndex"]["g1|12345"]
        self.assertEqual(before["status"], "out")
        typo = make_edition(
            "2026-12-10T19:00:00+00:00", [],
            unmatched=[{
                "gameId": "g1", "team": "DEN", "rawPlayer": "Player, Tst",
                "status": "Out", "detail": "Ankle",
                "matchStatus": "unmatched"}])
        self.ingest(db, typo)
        after = history.status_as_of(
            db, "2026-12-10T19:30:00+00:00")["statusIndex"]["g1|12345"]
        self.assertEqual(after["status"], "out")
        self.assertFalse(after["cleared"])
        self.assertTrue(after["clearanceBlocked"])
        self.assertTrue(after["unresolvedContinuingListings"])
        self.assertEqual(history._count(db, "injury_report_clears"), 0)
        rows = history.report_rows_as_of(
            db, "2026-12-10T19:30:00+00:00")
        self.assertFalse(any(row.get("cleared") for row in rows))

        # Identical raw name now ambiguous across two directory players keeps
        # candidate IDs and never clears either plausible continuation.
        text = layout(row_line("Denver Nuggets", "Player, Test", "Out"))
        edition = sources.parse_report_edition(
            text, {"12345": "Test Player", "99999": "Test Player"}, GAMES,
            observed_at="2026-12-10T19:30:00+00:00",
            observed_at_source="test")
        self.assertEqual(
            edition["unmatchedStatusRows"][0]["matchStatus"], "ambiguous")
        self.assertEqual(
            sorted(edition["unmatchedStatusRows"][0]["matchedPlayerIds"]),
            ["12345", "99999"])
        db2 = self.open_db()
        self.ingest(db2, prior)
        self.ingest(db2, edition)
        statuses = history.status_as_of(
            db2, "2026-12-10T20:00:00+00:00")
        after2 = statuses["statusIndex"]["g1|12345"]
        self.assertEqual(after2["status"], "out")
        self.assertFalse(after2["cleared"])
        self.assertTrue(after2["clearanceBlocked"])
        self.assertNotIn("g1|99999", statuses["statusIndex"])
        unresolved = after2["unresolvedContinuingListings"]
        self.assertEqual(sorted(unresolved[0]["matchedPlayerIds"]),
                         ["12345", "99999"])
        self.assertEqual(history._count(db2, "injury_report_clears"), 0)

    def test_unrelated_unmatched_does_not_block_valid_clear(self):
        db = self.open_db()
        prior = make_edition(
            "2026-12-10T18:00:00+00:00",
            [("g1", "22222", "Out", "DEN", "Ankle")])
        self.ingest(db, prior)
        later = make_edition(
            "2026-12-10T19:00:00+00:00",
            [("g1", "12345", "Out", "DEN", "Knee")],
            unmatched=[{
                "gameId": "g1", "team": "DEN",
                "rawPlayer": "Stranger, Someone", "status": "Out",
                "detail": "Wrist", "matchStatus": "unmatched"}])
        # The explicit listing row uses a distinct rawPlayer for p1.
        later["matchedReports"][0]["rawPlayer"] = "Player, Test"
        self.ingest(db, later)
        statuses = history.status_as_of(
            db, "2026-12-10T19:30:00+00:00")["statusIndex"]
        self.assertEqual(statuses["g1|12345"]["status"], "out")
        self.assertFalse(statuses["g1|12345"]["cleared"])
        self.assertTrue(statuses["g1|22222"]["cleared"])
        self.assertEqual(statuses["g1|22222"]["status"], "not_listed")
        self.assertEqual(history._count(db, "injury_report_clears"), 1)


class _RefreshFixtureMixin:
    @staticmethod
    def _make_row(day, game, player, team, opponent):
        return {
            "game": game, "date": day, "player": player, "team": team,
            "opponent": opponent, "min": 30.0, "starter": True,
            "status": "played", "fga": 16, "fgm": 7, "fg3a": 5,
            "fg3m": 2, "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5, "ast": 4,
            "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0, "pts": 19,
        }

    def _seed_refresh_fixture(self, tmp):
        db = service.connect(Path(tmp) / "refresh.sqlite3")
        self.addCleanup(db.close)
        team_id, opponent_id = "1610612743", "1610612747"
        save_time = "2026-12-01T00:00:00+00:00"
        for i in range(16):
            day = (dt_mod.date(2026, 11, 1) +
                   dt_mod.timedelta(days=i * 2)).isoformat()
            game = f"h{i}"
            service._save_appearances(
                db, [self._make_row(day, game, "12345", team_id,
                                    opponent_id)], save_time)
            team_rows = []
            for team, opponent, off in ((team_id, opponent_id, 114.0),
                                        (opponent_id, team_id, 112.0)):
                team_rows.append({
                    "game": game, "date": day, "team": team,
                    "opponent": opponent, "pace": 100.0, "off_rating": off,
                    "def_rating": 108.0, "opp_tov_per100": 14.0,
                    "opp_misses_per100": 45.0, "opp_fta_per100": 20.0,
                })
            service._save_team_games(db, team_rows, save_time)
        nba_schedule = {
            "leagueSchedule": {
                "seasonYear": "2026-27",
                "gameDates": [
                    {"gameDate": "2026-12-05", "games": [{
                        "gameId": "0022600901",
                        "gameDateEst": "2026-12-05T00:00:00",
                        "gameDateTimeUTC": "2026-12-05T00:30:00Z",
                        "gameStatus": 3, "weekNumber": 8,
                        "homeTeam": {"teamId": int(team_id),
                                     "teamTricode": "DEN",
                                     "teamCity": "Denver",
                                     "teamName": "Nuggets"},
                        "awayTeam": {"teamId": int(opponent_id),
                                     "teamTricode": "LAL",
                                     "teamCity": "Los Angeles",
                                     "teamName": "Lakers"},
                    }]},
                    {"gameDate": "2026-12-11", "games": [{
                        "gameId": "0022600902",
                        "gameDateEst": "2026-12-11T00:00:00",
                        "gameDateTimeUTC": "2026-12-11T00:30:00Z",
                        "gameStatus": 1, "weekNumber": 8,
                        "homeTeam": {"teamId": int(team_id),
                                     "teamTricode": "DEN",
                                     "teamCity": "Denver",
                                     "teamName": "Nuggets"},
                        "awayTeam": {"teamId": int(opponent_id),
                                     "teamTricode": "LAL",
                                     "teamCity": "Los Angeles",
                                     "teamName": "Lakers"},
                    }]},
                ],
            },
        }
        service._put(db, "schedule",
                     [nba_schedule, "2026-12-10T17:00:00+00:00"])
        db.commit()
        fixture = {
            "settings": {
                "season": "2026", "name": "Frozen League",
                "scoring_settings": {
                    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0,
                    "blk": 2.0, "to": -1.0, "fg3m": 0.5, "oreb": 0.2,
                    "dreb": 0.8}},
            "rosters": [{"roster_id": "7", "owner_id": "owner1",
                         "players": ["sleeper1"], "starters": ["sleeper1"]}],
            "directory": {"sleeper1": {"full_name": "Test Player",
                                       "team": "DEN", "active": True}},
            "people": {"12345": {"id": "12345", "name": "Test Player",
                                 "team": "DEN"}},
            "bySleeper": {"sleeper1": "12345"},
            "coverage": "2026-12-01",
        }
        return db, fixture

    def _refresh(self, db, fixture, now_text, *, layout_text, names=None,
                 persist_failure=False):
        names = names or {"12345": "Test Player"}
        fitted = {
            "through": fixture["coverage"], "modelVersion": service.VERSION,
            "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
            "countStats": [], "boxScoreCountStats": [],
        }
        completed = mock.Mock(stdout=layout_text.encode("utf-8"))
        patches = [
            mock.patch.object(
                sources, "league_inputs",
                return_value=(fixture["settings"], fixture["rosters"],
                              fixture["directory"], "owner1")),
            mock.patch.object(sources, "player_directory",
                              return_value=names),
            mock.patch.object(sources, "build_identity",
                              return_value=(fixture["people"],
                                            fixture["bySleeper"])),
            mock.patch.object(calibration, "fit_release",
                              mock.Mock(return_value=fitted)),
            mock.patch.object(sources.subprocess, "run",
                              return_value=completed),
        ]
        if persist_failure:
            patches.append(mock.patch.object(
                history, "ingest_edition",
                side_effect=RuntimeError("fixture persistence failure")))
        pdf_path = Path(db.execute("PRAGMA database_list").fetchone()[2]).parent / "fake.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
        for patch in patches:
            patch.start()
        try:
            return service._refresh(
                db, "L", "tester", offline=True, archive_dir=None,
                pdf=str(pdf_path), roster="7", now=service.ts(now_text),
                retention_days=None)
        finally:
            for patch in reversed(patches):
                patch.stop()

    def _forecast_for(self, db, issued, player_id="12345"):
        row = db.execute(
            "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
            "AND issued=?", (issued,)).fetchone()
        self.assertIsNotNone(row)
        snapshot = service.unpack(row[0])
        forecasts = snapshot["forecasts"].get(player_id) or []
        self.assertTrue(forecasts)
        return forecasts[0], snapshot


class ServiceMergeAndRefreshTest(unittest.TestCase, _RefreshFixtureMixin):
    def test_latest_reports_equal_instant_orders_idempotence_and_precedence(self):
        key = ("g1", "12345")
        archive = {key: {
            "status": "Out", "team": "DEN", "detail": "Ankle",
            "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
            "statusPublishedAt": "2026-12-10T19:00:00+00:00"}}
        live = {key: {
            "status": "Available", "team": "DEN", "detail": "Ankle",
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": "2026-12-10T14:00:00-05:00"}}
        first = service._latest_reports(archive, live)
        second = service._latest_reports(live, archive)
        self.assertEqual(first, second)
        merged = first[key]
        self.assertIsNone(merged["status"])
        self.assertTrue(merged["ambiguous"])
        self.assertTrue(merged["sameTimeConflict"])
        self.assertEqual(
            merged["statusSource"],
            "AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS")
        self.assertEqual(
            {item["status"] for item in merged["ambiguousStatuses"]},
            {"available", "out"})
        self.assertEqual(merged["statusPublishedAt"],
                         "2026-12-10T19:00:00+00:00")
        for remerged in (
                service._latest_reports(first, live),
                service._latest_reports(first, archive),
                service._latest_reports(first, first),
                service._latest_reports(archive, first),
                service._latest_reports(second, archive),
                service._latest_reports(second, live)):
            self.assertIsNone(remerged[key]["status"])
            self.assertTrue(remerged[key]["ambiguous"])
            self.assertEqual(
                {item["status"]
                 for item in remerged[key]["ambiguousStatuses"]},
                {"available", "out"})
        self.assertEqual(archive[key]["status"], "Out")
        self.assertEqual(live[key]["status"], "Available")
        # Equivalent duplicates at the same instant collapse and prefer the
        # live official source provenance regardless of argument order.
        archive_out = {key: {
            "status": "Out", "team": "DEN", "detail": "Ankle",
            "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
            "statusPublishedAt": "2026-12-10T19:00:00+00:00"}}
        live_out = {key: {
            "status": "Out", "team": "DEN", "detail": "Ankle",
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": "2026-12-10T14:00:00-05:00"}}
        for merged_map in (
                service._latest_reports(archive_out, live_out),
                service._latest_reports(live_out, archive_out)):
            row = merged_map[key]
            self.assertEqual(row["status"], "Out")
            self.assertEqual(row["statusSource"], "NBA_INJURY_REPORT")
            self.assertFalse(row.get("ambiguous", False))
        # Legacy cached rows lack official authority at an equal instant.
        legacy_out = {key: {
            "status": "Out", "team": "DEN",
            "statusPublishedAt": "2026-12-10T19:00:00+00:00"}}
        live_available = {key: {
            "status": "Available", "team": "DEN",
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": "2026-12-10T19:00:00+00:00"}}
        for merged_map in (
                service._latest_reports(legacy_out, live_available),
                service._latest_reports(live_available, legacy_out)):
            self.assertEqual(merged_map[key]["status"], "Available")
            self.assertEqual(merged_map[key]["statusSource"],
                             "NBA_INJURY_REPORT")
        # Invalid cached timestamp never raises and cannot beat valid evidence.
        malformed = {key: {
            "status": "Out", "team": "DEN",
            "statusPublishedAt": "garbled"}}
        for merged_map in (
                service._latest_reports(malformed, live_available),
                service._latest_reports(live_available, malformed)):
            self.assertEqual(merged_map[key]["status"], "Available")
        # Strictly later report wins in either order.
        later = {key: {
            "status": "Questionable", "team": "DEN",
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": "2026-12-10T19:05:00+00:00"}}
        for merged_map in (
                service._latest_reports(live_out, later),
                service._latest_reports(later, live_out)):
            self.assertEqual(merged_map[key]["status"], "Questionable")

    def test_refresh_pdf_cross_team_and_same_team_ordering_parity(self):
        lal_out = row_line("Los Angeles Lakers", "Player, Test", "Out")
        den_avail = row_line("Denver Nuggets", "Player, Test", "Available")
        results = []
        for title, lines in (
                ("cross_lal_first", [lal_out, den_avail]),
                ("cross_den_first", [den_avail, lal_out])):
            with TemporaryDirectory(prefix="d34b-refresh-cross-") as tmp:
                db, fixture = self._seed_refresh_fixture(tmp)
                now = "2026-12-10T18:00:00+00:00"
                response = self._refresh(
                    db, fixture, now,
                    layout_text=layout(
                        *lines, title="12/10/26 01:00 PM"))
                forecast, _ = self._forecast_for(db, now)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                resolved = history.status_as_of(db, now)[
                    "statusIndex"].get("0022600902|12345")
                self.assertEqual(forecast["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(forecast["availability"]["status"],
                                 "Available")
                self.assertEqual(forecast["availability"]["team"], "DEN")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Available")
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["team"], "DEN")
                self.assertNotIn("LAL", {resolved.get("team")})
                results.append((forecast["availability"]["status"],
                                forecast["availability"]["team"],
                                forecast["forecastBasis"],
                                latest[("0022600902", "12345")]["status"],
                                resolved["status"], resolved["team"]))
        self.assertEqual(results[0], results[1])
        same_results = []
        den_out = row_line("Denver Nuggets", "Player, Test", "Out")
        for title, lines in (
                ("same_out_first", [den_out, den_avail]),
                ("same_avail_first", [den_avail, den_out])):
            with TemporaryDirectory(prefix="d34b-refresh-same-") as tmp:
                db, fixture = self._seed_refresh_fixture(tmp)
                now = "2026-12-10T18:00:00+00:00"
                self._refresh(
                    db, fixture, now,
                    layout_text=layout(
                        *lines, title="12/10/26 01:00 PM"))
                forecast, _ = self._forecast_for(db, now)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                resolved = history.status_as_of(db, now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(forecast["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(forecast["availability"]["status"],
                                 "unknown")
                self.assertTrue(forecast["availability"]["ambiguous"])
                self.assertIsNone(latest[("0022600902", "12345")]["status"])
                self.assertTrue(latest[("0022600902", "12345")]["ambiguous"])
                self.assertIsNone(resolved["status"])
                self.assertTrue(resolved["ambiguous"])
                self.assertEqual(
                    {item["status"] for item in resolved["ambiguousStatuses"]},
                    {"available", "out"})
                same_results.append((forecast["forecastBasis"],
                                     forecast["availability"]["status"],
                                     resolved["status"],
                                     resolved["ambiguous"]))
        self.assertEqual(same_results[0], same_results[1])
        # Valid Out control still yields the existing zero forecast.
        with TemporaryDirectory(prefix="d34b-refresh-out-") as tmp:
            db, fixture = self._seed_refresh_fixture(tmp)
            now = "2026-12-10T18:00:00+00:00"
            self._refresh(
                db, fixture, now,
                layout_text=layout(
                    den_out, title="12/10/26 01:00 PM"))
            forecast, _ = self._forecast_for(db, now)
            self.assertEqual(forecast["forecastBasis"],
                             "official_status_zero")
            self.assertEqual(forecast["availability"]["status"], "Out")

    def test_refresh_live_only_pdf_conflict_parity_matches_durable(self):
        lal_out = row_line("Los Angeles Lakers", "Player, Test", "Out")
        den_avail = row_line("Denver Nuggets", "Player, Test", "Available")
        den_out = row_line("Denver Nuggets", "Player, Test", "Out")
        cases = (
            ("cross", [lal_out, den_avail]),
            ("cross_reversed", [den_avail, lal_out]),
            ("same", [den_out, den_avail]),
            ("same_reversed", [den_avail, den_out]),
        )
        outcomes = {}
        for mode, persist_failure in (("durable", False), ("live_only", True)):
            for name, lines in cases:
                with TemporaryDirectory(prefix="d34b-refresh-liveonly-") as tmp:
                    db, fixture = self._seed_refresh_fixture(tmp)
                    now = "2026-12-10T18:00:00+00:00"
                    self._refresh(
                        db, fixture, now,
                        layout_text=layout(
                            *lines, title="12/10/26 01:00 PM"),
                        persist_failure=persist_failure)
                    forecast, _ = self._forecast_for(db, now)
                    latest = {(g, p): i for g, p, i in
                              history._get_input_value(db, "future_injuries")}
                    row = latest[("0022600902", "12345")]
                    self.assertEqual(
                        history._count(db, "injury_report_editions"),
                        0 if persist_failure else 1)
                    if persist_failure:
                        self.assertIsNone(history.status_as_of(db, now)[
                            "statusIndex"].get("0022600902|12345"))
                    outcomes[(mode, name)] = (
                        forecast["forecastBasis"],
                        forecast["availability"]["status"],
                        forecast["availability"].get("team"),
                        bool(forecast["availability"].get("ambiguous")),
                        row["status"], bool(row.get("ambiguous")))
        for mode in ("durable", "live_only"):
            self.assertEqual(outcomes[(mode, "cross")],
                             outcomes[(mode, "cross_reversed")])
            self.assertEqual(outcomes[(mode, "same")],
                             outcomes[(mode, "same_reversed")])
        for name in ("cross", "cross_reversed", "same", "same_reversed"):
            self.assertEqual(outcomes[("durable", name)],
                             outcomes[("live_only", name)])
        self.assertEqual(outcomes[("durable", "cross")][:3],
                         ("assumes_playing", "Available", "DEN"))
        self.assertEqual(outcomes[("durable", "same")][:4],
                         ("assumes_playing", "unknown", "DEN", True))

    def test_refresh_contradictory_submission_no_clear_durable_and_live_only(self):
        initial_out = row_line("Denver Nuggets", "Player, Test", "Out")
        no_injuries = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "No injuries to report.")
        not_yet = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "Not Yet Submitted")
        for label, lines in (("noinj_first", [no_injuries, not_yet]),
                             ("notyet_first", [not_yet, no_injuries])):
            for persist_failure in (False, True):
                with self.subTest(order=label, failure=persist_failure), \
                        TemporaryDirectory(prefix="d34b-refresh-sub-") as tmp:
                    db, fixture = self._seed_refresh_fixture(tmp)
                    self._refresh(
                        db, fixture, "2026-12-10T18:00:00+00:00",
                        layout_text=layout(
                            initial_out, title="12/10/26 01:00 PM"))
                    now = "2026-12-10T22:00:00+00:00"
                    self._refresh(
                        db, fixture, now,
                        layout_text=layout(
                            *lines, title="12/10/26 04:00 PM"),
                        persist_failure=persist_failure)
                    latest = {(g, p): i for g, p, i in
                              history._get_input_value(db, "future_injuries")}
                    row = latest[("0022600902", "12345")]
                    self.assertEqual(row["status"], "Out")
                    self.assertNotEqual(row["status"], "not_listed")
                    forecast, _ = self._forecast_for(db, now)
                    self.assertEqual(forecast["forecastBasis"],
                                     "official_status_zero")
                    self.assertEqual(history._count(
                        db, "injury_report_clears"), 0)
                    resolved = history.status_as_of(db, now)[
                        "statusIndex"].get("0022600902|12345")
                    self.assertEqual(resolved["status"], "out")
                    self.assertFalse(resolved["cleared"])

    def test_refresh_no_injuries_plus_listing_preserves_explicit_row(self):
        initial_out = row_line("Denver Nuggets", "Player, Test", "Out")
        no_injuries = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "No injuries to report.")
        explicit = row_line("Denver Nuggets", "Player, Other", "Out", "Knee")
        names = {"12345": "Test Player", "22222": "Other Player"}
        for label, lines in (("noinj_first", [no_injuries, explicit]),
                             ("listing_first", [explicit, no_injuries])):
            for persist_failure in (False, True):
                with self.subTest(order=label, failure=persist_failure), \
                        TemporaryDirectory(prefix="d34b-refresh-list-") as tmp:
                    db, fixture = self._seed_refresh_fixture(tmp)
                    self._refresh(
                        db, fixture, "2026-12-10T18:00:00+00:00",
                        layout_text=layout(
                            initial_out, title="12/10/26 01:00 PM"))
                    now = "2026-12-10T22:00:00+00:00"
                    response = self._refresh(
                        db, fixture, now,
                        layout_text=layout(
                            *lines, title="12/10/26 04:00 PM"),
                        names=names, persist_failure=persist_failure)
                    latest = {(g, p): i for g, p, i in
                              history._get_input_value(db, "future_injuries")}
                    self.assertEqual(
                        latest[("0022600902", "12345")]["status"], "Out")
                    self.assertEqual(
                        latest[("0022600902", "22222")]["status"], "Out")
                    self.assertIn(
                        ("0022600902", "22222"), latest)
                    self.assertEqual(history._count(
                        db, "injury_report_clears"), 0)
                    if not persist_failure:
                        edition = history._rows(
                            db, "SELECT * FROM injury_report_editions "
                                "ORDER BY published_at DESC LIMIT 1")[0]
                        content = history._edition_row_to_content(edition)
                        self.assertEqual(
                            [item["rawStatus"]
                             for item in content["statuses"]], ["Out"])
                        self.assertEqual(
                            content["statuses"][0]["playerId"], "22222")
                    resolved = history.status_as_of(db, now)[
                        "statusIndex"].get("0022600902|12345")
                    self.assertEqual(resolved["status"], "out")
                    self.assertFalse(resolved["cleared"])

    def test_refresh_unresolved_typo_and_ambiguous_directory_no_clear(self):
        initial_out = row_line("Denver Nuggets", "Player, Test", "Out")
        typo = row_line("Denver Nuggets", "Player, Tst", "Out", "Ankle")
        for persist_failure in (False, True):
            with self.subTest(typo=True, failure=persist_failure), \
                    TemporaryDirectory(prefix="d34b-refresh-typo-") as tmp:
                db, fixture = self._seed_refresh_fixture(tmp)
                self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout_text=layout(
                        initial_out, title="12/10/26 01:00 PM"))
                now = "2026-12-10T22:00:00+00:00"
                self._refresh(
                    db, fixture, now,
                    layout_text=layout(
                        typo, title="12/10/26 04:00 PM"),
                    persist_failure=persist_failure)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                forecast, _ = self._forecast_for(db, now)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(history._count(
                    db, "injury_report_clears"), 0)
                resolved = history.status_as_of(db, now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertFalse(resolved["cleared"])
                if not persist_failure:
                    self.assertTrue(resolved.get("clearanceBlocked"))
        for persist_failure in (False, True):
            names = {"12345": "Test Player", "99999": "Test Player"}
            with self.subTest(ambiguous_name=True,
                              failure=persist_failure), \
                    TemporaryDirectory(prefix="d34b-refresh-ambig-") as tmp:
                db, fixture = self._seed_refresh_fixture(tmp)
                self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout_text=layout(
                        initial_out, title="12/10/26 01:00 PM"))
                now = "2026-12-10T22:00:00+00:00"
                self._refresh(
                    db, fixture, now,
                    layout_text=layout(
                        initial_out, title="12/10/26 04:00 PM"),
                    names=names, persist_failure=persist_failure)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                self.assertNotIn(("0022600902", "99999"), latest)
                self.assertEqual(history._count(
                    db, "injury_report_clears"), 0)
                resolved = history.status_as_of(db, now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertFalse(resolved["cleared"])
                if not persist_failure:
                    self.assertTrue(resolved.get("clearanceBlocked"))
                    unresolved = (resolved.get("unresolvedContinuingListings")
                                  or [])
                    self.assertEqual(
                        unresolved[0]["matchedPlayerIds"],
                        ["12345", "99999"])


# Sleeper injuries

SECOND_GAME_ID = "0022600903"
TARGET = "2026-12-11"
SECOND_TARGET = "2026-12-13"
NOW = "2026-12-10T18:00:00+00:00"
TEAM_DEN = "1610612743"
TEAM_LAL = "1610612747"
TEAM_BOS = "1610612738"
VALID_NEWS = 1796920000000  # 2026-12-10T16:26:40+00:00


def _row(day, game, player="12345", team=TEAM_DEN, opp=TEAM_LAL):
    return {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": opp, "min": 30.0, "starter": True, "status": "played",
        "fga": 16, "fgm": 7, "fg3a": 5, "fg3m": 2, "fta": 4, "ftm": 3,
        "oreb": 1, "dreb": 5, "ast": 4, "stl": 1, "blk": 0, "tov": 2,
        "pf": 2, "tf": 0, "ff": 0, "pts": 19,
    }


def _schedule(*, include_second=False, second_week=9, first_home="DEN",
              first_away="LAL"):
    def game(game_id, date, tipoff, week, status, home, away,
             home_id, away_id, home_name, away_name):
        return {
            "gameId": game_id, "gameDateEst": f"{date}T00:00:00",
            "gameDateTimeUTC": tipoff, "gameStatus": status,
            "weekNumber": week,
            "homeTeam": {"teamId": int(home_id), "teamTricode": home,
                         "teamCity": home_name.split()[0],
                         "teamName": " ".join(home_name.split()[1:])},
            "awayTeam": {"teamId": int(away_id), "teamTricode": away,
                         "teamCity": away_name.split()[0],
                         "teamName": " ".join(away_name.split()[1:])},
        }

    dates = [
        {"gameDate": "2026-12-05", "games": [game(
            "0022600901", "2026-12-05", "2026-12-05T00:30:00Z", 8, 3,
            "DEN", "LAL", TEAM_DEN, TEAM_LAL,
            "Denver Nuggets", "Los Angeles Lakers")]},
        {"gameDate": TARGET, "games": [game(
            GAME_ID, TARGET, "2026-12-11T00:30:00Z", 8, 1,
            first_home, first_away,
            TEAM_DEN if first_home == "DEN" else TEAM_LAL,
            TEAM_DEN if first_away == "DEN" else TEAM_LAL,
            "Denver Nuggets" if first_home == "DEN" else "Los Angeles Lakers",
            "Denver Nuggets" if first_away == "DEN" else "Los Angeles Lakers")]},
    ]
    if include_second:
        dates.append({"gameDate": SECOND_TARGET, "games": [game(
            SECOND_GAME_ID, SECOND_TARGET, "2026-12-13T00:30:00Z",
            second_week, 1, "DEN", "LAL", TEAM_DEN, TEAM_LAL,
            "Denver Nuggets", "Los Angeles Lakers")]})
    return {"leagueSchedule": {
        "seasonYear": "2026-27", "gameDates": dates}}


def _layout(*, status="Out", title="12/10/26 01:00 PM", denver="row"):
    lines = [
        "                                         Injury Report: " + title,
        "Game Date    Game Time    Matchup   Team                        "
        "Player Name         Current Status   Reason",
        "12/11/2026   07:00 (ET)   LAL@DEN   Los Angeles Lakers         "
        "No injuries to report.",
    ]
    if denver == "row":
        lines.append(
            "                                    Denver Nuggets             "
            f"Player, Test        {status:<12}     Ankle")
    elif denver == "no_injuries":
        lines.append(
            "                                    Denver Nuggets             "
            "No injuries to report.")
    elif denver == "missing":
        pass
    else:
        raise AssertionError(f"unknown denver layout mode {denver!r}")
    return "\n".join(lines) + "\n"


def _directory(injury_status="Out", *, team="DEN", active=True,
               news_updated=VALID_NEWS, sleeper_id="sleeper1",
               extra=None, include_field=True):
    entry = {
        "full_name": "Test Player", "team": team, "active": active,
        "status": "ACT", "injury_body_part": "Ankle",
        "injury_notes": "synthetic note", "injury_start_date": "2026-12-09",
        "practice_participation": "LP", "practice_description": "limited",
        "news_updated": news_updated, "depth_chart_order": 1,
        "depth_chart_position": "PG",
    }
    if include_field:
        entry["injury_status"] = injury_status
    payload = {sleeper_id: entry}
    if extra:
        payload.update(extra)
    return payload


class SleeperInjuryAdapterTest(unittest.TestCase):
    def _adapter(self, directory, *, names=None, observed_at=NOW,
                 refresh_cutoff=NOW, fresh=True, people=None,
                 by_sleeper=None):
        names = names or {"12345": "Test Player"}
        if people is None or by_sleeper is None:
            people, by_sleeper = sources.build_identity(
                directory if isinstance(directory, dict) else {},
                names, {}, {TEAM_DEN: "DEN", TEAM_LAL: "LAL",
                            TEAM_BOS: "BOS"})
        return sources.sleeper_injuries(
            directory, people, by_sleeper, observed_at=observed_at,
            refresh_cutoff=refresh_cutoff, fresh=fresh)

    def test_adapter_returns_full_source_tagged_fields_and_converts_news(self):
        directory = _directory("  Out  ")
        people, by_sleeper = sources.build_identity(
            directory, {"12345": "Test Player"}, {}, {TEAM_DEN: "DEN"})
        result = sources.sleeper_injuries(
            directory, people, by_sleeper, observed_at=NOW,
            refresh_cutoff=NOW)
        self.assertTrue(result["usable"])
        self.assertEqual(result["source"], "SLEEPER")
        self.assertEqual(result["observedAt"],
                         "2026-12-10T18:00:00+00:00")
        row = result["players"]["12345"]
        self.assertEqual(row["sleeperId"], "sleeper1")
        self.assertEqual(row["playerId"], "12345")
        self.assertEqual(row["team"], "DEN")
        self.assertEqual(row["injury_status"], "  Out  ")
        self.assertEqual(row["injuryStatusRaw"], "  Out  ")
        self.assertEqual(row["status"], "ACT")
        self.assertEqual(row["normalizedStatus"], "out")
        self.assertTrue(row["gating"])
        self.assertTrue(row["primaryUsable"])
        self.assertEqual(row["injury_body_part"], "Ankle")
        self.assertEqual(row["injury_notes"], "synthetic note")
        self.assertEqual(row["injury_start_date"], "2026-12-09")
        self.assertEqual(row["practice_participation"], "LP")
        self.assertEqual(row["practice_description"], "limited")
        self.assertEqual(row["news_updated"],
                         "2026-12-10T16:26:40+00:00")
        self.assertEqual(row["newsUpdated"], row["news_updated"])
        self.assertEqual(row["depth_chart_order"], 1)
        self.assertEqual(row["depth_chart_position"], "PG")
        self.assertEqual(row["observedAt"], NOW)
        self.assertEqual(result["playerCount"], 1)
        self.assertEqual(result["matchedPlayerCount"], 1)
        self.assertIsNotNone(result["payloadSha256"])

    def test_status_normalization_matrix(self):
        cases = {
            "Out": ("out", True, True),
            "Doubtful": ("doubtful", True, True),
            "  oUt  ": ("out", True, True),
            "DOUBTFUL": ("doubtful", True, True),
            "GTD": ("gtd", False, True),
            "game-time decision": ("gtd", False, True),
            "DTD": ("dtd", False, True),
            "day-to-day": ("dtd", False, True),
            "Questionable": ("questionable", False, True),
            "Probable": ("probable", False, True),
            "Available": ("available", False, True),
            None: ("no_designation", False, True),
            "   ": ("no_designation", False, True),
            "Suspended": ("unknown", False, False),
            "IR": ("unknown", False, False),
            7: ("unknown", False, False),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                normalized, gating, recognized = (
                    sources.normalize_sleeper_injury_status(raw))
                self.assertEqual((normalized, gating, recognized), expected)
                self.assertNotEqual(normalized, "not_listed")

    def test_present_blank_no_designation_and_missing_field_payload(self):
        blank = _directory(None)
        result = self._adapter(blank)
        row = result["players"]["12345"]
        self.assertEqual(row["normalizedStatus"], "no_designation")
        self.assertTrue(row["primaryUsable"])
        self.assertFalse(row["gating"])
        self.assertNotEqual(row["status"], "not_listed")
        missing_entry = _directory(include_field=False)
        result = self._adapter(missing_entry)
        self.assertFalse(result["usable"])
        self.assertEqual(result["status"],
                         "unavailable_missing_injury_status_field")
        row = result["entries"][0]
        self.assertEqual(row["normalizedStatus"], "missing_field")
        self.assertFalse(row["primaryUsable"])
        self.assertEqual(row["reason"], "payload_missing_injury_status_field")

    def test_unknown_unmapped_inactive_and_invalid_payloads(self):
        unmapped = self._adapter(
            {"other": {"full_name": "Other Player", "team": "DEN",
                       "active": True, "injury_status": "Out"}},
            names={"12345": "Test Player"})
        self.assertEqual(unmapped["entries"][0]["reason"], "unmapped_player")
        self.assertFalse(unmapped["entries"][0]["primaryUsable"])
        self.assertEqual(unmapped["diagnostics"]["unmappedPlayers"], 1)
        inactive = self._adapter(_directory("Out", team=None, active=False))
        row = inactive["entries"][0]
        self.assertFalse(row["primaryUsable"])
        self.assertIn("no_team", row["diagnostics"])
        self.assertIn("inactive_or_off_roster", row["diagnostics"])
        unknown = self._adapter(_directory("Suspended"))
        row = unknown["entries"][0]
        self.assertEqual(row["normalizedStatus"], "unknown")
        self.assertFalse(row["primaryUsable"])
        self.assertEqual(row["reason"], "unknown_injury_status")
        not_mapping = self._adapter(["not", "a", "mapping"])
        self.assertFalse(not_mapping["usable"])
        self.assertEqual(not_mapping["status"], "unavailable_invalid_payload")
        empty = self._adapter({})
        self.assertTrue(empty["usable"])
        self.assertEqual(empty["players"], {})
        self.assertTrue(empty["diagnostics"]["emptyPayload"])

    def test_news_updated_and_observation_freshness_rules(self):
        missing_news = _directory("Out", news_updated=None)
        result = self._adapter(missing_news)
        self.assertTrue(result["players"]["12345"]["primaryUsable"])
        self.assertEqual(result["players"]["12345"]["newsUpdatedStatus"],
                         "missing")
        self.assertEqual(result["diagnostics"]["newsUpdatedMissing"], 1)
        malformed_news = _directory("Out", news_updated="not-a-timestamp")
        result = self._adapter(malformed_news)
        row = result["players"]["12345"]
        self.assertTrue(row["primaryUsable"])
        self.assertEqual(row["newsUpdatedStatus"], "malformed")
        self.assertIsNone(row["news_updated"])
        self.assertEqual(result["diagnostics"]["newsUpdatedMalformed"], 1)
        future_news = _directory(
            "Out", news_updated=1797000000000)  # 2026-12-11T14:40:00Z
        result = self._adapter(future_news)
        row = result["entries"][0]
        self.assertFalse(row["primaryUsable"])
        self.assertEqual(row["reason"], "news_updated_after_cutoff")
        # Observation exactly at cutoff is accepted; after cutoff is not.
        at_cutoff = self._adapter(_directory("Out"), observed_at=NOW)
        self.assertTrue(at_cutoff["usable"])
        after_cutoff = self._adapter(
            _directory("Out"), observed_at="2026-12-10T18:00:01+00:00")
        self.assertFalse(after_cutoff["usable"])
        self.assertEqual(after_cutoff["status"],
                         "unavailable_observed_after_cutoff")
        invalid_observed = self._adapter(_directory("Out"),
                                         observed_at="garbled")
        self.assertFalse(invalid_observed["usable"])
        self.assertEqual(invalid_observed["status"],
                         "unavailable_invalid_observation_time")
        not_fresh = self._adapter(_directory("Out"), fresh=False)
        self.assertFalse(not_fresh["usable"])
        self.assertEqual(not_fresh["status"], "unavailable_not_fresh")


class D36RefreshTest(unittest.TestCase):
    def _seed(self, db, *, schedule=None, players=None):
        schedule = schedule or _schedule()
        save_time = "2026-12-01T00:00:00+00:00"
        players = players or [("12345", TEAM_DEN)]
        for index in range(16):
            day = (dt.date(2026, 11, 8)
                   + dt.timedelta(days=index * 2)).isoformat()
            game = f"h{index}"
            for pid, team in players:
                opponent = TEAM_LAL if team == TEAM_DEN else TEAM_DEN
                if team not in {TEAM_DEN, TEAM_LAL}:
                    opponent = TEAM_DEN
                service._save_appearances(
                    db, [_row(day, game, pid, team, opponent)], save_time)
            team_rows = []
            for team, opponent, off in ((TEAM_DEN, TEAM_LAL, 114.0),
                                        (TEAM_LAL, TEAM_DEN, 112.0)):
                team_rows.append({
                    "game": game, "date": day, "team": team,
                    "opponent": opponent, "pace": 100.0, "off_rating": off,
                    "def_rating": 108.0, "opp_tov_per100": 14.0,
                    "opp_misses_per100": 45.0, "opp_fta_per100": 20.0,
                })
            service._save_team_games(db, team_rows, save_time)
        service._put(db, "schedule", [
            schedule, "2026-12-10T17:00:00+00:00"])
        db.commit()
        return schedule

    def _refresh(self, db, tmp, *, directory, names=None, schedule=None,
                 now=NOW, layout=None, pdf_fail=False, league_inputs_error=False,
                 extra_patches=(), offline=False):
        """Run the public refresh entry point with controlled source seams."""
        tmp = Path(tmp)
        empty_archive = tmp / "empty_archive"
        empty_archive.mkdir(exist_ok=True)
        schedule = schedule if schedule is not None else _schedule()
        names = names or {"12345": "Test Player"}
        settings = {
            "season": "2026", "name": "Frozen League",
            "scoring_settings": {
                "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0,
                "blk": 2.0, "to": -1.0, "fg3m": 0.5, "oreb": 0.2,
                "dreb": 0.8,
            },
        }
        rosters = [{
            "roster_id": "7", "owner_id": "owner1",
            "players": ["sleeper1"], "starters": ["sleeper1"],
        }]
        fitted = {
            "through": "2026-12-01", "modelVersion": service.VERSION,
            "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
            "countStats": [], "boxScoreCountStats": [],
        }
        pdf_path = None
        if not pdf_fail:
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 synthetic report bytes")

        def http_json(url):
            if "scheduleLeagueV2_1" in str(url):
                return schedule
            raise OSError("synthetic network disabled")

        patches = [
            mock.patch.object(service, "clock_now", return_value=service.ts(now)),
            mock.patch.object(sources, "player_directory",
                              return_value=names),
            mock.patch.object(sources, "http_json", side_effect=http_json),
            mock.patch.object(calibration, "fit_release",
                              return_value=fitted),
            mock.patch.object(
                service, "_catch_up_finals",
                return_value={"status": "not_needed", "pending": 0}),
        ]
        if league_inputs_error:
            patches.extend([
                mock.patch.object(
                    sources, "league_inputs",
                    side_effect=OSError("synthetic Sleeper fetch failed")),
                mock.patch.object(
                    sources, "saved_inputs",
                    return_value=(settings, rosters, {}, "owner1")),
            ])
        else:
            patches.append(mock.patch.object(
                sources, "league_inputs",
                return_value=(settings, rosters, directory, "owner1")))
        if pdf_fail:
            patches.append(mock.patch.object(
                sources, "latest_injuries",
                side_effect=OSError("synthetic PDF unavailable")))
        else:
            completed = mock.Mock(
                stdout=(layout if layout is not None
                        else _layout()).encode("utf-8"))
            patches.append(mock.patch.object(
                sources.subprocess, "run", return_value=completed))
        patches.extend(extra_patches)
        from contextlib import ExitStack
        with ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            response = service.refresh(
                db, "L", "tester", offline=offline,
                archive_dir=(None if offline else empty_archive),
                pdf=(str(pdf_path) if pdf_path is not None else None),
                roster="7", now=service.ts(now), retention_days=None)
        return response

    def _snapshot(self, db, issued=NOW):
        return service.snapshot(db, "L", "7", as_of=issued)

    def _forecast(self, snapshot, pid="12345", game_id=GAME_ID):
        for row in snapshot["forecasts"].get(pid) or []:
            if row["gameId"] == game_id:
                return row
        self.fail(f"forecast for {pid}/{game_id} missing")

    def test_a_fresh_sleeper_out_gates_with_pdf_agree_conflict_or_unavailable(self):
        scenarios = [
            ("agree", _layout(status="Out", denver="row"), "agrees", "Out",
             "NBA_INJURY_REPORT", False),
            ("pdf_available", _layout(status="Available", denver="row"),
             "conflict", "Available", "NBA_INJURY_REPORT", True),
            ("pdf_no_injuries", _layout(denver="no_injuries"),
             "conflict", None, None, True),
            ("pdf_missing_denver", _layout(denver="missing"),
             "conflict", None, None, True),
            ("pdf_unavailable", None, "secondary_unavailable", None, None,
             False),
        ]
        for label, layout, comparison, pdf_raw, pdf_source, conflict in scenarios:
            with self.subTest(label=label), TemporaryDirectory(
                    prefix="d36-a-") as tmp:
                tmp = Path(tmp)
                db = service.connect(tmp / "refresh.sqlite3")
                try:
                    schedule = self._seed(db)
                    response = self._refresh(
                        db, tmp, directory=_directory("Out"),
                        schedule=schedule, layout=layout,
                        pdf_fail=layout is None)
                    snapshot = self._snapshot(db)
                    forecast = self._forecast(snapshot)
                    availability = forecast["availability"]
                    self.assertEqual(forecast["forecastBasis"],
                                     "official_status_zero")
                    self.assertEqual(availability["status"], "out")
                    self.assertEqual(availability["statusRaw"], "Out")
                    self.assertEqual(availability["statusSource"], "SLEEPER")
                    self.assertEqual(availability["source"], "SLEEPER")
                    self.assertEqual(availability["sourceAuthority"],
                                     "SLEEPER_LIVE_PLAYER_DIRECTORY")
                    self.assertFalse(
                        availability["officialEditionAuthority"])
                    self.assertEqual(availability["observedAt"], NOW)
                    self.assertEqual(availability["pdfComparison"],
                                     comparison)
                    self.assertEqual(bool(availability["conflict"]),
                                     conflict)
                    self.assertEqual(availability["pdfStatusRaw"], pdf_raw)
                    self.assertEqual(availability["pdfStatusSource"],
                                     pdf_source)
                    source = snapshot["sources"]["injuries"]
                    self.assertTrue(source["primary"]["available"])
                    self.assertEqual(source["primary"]["selectedCount"], 1)
                    self.assertEqual(
                        source["comparisons"][0]["comparison"], comparison)
                    self.assertEqual(
                        source["comparisons"][0]["pdfRawStatus"], pdf_raw)
                    if conflict:
                        self.assertEqual(
                            source["comparisonCounts"]["conflict"], 1)
                    else:
                        self.assertEqual(
                            source["comparisonCounts"]["conflict"], 0)
                    # PDF secondary remains parsed, ingested and inspectable.
                    if layout is not None:
                        self.assertEqual(
                            service.injury_report_history._count(
                                db, "injury_report_editions"), 1)
                    else:
                        self.assertFalse(source["secondary"]["available"])
                finally:
                    db.close()

    def test_a_non_gating_sleeper_conflicts_with_pdf_out_and_pdf_remains_durable(self):
        cases = [
            ("no_designation", None, "no_designation", "Out"),
            ("GTD", "gtd", "gtd", "Doubtful"),
            ("DTD", "dtd", "dtd", "Out"),
            ("Available", "available", "available", "Out"),
        ]
        for label, raw, expected, pdf_status in cases:
            with self.subTest(raw=label), TemporaryDirectory(
                    prefix="d36-conflict-") as tmp:
                tmp = Path(tmp)
                db = service.connect(tmp / "refresh.sqlite3")
                try:
                    schedule = self._seed(db)
                    self._refresh(
                        db, tmp, directory=_directory(raw),
                        schedule=schedule,
                        layout=_layout(status=pdf_status))
                    snapshot = self._snapshot(db)
                    forecast = self._forecast(snapshot)
                    self.assertNotEqual(forecast["forecastBasis"],
                                        "official_status_zero")
                    self.assertEqual(forecast["forecastBasis"],
                                     "assumes_playing")
                    availability = forecast["availability"]
                    self.assertEqual(availability["status"], expected)
                    self.assertEqual(availability["statusSource"], "SLEEPER")
                    self.assertTrue(availability["conflict"])
                    self.assertEqual(availability["pdfComparison"], "conflict")
                    self.assertEqual(availability["pdfStatusRaw"], pdf_status)
                    self.assertEqual(availability["pdfStatusSource"],
                                     "NBA_INJURY_REPORT")
                    source = snapshot["sources"]["injuries"]
                    self.assertEqual(
                        source["comparisonCounts"]["conflict"], 1)
                    # Official PDF edition persisted and strict history sees
                    # only the official PDF Out/Doubtful status.
                    self.assertEqual(
                        service.injury_report_history._count(
                            db, "injury_report_editions"), 1)
                    resolved = service.injury_report_history.status_as_of(
                        db, NOW)
                    self.assertEqual(
                        resolved["statusIndex"][f"{GAME_ID}|12345"]["status"],
                        pdf_status.casefold())
                    index = replay_origin.EvidenceIndex(db)
                    evidence = index.evidence(
                        NOW, policy="strict", include_team=True,
                        include_role_events=True, include_injuries=True,
                        scoring_weights=snapshot["scoringWeights"],
                        scoring_provenance="test_explicit",
                        model_version=service.VERSION,
                        calibration_mode="none", include_schedule=True,
                        league="L", season="2026")
                    strict_injury = evidence["injuries"][(GAME_ID, "12345")]
                    self.assertEqual(
                        strict_injury["source"], "NBA_INJURY_REPORT")
                    self.assertEqual(
                        strict_injury["status"], pdf_status.casefold())
                    self.assertNotEqual(
                        strict_injury.get("statusSource"), "SLEEPER")
                finally:
                    db.close()

    def test_b_unknown_missing_field_and_stale_cache_fall_through_to_pdf(self):
        with TemporaryDirectory(prefix="d36-fall-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                # Unrecognized status falls through to PDF Out.
                self._refresh(
                    db, tmp, directory=_directory("Suspended"),
                    schedule=schedule, layout=_layout(status="Out"))
                forecast = self._forecast(self._snapshot(db))
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(
                    self._snapshot(db)["sources"]["injuries"]["primary"]
                    ["counts"]["selected"], 0)
                # Entire payload missing the injury_status field falls through.
                now = "2026-12-10T19:00:00+00:00"
                self._refresh(
                    db, tmp,
                    directory=_directory(include_field=False),
                    schedule=schedule, layout=_layout(
                        title="12/10/26 02:00 PM", status="Out"),
                    now=now)
                forecast = self._forecast(self._snapshot(db, now))
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                primary = self._snapshot(db, now)["sources"]["injuries"][
                    "primary"]
                self.assertFalse(primary["available"])
                self.assertEqual(primary["status"],
                                 "unavailable_missing_injury_status_field")
                # Stale cached Sleeper directory is never a fresh primary.
                stale_now = "2026-12-10T20:00:00+00:00"
                cache_entry = [
                    {
                        "season": "2026", "name": "Frozen League",
                        "scoring_settings": {
                            "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0,
                            "blk": 2.0, "to": -1.0, "fg3m": 0.5,
                            "oreb": 0.2, "dreb": 0.8},
                    },
                    [{"roster_id": "7", "owner_id": "owner1",
                      "players": ["sleeper1"], "starters": ["sleeper1"]}],
                    _directory("Out"), "owner1", NOW,
                ]
                service._put(db, "sleeper:L:tester", cache_entry)
                db.commit()
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(
                        title="12/10/26 03:00 PM", status="Out"),
                    now=stale_now, league_inputs_error=True)
                snapshot = self._snapshot(db, stale_now)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                self.assertNotEqual(forecast["availability"]["statusSource"],
                                    "SLEEPER")
                source = snapshot["sources"]["injuries"]
                self.assertEqual(snapshot["sources"]["sleeper"]["status"],
                                 "stale")
                self.assertFalse(source["primary"]["available"])
                self.assertEqual(source["primary"]["status"],
                                 "unavailable_stale_cached_directory")
            finally:
                db.close()

    def test_c_pdf_secondary_works_without_sleeper_and_both_missing_is_unknown(self):
        with TemporaryDirectory(prefix="d36-nosleeper-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                # Fresh Sleeper unavailable payload -> PDF Out still gates.
                self._refresh(
                    db, tmp, directory=["not", "a", "mapping"],
                    schedule=schedule, layout=_layout(status="Out"))
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                source = snapshot["sources"]["injuries"]
                self.assertFalse(source["primary"]["available"])
                self.assertEqual(source["primary"]["status"],
                                 "unavailable_invalid_payload")
                self.assertTrue(source["secondary"]["available"])
            finally:
                db.close()
        # Neither source usable on a fresh database -> assumes playing with
        # explicit provenance rather than crashing.
        with TemporaryDirectory(prefix="d36-bothmissing-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp, directory=["not", "a", "mapping"],
                    schedule=schedule, pdf_fail=True)
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "assumes_playing")
                availability = forecast["availability"]
                self.assertEqual(availability["status"], "unknown")
                self.assertEqual(availability["statusSource"], "UNKNOWN")
                self.assertIsNone(availability["statusRaw"])
                self.assertFalse(availability["conflict"])
                source = snapshot["sources"]["injuries"]
                self.assertFalse(source["primary"]["available"])
                self.assertFalse(source["secondary"]["available"])
            finally:
                db.close()

    def test_d_two_upcoming_games_only_first_gets_sleeper_status(self):
        with TemporaryDirectory(prefix="d36-horizon-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(
                    db, schedule=_schedule(include_second=True))
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(denver="no_injuries"))
                snapshot = self._snapshot(db)
                first = self._forecast(snapshot, game_id=GAME_ID)
                second = self._forecast(snapshot,
                                        game_id=SECOND_GAME_ID)
                self.assertEqual(first["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(first["availability"]["statusSource"],
                                 "SLEEPER")
                self.assertEqual(second["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(second["availability"]["status"], "unknown")
                self.assertEqual(second["availability"]["statusSource"],
                                 "UNKNOWN")
                source = snapshot["sources"]["injuries"]
                self.assertEqual(source["primary"]["selectedCount"], 1)
                self.assertEqual(source["comparisonCounts"]["conflict"], 1)
                self.assertIsNone(source["comparisons"][0]["pdfRawStatus"])
            finally:
                db.close()

    def test_d_team_identity_trade_and_ineligible_players_use_pdf_or_unknown(self):
        with TemporaryDirectory(prefix="d36-team-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                # Trade: current verified Sleeper team LAL takes the LAL side
                # of DEN vs LAL; history rows remain DEN but identity uses the
                # current Sleeper team.
                schedule = self._seed(db, schedule=_schedule())
                self._refresh(
                    db, tmp, directory=_directory("Out", team="LAL"),
                    schedule=schedule, layout=_layout(denver="no_injuries"))
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "SLEEPER")
                self.assertEqual(forecast["availability"]["team"], "LAL")
                # Unmapped player is not primary-gated and falls to PDF.
                now = "2026-12-10T19:00:00+00:00"
                unmapped_directory = {
                    "sleeper1": {
                        "full_name": "Unknown Rookie", "team": "DEN",
                        "active": True, "status": "ACT",
                        "injury_status": "Out",
                        "news_updated": VALID_NEWS,
                    },
                    "sleeper2": {
                        "full_name": "Test Player", "team": "DEN",
                        "active": True, "status": "ACT",
                        "news_updated": VALID_NEWS,
                    },
                }
                self._refresh(
                    db, tmp, directory=unmapped_directory, schedule=schedule,
                    layout=_layout(title="12/10/26 02:00 PM", status="Out"),
                    now=now)
                snapshot = self._snapshot(db, now)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                source = snapshot["sources"]["injuries"]
                self.assertEqual(source["primary"]["adapter"][
                    "unmappedPlayers"], 1)
                # Direct selection helper: wrong team / unverified identity.
                adapter = sources.sleeper_injuries(
                    _directory("Out"), {
                        "12345": {"id": "12345", "name": "Test Player",
                                  "team": "DEN",
                                  "teamSource": "sleeper_player_directory"}},
                    {"sleeper1": "12345"}, observed_at=NOW,
                    refresh_cutoff=NOW)
                selection = service._sleeper_primary_selection(
                    adapter,
                    people={"12345": {"id": "12345", "name": "Test Player",
                                      "team": "BOS"}},
                    team_ids={"DEN": TEAM_DEN, "LAL": TEAM_LAL,
                              "BOS": TEAM_BOS},
                    future_games=[{
                        "id": GAME_ID, "home": "DEN", "away": "LAL",
                        "status": 1,
                        "tipoff": "2026-12-11T00:30:00+00:00"}],
                    now=service.ts(NOW), known_teams={"DEN", "LAL", "BOS"})
                self.assertEqual(selection["selected"], {})
                self.assertEqual(
                    selection["diagnostics"]["excluded"][0]["reason"],
                    "team_mapping_mismatch")
                no_identity = service._sleeper_primary_selection(
                    adapter,
                    people={"12345": {"id": "12345", "team": "DEN"}},
                    team_ids={},
                    future_games=[{
                        "id": GAME_ID, "home": "DEN", "away": "LAL",
                        "status": 1,
                        "tipoff": "2026-12-11T00:30:00+00:00"}],
                    now=service.ts(NOW), known_teams={"DEN"})
                self.assertEqual(no_identity["selected"], {})
                self.assertEqual(
                    no_identity["diagnostics"]["excluded"][0]["reason"],
                    "unverified_team_identity")
            finally:
                db.close()

    def test_e_news_updated_after_cutoff_blocks_primary_and_malformed_is_diagnosed(self):
        with TemporaryDirectory(prefix="d36-cutoff-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp,
                    directory=_directory(
                        "Out", news_updated=1797000000000),
                    schedule=schedule, layout=_layout(status="Out"))
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                source = snapshot["sources"]["injuries"]
                self.assertEqual(source["primary"]["selectedCount"], 0)
                self.assertEqual(
                    source["primary"]["excluded"][0]["reason"],
                    "news_updated_after_cutoff")
                # Malformed news_updated is diagnosed metadata only; the valid
                # designation still gates (documented contract interpretation).
                now = "2026-12-10T19:00:00+00:00"
                self._refresh(
                    db, tmp,
                    directory=_directory(
                        "Out", news_updated="garbled"),
                    schedule=schedule,
                    layout=_layout(title="12/10/26 02:00 PM",
                                   denver="no_injuries"),
                    now=now)
                snapshot = self._snapshot(db, now)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "SLEEPER")
                self.assertEqual(
                    forecast["availability"]["newsUpdatedStatus"],
                    "malformed")
                self.assertEqual(
                    snapshot["sources"]["injuries"]["primary"]["adapter"]
                    ["newsUpdatedMalformed"], 1)
            finally:
                db.close()

    def test_f_snapshot_persistence_append_only_idempotent_and_failure_live_only(self):
        with TemporaryDirectory(prefix="d36-persist-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(status="Out"))
                first_rows = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertEqual(len(first_rows), 1)
                first_body = first_rows[0]["body"]
                self.assertEqual(first_rows[0]["source"], "SLEEPER")
                self.assertEqual(first_body["observedAt"], NOW)
                self.assertEqual(len(first_body["rows"]), 1)
                row = first_body["rows"][0]
                self.assertEqual(row["playerId"], "12345")
                self.assertEqual(row["gameId"], GAME_ID)
                self.assertEqual(row["status"], "out")
                self.assertEqual(row["statusRaw"], "Out")
                self.assertEqual(row["observedAt"], NOW)
                self.assertEqual(
                    service.sleeper_injury_snapshots(
                        db, league="L", roster="7",
                        as_of="2026-12-10T17:00:00+00:00"), [])
                # A repeat at the same issue timestamp preserves earlier rows
                # and appends by observation identity when the existing PDF
                # duplicate-diagnostic revision rule allocates a new issue
                # timestamp (append-only, never rewriting earlier rows).
                first_snapshots = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(status="Out"))
                rows_after_repeat = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertGreaterEqual(len(rows_after_repeat), 1)
                self.assertEqual(rows_after_repeat[0]["body"], first_body)
                self.assertTrue(all(
                    row["payloadSha256"] == first_body["payloadSha256"]
                    for row in rows_after_repeat))
                snapshots_after = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                self.assertEqual(snapshots_after[:len(first_snapshots)],
                                 first_snapshots)
                latest_forecast = self._forecast(self._snapshot(db))
                self.assertEqual(latest_forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(
                    latest_forecast["availability"]["statusSource"],
                    "SLEEPER")
                rows_before_later = len(rows_after_repeat)
                # A later observation appends without rewriting earlier rows.
                later = "2026-12-10T18:30:00+00:00"
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule,
                    layout=_layout(title="12/10/26 01:30 PM", status="Out"),
                    now=later)
                rows = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertEqual(len(rows), rows_before_later + 1)
                self.assertEqual(rows[0]["body"], first_body)
                self.assertEqual(rows[-1]["observedAt"], later)
                self.assertEqual(
                    service.sleeper_injury_snapshots(
                        db, league="L", roster="7",
                        as_of=NOW)[0]["body"], first_body)
                # Persistence failure still publishes a live-only Sleeper zero.
                later2 = "2026-12-10T19:00:00+00:00"
                rows_before_failure = len(rows)
                with mock.patch.object(
                        service, "_persist_sleeper_injury_snapshot",
                        side_effect=RuntimeError("synthetic snapshot write fail")):
                    self._refresh(
                        db, tmp, directory=_directory("Out"),
                        schedule=schedule,
                        layout=_layout(title="12/10/26 02:00 PM",
                                       status="Out"),
                        now=later2)
                snapshot = self._snapshot(db, later2)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                availability = forecast["availability"]
                self.assertEqual(availability["statusSource"], "SLEEPER")
                self.assertTrue(availability["liveOnly"])
                self.assertEqual(availability["snapshotPersistence"],
                                 "live_only")
                source = snapshot["sources"]["injuries"]
                self.assertTrue(source["sleeper"]["liveOnly"])
                self.assertFalse(source["sleeper"]["persisted"])
                self.assertEqual(
                    source["primary"]["persistence"]["liveOnlyReason"],
                    "snapshot_persistence_failed")
                self.assertIn("synthetic snapshot write fail",
                              source["primary"]["persistence"]["error"])
                self.assertEqual(len(service.sleeper_injury_snapshots(
                    db, league="L", roster="7")), rows_before_failure)
                # Strict replay never uses live-only or persisted Sleeper rows.
                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    later2, policy="strict", include_team=True,
                    include_role_events=True, include_injuries=True,
                    scoring_weights=snapshot["scoringWeights"],
                    scoring_provenance="test_explicit",
                    model_version=service.VERSION, calibration_mode="none",
                    include_schedule=True, league="L", season="2026")
                strict_injury = evidence["injuries"].get((GAME_ID, "12345"))
                self.assertIsNotNone(strict_injury)
                self.assertEqual(strict_injury["source"],
                                 "NBA_INJURY_REPORT")
                self.assertNotEqual(strict_injury.get("statusSource"),
                                    "SLEEPER")
            finally:
                db.close()

    def test_f_identical_repeat_payload_is_idempotent_and_preserves_snapshot(self):
        with TemporaryDirectory(prefix="d36-idem-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, pdf_fail=True)
                first_snapshots = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                first_sleeper = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertEqual(len(first_snapshots), 1)
                self.assertEqual(len(first_sleeper), 1)
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, pdf_fail=True)
                second_snapshots = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                second_sleeper = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertEqual(second_snapshots, first_snapshots)
                self.assertEqual(len(second_sleeper), 1)
                self.assertEqual(second_sleeper[0]["body"],
                                 first_sleeper[0]["body"])
            finally:
                db.close()

    def test_f_lookup_is_read_only_and_sees_same_selected_source(self):
        with TemporaryDirectory(prefix="d36-lookup-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(status="Out"))
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                expected_availability = forecast["availability"]
                counts_before = {
                    table: service.injury_report_history._count(db, table)
                    for table in ("injury_report_editions",
                                  "injury_report_edition_observations")
                }
                counts_before["snapshots"] = db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0]
                counts_before["sleeper_injury_snapshots"] = db.execute(
                    "SELECT COUNT(*) FROM sleeper_injury_snapshots"
                ).fetchone()[0]
                counts_before["inputs"] = db.execute(
                    "SELECT COUNT(*) FROM inputs").fetchone()[0]
                with mock.patch.object(
                        sources, "league_inputs",
                        side_effect=AssertionError("no fetch")), \
                        mock.patch.object(
                            sources, "http_json",
                            side_effect=AssertionError("no fetch")), \
                        mock.patch.object(
                            sources, "http_bytes",
                            side_effect=AssertionError("no fetch")):
                    player = service.player_view(snapshot, "12345")
                    roster = service.roster_view(snapshot)
                    searched = service.search(snapshot, "Test")
                self.assertEqual(
                    player["games"][0]["availability"]["statusSource"],
                    "SLEEPER")
                self.assertEqual(
                    player["games"][0]["availability"]["status"],
                    expected_availability["status"])
                roster_player = next(
                    row for row in roster["players"]
                    if row.get("playerId") == "12345")
                self.assertEqual(
                    roster_player["games"][0]["availability"]["statusSource"],
                    "SLEEPER")
                self.assertEqual(searched[0]["id"], "12345")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots"
                               ).fetchone()[0], counts_before["snapshots"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM sleeper_injury_snapshots"
                    ).fetchone()[0],
                    counts_before["sleeper_injury_snapshots"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM inputs").fetchone()[0],
                    counts_before["inputs"])
                for table, count in counts_before.items():
                    if table in ("injury_report_editions",
                                 "injury_report_edition_observations"):
                        self.assertEqual(
                            service.injury_report_history._count(db, table),
                            count)
                # Scorecard refresh input consumption sees the same selected
                # zero basis for the issued snapshot.
                input_row = db.execute(
                    """SELECT forecast_basis FROM scorecard_inputs
                       WHERE league='L' AND roster='7' AND player='12345'
                         AND game=? AND issued_at=?""",
                    (GAME_ID, NOW)).fetchone()
                self.assertIsNotNone(input_row)
                self.assertEqual(input_row[0], "official_status_zero")
            finally:
                db.close()

    def test_g_offline_refresh_reports_primary_unavailable_and_keeps_pdf_path(self):
        with TemporaryDirectory(prefix="d36-offline-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                # Seed a previously cached live Sleeper row; offline must not
                # treat it as a fresh primary observation or official row.
                service._put(db, "future_injuries", [[
                    GAME_ID, "12345", {
                        "gameId": GAME_ID, "playerId": "12345",
                        "status": "out", "statusRaw": "Out",
                        "statusSource": "SLEEPER", "observedAt": NOW,
                    }]])
                db.commit()
                # Offline PDF control continues to use official PDF Out.
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(status="Out"),
                    offline=True)
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                source = snapshot["sources"]["injuries"]
                self.assertFalse(source["primary"]["available"])
                self.assertEqual(source["primary"]["status"],
                                 "unavailable_offline")
            finally:
                db.close()
        # Offline refresh with only a cached Sleeper row and no official PDF
        # edition must not gate: no fresh primary observation exists offline.
        with TemporaryDirectory(prefix="d36-offline-cache-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                service._put(db, "future_injuries", [[
                    GAME_ID, "12345", {
                        "gameId": GAME_ID, "playerId": "12345",
                        "status": "out", "statusRaw": "Out",
                        "statusSource": "SLEEPER", "observedAt": NOW,
                    }]])
                db.commit()
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=None, pdf_fail=True,
                    offline=True)
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "UNKNOWN")
                self.assertFalse(
                    snapshot["sources"]["injuries"]["primary"]["available"])
                self.assertEqual(
                    snapshot["sources"]["injuries"]["primary"]["status"],
                    "unavailable_offline")
            finally:
                db.close()

    def test_g_read_only_snapshot_reader_without_table_does_not_migrate(self):
        with TemporaryDirectory(prefix="d36-readonly-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                db.execute("DROP TABLE sleeper_injury_snapshots")
                db.commit()
                self.assertEqual(
                    service.sleeper_injury_snapshots(db), [])
                exists = db.execute(
                    """SELECT name FROM sqlite_master WHERE type='table'
                       AND name='sleeper_injury_snapshots'""").fetchone()
                self.assertIsNone(exists)
                service.migrate_sleeper_injury_snapshots(db)
                service.migrate_sleeper_injury_snapshots(db)
                self.assertEqual(
                    service.sleeper_injury_snapshots(db), [])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
