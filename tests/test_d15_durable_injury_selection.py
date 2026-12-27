"""D15 durable injury edition selection and live/replay parity regression tests.

Synthetic contract-only fixtures based on the frozen
``RefreshEntrypointTest`` wiring.  Covers durable precedence over stale
cached/archive status, confirmed clears and canonical ambiguity, malformed or
future legacy publication/observation metadata, live-only persistence failure
and clearing, and verified game-side/player-team attribution.
"""
from __future__ import annotations

import hashlib
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import calibration
from . import injury_report_history as history
from . import replay_origin
from . import service
from . import sources
from . import test_injury_report_history as _injury_history_tests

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


if __name__ == "__main__":
    unittest.main()
