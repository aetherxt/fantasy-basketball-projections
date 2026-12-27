"""D28 regression tests: compound schedule imports publish atomically.

These tests are synthetic contract fixtures only; they exercise the public
schedule module, transaction helpers and CLI entry point against temporary
SQLite databases.  No real schedule or league data is used.
"""
from __future__ import annotations

import importlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path
from unittest import mock

from . import calibration, import_integrity, revision_store, schedule, service, sources



def _connect(path):
    db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    schedule.migrate(db)
    db.commit()
    return db


def _boundary(week, start, end, *, verified=True, league="1", season="2026"):
    return {
        "week": week, "startAt": start, "endAt": end, "verified": verified,
        "leagueId": league, "season": season,
    }


def _game(game_id, *, date="2026-12-10", week=8,
          tipoff="2026-12-10T23:00:00Z", home="MIA", away="CHI", **extra):
    row = {
        "gameId": game_id, "date": date, "week": week, "tipoff": tipoff,
        "home": home, "away": away, "homeTeamId": "1610612748",
        "awayTeamId": "1610612741",
    }
    row.update(extra)
    return row


def _fixture(version="d28-synthetic-r1", known_from="2026-12-01T12:00:00Z",
             boundaries=None, games=None,
             boundary_source="sleeper_matchup_calendar",
             source="contract_fixture", league="1", season="2026"):
    data = {
        "scheduleVersion": version, "knownFrom": known_from, "season": season,
        "leagueId": league, "source": source,
        "games": games if games is not None else [_game("0022600801")],
        "boundaries": boundaries if boundaries is not None else [
            _boundary(8, "2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z")],
    }
    if boundary_source is not None:
        data["boundarySource"] = boundary_source
    return data


def _raw_counts(path):
    connection = sqlite3.connect(path, timeout=5)
    try:
        revisions = connection.execute(
            "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0]
        boundary_rows = connection.execute(
            "SELECT COUNT(*) FROM matchup_week_boundaries").fetchone()[0]
    finally:
        connection.close()
    return revisions, boundary_rows


class D28AtomicScheduleImportTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="fantasy-projections-d28-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _snapshot_state(self, path, *, league="1", season="2026",
                        cutoff="2026-12-02T00:00:00Z"):
        db = _connect(path)
        try:
            revisions = db.execute(
                "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0]
            boundary_rows = db.execute(
                "SELECT COUNT(*) FROM matchup_week_boundaries").fetchone()[0]
            latest = schedule.latest_schedule_revision(
                db, season=season, cutoff=cutoff)
            boundary = schedule.boundary_revision_for_cutoff(
                db, league=league, season=season, cutoff=cutoff)
            state = schedule.schedule_state(
                db, league=league, season=season, cutoff=cutoff)
            return {
                "revisions": revisions,
                "boundaryRows": boundary_rows,
                "scheduleRevisionId": latest["revisionId"] if latest else None,
                "schedulePayloadHash": latest["payloadHash"] if latest else None,
                "boundaryRevisionId": boundary["revisionId"] if boundary else None,
                "boundaryHash": boundary["payloadHash"] if boundary else None,
                "boundaryStarts": ([row["startAt"] for row in boundary["boundaries"]]
                                   if boundary else []),
                "stateScheduleVersion": state.get("scheduleVersion"),
                "stateBoundaryRevisionId": state.get("boundaryRevisionId"),
            }
        finally:
            db.close()

    def test_rejected_import_with_invalid_game_leaves_no_half_import(self):
        path = self.tmp / "invalid-game.db"
        # Raw connection without prior migrate(): migration remains idempotent
        # and creates empty tables even though the import is rejected.
        db = sqlite3.connect(path, timeout=60)
        try:
            fixture = _fixture(games=[{
                "date": "2026-12-10", "week": 8,
                "tipoff": "2026-12-10T23:00:00Z", "home": "MIA", "away": "CHI",
            }])
            with self.assertRaisesRegex(ValueError, "lacks gameId"):
                schedule.import_contract_schedule(db, fixture, league="1")
        finally:
            db.close()
        self.assertEqual(_raw_counts(path), (0, 0))
        reopened = _connect(path)
        try:
            self.assertIsNone(schedule.boundary_revision_for_cutoff(
                reopened, league="1", season="2026",
                cutoff="2026-12-02T00:00:00Z"))
            self.assertIsNone(schedule.latest_schedule_revision(
                reopened, season="2026"))
        finally:
            reopened.close()

    def test_malformed_boundary_rejects_import_without_writing(self):
        cases = {
            "missing-timezone": (
                [_boundary(8, "2026-12-07T00:00:00", "2026-12-14T00:00:00Z")],
                None, "explicit timezone"),
            "unverified-source-claimed-verified": (
                [_boundary(8, "2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z")],
                "synthetic_local_fixture", "cannot be verified"),
            "overlapping-weeks": (
                [_boundary(8, "2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z"),
                 _boundary(9, "2026-12-13T00:00:00Z", "2026-12-21T00:00:00Z")],
                "sleeper_matchup_calendar", "overlap"),
            "non-list-boundaries": (
                {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                 "endAt": "2026-12-14T00:00:00Z"}, None, "must be a list"),
        }
        for name, (boundaries, boundary_source, message) in cases.items():
            with self.subTest(case=name):
                path = self.tmp / f"{name}.db"
                db = _connect(path)
                try:
                    fixture = _fixture(
                        version=f"d28-{name}", boundaries=boundaries,
                        boundary_source=boundary_source)
                    with self.assertRaisesRegex(ValueError, message):
                        schedule.import_contract_schedule(db, fixture, league="1")
                finally:
                    db.close()
                self.assertEqual(_raw_counts(path), (0, 0))
                reopened = _connect(path)
                try:
                    self.assertIsNone(schedule.latest_schedule_revision(
                        reopened, season="2026"))
                    self.assertIsNone(schedule.boundary_revision_for_cutoff(
                        reopened, league="1", season="2026",
                        cutoff="2026-12-02T00:00:00Z"))
                finally:
                    reopened.close()

    def test_failure_between_stores_rolls_back_the_entire_import(self):
        fixture = _fixture(version="d28-between-stores")
        for name, after_store in (("before-store", False), ("after-store", True)):
            with self.subTest(case=name):
                path = self.tmp / f"{name}.db"
                db = _connect(path)
                original = schedule.store_schedule_revision

                def failing_store(*args, **kwargs):
                    if after_store:
                        original(*args, **kwargs)
                    raise RuntimeError("injected failure between stores")

                try:
                    with mock.patch.object(
                            schedule, "store_schedule_revision",
                            side_effect=failing_store):
                        with self.assertRaisesRegex(
                                RuntimeError, "injected failure between stores"):
                            schedule.import_contract_schedule(db, fixture, league="1")
                finally:
                    db.close()
                self.assertEqual(_raw_counts(path), (0, 0))
                reopened = _connect(path)
                try:
                    self.assertIsNone(schedule.boundary_revision_for_cutoff(
                        reopened, league="1", season="2026",
                        cutoff="2026-12-02T00:00:00Z"))
                    self.assertIsNone(schedule.latest_schedule_revision(
                        reopened, season="2026"))
                finally:
                    reopened.close()

    def test_conflicting_schedule_id_preserves_prior_editions_and_evidence(self):
        path = self.tmp / "conflict.db"
        db = _connect(path)
        try:
            prior = schedule.import_contract_schedule(
                db, _fixture(version="d28-conflict-r1"), league="1")
            self.assertEqual(prior["scheduleVersion"], "d28-conflict-r1")
        finally:
            db.close()
        before = self._snapshot_state(path)

        db = _connect(path)
        try:
            conflicting = _fixture(
                version="d28-conflict-r1", known_from="2026-12-02T12:00:00Z",
                boundaries=[_boundary(
                    8, "2026-12-07T01:00:00Z", "2026-12-14T01:00:00Z")],
                games=[_game("0022600801", tipoff="2026-12-10T23:30:00Z")])
            with self.assertRaisesRegex(
                    ValueError, "already exists with a different payload"):
                schedule.import_contract_schedule(db, conflicting, league="1")
        finally:
            db.close()
        after = self._snapshot_state(path)
        self.assertEqual(after, before)
        self.assertEqual(after["scheduleRevisionId"], "d28-conflict-r1")
        self.assertEqual(after["boundaryStarts"], ["2026-12-07T00:00:00+00:00"])

    def test_rejected_update_preserves_prior_selection_and_evidence(self):
        path = self.tmp / "rejected-update.db"
        db = _connect(path)
        try:
            prior = schedule.import_contract_schedule(
                db, _fixture(version="d28-prior-r1"), league="1")
        finally:
            db.close()
        before = self._snapshot_state(path)
        db = _connect(path)
        try:
            invalid = _fixture(
                version="d28-update-r2", known_from="2026-12-02T12:00:00Z",
                boundaries=[_boundary(
                    8, "2026-12-07T02:00:00Z", "2026-12-14T02:00:00Z")],
                games=[{"date": "2026-12-10", "week": 8,
                        "tipoff": "2026-12-10T23:00:00Z",
                        "home": "MIA", "away": "CHI"}])
            with self.assertRaisesRegex(ValueError, "lacks gameId"):
                schedule.import_contract_schedule(db, invalid, league="1")
        finally:
            db.close()
        after = self._snapshot_state(path)
        self.assertEqual(after, before)
        self.assertEqual(after["scheduleRevisionId"], prior["scheduleVersion"])
        self.assertEqual(after["boundaryRevisionId"],
                         prior["boundaryRevisionId"])
        # Historical lookup at the attempted update's knownFrom still sees
        # the accepted edition pair, never the rejected boundary half.
        reopened = _connect(path)
        try:
            fixture_view = schedule.schedule_fixture_for_snapshot(
                reopened, league="1", timestamp="2026-12-02T12:00:00Z")
            self.assertEqual(fixture_view["scheduleVersion"],
                             prior["scheduleVersion"])
            self.assertEqual(fixture_view["boundaryRevisionId"],
                             prior["boundaryRevisionId"])
            self.assertEqual(
                [(row["week"], row["startAt"])
                 for row in fixture_view["boundaries"]],
                [(8, "2026-12-07T00:00:00+00:00")])
            self.assertEqual(
                [(game["gameId"], game["week"], game["weekAssignmentSource"],
                  game["weekAssignmentVerified"])
                 for game in fixture_view["games"]],
                [("0022600801", 8, "sleeper_matchup_boundaries", True)])
            resolved = schedule.resolve_game(
                reopened, "1", "0022600801", cutoff="2026-12-02T12:00:00Z")
            self.assertEqual(resolved["revisionId"], prior["scheduleVersion"])
            self.assertEqual(resolved["resolvedWeek"], 8)
            self.assertEqual(resolved["weekAssignmentSource"],
                             "sleeper_matchup_boundaries")
            self.assertTrue(resolved["weekAssignmentVerified"])
            self.assertEqual(resolved["boundaryKnownFrom"],
                             "2026-12-01T12:00:00+00:00")
            self.assertEqual(resolved["boundarySource"],
                             "sleeper_matchup_calendar")
            self.assertIsNone(schedule.schedule_fixture_for_snapshot(
                reopened, league="1", timestamp="2026-12-01T11:59:59Z"))
        finally:
            reopened.close()

    def test_successful_import_and_idempotent_retry(self):
        path = self.tmp / "success.db"
        # Deliberately use a raw connection without prior migrate() to check
        # the compound import keeps its idempotent migration contract.
        db = sqlite3.connect(path, timeout=60)
        fixture = _fixture(
            version="d28-success-r1",
            boundaries=[
                _boundary(8, "2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z"),
                _boundary(9, "2026-12-14T00:00:00Z", "2026-12-21T00:00:00Z"),
            ],
            games=[
                _game("0022600801", date="2026-12-10", week=8),
                _game("0022600802", date="2026-12-15", week=9,
                      tipoff="2026-12-15T23:00:00Z"),
            ])
        try:
            loaded = schedule.import_contract_schedule(db, fixture, league="1")
        finally:
            db.close()
        self.assertEqual(loaded["scheduleVersion"], "d28-success-r1")
        self.assertEqual(loaded["knownFrom"], "2026-12-01T12:00:00+00:00")
        self.assertEqual(loaded["season"], "2026")
        self.assertEqual(loaded["games"], 2)
        self.assertEqual(loaded["boundaries"], 2)
        self.assertTrue(loaded["boundaryRevisionId"])

        reopened = _connect(path)
        try:
            self.assertIsNone(schedule.latest_schedule_revision(
                reopened, season="2026", cutoff="2026-12-01T11:59:59Z"))
            self.assertIsNone(schedule.boundary_revision_for_cutoff(
                reopened, league="1", season="2026",
                cutoff="2026-12-01T11:59:59Z"))
            latest = schedule.latest_schedule_revision(
                reopened, season="2026", cutoff="2026-12-01T12:00:00Z")
            boundary = schedule.boundary_revision_for_cutoff(
                reopened, league="1", season="2026",
                cutoff="2026-12-01T12:00:00Z")
            self.assertEqual(latest["revisionId"], "d28-success-r1")
            self.assertEqual(boundary["revisionId"], loaded["boundaryRevisionId"])
            self.assertTrue(boundary["verified"])
            self.assertEqual([row["week"] for row in boundary["boundaries"]], [8, 9])
            state = schedule.schedule_state(
                reopened, league="1", season="2026",
                cutoff="2026-12-01T12:00:00Z")
            self.assertEqual(state["scheduleVersion"], "d28-success-r1")
            self.assertEqual(state["boundaryRevisionId"],
                             loaded["boundaryRevisionId"])
            fixture_view = schedule.schedule_fixture_for_snapshot(
                reopened, league="1", timestamp="2026-12-01T12:00:00Z")
            self.assertEqual(fixture_view["scheduleVersion"], "d28-success-r1")
            self.assertEqual(fixture_view["boundaryRevisionId"],
                             loaded["boundaryRevisionId"])
            self.assertFalse(fixture_view["provisional"])
            self.assertIsNone(schedule.schedule_fixture_for_snapshot(
                reopened, league="1", timestamp="2026-12-01T11:59:59Z"))
            resolved = schedule.resolved_schedule_games(
                reopened, league="1", season="2026",
                cutoff="2026-12-01T12:00:00Z")
            weeks = {game["gameId"]: (game["week"],
                                      game["weekAssignmentSource"],
                                      game["weekAssignmentVerified"])
                     for game in resolved["games"]}
            self.assertEqual(weeks["0022600801"],
                             (8, "sleeper_matchup_boundaries", True))
            self.assertEqual(weeks["0022600802"],
                             (9, "sleeper_matchup_boundaries", True))
            retried = schedule.import_contract_schedule(
                reopened, fixture, league="1")
            self.assertEqual(retried, loaded)
        finally:
            reopened.close()
        self.assertEqual(_raw_counts(path), (2, 2))

    def test_individual_library_calls_commit_alone_and_join_enclosing_transaction(self):
        payload = {
            "season": "2026", "source": "nba_official_schedule",
            "games": [_game("0022600801")],
        }
        rows = [_boundary(8, "2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z")]

        # Standalone calls still commit their own writes.
        standalone = self.tmp / "standalone.db"
        db = _connect(standalone)
        schedule.store_schedule_revision(
            db, payload, source="nba_official_schedule",
            known_from="2026-12-01T12:00:00Z", season="2026")
        schedule.import_boundaries(
            db, league="1", season="2026", boundaries=rows,
            known_from="2026-12-01T12:00:00Z",
            source="sleeper_matchup_calendar", verified=True)
        db.close()
        state = self._snapshot_state(standalone)
        self.assertIsNotNone(state["scheduleRevisionId"])
        self.assertIsNotNone(state["boundaryRevisionId"])
        self.assertEqual((state["revisions"], state["boundaryRows"]), (2, 1))

        # Individual calls join a plain enclosing savepoint and roll back with it.
        plain = self.tmp / "outer-plain.db"
        db = _connect(plain)
        with self.assertRaisesRegex(RuntimeError, "abort outer"):
            with import_integrity.unit_savepoint(db, "d28_outer_plain"):
                schedule.store_schedule_revision(
                    db, payload, source="nba_official_schedule",
                    known_from="2026-12-01T12:00:00Z", season="2026")
                schedule.import_boundaries(
                    db, league="1", season="2026", boundaries=rows,
                    known_from="2026-12-01T12:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                raise RuntimeError("abort outer")
        db.close()
        self.assertEqual(_raw_counts(plain), (0, 0))

        # A deferred-commit proxy also joins an enclosing transaction.
        proxied = self.tmp / "outer-proxy.db"
        db = _connect(proxied)
        proxy = revision_store.deferred_commit(db)
        with self.assertRaisesRegex(RuntimeError, "abort proxy"):
            with import_integrity.unit_savepoint(proxy, "d28_outer_proxy"):
                schedule.store_schedule_revision(
                    proxy, payload, source="nba_official_schedule",
                    known_from="2026-12-01T12:00:00Z", season="2026")
                schedule.import_boundaries(
                    proxy, league="1", season="2026", boundaries=rows,
                    known_from="2026-12-01T12:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                raise RuntimeError("abort proxy")
        db.close()
        self.assertEqual(_raw_counts(proxied), (0, 0))

        # Releasing the enclosing transaction publishes both individual writes.
        committed = self.tmp / "outer-commit.db"
        db = _connect(committed)
        proxy = revision_store.deferred_commit(db)
        with import_integrity.unit_savepoint(proxy, "d28_outer_commit"):
            schedule.store_schedule_revision(
                proxy, payload, source="nba_official_schedule",
                known_from="2026-12-01T12:00:00Z", season="2026")
            schedule.import_boundaries(
                proxy, league="1", season="2026", boundaries=rows,
                known_from="2026-12-01T12:00:00Z",
                source="sleeper_matchup_calendar", verified=True)
        db.close()
        state = self._snapshot_state(committed)
        self.assertIsNotNone(state["scheduleRevisionId"])
        self.assertIsNotNone(state["boundaryRevisionId"])
        self.assertEqual((state["revisions"], state["boundaryRows"]), (2, 1))

        # Supplying only a deferred-commit proxy leaves commit/rollback to the
        # connection owner instead of publishing through an outer savepoint.
        proxy_only = self.tmp / "proxy-alone.db"
        db = _connect(proxy_only)
        proxy = revision_store.deferred_commit(db)
        schedule.import_contract_schedule(
            proxy, _fixture(version="d28-proxy-alone"), league="1")
        self.assertEqual(
            db.execute("SELECT COUNT(*) FROM schedule_revisions").fetchone()[0], 2)
        self.assertEqual(
            db.execute("SELECT COUNT(*) FROM matchup_week_boundaries").fetchone()[0], 1)
        self.assertTrue(db.in_transaction)
        self.assertEqual(_raw_counts(proxy_only), (0, 0))
        db.rollback()
        db.close()
        self.assertEqual(_raw_counts(proxy_only), (0, 0))

        boundary_proxy_only = self.tmp / "boundary-proxy-alone.db"
        db = _connect(boundary_proxy_only)
        proxy = revision_store.deferred_commit(db)
        schedule.import_boundaries(
            proxy, league="1", season="2026", boundaries=rows,
            known_from="2026-12-01T12:00:00Z",
            source="sleeper_matchup_calendar", verified=True)
        self.assertEqual(
            db.execute("SELECT COUNT(*) FROM matchup_week_boundaries").fetchone()[0], 1)
        self.assertTrue(db.in_transaction)
        self.assertEqual(_raw_counts(boundary_proxy_only), (0, 0))
        db.rollback()
        db.close()
        self.assertEqual(_raw_counts(boundary_proxy_only), (0, 0))

    def test_refresh_style_transaction_exposes_both_or_neither_half(self):
        path = self.tmp / "refresh-tx.db"
        main = service.connect(path)
        try:
            # Rollback of the enclosing refresh transaction removes both halves.
            fixture_rollback = _fixture(version="d28-refresh-rollback")
            main.execute("SAVEPOINT a13a_refresh_build_rollback")
            schedule.import_contract_schedule(
                revision_store.deferred_commit(main), fixture_rollback, league="1")
            self.assertEqual(_raw_counts(path), (0, 0))
            main.execute("ROLLBACK TO SAVEPOINT a13a_refresh_build_rollback")
            main.execute("RELEASE SAVEPOINT a13a_refresh_build_rollback")
            self.assertEqual(_raw_counts(path), (0, 0))

            # A failed compound import inside the outer savepoint rolls back
            # only its own nested savepoint; the outer refresh can continue.
            fixture_success = _fixture(
                version="d28-refresh-success",
                known_from="2026-12-03T12:00:00Z")
            main.execute("SAVEPOINT a13a_refresh_build_retry")
            invalid = _fixture(
                version="d28-refresh-invalid",
                known_from="2026-12-02T12:00:00Z",
                games=[{"date": "2026-12-10", "week": 8,
                        "tipoff": "2026-12-10T23:00:00Z",
                        "home": "MIA", "away": "CHI"}])
            with self.assertRaisesRegex(ValueError, "lacks gameId"):
                schedule.import_contract_schedule(
                    revision_store.deferred_commit(main), invalid, league="1")
            self.assertEqual(_raw_counts(path), (0, 0))
            result = schedule.import_contract_schedule(
                revision_store.deferred_commit(main), fixture_success, league="1")
            # Another connection cannot observe only one half before commit.
            self.assertEqual(_raw_counts(path), (0, 0))
            main.execute("RELEASE SAVEPOINT a13a_refresh_build_retry")
            self.assertEqual(_raw_counts(path), (2, 1))
        finally:
            main.close()

        reopened = _connect(path)
        try:
            latest = schedule.latest_schedule_revision(
                reopened, season="2026", cutoff="2026-12-03T12:00:00Z")
            boundary = schedule.boundary_revision_for_cutoff(
                reopened, league="1", season="2026",
                cutoff="2026-12-03T12:00:00Z")
            self.assertEqual(latest["revisionId"], result["scheduleVersion"])
            self.assertEqual(boundary["revisionId"], result["boundaryRevisionId"])
            self.assertIsNone(schedule.latest_schedule_revision(
                reopened, season="2026", cutoff="2026-12-02T12:00:00Z"))
            self.assertIsNone(schedule.boundary_revision_for_cutoff(
                reopened, league="1", season="2026",
                cutoff="2026-12-02T12:00:00Z"))
        finally:
            reopened.close()

    def test_refresh_and_historical_lookup_consume_both_halves(self):
        try:
            from .test_replay_origin import build_refresh_fixture
        except Exception as error:  # pragma: no cover - optional shared fixture
            self.skipTest(f"refresh fixture unavailable: {error}")
        path = self.tmp / "refresh-integration.db"
        db = service.connect(path)
        try:
            fixture = build_refresh_fixture(db)
            issued = service.ts(fixture["issued"])
            fitted = {
                "through": fixture["coverage"], "modelVersion": service.VERSION,
                "matchupEnabled": False, "historicalWeight": 0.0,
                "cdf": None, "countStats": [], "boxScoreCountStats": [],
            }

            def run_refresh(now):
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(fixture["settings"], fixture["rosters"],
                                      fixture["directory"], "owner1")), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={"12345": "Test Player",
                                          "99999": "Other Player"}), \
                        mock.patch.object(
                            sources, "build_identity",
                            return_value=(fixture["people"],
                                          fixture["bySleeper"])), \
                        mock.patch.object(
                            calibration, "fit_release", return_value=fitted):
                    return service.refresh(
                        db, "L", "tester", roster="7", now=now, offline=True)

            def latest_snapshot():
                body = db.execute(
                    "SELECT body FROM snapshots ORDER BY issued DESC LIMIT 1"
                ).fetchone()[0]
                return revision_store.unpack(body)

            # A rejected compound import whose boundary half is valid must not
            # leave that boundary visible to the refresh pipeline.
            bad = _fixture(
                version="d28-refresh-bad", known_from="2026-12-01T00:00:00Z",
                league="L",
                boundaries=[_boundary(
                    8, "2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z",
                    league="L")],
                games=[{"date": "2026-12-08", "week": 8,
                        "tipoff": "2026-12-08T23:00:00Z",
                        "home": "DEN", "away": "LAL"}])
            with self.assertRaisesRegex(ValueError, "lacks gameId"):
                schedule.import_contract_schedule(db, bad, league="L")
            self.assertIsNone(schedule.boundary_revision_for_cutoff(
                db, league="L", season="2026",
                cutoff="2026-12-02T00:00:00Z"))
            self.assertIsNone(schedule.latest_schedule_revision(
                db, season="2026"))
            run_refresh(issued)
            first = latest_snapshot()
            self.assertIsNone(first.get("boundaryRevisionId"))
            self.assertIsNone(
                first.get("sources", {}).get("schedule", {}).get("boundaryRevisionId"))
            self.assertNotEqual(first.get("currentWeekSource"),
                                "sleeper_matchup_boundaries")

            # After a valid compound import, refresh and historical lookup
            # consume the boundary half together with a schedule revision.
            good = _fixture(
                version="d28-refresh-good", known_from="2026-12-01T01:00:00Z",
                league="L",
                boundaries=[_boundary(
                    8, "2026-12-07T00:00:00Z", "2026-12-14T00:00:00Z",
                    league="L")],
                games=[_game("0022600999", date="2026-12-08", week=8,
                             tipoff="2026-12-08T23:00:00Z",
                             home="DEN", away="LAL")])
            loaded = schedule.import_contract_schedule(db, good, league="L")
            self.assertEqual(loaded["scheduleVersion"], "d28-refresh-good")
            later = issued + timedelta(hours=1)
            run_refresh(later)
            second = latest_snapshot()
            self.assertEqual(second.get("boundaryRevisionId"),
                             loaded["boundaryRevisionId"])
            self.assertIsNotNone(second.get("scheduleVersion"))
            self.assertEqual(
                second.get("sources", {}).get("schedule", {}).get("boundaryRevisionId"),
                loaded["boundaryRevisionId"])
            self.assertTrue(second["sources"]["schedule"]["boundariesVerified"])
            self.assertEqual(second.get("currentWeekSource"),
                             "sleeper_matchup_boundaries")
            view = schedule.schedule_fixture_for_snapshot(
                db, league="L", schedule_version=second["scheduleVersion"],
                boundary_revision_id=second["boundaryRevisionId"],
                timestamp=second["issuedAt"])
            self.assertEqual(view["scheduleVersion"], second["scheduleVersion"])
            self.assertEqual(view["boundaryRevisionId"],
                             loaded["boundaryRevisionId"])
            resolved = schedule.resolve_game(
                db, "L", "0022600901", cutoff=second["issuedAt"])
            self.assertEqual(resolved["revisionId"], second["scheduleVersion"])
            self.assertEqual(resolved["boundaryKnownFrom"],
                             "2026-12-01T01:00:00+00:00")
            self.assertEqual(resolved["boundarySource"],
                             "sleeper_matchup_calendar")
        finally:
            db.close()

    def test_cli_import_fixture_is_atomic_and_retry_safe(self):
        cli_module = importlib.import_module("fantasy_projections.__main__")
        path = self.tmp / "cli.db"
        valid_file = self.tmp / "valid.json"
        invalid_file = self.tmp / "invalid.json"
        later_invalid_file = self.tmp / "later-invalid.json"
        valid_file.write_text(json.dumps(_fixture(version="d28-cli-r1")))
        invalid_file.write_text(json.dumps(_fixture(
            version="d28-cli-invalid",
            games=[{"date": "2026-12-10", "week": 8,
                    "tipoff": "2026-12-10T23:00:00Z",
                    "home": "MIA", "away": "CHI"}])))
        later_invalid_file.write_text(json.dumps(_fixture(
            version="d28-cli-r2", known_from="2026-12-02T12:00:00Z",
            boundaries=[_boundary(
                8, "2026-12-07T02:00:00Z", "2026-12-14T02:00:00Z")],
            games=[{"date": "2026-12-10", "week": 8,
                    "tipoff": "2026-12-10T23:00:00Z",
                    "home": "MIA", "away": "CHI"}])))

        def run_cli(file_path):
            buffer = io.StringIO()
            argv = ["fantasy_projections", "--db", str(path),
                    "schedule", "import-fixture", "--file", str(file_path),
                    "--league", "1"]
            with mock.patch.object(sys, "argv", argv):
                with redirect_stdout(buffer):
                    cli_module.cli()
            return json.loads(buffer.getvalue())

        with self.assertRaisesRegex(ValueError, "lacks gameId"):
            run_cli(invalid_file)
        self.assertEqual(_raw_counts(path), (0, 0))

        first = run_cli(valid_file)
        self.assertEqual(first["scheduleVersion"], "d28-cli-r1")
        self.assertEqual(first["games"], 1)
        self.assertEqual(first["boundaries"], 1)
        self.assertEqual(self._snapshot_state(path)["scheduleRevisionId"],
                         "d28-cli-r1")

        retry = run_cli(valid_file)
        self.assertEqual(retry, first)
        self.assertEqual(_raw_counts(path), (2, 1))

        before = self._snapshot_state(path)
        with self.assertRaisesRegex(ValueError, "lacks gameId"):
            run_cli(later_invalid_file)
        self.assertEqual(self._snapshot_state(path), before)


if __name__ == "__main__":
    unittest.main()
