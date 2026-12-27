"""Focused D09 regressions: ordinary reads use read-only connections.

Synthetic fixtures only: these tests assert connection ownership, schema
compatibility and non-mutation behaviour, not real forecast accuracy.
"""
from __future__ import annotations

import hashlib
import http.client
import importlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import form_validation, schedule, service
from .service import pack

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "task5"
SNAPSHOT_ISSUED = "2026-12-20T12:00:00+00:00"
APPEARANCE_KNOWN_FROM = "2026-12-22T00:00:00+00:00"
LEGACY_CLI_ROUTES = (
    ["projections", "--league", "1", "--roster", "7"],
    ["player-lookup", "--league", "1", "--roster", "7", "--player", "101"],
    ["player-lookup", "--league", "1", "--roster", "7", "--name", "Probe"],
    ["player-history", "--league", "1", "--roster", "7", "--player", "101"],
    ["evaluate", "--league", "1"],
    ["scorecard", "--league", "1"],
    ["schedule", "show", "--league", "1"],
    ["closing-audit"],
    ["closing-evidence-at", "--as-of", "2026-12-22T00:00:00+00:00"],
    ["final-coverage-audit"],
    ["period-audit"],
    ["lock-in", "list-evidence"],
)
READONLY_CLI_ROUTES = (
    ["projections", "--league", "1", "--roster", "7"],
    ["player-history", "--league", "1", "--roster", "7", "--player", "101"],
    ["evaluate", "--league", "1"],
    ["scorecard", "--league", "1"],
    ["schedule", "show", "--league", "1"],
    ["closing-audit"],
    ["closing-evidence-at", "--as-of", "2026-12-22T00:00:00+00:00"],
    ["final-coverage-audit"],
    ["period-audit"],
)
API_ROUTES = (
    "/api/v1/leagues/1/rosters/7/projections",
    "/api/v1/leagues/1/players/search?q=Probe",
    "/api/v1/leagues/1/players/101/projections",
    "/api/v1/leagues/1/players/101/history",
    "/api/v1/leagues/1/evaluation",
    "/api/v1/leagues/1/scorecard",
    "/api/v1/leagues/1/schedule",
    "/api/v1/leagues/1/closing",
)


def tempdir(prefix="d09-"):
    return TemporaryDirectory(prefix=prefix)


def snapshot_payload():
    return {
        "schemaVersion": 1,
        "modelVersion": "m1",
        "scoringVersion": "s1",
        "leagueId": "1",
        "rosterId": "7",
        "issuedAt": SNAPSHOT_ISSUED,
        "dataThrough": "2026-12-19",
        "currentWeek": 8,
        "scoringWeights": {"pts": 1.0},
        "people": {"101": {"id": "101", "name": "Probe Player",
                            "team": "BOS", "nbaTeamId": "1610612738"}},
        "forecasts": {"101": [{
            "gameId": "0022600001", "date": "2026-12-21",
            "tipoff": "2026-12-21T23:00:00+00:00", "week": 8,
            "forecastBasis": "assumes_playing", "projectedFpts": 25.0,
        }]},
        "results": {"101": []},
        "roster": [{"playerId": "101"}],
    }


def appearance_row():
    return {
        "game": "0022600001", "player": "101", "date": "2026-12-21",
        "team": "BOS", "opponent": "LAL", "min": 30, "pts": 25,
        "fgm": 9, "fga": 18, "fg3m": 2, "fg3a": 6, "ftm": 5, "fta": 5,
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 2,
        "pf": 2, "status": "played", "starter": True,
        "disciplineVerified": True,
    }


def make_migrated_db(path, *, missing_coverage=True):
    db = service.connect(path)
    try:
        snapshot = snapshot_payload()
        db.execute("INSERT INTO snapshots(league,roster,issued,body) VALUES (?,?,?,?)",
                   ("1", "7", snapshot["issuedAt"], pack(snapshot)))
        service._save_appearances(db, [appearance_row()], APPEARANCE_KNOWN_FROM)
        if missing_coverage:
            db.execute("DELETE FROM appearance_coverage")
        db.commit()
    finally:
        db.close()


def make_legacy_db(path):
    """Readable old schema: base tables without additive revision sidecars."""
    db = sqlite3.connect(path)
    try:
        db.executescript("""
          CREATE TABLE appearances (
            game TEXT NOT NULL, player TEXT NOT NULL, date TEXT NOT NULL,
            body BLOB NOT NULL, PRIMARY KEY(game, player)
          ) WITHOUT ROWID;
          CREATE TABLE team_games (
            game TEXT NOT NULL, team TEXT NOT NULL, body BLOB NOT NULL,
            PRIMARY KEY(game, team)
          ) WITHOUT ROWID;
          CREATE TABLE snapshots (
            league TEXT NOT NULL, roster TEXT NOT NULL, issued TEXT NOT NULL,
            body BLOB NOT NULL, PRIMARY KEY(league, roster, issued)
          ) WITHOUT ROWID;
          CREATE TABLE inputs (
            name TEXT PRIMARY KEY, body BLOB NOT NULL
          ) WITHOUT ROWID;
          CREATE TABLE scorecard_inputs (
            league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
            game TEXT NOT NULL, date TEXT, week INTEGER,
            scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
            forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
            lead_hours REAL NOT NULL, forecast_basis TEXT NOT NULL,
            scoring_weights TEXT NOT NULL, quantiles TEXT NOT NULL,
            draws BLOB NOT NULL, recorded_at TEXT NOT NULL,
            PRIMARY KEY(league, roster, player, game, scoring_version,
                        model_version, issued_at)
          ) WITHOUT ROWID;
          CREATE TABLE scorecard_records (
            league TEXT NOT NULL, roster TEXT NOT NULL, player TEXT NOT NULL,
            game TEXT NOT NULL, date TEXT NOT NULL, week INTEGER,
            scoring_version TEXT NOT NULL, model_version TEXT NOT NULL,
            forecast_id TEXT, issued_at TEXT NOT NULL, tipoff TEXT NOT NULL,
            lead_hours REAL NOT NULL, actual_fpts REAL NOT NULL,
            quantiles TEXT NOT NULL, probabilities TEXT NOT NULL,
            crps REAL NOT NULL, median_abs_error REAL NOT NULL,
            recorded_at TEXT NOT NULL,
            PRIMARY KEY(league, roster, player, game, scoring_version,
                        model_version, issued_at)
          ) WITHOUT ROWID;
        """)
        snapshot = snapshot_payload()
        db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                   ("1", "7", snapshot["issuedAt"], pack(snapshot)))
        db.execute("INSERT INTO appearances VALUES (?,?,?,?)",
                   ("0022600001", "101", "2026-12-21", pack(appearance_row())))
        db.execute("INSERT INTO team_games VALUES (?,?,?)",
                   ("0022600001", "BOS",
                    pack({"game": "0022600001", "team": "BOS",
                          "date": "2026-12-21", "pace": 100.0})))
        db.commit()
    finally:
        db.close()


def file_and_table_state(path):
    path = Path(path)
    if not path.exists():
        return {"exists": False,
                "files": sorted(os.listdir(path.parent)) if path.parent.exists() else []}
    directory = path.parent
    files = {}
    for name in sorted(os.listdir(directory)):
        item = directory / name
        if item.is_file():
            stat = item.stat()
            files[name] = {
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
            }
    db = sqlite3.connect(f"file:{path.resolve()}?mode=ro&immutable=1", uri=True)
    try:
        tables = [row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        counts = {}
        for table in tables:
            try:
                counts[table] = db.execute(
                    f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            except sqlite3.Error:
                counts[table] = "error"
    finally:
        db.close()
    return {"exists": True, "files": files, "counts": counts}


def run_cli(args, *, timeout=120):
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(ROOT),
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return subprocess.run(
        [sys.executable, "-m", "fantasy_projections", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


def start_api_server(path):
    cli_main = importlib.import_module("fantasy_projections.__main__")
    server = ThreadingHTTPServer(("127.0.0.1", 0), cli_main.handler(str(path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def stop_api_server(server, thread):
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def api_get(server, url):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
    try:
        connection.request("GET", url)
        response = connection.getresponse()
        body = response.read()
        return response.status, body
    finally:
        connection.close()


class D09ReadonlyReadTests(unittest.TestCase):
    maxDiff = None

    def test_connect_readonly_is_actual_readonly_and_preserves_file_state(self):
        with tempdir("d09-ro-") as tmp:
            path = Path(tmp) / "db.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            db = service.connect_readonly(path)
            try:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_coverage").fetchone()[0],
                    0)
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute("CREATE TABLE forbidden_read_write(x)")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0], 1)
            finally:
                db.close()
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(sorted(os.listdir(tmp)), ["db.sqlite3"])

    def test_absent_database_stays_absent_for_cli_and_api(self):
        with tempdir("d09-absent-") as tmp:
            path = Path(tmp) / "nested" / "missing.sqlite3"
            result = run_cli(["--db", str(path), "projections",
                              "--league", "1", "--roster", "7"])
            self.assertEqual(result.returncode, 1)
            error = json.loads(result.stderr)
            self.assertEqual(error["code"], service.DATABASE_NOT_FOUND)
            self.assertIn("does not exist", error["error"])
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())

            server, thread = start_api_server(path)
            try:
                status, body = api_get(server, API_ROUTES[0])
            finally:
                stop_api_server(server, thread)
            self.assertEqual(status, 404)
            payload = json.loads(body)
            self.assertEqual(payload["code"], service.DATABASE_NOT_FOUND)
            self.assertIn("does not exist", payload["error"])
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())

            with self.assertRaises(service.DatabaseNotFoundError) as caught:
                service.connect_readonly(path)
            self.assertEqual(caught.exception.code, service.DATABASE_NOT_FOUND)

    def test_uninitialized_or_incompatible_schema_is_precise_migration_required(self):
        with tempdir("d09-schema-") as tmp:
            empty_path = Path(tmp) / "empty.sqlite3"
            sqlite3.connect(empty_path).close()
            before_empty = file_and_table_state(empty_path)
            result = run_cli(["--db", str(empty_path), "projections",
                              "--league", "1", "--roster", "7"])
            self.assertEqual(result.returncode, 1)
            error = json.loads(result.stderr)
            self.assertEqual(error["code"], service.DATABASE_MIGRATION_REQUIRED)
            self.assertIn("snapshots", error["details"]["missingTables"])
            self.assertEqual(file_and_table_state(empty_path), before_empty)

            server, thread = start_api_server(empty_path)
            try:
                status, body = api_get(server, API_ROUTES[0])
            finally:
                stop_api_server(server, thread)
            self.assertEqual(status, 404)
            payload = json.loads(body)
            self.assertEqual(payload["code"], service.DATABASE_MIGRATION_REQUIRED)
            self.assertIn("missingTables", payload["details"])
            self.assertEqual(file_and_table_state(empty_path), before_empty)

            incompatible = Path(tmp) / "old-incompatible.sqlite3"
            raw = sqlite3.connect(incompatible)
            try:
                raw.execute(
                    "CREATE TABLE snapshots (league TEXT, roster TEXT, issued TEXT)")
                raw.execute(
                    "CREATE TABLE appearances (game TEXT, player TEXT, date TEXT)")
                raw.commit()
            finally:
                raw.close()
            before_bad = file_and_table_state(incompatible)
            with self.assertRaises(service.DatabaseMigrationRequiredError) as caught:
                service.connect_readonly(incompatible)
            self.assertEqual(caught.exception.code,
                             service.DATABASE_MIGRATION_REQUIRED)
            self.assertEqual(caught.exception.details["missingColumns"],
                             {"appearances": ["body"], "snapshots": ["body"]})
            bad_cli = run_cli(["--db", str(incompatible), "projections",
                               "--league", "1", "--roster", "7"])
            self.assertEqual(bad_cli.returncode, 1)
            bad_error = json.loads(bad_cli.stderr)
            self.assertEqual(bad_error["code"], service.DATABASE_MIGRATION_REQUIRED)
            self.assertEqual(file_and_table_state(incompatible), before_bad)

    def test_cli_read_routes_return_saved_projections_without_mutation(self):
        with tempdir("d09-cli-") as tmp:
            path = Path(tmp) / "db.sqlite3"
            reference = Path(tmp) / "reference.sqlite3"
            make_migrated_db(path)
            make_migrated_db(reference, missing_coverage=False)
            # Explicit writable connect restores missing coverage on the
            # reference copy only; the ordinary read path never backfills.
            ref_db = service.connect(reference)
            try:
                self.assertEqual(
                    ref_db.execute("SELECT COUNT(*) FROM appearance_coverage").fetchone()[0],
                    1)
            finally:
                ref_db.close()
            before = file_and_table_state(path)
            reference_projection = run_cli([
                "--db", str(reference), "projections",
                "--league", "1", "--roster", "7"])
            self.assertEqual(reference_projection.returncode, 0)
            reference_payload = json.loads(reference_projection.stdout)

            for args in LEGACY_CLI_ROUTES:
                result = run_cli(["--db", str(path), *args])
                self.assertEqual(result.returncode, 0,
                                 f"{args}: {result.stderr[-500:]}")
                payload = json.loads(result.stdout)
                self.assertIsInstance(payload, dict)
                if args[:1] == ["projections"]:
                    self.assertEqual(payload, reference_payload)
                    self.assertIn("Probe Player", result.stdout)
                    self.assertEqual(payload["players"][0]["games"][0]
                                     ["projectedFpts"], 25.0)
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(after["counts"]["appearance_coverage"], 0)
            self.assertEqual(sorted(os.listdir(tmp)),
                             ["db.sqlite3", "reference.sqlite3"])

    def test_http_get_routes_at_boundary_do_not_mutate_or_backfill(self):
        with tempdir("d09-api-") as tmp:
            path = Path(tmp) / "db.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            server, thread = start_api_server(path)
            try:
                for route in API_ROUTES:
                    status, body = api_get(server, route)
                    self.assertEqual(status, 200, f"{route}: {body[:300]}")
                    payload = json.loads(body)
                    self.assertIsInstance(payload, dict)
                    if route.endswith("/rosters/7/projections"):
                        self.assertIn("Probe Player", body.decode())
                        self.assertEqual(
                            payload["players"][0]["games"][0]["projectedFpts"],
                            25.0)
                        self.assertEqual(payload["issuedAt"], SNAPSHOT_ISSUED)
            finally:
                stop_api_server(server, thread)
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(after["counts"]["appearance_coverage"], 0)
            self.assertEqual(sorted(os.listdir(tmp)), ["db.sqlite3"])

    def test_readonly_database_file_and_directory_support_reads(self):
        with tempdir("d09-readonly-fs-") as tmp:
            directory = Path(tmp) / "store"
            directory.mkdir()
            path = directory / "db.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            os.chmod(path, 0o444)
            os.chmod(directory, 0o555)
            try:
                for args in READONLY_CLI_ROUTES:
                    result = run_cli(["--db", str(path), *args])
                    self.assertEqual(result.returncode, 0,
                                     f"{args}: {result.stderr[-500:]}")
                server, thread = start_api_server(path)
                try:
                    for route in API_ROUTES:
                        status, body = api_get(server, route)
                        self.assertEqual(status, 200,
                                         f"{route}: {body[:300]}")
                finally:
                    stop_api_server(server, thread)
            finally:
                os.chmod(directory, 0o755)
                os.chmod(path, 0o644)
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(after["counts"]["appearance_coverage"], 0)

    def test_legacy_readable_schema_routes_and_optional_tables(self):
        with tempdir("d09-legacy-") as tmp:
            path = Path(tmp) / "legacy.sqlite3"
            make_legacy_db(path)
            before = file_and_table_state(path)
            for args in LEGACY_CLI_ROUTES:
                result = run_cli(["--db", str(path), *args])
                self.assertEqual(result.returncode, 0,
                                 f"{args}: {result.stderr[-500:]}")
                json.loads(result.stdout)
            # Lock-In tables are an additive optional subsystem: the read
            # either works or reports precise migration-required without
            # mutating the legacy schema.
            lock_list = run_cli(["--db", str(path), "lock-in", "list",
                                 "--league", "1"])
            if lock_list.returncode == 0:
                self.assertIsInstance(json.loads(lock_list.stdout), dict)
            else:
                error = json.loads(lock_list.stderr)
                self.assertEqual(error["code"],
                                 service.DATABASE_MIGRATION_REQUIRED)
            server, thread = start_api_server(path)
            try:
                for route in API_ROUTES:
                    status, body = api_get(server, route)
                    self.assertEqual(status, 200, f"{route}: {body[:300]}")
            finally:
                stop_api_server(server, thread)
            after = file_and_table_state(path)
            self.assertEqual(before, after)
            self.assertEqual(before["counts"], after["counts"])
            self.assertNotIn("appearance_coverage", after["counts"])
            self.assertNotIn("appearance_revisions", after["counts"])
            self.assertNotIn("schedule_revisions", after["counts"])
            self.assertNotIn("final_game_coverage", after["counts"])
            self.assertNotIn("closing_evidence_meta", after["counts"])
            # Direct read helpers tolerate absent optional sidecars.
            db = service.connect_readonly(path)
            try:
                audit = service.period_audit(db)
                self.assertEqual(audit["revisions"]["distinctRevisions"], 0)
                self.assertEqual(audit["current"]["rows"], 1)
                final_audit = service.final_coverage_audit(db)
                self.assertEqual(final_audit["coverage"]["total"], 0)
                self.assertEqual(service.closing_audit(db)["evidence"]["rows"], 0)
                self.assertEqual(service.import_integrity_audit(db)["units"], 0)
                self.assertEqual(schedule.schedule_state(db, league="1")["revisions"], [])
                history = service.player_history(
                    db, service.snapshot(db, "1", "7"), "101", 10,
                    "appearances")
                self.assertEqual(history["player"]["id"], "101")
                self.assertIn("appearanceCoverage", history)
            finally:
                db.close()
            self.assertEqual(file_and_table_state(path), before)

    def test_explicit_backfill_runs_only_through_writable_migration_owner(self):
        with tempdir("d09-backfill-") as tmp:
            path = Path(tmp) / "restored.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            db = service.connect_readonly(path)
            try:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_coverage").fetchone()[0],
                    0)
            finally:
                db.close()
            self.assertEqual(file_and_table_state(path), before)

            writable = service.connect(path)
            try:
                rows = writable.execute(
                    "SELECT game, player, first_known_from FROM appearance_coverage"
                ).fetchall()
            finally:
                writable.close()
            self.assertEqual(rows, [("0022600001", "101", APPEARANCE_KNOWN_FROM)])

            # Direct migration-owner call on a writable restored copy.
            raw = sqlite3.connect(path)
            try:
                raw.execute("DELETE FROM appearance_coverage")
                raw.commit()
                service.initialize_schema(raw)
                raw.commit()
                rows = raw.execute(
                    "SELECT game, player, first_known_from FROM appearance_coverage"
                ).fetchall()
            finally:
                raw.close()
            self.assertEqual(rows, [("0022600001", "101", APPEARANCE_KNOWN_FROM)])

    def test_live_wal_rows_visible_to_readonly_connection(self):
        with tempdir("d09-wal-") as tmp:
            path = Path(tmp) / "wal.sqlite3"
            make_migrated_db(path)
            writer = sqlite3.connect(path)
            try:
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute(
                    "INSERT INTO inputs(name, body) VALUES (?, ?)",
                    ("d09:live-wal", pack({"ok": True})))
                writer.commit()
                wal = Path(str(path) + "-wal")
                self.assertTrue(wal.exists() and wal.stat().st_size > 0)
                reader = service.connect_readonly(path)
                try:
                    row = reader.execute(
                        "SELECT body FROM inputs WHERE name=?",
                        ("d09:live-wal",)).fetchone()
                    self.assertIsNotNone(row)
                    self.assertEqual(service.unpack(row[0]), {"ok": True})
                finally:
                    reader.close()
            finally:
                writer.close()

    def test_failed_backfill_does_not_mask_read_result(self):
        with tempdir("d09-readonly-backfill-") as tmp:
            path = Path(tmp) / "db.sqlite3"
            make_migrated_db(path)
            before = file_and_table_state(path)
            # Simulate an unwritable DB where a migration would fail; the
            # read-only connection still serves the saved snapshot.
            os.chmod(path, 0o444)
            try:
                result = run_cli(["--db", str(path), "projections",
                                  "--league", "1", "--roster", "7"])
                self.assertEqual(result.returncode, 0, result.stderr[-500:])
                self.assertIn("Probe Player", result.stdout)
            finally:
                os.chmod(path, 0o644)
            self.assertEqual(file_and_table_state(path), before)

    def test_schedule_parse_and_validate_do_not_create_absent_database(self):
        with tempdir("d09-schedule-") as tmp:
            path = Path(tmp) / "absent" / "schedule.sqlite3"
            nba = run_cli([
                "--db", str(path), "schedule", "parse-nba",
                "--file", str(FIXTURES / "nba_schedule_raw_2027.json")])
            self.assertEqual(nba.returncode, 0, nba.stderr[-500:])
            self.assertEqual(json.loads(nba.stdout)["season"], "2027")
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())
            boundaries = run_cli([
                "--db", str(path), "schedule", "validate-boundaries",
                "--file", str(FIXTURES / "boundaries_2027.json")])
            self.assertEqual(boundaries.returncode, 0, boundaries.stderr[-500:])
            self.assertTrue(json.loads(boundaries.stdout)["valid"])
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())

    def test_form_validation_main_closes_connection_and_preserves_transactions(self):
        with tempdir("d09-form-validation-") as tmp:
            path = Path(tmp) / "validation.sqlite3"
            db = service.connect(path)
            try:
                db.execute("CREATE TABLE d09_probe_marker (label TEXT NOT NULL)")
                db.commit()
            finally:
                db.close()
            captured = []
            original_connect = form_validation.service.connect
            original_run = form_validation.run_validation

            def recording_connect(value):
                connection = original_connect(value)
                captured.append(connection)
                return connection

            def successful_run(connection, **kwargs):
                connection.execute(
                    "INSERT INTO d09_probe_marker VALUES ('success')")
                return {"ok": True}

            def failing_run(connection, **kwargs):
                connection.execute(
                    "INSERT INTO d09_probe_marker VALUES ('failure')")
                raise RuntimeError("validation boom")

            form_validation.service.connect = recording_connect
            try:
                form_validation.run_validation = successful_run
                output = StringIO()
                with redirect_stdout(output):
                    form_validation.main(
                        ["--db", str(path), "--skip-tuning"])
                self.assertEqual(json.loads(output.getvalue()), {"ok": True})
                success_connection = captured[-1]
                with self.assertRaises(sqlite3.ProgrammingError):
                    success_connection.execute("SELECT 1").fetchone()

                form_validation.run_validation = failing_run
                with self.assertRaises(RuntimeError) as raised:
                    with redirect_stdout(StringIO()):
                        form_validation.main(
                            ["--db", str(path), "--skip-tuning"])
                self.assertEqual(str(raised.exception), "validation boom")
                failure_connection = captured[-1]
                with self.assertRaises(sqlite3.ProgrammingError):
                    failure_connection.execute("SELECT 1").fetchone()
            finally:
                form_validation.service.connect = original_connect
                form_validation.run_validation = original_run

            check = sqlite3.connect(path)
            try:
                rows = check.execute(
                    "SELECT label FROM d09_probe_marker ORDER BY rowid").fetchall()
            finally:
                check.close()
            self.assertEqual(rows, [("success",)])


if __name__ == "__main__":
    unittest.main()
