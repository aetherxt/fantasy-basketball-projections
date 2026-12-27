"""D05 regressions for the retained role-event migration baseline resolver."""
from __future__ import annotations

import hashlib
import os
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import role_events
from . import test_role_event_revisions as role_tests

MISSING = object()
LEGACY_ROLE_EVENTS_SQL = """
CREATE TABLE role_events (
    player TEXT NOT NULL,
    effective_date TEXT NOT NULL,
    event_type TEXT NOT NULL,
    known_from TEXT NOT NULL,
    body BLOB NOT NULL,
    PRIMARY KEY(player, effective_date, event_type, known_from)
) WITHOUT ROWID
"""


def _env(override=MISSING):
    """Patch os.environ with a clean FANTASY_PROJECTIONS_BASELINE_DB value."""
    env = {key: value for key, value in os.environ.items()
           if key != role_tests.BASELINE_DB_ENV}
    if override is not MISSING:
        env[role_tests.BASELINE_DB_ENV] = override
    return mock.patch.dict(os.environ, env, clear=True)


def _pre_c17_fixture(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(LEGACY_ROLE_EVENTS_SQL)
        conn.commit()
    finally:
        conn.close()
    return path


def _sqlite_with_table(path, statement):
    conn = sqlite3.connect(path)
    try:
        conn.execute(statement)
        conn.commit()
    finally:
        conn.close()
    return path


def _migrated_fixture(path):
    _pre_c17_fixture(path)
    conn = sqlite3.connect(path)
    try:
        role_events.ensure_schema(conn)
        conn.commit()
    finally:
        conn.close()
    return path


def _run_migration_test():
    test = role_tests.RoleEventMigrationTest(
        "test_restored_db_migration_twice_preserves_legacy_rows_and_notes")
    result = unittest.TestResult()
    test.run(result)
    return result


class RoleEventBaselineResolverTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory(prefix="d05-role-event-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_default_backup_path_and_env_constant(self):
        self.assertEqual(role_tests.BASELINE_DB_ENV,
                         "FANTASY_PROJECTIONS_BASELINE_DB")
        project = Path(role_tests.__file__).resolve().parents[1]
        expected = (project / "data" / "backups" /
                    "player-projections-main-backup-20261224-183136.sqlite3")
        self.assertEqual(role_tests.DEFAULT_BASELINE_DB, expected)
        self.assertNotIn(
            "fantasy-projections-baseline-goal-corrective-c-20261223-180348",
            role_tests.DEFAULT_BASELINE_DB.as_posix())

    def test_default_fixture_is_used_when_override_is_unset(self):
        default = _pre_c17_fixture(self.tmp / "data" / "backups" / "backup.db")
        with _env(), mock.patch.object(
                role_tests, "DEFAULT_BASELINE_DB", default):
            path, reason = role_tests._resolve_baseline_db()
        self.assertEqual(path, default)
        self.assertIsNone(reason)
        self.assertIsNone(role_tests._baseline_fixture_problem(default))

    def test_explicit_override_takes_precedence_over_default(self):
        default = _pre_c17_fixture(self.tmp / "default.db")
        override = _pre_c17_fixture(self.tmp / "override.db")
        with _env(str(override)), mock.patch.object(
                role_tests, "DEFAULT_BASELINE_DB", default):
            path, reason = role_tests._resolve_baseline_db()
        self.assertEqual(path, override)
        self.assertIsNone(reason)

    def test_blank_override_is_treated_as_unset(self):
        default = _pre_c17_fixture(self.tmp / "default.db")
        for value in ("", "   "):
            with self.subTest(value=value), _env(value), mock.patch.object(
                    role_tests, "DEFAULT_BASELINE_DB", default):
                path, reason = role_tests._resolve_baseline_db()
            self.assertEqual(path, default)
            self.assertIsNone(reason)

    def test_bad_override_reports_path_and_cause_without_fallback(self):
        default = _pre_c17_fixture(self.tmp / "default.db")
        missing = self.tmp / "missing.sqlite3"
        directory = self.tmp / "directory"
        directory.mkdir()
        not_sqlite = self.tmp / "not-sqlite.sqlite3"
        not_sqlite.write_text("not a sqlite database", encoding="utf-8")
        no_legacy_table = _sqlite_with_table(
            self.tmp / "no-legacy-table.sqlite3", "CREATE TABLE other (x)")
        bad_columns = _sqlite_with_table(
            self.tmp / "bad-columns.sqlite3",
            "CREATE TABLE role_events (player TEXT)")
        migrated = _migrated_fixture(self.tmp / "migrated.sqlite3")
        broken_link = self.tmp / "broken.sqlite3"
        broken_link.symlink_to(self.tmp / "absent-target.sqlite3")
        cases = (
            ("missing", missing, "missing"),
            ("broken symlink", broken_link, "broken symlink"),
            ("directory", directory, "not a regular file"),
            ("not sqlite", not_sqlite, "invalid or unreadable SQLite"),
            ("missing table", no_legacy_table,
             "missing legacy role_events table"),
            ("bad columns", bad_columns, "lacks columns"),
            ("migrated", migrated, "already contains C17 role-event sidecar"),
        )
        for label, bad, cause in cases:
            with self.subTest(case=label), _env(str(bad)), mock.patch.object(
                    role_tests, "DEFAULT_BASELINE_DB", default):
                path, reason = role_tests._resolve_baseline_db()
            self.assertIsNone(path)
            self.assertIn(role_tests.BASELINE_DB_ENV, reason)
            self.assertIn(str(bad), reason)
            self.assertIn(cause, reason)
            self.assertNotIn(str(default), reason)

    def test_unreadable_override_reports_path_and_cause(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("running as root ignores chmod read restrictions")
        default = _pre_c17_fixture(self.tmp / "default.db")
        unreadable = _pre_c17_fixture(self.tmp / "unreadable.db")
        unreadable.chmod(0)
        try:
            try:
                unreadable.open("rb").close()
            except PermissionError:
                pass
            else:
                self.skipTest("file permissions do not deny reads here")
            with _env(str(unreadable)), mock.patch.object(
                    role_tests, "DEFAULT_BASELINE_DB", default):
                path, reason = role_tests._resolve_baseline_db()
        finally:
            unreadable.chmod(0o600)
        self.assertIsNone(path)
        self.assertIn(str(unreadable), reason)
        self.assertIn("unreadable", reason)

    def test_missing_or_unusable_default_reports_path_and_cause(self):
        missing = self.tmp / "missing-default.sqlite3"
        not_sqlite = self.tmp / "not-sqlite-default.sqlite3"
        not_sqlite.write_text("still not sqlite", encoding="utf-8")
        migrated = _migrated_fixture(self.tmp / "migrated-default.sqlite3")
        cases = (
            (missing, "missing"),
            (not_sqlite, "invalid or unreadable SQLite"),
            (migrated, "already contains C17 role-event sidecar"),
        )
        for default, cause in cases:
            with self.subTest(default=default.name), _env(), mock.patch.object(
                    role_tests, "DEFAULT_BASELINE_DB", default):
                path, reason = role_tests._resolve_baseline_db()
            self.assertIsNone(path)
            self.assertIn(
                "usable retained pre-C17 role-event baseline unavailable",
                reason)
            self.assertIn(str(default), reason)
            self.assertIn(cause, reason)

    def test_resolver_does_not_mutate_source_or_create_sidecars(self):
        fixture = _pre_c17_fixture(self.tmp / "source.db")
        before_bytes = fixture.read_bytes()
        before_digest = hashlib.sha256(before_bytes).hexdigest()
        before_stat = fixture.stat()
        before_files = sorted(path.name for path in self.tmp.iterdir())
        with _env(str(fixture)), mock.patch.object(
                role_tests, "DEFAULT_BASELINE_DB", self.tmp / "missing.db"):
            path, reason = role_tests._resolve_baseline_db()
        self.assertEqual(path, fixture)
        self.assertIsNone(reason)
        after_stat = fixture.stat()
        self.assertEqual(fixture.read_bytes(), before_bytes)
        self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(),
                         before_digest)
        self.assertEqual(after_stat.st_size, before_stat.st_size)
        self.assertEqual(after_stat.st_mtime_ns, before_stat.st_mtime_ns)
        self.assertEqual(sorted(path.name for path in self.tmp.iterdir()),
                         before_files)

    def test_migration_test_runs_twice_on_synthetic_default_fixture(self):
        fixture = _pre_c17_fixture(self.tmp / "main" / "backup.db")
        before_digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
        before_files = sorted(path.name for path in fixture.parent.iterdir())
        with _env(), mock.patch.object(
                role_tests, "DEFAULT_BASELINE_DB", fixture):
            result = _run_migration_test()
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(result.failures, [])
        self.assertEqual(result.errors, [])
        self.assertEqual(result.skipped, [])
        self.assertTrue(result.wasSuccessful())
        self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(),
                         before_digest)
        self.assertEqual(sorted(path.name for path in fixture.parent.iterdir()),
                         before_files)

    def test_migration_test_uses_explicit_override_with_default_absent(self):
        fixture = _pre_c17_fixture(self.tmp / "override.db")
        before_digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
        default = self.tmp / "missing-default.db"
        with _env(str(fixture)), mock.patch.object(
                role_tests, "DEFAULT_BASELINE_DB", default):
            result = _run_migration_test()
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(result.failures, [])
        self.assertEqual(result.errors, [])
        self.assertEqual(result.skipped, [])
        self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(),
                         before_digest)

    def test_migration_test_skips_cleanly_when_no_fixture_is_usable(self):
        missing = self.tmp / "missing-default.db"
        with _env(), mock.patch.object(
                role_tests, "DEFAULT_BASELINE_DB", missing):
            result = _run_migration_test()
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(result.failures, [])
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.skipped), 1)
        reason = result.skipped[0][1]
        self.assertIn(str(missing), reason)
        self.assertIn("missing", reason)

    def test_migration_test_bad_override_reports_path_and_cause(self):
        default = _pre_c17_fixture(self.tmp / "default.db")
        default_digest = hashlib.sha256(default.read_bytes()).hexdigest()
        bad = self.tmp / "bad-override.db"
        bad.write_text("bad override contents", encoding="utf-8")
        with _env(str(bad)), mock.patch.object(
                role_tests, "DEFAULT_BASELINE_DB", default):
            result = _run_migration_test()
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(result.failures, [])
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.skipped), 1)
        reason = result.skipped[0][1]
        self.assertIn(role_tests.BASELINE_DB_ENV, reason)
        self.assertIn(str(bad), reason)
        self.assertIn("invalid or unreadable SQLite", reason)
        self.assertNotIn(str(default), reason)
        self.assertEqual(hashlib.sha256(default.read_bytes()).hexdigest(),
                         default_digest)


if __name__ == "__main__":
    unittest.main()
