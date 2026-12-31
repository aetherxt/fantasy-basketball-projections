"""Tests for A14b durable injury-report edition history and as-of readers."""
from __future__ import annotations

import datetime as dt_mod
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import absence_pilot, calibration, injury_report_history as history
from . import service, sources

PACKAGE_DIR = Path(__file__).resolve().parent
TRACK_ROOT = PACKAGE_DIR.parent
BASELINE_DB_ENV = "FANTASY_PROJECTIONS_BASELINE_DB"
DEFAULT_BASELINE_DB = (
    TRACK_ROOT / "data" / "backups" /
    "player-projections-main-backup-20261221-022627.sqlite3")
# Frozen 20261221-022627 pre-corrective baseline identity (from A01c/A14b and
# the durable backup retained by the historical-work archive).
FROZEN_BASELINE_DB_BYTES = 77225984
FROZEN_BASELINE_DB_SHA256 = (
    "28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7")
_BASELINE_FINGERPRINTS = {}
REAL_RESEARCH = (sources.WORKSPACE_ROOT / "research" /
                 "week5-lineup-2026-11-16")
REAL_PDF = REAL_RESEARCH / "injury-report-2026-11-16-0215ET.pdf"
REAL_TEXT = REAL_RESEARCH / "injury-report.txt"
UTCNOW = dt_mod.datetime(2026, 11, 16, 12, 0, tzinfo=dt_mod.timezone.utc)


def _utc(text):
    return history._parse_ts(text)


def _baseline_fingerprint(path):
    """Return (bytes, sha256) for a baseline candidate without opening SQLite."""
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    cached = _BASELINE_FINGERPRINTS.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    result = (stat.st_size, digest.hexdigest())
    _BASELINE_FINGERPRINTS[key] = result
    return result


def _resolve_baseline_db():
    """Resolve the frozen historical baseline fixture.

    Uses the `FANTASY_PROJECTIONS_BASELINE_DB` override convention first, then
    the durable project-relative backup. Only a readable, byte-identical copy of
    the frozen 20261221-022627 baseline is accepted; callers skip with an
    explicit reason when no candidate is available.
    """
    explicit = os.environ.get(BASELINE_DB_ENV)
    candidates = []
    if explicit:
        candidates.append((Path(explicit).expanduser(),
                           f"{BASELINE_DB_ENV} override"))
    candidates.append((DEFAULT_BASELINE_DB, "retained baseline backup"))
    problems = []
    for path, label in candidates:
        if not path.is_file():
            problems.append(f"{label} missing at {path}")
            continue
        try:
            size, digest = _baseline_fingerprint(path)
        except OSError as error:
            problems.append(f"{label} unreadable at {path}: {error}")
            continue
        if (size != FROZEN_BASELINE_DB_BYTES or
                digest != FROZEN_BASELINE_DB_SHA256):
            problems.append(
                f"{label} at {path} does not match frozen baseline "
                f"20261221-022627 (size={size}, sha256={digest})")
            continue
        return path, None
    return None, "frozen baseline DB unavailable: " + "; ".join(problems)


def _baseline_schedule_games(baseline_db):
    with TemporaryDirectory(prefix="a14b-sched-") as tmp:
        path = Path(tmp) / "baseline.sqlite3"
        shutil.copyfile(baseline_db, path)
        os.chmod(path, 0o600)
        db = sqlite3.connect(path)
        try:
            return history.saved_schedule_games(db)
        finally:
            db.close()


def _paywall_pack(value):
    return gzip.compress(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                   allow_nan=False).encode(),
        compresslevel=4, mtime=0)


def _slot(team, opponent, status):
    return {
        "team": team, "opponent": opponent, "status": status,
        "explicitNotYetSubmitted": status == "not_yet_submitted",
        "statusRowSeen": status == "submitted",
        "teamNamedInReport": status != "unknown",
    }


def make_edition(published, *, observed=None, games=None, statuses=None,
                 unmatched=None, report_date=None, report_dates=None,
                 game_id="g1", date="2026-11-16", home="NYK", away="BOS",
                 home_name="New York Knicks", away_name="Boston Celtics",
                 matchup="BOS@NYK", tipoff="2026-11-16T23:30:00Z",
                 slots=None, schema="report-edition-a14b-1",
                 parser="test-parser-1", source=None):
    if observed is None:
        observed = (_utc(published) + dt_mod.timedelta(minutes=1)).isoformat()
    if games is None:
        if slots is None:
            slots = {away: "submitted", home: "submitted"}
        if isinstance(slots, dict):
            slot_rows = []
            for team, status in slots.items():
                opponent = home if team == away else (away if team == home else None)
                slot_rows.append(_slot(team, opponent, status))
        else:
            slot_rows = [_slot(team, None, status) for team, status in slots]
        games = [{
            "gameId": game_id, "date": date, "matchup": matchup,
            "home": home, "away": away, "tipoff": tipoff,
            "slots": slot_rows,
        }]
    normalized_games = []
    for game in games:
        item = dict(game)
        raw_slots = item.get("slots")
        if isinstance(raw_slots, dict):
            slot_rows = []
            for team, status in raw_slots.items():
                other = (item.get("home") if team == item.get("away")
                         else (item.get("away") if team == item.get("home") else None))
                slot_rows.append(_slot(team, other, status))
            item["slots"] = slot_rows
        elif raw_slots is None:
            item["slots"] = []
        normalized_games.append(item)
    normalized_statuses = []
    for index, item in enumerate(statuses or ()):
        if isinstance(item, dict):
            row = dict(item)
            row.setdefault("statusSource", "TEST_REPORT")
            row.setdefault("detail", "Ankle")
            row.setdefault("rawPlayer", "Test, Player")
            normalized_statuses.append(row)
        else:
            gid, pid, raw, team = item[:4]
            detail = item[4] if len(item) > 4 else "Ankle"
            normalized_statuses.append({
                "gameId": gid, "playerId": pid, "team": team,
                "status": raw, "detail": detail, "rawPlayer": "Test, Player",
                "statusSource": "TEST_REPORT",
            })
    game_dates = sorted({game.get("date") for game in normalized_games
                         if game.get("date")})
    if report_dates is None:
        report_dates = sorted(set(game_dates) |
                              ({date} if date else set()))
    if report_date is None:
        report_date = date or (_utc(published).date().isoformat())
    # Include an explicitly named date for report_id derivation when provided.
    if date and date not in report_dates and not game_dates:
        report_dates = sorted(set(report_dates) | {date})
    payload = {
        "schemaVersion": schema,
        "parserVersion": parser,
        "issued": published,
        "issuedUtc": _utc(published).isoformat(),
        "reportDate": report_date,
        "reportDates": report_dates,
        "games": normalized_games,
        "matchedReports": normalized_statuses,
        "unmatchedStatusRows": list(unmatched or []),
        "unreportedScheduleGames": [],
        "anomalies": [],
        "gaps": {},
        "observedAt": _utc(observed).isoformat(),
        "observedAtSource": "test_observation",
        "sourceFiles": {},
    }
    if source is not None:
        payload["source"] = source
    if normalized_statuses:
        payload["playerReportCounts"] = {
            "totalStatusRows": len(normalized_statuses) + len(unmatched or []),
            "matched": len(normalized_statuses),
            "unmatched": len(unmatched or []),
            "ambiguous": 0,
            "uniqueMatchedGamePlayerPairs": len(normalized_statuses),
        }
    return payload


class InjuryReportHistoryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory(prefix="a14b-test-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db = sqlite3.connect(self.tmp / "store.sqlite3")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE inputs (name TEXT PRIMARY KEY, body BLOB)")
        history.migrate(self.db, now="2026-11-16T00:00:00+00:00")

    def ingest(self, edition, **kwargs):
        kwargs.setdefault("recorded_at",
                          edition.get("observedAt") or "2026-11-16T00:00:00+00:00")
        return history.ingest_edition(self.db, edition, **kwargs)

    # -- schema / migration -------------------------------------------------

    def test_migration_idempotent_append_only_triggers_and_ledger(self):
        with TemporaryDirectory(prefix="a14b-mig-") as tmp:
            fresh = sqlite3.connect(Path(tmp) / "fresh.sqlite3")
            try:
                first = history.migrate(fresh, now="2026-11-16T00:01:00+00:00")
                second = history.migrate(fresh, now="2026-11-16T00:02:00+00:00")
            finally:
                fresh.close()
        self.assertEqual(first["applied"], [history.SCHEMA_VERSION])
        self.assertFalse(first["alreadyApplied"])
        self.assertEqual(second["applied"], [])
        self.assertTrue(second["alreadyApplied"])
        self.assertFalse(second["changed"])
        # The setUp database is already migrated; re-running is a no-op.
        again = history.migrate(self.db, now="2026-11-16T00:03:00+00:00")
        self.assertEqual(again["applied"], [])
        self.assertTrue(again["alreadyApplied"])
        self.assertEqual(history._count(self.db, "injury_report_history_migrations"), 1)
        ledger = self.db.execute(
            "SELECT version, name, details FROM injury_report_history_migrations"
        ).fetchone()
        self.assertEqual(ledger[0], history.SCHEMA_VERSION)
        self.assertEqual(ledger[1], history.MIGRATION_NAME)
        details = json.loads(ledger[2])
        self.assertEqual(details["contractVersion"], history.CONTRACT_VERSION)
        tables = {row[0] for row in self.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        for table in history._APPEND_ONLY_TABLES:
            self.assertIn(table, tables)
            self.assertIn(f"{table}_no_update", {
                row[0] for row in self.db.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'")})
        self.ingest(make_edition(
            "2026-11-16T18:00:00+00:00",
            statuses=[("g1", "p1", "Out", "BOS")]))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute(
                "UPDATE injury_report_editions SET source='tampered'")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("DELETE FROM injury_report_player_statuses")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("DELETE FROM injury_report_editions")

    # -- Out -> Questionable -> cleared with submission present/absent -------

    def test_out_questionable_cleared_with_confirmed_submission(self):
        out = self.ingest(make_edition(
            "2026-11-16T18:00:00+00:00",
            statuses=[("g1", "p1", "Out", "BOS")]))
        question = self.ingest(make_edition(
            "2026-11-16T19:00:00+00:00",
            statuses=[("g1", "p1", "Questionable", "BOS")]))
        clear = self.ingest(make_edition(
            "2026-11-16T20:00:00+00:00", statuses=[]))
        self.assertEqual(clear["clearingRowsAdded"], 1)
        snapshot = history.status_as_of(
            self.db, "2026-11-16T20:30:00+00:00")
        status = snapshot["statusIndex"]["g1|p1"]
        self.assertEqual(status["status"], "not_listed")
        self.assertTrue(status["cleared"])
        self.assertTrue(status["derived"])
        self.assertEqual(status["priorEditionId"], question["editionId"])
        self.assertEqual(status["priorStatus"], "Questionable")
        self.assertEqual(status["clearingEditionId"], clear["editionId"])
        self.assertEqual(len(snapshot["clears"]), 1)
        self.assertEqual(snapshot["clears"][0]["basis"], history.CLEAR_BASIS)
        self.assertEqual(snapshot["provenance"]["status"], "available")
        self.assertTrue(snapshot["provenance"]["strictPointInTime"])
        self.assertEqual(history._count(self.db, "injury_report_clears"), 1)
        earlier = history.status_as_of(
            self.db, "2026-11-16T18:30:00+00:00")["statusIndex"]["g1|p1"]
        self.assertEqual(earlier["status"], "out")
        self.assertFalse(earlier["cleared"])
        middle = history.status_as_of(
            self.db, "2026-11-16T19:30:00+00:00")["statusIndex"]["g1|p1"]
        self.assertEqual(middle["status"], "questionable")
        injuries, provenance = history.replay_injuries_at(
            self.db, "2026-11-16T20:30:00+00:00")
        self.assertEqual(injuries[("g1", "p1")]["status"], "not_listed")
        self.assertEqual(injuries[("g1", "p1")]["rawStatus"], "not_listed")
        self.assertEqual(injuries[("g1", "p1")]["availabilityStatus"], "available")
        self.assertTrue(injuries[("g1", "p1")]["cleared"])
        self.assertEqual(provenance["rowsKnown"], 1)
        self.assertEqual(provenance["derivedClearsKnown"], 1)
        self.assertTrue(provenance["strictPointInTime"])
        alias_injuries, alias_provenance = history.injuries_as_of(
            self.db, "2026-11-16T20:30:00+00:00")
        self.assertEqual(alias_injuries[("g1", "p1")]["status"], "not_listed")
        self.assertEqual(alias_provenance["rowsKnown"], 1)
        player = history.player_status_as_of(
            self.db, "p1", "2026-11-16T20:30:00+00:00")
        self.assertEqual(len(player["statuses"]), 1)
        self.assertEqual([item["kind"] for item in player["timeline"]],
                         ["listing", "listing", "clear"])
        self.assertEqual([item["status"] for item in player["timeline"]],
                         ["out", "questionable", "not_listed"])
        self.assertEqual(history._count(self.db, "injury_report_editions"), 3)
        self.assertNotEqual(out["editionId"], question["editionId"])
        rows = history.report_rows_as_of(
            self.db, "2026-11-16T20:30:00+00:00",
            team_id_lookup={"BOS": "1", "NYK": "2"})
        self.assertEqual(len(rows), 3)
        clear_rows = [row for row in rows if row["derived"]]
        self.assertEqual(len(clear_rows), 1)
        self.assertEqual(clear_rows[0]["status"], "available")
        self.assertEqual(clear_rows[0]["rawStatus"], "not_listed")
        self.assertEqual(clear_rows[0]["player_id"], "p1")
        self.assertEqual(clear_rows[0]["team_id"], "1")

    def test_missing_not_yet_conflict_and_unknown_slots_never_clear(self):
        for slot_status in ("not_yet_submitted", "missing", "conflict", "unknown"):
            with self.subTest(slot_status=slot_status):
                with TemporaryDirectory(prefix="a14b-test-") as tmp:
                    db = sqlite3.connect(Path(tmp) / "slots.sqlite3")
                    try:
                        db.execute("CREATE TABLE inputs (name TEXT PRIMARY KEY, body BLOB)")
                        history.migrate(db)
                        history.ingest_edition(db, make_edition(
                            "2026-11-16T18:00:00+00:00",
                            statuses=[("g1", "p1", "Out", "BOS")]))
                        result = history.ingest_edition(db, make_edition(
                            "2026-11-16T20:00:00+00:00", statuses=[],
                            slots={"BOS": slot_status, "NYK": "submitted"}))
                        self.assertEqual(result["clearingRowsAdded"], 0)
                        snapshot = history.status_as_of(
                            db, "2026-11-16T20:30:00+00:00")
                        status = snapshot["statusIndex"]["g1|p1"]
                        self.assertEqual(status["status"], "out")
                        self.assertFalse(status["cleared"])
                        self.assertEqual(history._count(db, "injury_report_clears"), 0)
                        team = history.team_submission_as_of(
                            db, "g1", "BOS", "2026-11-16T20:30:00+00:00")
                        self.assertEqual(team["status"], slot_status)
                        self.assertFalse(team["clearingEligible"])
                        rows = history.report_rows_as_of(
                            db, "2026-11-16T20:30:00+00:00",
                            team_id_lookup={"BOS": "1", "NYK": "2"})
                        self.assertFalse(any(row["derived"] for row in rows))
                    finally:
                        db.close()

    def test_submitted_vs_not_yet_explicit_team_submission_reader(self):
        self.ingest(make_edition(
            "2026-11-16T18:00:00+00:00", statuses=[],
            slots={"BOS": "submitted", "NYK": "not_yet_submitted"}))
        bos = history.team_submission_as_of(
            self.db, "g1", "BOS", "2026-11-16T18:30:00+00:00")
        nyk = history.team_submission_as_of(
            self.db, "g1", "NYK", "2026-11-16T18:30:00+00:00")
        missing = history.team_submission_as_of(
            self.db, "g1", "LAL", "2026-11-16T18:30:00+00:00")
        self.assertEqual(bos["status"], "submitted")
        self.assertTrue(bos["clearingEligible"])
        self.assertTrue(bos["statusRowSeen"])
        self.assertEqual(nyk["status"], "not_yet_submitted")
        self.assertFalse(nyk["clearingEligible"])
        self.assertTrue(nyk["explicitNotYetSubmitted"])
        self.assertEqual(missing["status"], "no_edition")
        self.assertFalse(missing["clearingEligible"])
        self.assertFalse(missing["available"])
        # A confirmed submission clears; explicit NOT YET SUBMITTED does not.
        with TemporaryDirectory(prefix="a14b-test-") as tmp:
            for slot_status, expect_cleared in (
                    ("submitted", True), ("not_yet_submitted", False)):
                db = sqlite3.connect(Path(tmp) / f"{slot_status}.sqlite3")
                try:
                    history.migrate(db)
                    history.ingest_edition(db, make_edition(
                        "2026-11-16T18:00:00+00:00",
                        statuses=[("g1", "p1", "Out", "BOS")]))
                    history.ingest_edition(db, make_edition(
                        "2026-11-16T20:00:00+00:00", statuses=[],
                        slots={"BOS": slot_status, "NYK": "submitted"}))
                    status = history.status_as_of(
                        db, "2026-11-16T20:30:00+00:00")["statusIndex"]["g1|p1"]
                    self.assertEqual(status["cleared"], expect_cleared)
                    self.assertEqual(status["status"],
                                     "not_listed" if expect_cleared else "out")
                finally:
                    db.close()

    # -- out-of-order / origin invariance / availability basis --------------

    def test_out_of_order_backfill_appends_clear_adjacency_and_origin_invariant(self):
        first = self.ingest(make_edition(
            "2026-11-16T18:00:00+00:00",
            statuses=[("g1", "p1", "Out", "BOS")]))
        third = self.ingest(make_edition(
            "2026-11-16T20:00:00+00:00", statuses=[]))
        self.assertEqual(third["clearingRowsAdded"], 1)
        before_backfill = history.status_as_of(
            self.db, "2026-11-16T20:30:00+00:00")["statusIndex"]["g1|p1"]
        self.assertEqual(before_backfill["priorEditionId"], first["editionId"])
        second = self.ingest(make_edition(
            "2026-11-16T19:00:00+00:00",
            statuses=[("g1", "p1", "Questionable", "BOS")]))
        self.assertEqual(second["status"], "created")
        # Backfill adds a newly discovered adjacency, never rewrites old rows.
        self.assertEqual(history._count(self.db, "injury_report_clears"), 2)
        after_backfill = history.status_as_of(
            self.db, "2026-11-16T20:30:00+00:00")["statusIndex"]["g1|p1"]
        self.assertEqual(after_backfill["priorEditionId"], second["editionId"])
        self.assertEqual(after_backfill["priorStatus"], "Questionable")
        self.assertEqual(after_backfill["status"], "not_listed")
        # Duplicate ingestion after backfill changes nothing.
        dup = self.ingest(make_edition(
            "2026-11-16T19:00:00+00:00",
            statuses=[("g1", "p1", "Questionable", "BOS")]))
        self.assertEqual(dup["status"], "duplicate")
        self.assertFalse(dup["observationAdded"])
        self.assertEqual(history._count(self.db, "injury_report_clears"), 2)
        # Origin invariance: later reports never rewrite earlier origins.
        at_1830 = history.status_as_of(
            self.db, "2026-11-16T18:30:00+00:00")
        self.assertEqual(at_1830["statusIndex"]["g1|p1"]["status"], "out")
        self.assertEqual(len(at_1830["editions"]), 1)
        at_1930 = history.status_as_of(
            self.db, "2026-11-16T19:30:00+00:00")
        self.assertEqual(at_1930["statusIndex"]["g1|p1"]["status"], "questionable")
        self.assertEqual(len(at_1930["editions"]), 2)
        at_2030 = history.status_as_of(
            self.db, "2026-11-16T20:30:00+00:00")
        self.assertTrue(at_2030["statusIndex"]["g1|p1"]["cleared"])
        self.assertEqual(len(at_2030["editions"]), 3)

    def test_origin_observation_availability_strict_vs_published_only(self):
        self.ingest(make_edition(
            "2026-11-16T18:00:00+00:00", statuses=[("g1", "p1", "Out", "BOS")]))
        self.ingest(make_edition(
            "2026-11-16T19:00:00+00:00",
            observed="2026-11-16T19:30:00+00:00",
            statuses=[("g1", "p1", "Questionable", "BOS")]))
        origin = "2026-11-16T19:15:00+00:00"
        strict = history.status_as_of(self.db, origin, availability="strict")
        self.assertEqual(strict["statusIndex"]["g1|p1"]["status"], "out")
        self.assertEqual(strict["provenance"]["excludedObservedAfterOrigin"], 1)
        self.assertEqual(strict["provenance"]["excludedObservedAfterOriginRows"], 1)
        self.assertTrue(strict["provenance"]["strictPointInTime"])
        published = history.status_as_of(
            self.db, origin, availability="published_only")
        self.assertEqual(published["statusIndex"]["g1|p1"]["status"], "questionable")
        self.assertFalse(published["provenance"]["strictPointInTime"])
        self.assertIn("published_only", published["provenance"]["availabilityBasis"])
        self.assertEqual(published["provenance"]["editionsAvailableAtOrigin"], 2)
        # Strict reader at/after observation sees the newer report; at an
        # origin before the first observation no edition leaks in.
        self.assertEqual(history.status_as_of(
            self.db, "2026-11-16T19:30:00+00:00")["statusIndex"]["g1|p1"]["status"],
            "questionable")
        early = history.status_as_of(
            self.db, "2026-11-16T18:00:30+00:00", availability="strict")
        self.assertEqual(early["statuses"], [])
        self.assertEqual(early["provenance"]["status"],
                         "unavailable_no_report_editions")
        self.assertEqual(early["provenance"]["excludedObservedAfterOrigin"], 1)

    def test_same_time_duplicate_conflict_policies_and_ambiguity(self):
        first_payload = make_edition(
            "2026-11-16T18:00:00+00:00",
            observed="2026-11-16T18:00:10+00:00",
            statuses=[("g1", "p1", "Out", "BOS")], source="SOURCE_KEEP")
        first = self.ingest(first_payload)
        duplicate = self.ingest(make_edition(
            "2026-11-16T18:00:00+00:00",
            observed="2026-11-16T18:01:00+00:00",
            statuses=[("g1", "p1", "Out", "BOS")], source="SOURCE_LIVE"))
        self.assertEqual(duplicate["status"], "duplicate")
        self.assertEqual(duplicate["editionId"], first["editionId"])
        self.assertTrue(duplicate["observationAdded"])
        self.assertEqual(history._count(self.db, "injury_report_edition_observations"), 2)
        self.assertEqual(history._count(self.db, "injury_report_edition_conflicts"), 0)
        # Differing content at the same publication instant -> conflict audit.
        conflicting = make_edition(
            "2026-11-16T18:00:00+00:00",
            observed="2026-11-16T18:05:00+00:00",
            statuses=[("g1", "p1", "Questionable", "BOS")], source="SOURCE_CONFLICT")
        with self.assertRaises(history.ReportEditionConflictError) as caught:
            self.ingest(conflicting)
        self.assertEqual(caught.exception.published_at,
                         "2026-11-16T18:00:00+00:00")
        self.assertEqual(history._count(self.db, "injury_report_editions"), 1)
        self.assertEqual(history._count(self.db, "injury_report_edition_conflicts"), 1)
        # record_and_keep keeps the existing edition and reuses the conflict row.
        kept = self.ingest(conflicting, on_conflict="record_and_keep")
        self.assertFalse(kept["accepted"])
        self.assertEqual(kept["status"], "conflict_kept_existing")
        self.assertTrue(kept["conflict"])
        self.assertFalse(kept["conflictRecorded"])
        self.assertEqual(history._count(self.db, "injury_report_editions"), 1)
        self.assertEqual(history._count(self.db, "injury_report_edition_conflicts"), 1)
        # Strict origin before the conflicting observation knows only existing.
        before = history.status_as_of(
            self.db, "2026-11-16T18:04:00+00:00")
        self.assertEqual(before["statusIndex"]["g1|p1"]["status"], "out")
        self.assertFalse(before["statusIndex"]["g1|p1"]["ambiguous"])
        # At/after incoming observation the same-time conflict is ambiguous.
        after = history.status_as_of(
            self.db, "2026-11-16T18:10:00+00:00")
        ambiguous = after["statusIndex"]["g1|p1"]
        self.assertTrue(ambiguous["ambiguous"])
        self.assertIsNone(ambiguous["status"])
        self.assertTrue(ambiguous["sameTimeConflict"])
        self.assertEqual(len(ambiguous["ambiguousStatuses"]), 2)
        self.assertEqual({item["status"] for item in ambiguous["ambiguousStatuses"]},
                         {"out", "questionable"})
        injuries, provenance = history.replay_injuries_at(
            self.db, "2026-11-16T18:10:00+00:00")
        self.assertIsNone(injuries[("g1", "p1")]["status"])
        self.assertTrue(injuries[("g1", "p1")]["ambiguous"])
        self.assertEqual(provenance["ambiguousRowsKnown"], 1)
        # published_only at the earlier origin ignores observation timing and
        # explicitly reports ambiguity.
        pub_early = history.status_as_of(
            self.db, "2026-11-16T18:04:00+00:00", availability="published_only")
        self.assertTrue(pub_early["statusIndex"]["g1|p1"]["ambiguous"])
        self.assertFalse(pub_early["provenance"]["strictPointInTime"])
        rows = history.report_rows_as_of(
            self.db, "2026-11-16T18:10:00+00:00",
            team_id_lookup={"BOS": "1", "NYK": "2"})
        self.assertEqual({row["status"] for row in rows}, {"Out", "Questionable"})

    def test_same_time_record_and_append_ambiguity_same_status_and_slots(self):
        with TemporaryDirectory(prefix="a14b-test-") as tmp:
            db = sqlite3.connect(Path(tmp) / "append.sqlite3")
            try:
                history.migrate(db)
                payload_a = make_edition(
                    "2026-11-16T18:00:00+00:00",
                    observed="2026-11-16T18:00:10+00:00",
                    statuses=[("g1", "p1", "Out", "BOS")], source="A")
                payload_b = make_edition(
                    "2026-11-16T18:00:00+00:00",
                    observed="2026-11-16T18:01:00+00:00",
                    statuses=[("g1", "p1", "Questionable", "BOS")], source="B")
                history.ingest_edition(db, payload_a)
                result = history.ingest_edition(
                    db, payload_b, on_conflict="record_and_append")
                self.assertTrue(result["accepted"])
                self.assertEqual(result["status"], "created")
                self.assertTrue(result["conflict"])
                self.assertEqual(history._count(db, "injury_report_editions"), 2)
                self.assertEqual(history._count(db, "injury_report_edition_conflicts"), 1)
                before = history.status_as_of(
                    db, "2026-11-16T18:00:30+00:00")
                self.assertEqual(before["statusIndex"]["g1|p1"]["status"], "out")
                self.assertEqual(before["provenance"]["excludedObservedAfterOrigin"], 1)
                after = history.status_as_of(
                    db, "2026-11-16T18:10:00+00:00")
                self.assertTrue(after["statusIndex"]["g1|p1"]["ambiguous"])
                self.assertIsNone(after["statusIndex"]["g1|p1"]["status"])
                team = history.team_submission_as_of(
                    db, "g1", "BOS", "2026-11-16T18:10:00+00:00")
                self.assertEqual(team["status"], "submitted")
            finally:
                db.close()
        # Same status at the same instant is not ambiguous status, but is
        # marked same_time_conflict; differing slots become conflict.
        with TemporaryDirectory(prefix="a14b-test-") as tmp:
            db = sqlite3.connect(Path(tmp) / "same-status.sqlite3")
            try:
                history.migrate(db)
                history.ingest_edition(db, make_edition(
                    "2026-11-16T18:00:00+00:00",
                    observed="2026-11-16T18:00:10+00:00",
                    statuses=[("g1", "p1", "Out", "BOS", "Ankle")],
                    slots={"BOS": "submitted", "NYK": "submitted"},
                    source="A"))
                history.ingest_edition(db, make_edition(
                    "2026-11-16T18:00:00+00:00",
                    observed="2026-11-16T18:01:00+00:00",
                    statuses=[("g1", "p1", "Out", "BOS", "Knee")],
                    slots={"BOS": "not_yet_submitted", "NYK": "submitted"},
                    source="C"), on_conflict="record_and_append")
                same = history.status_as_of(
                    db, "2026-11-16T18:10:00+00:00")["statusIndex"]["g1|p1"]
                self.assertFalse(same["ambiguous"])
                self.assertEqual(same["status"], "out")
                self.assertTrue(same["sameTimeConflict"])
                slot = history.team_submission_as_of(
                    db, "g1", "BOS", "2026-11-16T18:10:00+00:00")
                self.assertEqual(slot["status"], "conflict")
                self.assertTrue(slot["ambiguous"])
                self.assertTrue(slot["sameTimeConflict"])
                self.assertFalse(slot["clearingEligible"])
                self.assertEqual(slot["ambiguousSlotStatuses"],
                                 ["not_yet_submitted", "submitted"])
            finally:
                db.close()

    def test_future_publication_rejected_and_audited(self):
        future = make_edition(
            "2026-11-16T21:00:00+00:00",
            observed="2026-11-16T20:00:00+00:00")
        with self.assertRaises(history.FutureReportError) as caught:
            self.ingest(future, refresh_cutoff="2026-11-16T20:00:00+00:00")
        self.assertEqual(caught.exception.future_by_seconds, 3600.0)
        self.assertEqual(history._count(self.db, "injury_report_editions"), 0)
        self.assertEqual(history._count(self.db, "injury_report_edition_rejections"), 1)
        rejection = history._rows(
            self.db, "SELECT * FROM injury_report_edition_rejections")[0]
        self.assertEqual(rejection["reason"], "future_report_edition")
        self.assertEqual(rejection["future_by_seconds"], 3600.0)
        recorded = self.ingest(
            future, refresh_cutoff="2026-11-16T20:00:00+00:00",
            future_policy="record")
        self.assertFalse(recorded["accepted"])
        self.assertEqual(recorded["status"], "rejected_future")
        self.assertTrue(recorded["future"])
        self.assertIsNotNone(recorded["rejectionId"])
        self.assertEqual(history._count(self.db, "injury_report_edition_rejections"), 2)
        self.assertEqual(history._count(self.db, "injury_report_editions"), 0)
        late = history.status_as_of(self.db, "2026-11-16T22:00:00+00:00")
        self.assertEqual(late["statuses"], [])
        self.assertEqual(late["provenance"]["status"],
                         "unavailable_no_report_editions")
        self.assertEqual(late["provenance"]["editionsKnown"], 0)
        coverage = history.coverage_report(self.db, games=[])
        self.assertEqual(coverage["rejections"]["count"], 2)
        self.assertEqual(coverage["rejections"]["byReason"],
                         {"future_report_edition": 2})

    # -- legacy / missing editions ------------------------------------------

    def test_missing_and_legacy_edition_provenance_never_clears(self):
        empty = history.status_as_of(
            self.db, "2026-11-16T20:00:00+00:00", include_legacy=True)
        self.assertEqual(empty["statuses"], [])
        self.assertEqual(empty["provenance"]["status"],
                         "unavailable_no_report_editions")
        self.assertFalse(empty["provenance"]["strictPointInTime"])
        self.assertEqual(empty["provenance"]["legacy"]["rowsKnown"], 0)
        legacy_rows = [
            ("g1", "p1", {
                "status": "Out", "statusSource": "LEGACY",
                "statusPublishedAt": "2026-11-16T19:00:00+00:00",
                "team": "BOS", "detail": "Ankle"}),
            ("g1", "p2", {
                "status": "Out", "statusSource": "LEGACY",
                "statusPublishedAt": "2026-11-16T22:00:00+00:00",
                "team": "BOS", "detail": "Future"}),
            ("g1", "p3", {"status": "Out", "team": "BOS"}),
            ("g1", "p4", {
                "status": "Out",
                "statusPublishedAt": "not-a-timestamp", "team": "BOS"}),
            ("g1", "p5", {
                "status": "Out", "statusSource": "LEGACY",
                "statusPublishedAt": "2026-11-16T19:00:00+00:00",
                "team": "BOS", "detail": "Legacy only"}),
        ]
        self.db.execute(
            "INSERT INTO inputs VALUES (?,?)",
            ("future_injuries", _paywall_pack(legacy_rows)))
        # Edition listing p1 Out at 18:00 (older than legacy 19:00 Occupied).
        edition = self.ingest(make_edition(
            "2026-11-16T18:00:00+00:00",
            statuses=[("g1", "p1", "Out", "BOS")]))
        strict_only = history.status_as_of(
            self.db, "2026-11-16T20:00:00+00:00")
        self.assertEqual(strict_only["statusIndex"]["g1|p1"]["status"], "out")
        self.assertFalse(strict_only["statusIndex"]["g1|p1"].get("legacy", False))
        merged = history.status_as_of(
            self.db, "2026-11-16T20:00:00+00:00", include_legacy=True)
        self.assertFalse(merged["provenance"]["strictPointInTime"])
        self.assertIn("legacy", merged["provenance"]["availabilityBasis"])
        legacy = merged["statusIndex"]["g1|p1"]
        self.assertTrue(legacy["legacy"])
        self.assertTrue(legacy["clearingEvidence"] is False)
        self.assertEqual(legacy["provenance"],
                         "legacy_input_status_no_observation_history")
        legacy_info = merged["provenance"]["legacy"]
        self.assertEqual(legacy_info["rowsUsed"], 2)
        self.assertEqual(legacy_info["futureRowsExcluded"], 1)
        self.assertEqual(legacy_info["undatedRowsExcluded"], 1)
        self.assertEqual(legacy_info["invalidRowsExcluded"], 1)
        self.assertNotIn("g1|p2", merged["statusIndex"])
        # A newer submitted edition clears the edition-listed p1 only; the
        # legacy-only p5 row never becomes clearing evidence.
        self.ingest(make_edition("2026-11-16T21:00:00+00:00", statuses=[]))
        cleared = self.db.execute(
            "SELECT DISTINCT player_id FROM injury_report_clears").fetchall()
        self.assertEqual(cleared, [("p1",)])
        after = history.status_as_of(
            self.db, "2026-11-16T21:30:00+00:00", include_legacy=True)
        self.assertTrue(after["statusIndex"]["g1|p1"]["cleared"])
        self.assertFalse(after["statusIndex"]["g1|p1"].get("legacy", False))
        self.assertTrue(after["statusIndex"]["g1|p5"]["legacy"])
        self.assertEqual(after["statusIndex"]["g1|p5"]["status"], "out")
        # A legacy row at/equal to an edition listing never overrides edition.
        self.db.execute(
            "INSERT INTO inputs VALUES (?,?)",
            ("injuries:legacy", _paywall_pack([{
                "gameId": "g1", "playerId": "p1", "status": "Questionable",
                "statusPublishedAt": edition["publishedAt"], "team": "BOS"}])))
        equal = history.status_as_of(
            self.db, "2026-11-16T18:30:00+00:00", include_legacy=True)
        self.assertFalse(equal["statusIndex"]["g1|p1"].get("legacy", False))
        self.assertEqual(equal["statusIndex"]["g1|p1"]["status"], "out")

    # -- A11b adapter migration / parse / archive ---------------------------

    def test_a11b_payload_sync_idempotent_and_cross_source_dedupe(self):
        payload = make_edition(
            "2026-11-16T02:15:00-05:00",
            observed="2026-11-16T08:37:13+00:00",
            date="2026-11-16", home="NYK", away="BOS",
            statuses=[("g1", "p1", "Out", "BOS")],
            schema="report-edition-a11b-1", parser="source-coverage-report-edition-1")
        payload["editionId"] = "nba-injury-report-test0001"
        payload["schemaVersion"] = "report-edition-a11b-1"
        key = history.A11B_EDITION_PREFIX + payload["editionId"]
        self.db.execute("INSERT INTO inputs VALUES (?,?)",
                        (key, _paywall_pack(payload)))
        first = history.migrate(self.db, now="2026-11-16T09:00:00+00:00")
        self.assertEqual(first["a11b"]["payloadsSeen"], 1)
        self.assertEqual(first["a11b"]["editionsCreated"], 1)
        self.assertEqual(first["counts"]["editions"], 1)
        edition = history._rows(
            self.db, "SELECT * FROM injury_report_editions")[0]
        self.assertEqual(edition["source"], "A11B_REPORT_EDITION")
        self.assertEqual(edition["source_edition_id"],
                         "nba-injury-report-test0001")
        self.assertEqual(edition["published_at"], "2026-11-16T07:15:00+00:00")
        second = history.migrate(self.db, now="2026-11-16T09:01:00+00:00")
        self.assertEqual(second["a11b"]["duplicates"], 1)
        self.assertFalse(second["changed"])
        self.assertEqual(history._count(self.db, "injury_report_editions"), 1)
        self.assertEqual(history._count(self.db, "injury_report_edition_observations"), 1)
        # Live parse of the same semantic report dedupes to the same edition
        # and appends only a new observation.
        live = make_edition(
            "2026-11-16T02:15:00-05:00",
            observed="2026-11-16T09:05:00+00:00",
            date="2026-11-16", home="NYK", away="BOS",
            statuses=[("g1", "p1", "Out", "BOS")])
        result = self.ingest(live, source="NBA_INJURY_REPORT")
        self.assertEqual(result["status"], "duplicate")
        self.assertEqual(result["editionId"], edition["edition_id"])
        self.assertTrue(result["observationAdded"])
        self.assertEqual(history._count(self.db, "injury_report_editions"), 1)
        self.assertEqual(history._count(self.db, "injury_report_edition_observations"), 2)
        self.assertEqual(history._count(self.db, "injury_report_edition_conflicts"), 0)
        coverage = history.coverage_report(self.db, games=[])
        self.assertEqual(coverage["editions"]["bySource"]["A11B_REPORT_EDITION"]["editions"], 1)
        self.assertEqual(coverage["observations"]["total"], 2)
        # Invalid stored payloads are audited, never crash migration.
        self.db.execute("INSERT INTO inputs VALUES (?,?)",
                        (history.A11B_EDITION_PREFIX + "bad", _paywall_pack({"nope": True})))
        third = history.migrate(self.db, now="2026-11-16T09:02:00+00:00")
        self.assertEqual(third["a11b"]["invalidPayloads"], 1)
        self.assertEqual(third["a11b"]["rejectionsRecorded"], 1)
        self.assertEqual(history._count(self.db, "injury_report_edition_rejections"), 1)
        fourth = history.migrate(self.db, now="2026-11-16T09:03:00+00:00")
        self.assertEqual(fourth["a11b"]["invalidPayloads"], 1)
        self.assertEqual(fourth["a11b"]["rejectionsRecorded"], 0)
        self.assertFalse(fourth["changed"])
        self.assertEqual(history._count(self.db, "injury_report_edition_rejections"), 1)

    def test_parse_report_edition_synthetic_matches_parse_report_and_layouts(self):
        layout = (
            "                                         Injury Report: 11/16/26 02:15 AM\n"
            "Game Date    Game Time    Matchup   Team                        Player Name         Current Status   Reason\n"
            "11/16/2026   07:00 (ET)   BOS@NYK   Boston Celtics              Test, Player        Out              Ankle\n"
            "                                                               Other, Player       Questionable     Knee\n"
            "                                    New York Knicks            No injuries to report.\n"
            "                                    LAL@DEN                    Los Angeles Lakers  Not Yet Submitted\n")
        games = [
            {"id": "g1", "date": "2026-11-16", "home": "NYK", "away": "BOS",
             "homeName": "New York Knicks", "awayName": "Boston Celtics",
             "tipoff": "2026-11-16T23:30:00Z"},
            {"id": "g2", "date": "2026-11-16", "home": "DEN", "away": "LAL",
             "homeName": "Denver Nuggets", "awayName": "Los Angeles Lakers",
             "tipoff": "2026-11-17T01:00:00Z"},
        ]
        names = {"1": "Player Test", "2": "Player Other"}
        edition = sources.parse_report_edition(
            layout, names, games,
            observed_at="2026-11-16T08:37:13+00:00",
            observed_at_source="test_fixture",
            source_files={"text": {"kind": "text", "sha256": "abc"}})
        self.assertEqual(edition["schemaVersion"], sources.REPORT_EDITION_SCHEMA_VERSION)
        self.assertEqual(edition["issued"], "2026-11-16T02:15:00-05:00")
        self.assertEqual(edition["issuedUtc"], "2026-11-16T07:15:00+00:00")
        self.assertEqual(edition["observedAt"], "2026-11-16T08:37:13+00:00")
        self.assertEqual(edition["reportDates"], ["2026-11-16"])
        by_game = {game["gameId"]: game for game in edition["games"]}
        self.assertEqual(set(by_game), {"g1", "g2"})
        slots = {slot["team"]: slot for slot in by_game["g1"]["slots"]}
        self.assertEqual(slots["BOS"]["status"], "submitted")
        self.assertEqual(slots["NYK"]["status"], "submitted")
        lal_slots = {slot["team"]: slot for slot in by_game["g2"]["slots"]}
        self.assertEqual(lal_slots["LAL"]["status"], "not_yet_submitted")
        self.assertEqual(lal_slots["DEN"]["status"], "missing")
        self.assertEqual(edition["submittedPairs"], [["g1", "BOS"], ["g1", "NYK"]])
        self.assertEqual(edition["notYetSubmittedPairs"], [["g2", "LAL"]])
        self.assertEqual(edition["missingPairs"], [["g2", "DEN"]])
        matched = {(row["gameId"], row["playerId"]): row["status"]
                   for row in edition["matchedReports"]}
        self.assertEqual(matched, {("g1", "1"): "Out", ("g1", "2"): "Questionable"})
        issued, reports, submitted = sources.parse_report(
            layout, names, games, include_coverage=True)
        self.assertEqual(issued.isoformat(), edition["issued"])
        self.assertEqual({key: value["status"] for key, value in reports.items()},
                         {("g1", "1"): "Out", ("g1", "2"): "Questionable"})
        self.assertEqual(submitted, {("g1", "BOS"), ("g1", "NYK")})
        # Legacy return shapes of parse_report remain unchanged.
        legacy = sources.parse_report(layout, names, games)
        self.assertEqual(len(legacy), 2)
        self.assertEqual(legacy[0].isoformat(), edition["issued"])

    def test_archive_loader_and_import_entrypoint_idempotent_no_clearing(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        def write_archive(directory, season, report_time="2026-11-15T23:00:00+00:00",
                          day="2026-11-15"):
            directory.mkdir(parents=True, exist_ok=True)
            date_value = dt_mod.date.fromisoformat(day)
            box = {"tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
                   "ftm": 0, "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0,
                   "blk": 0, "pf": 0}
            zero_box = {key: 0 for key in box}
            player_rows = [
                {"game_id": "0022600001", "player_id": "p1", "team_id": "1",
                 "game_date": date_value, "opp_team_id": "2", "min": 48.0, **box},
                {"game_id": "0022600001", "player_id": "p2", "team_id": "2",
                 "game_date": date_value, "opp_team_id": "1", "min": 43.0,
                 **zero_box},
            ]
            # D31 physically plausible participation: complete regulation box
            # (5+ played players and 240 team minutes per side).
            for index in range(1, 5):
                player_rows.append({
                    "game_id": "0022600001", "player_id": f"home_fill_{index}",
                    "team_id": "1", "game_date": date_value,
                    "opp_team_id": "2", "min": 48.0, **zero_box})
            for index in range(1, 5):
                player_rows.append({
                    "game_id": "0022600001", "player_id": f"away_fill_{index}",
                    "team_id": "2", "game_date": date_value,
                    "opp_team_id": "1", "min": 48.0, **zero_box})
            player_rows.append({
                "game_id": "0022600001", "player_id": "away_fill_5",
                "team_id": "2", "game_date": date_value,
                "opp_team_id": "1", "min": 5.0, **zero_box})
            pq.write_table(pa.Table.from_pylist(player_rows),
                           directory / f"fantasy-player_game_logs-{season}.parquet")
            common = {"game_id": "0022600001", "home_team_id": "1",
                      "away_team_id": "2", "matches_box_score": True,
                      "description": "", "sub_type": None, "is_field_goal": False,
                      "shot_value": None, "person_id": None, "shot_result": None,
                      "pts": 0}
            events = [
                {**common, "action_id": 1, "action_number": 1, "period": 1,
                 "time": 0.0, "home_score": 0, "away_score": 0, "action_type": "period"},
                {**common, "action_id": 2, "action_number": 2, "period": 1,
                 "time": 10.0, "home_score": 0, "away_score": 0,
                 "action_type": "Rebound", "person_id": "p1",
                 "description": "REBOUND (Off:1 Def:0)"},
                {**common, "action_id": 3, "action_number": 3, "period": 2,
                 "time": 720.0, "home_score": 0, "away_score": 0, "action_type": "period"},
                {**common, "action_id": 4, "action_number": 4, "period": 3,
                 "time": 1440.0, "home_score": 0, "away_score": 0, "action_type": "period"},
                {**common, "action_id": 5, "action_number": 5, "period": 4,
                 "time": 2160.0, "home_score": 0, "away_score": 0, "action_type": "period"},
                {**common, "action_id": 6, "action_number": 6, "period": 4,
                 "time": 2600.0, "home_score": 2, "away_score": 0,
                 "action_type": "Made Shot", "person_id": "p1",
                 "shot_result": "Made", "shot_value": 2, "pts": 2,
                 "is_field_goal": True},
                {**common, "action_id": 7, "action_number": 7, "period": 4,
                 "time": 2880.0, "home_score": 2, "away_score": 0, "action_type": "period"},
            ]
            pq.write_table(pa.Table.from_pylist(events),
                           directory / f"fantasy-game_events-{season}.parquet")
            rotation_rows = [
                {"game_id": "0022600001", "player_id": "p1", "in_time": 0.0,
                 "out_time": 2880.0, "matches_box_score": True},
                {"game_id": "0022600001", "player_id": "p2", "in_time": 0.0,
                 "out_time": 2580.0, "matches_box_score": True},
            ]
            for index in range(1, 5):
                rotation_rows.append({
                    "game_id": "0022600001", "player_id": f"home_fill_{index}",
                    "in_time": 0.0, "out_time": 2880.0,
                    "matches_box_score": True})
            for index in range(1, 5):
                rotation_rows.append({
                    "game_id": "0022600001", "player_id": f"away_fill_{index}",
                    "in_time": 0.0, "out_time": 2880.0,
                    "matches_box_score": True})
            rotation_rows.append({
                "game_id": "0022600001", "player_id": "away_fill_5",
                "in_time": 0.0, "out_time": 300.0, "matches_box_score": True})
            pq.write_table(pa.Table.from_pylist(rotation_rows),
                           directory / f"fantasy-game_rotations-{season}.parquet")
            team_rows = []
            for team, opponent, off, dfn in (("1", "2", 110.0, 108.0),
                                            ("2", "1", 108.0, 110.0)):
                team_rows.append({
                    "game_id": "0022600001", "team_id": team,
                    "opp_team_id": opponent, "game_date": date_value,
                    "pace": 100.0, "off_rating": off, "def_rating": dfn,
                    "poss": 100.0, "fga": 45.0, "fgm": 20.0, "fta": 10.0, "tov": 12.0,
                })
            pq.write_table(pa.Table.from_pylist(team_rows),
                           directory / f"fantasy-team_game_logs-{season}.parquet")
            report_dt = dt_mod.datetime.fromisoformat(
                report_time.replace("Z", "+00:00"))
            injury_rows = [
                {"game_id": "0022600001", "player_id": "p1", "team_id": "1",
                 "status": "Out", "report_time": report_dt, "detail": "Ankle"},
            ]
            pq.write_table(pa.Table.from_pylist(injury_rows),
                           directory / f"fantasy-injury_report-{season}.parquet")
            return directory

        archive_dir = write_archive(self.tmp / "archive", 2026)
        db = service.connect(self.tmp / "archive-store.sqlite3")
        self.addCleanup(db.close)
        now = dt_mod.datetime(2026, 11, 16, 12, 0, tzinfo=dt_mod.timezone.utc)
        reports, states = service._import_archive(
            db, [2026], now, archive_dir, offline=False, same_day_finals=[])
        self.assertEqual(states[0]["status"], "ok")
        self.assertEqual(history._count(db, "injury_report_editions"), 1)
        edition = history._rows(db, "SELECT * FROM injury_report_editions")[0]
        self.assertEqual(edition["source"], "NBA_INJURY_REPORT_ARCHIVE")
        self.assertEqual(edition["published_at"], "2026-11-15T23:00:00+00:00")
        self.assertEqual(history._count(db, "injury_report_team_submissions"), 1)
        slot = history.team_submission_as_of(
            db, "0022600001", "1", now.isoformat())
        self.assertEqual(slot["status"], "unknown")
        self.assertFalse(slot["clearingEligible"])
        status = history.status_as_of(
            db, now.isoformat())["statusIndex"]["0022600001|p1"]
        self.assertEqual(status["status"], "out")
        self.assertFalse(status["cleared"])
        rows = history.report_rows_as_of(
            db, now.isoformat(), team_id_lookup={"1": "1"})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["team_id"], "1")
        # Re-running archive import is idempotent; a new observation time only
        # appends an observation, never a duplicate edition or a clear.
        service._import_archive(
            db, [2026], now, archive_dir, offline=False, same_day_finals=[])
        self.assertEqual(history._count(db, "injury_report_editions"), 1)
        self.assertEqual(history._count(db, "injury_report_edition_observations"), 1)
        later = now + dt_mod.timedelta(days=1)
        service._import_archive(
            db, [2026], later, archive_dir, offline=False, same_day_finals=[])
        self.assertEqual(history._count(db, "injury_report_editions"), 1)
        self.assertEqual(history._count(db, "injury_report_edition_observations"), 2)
        self.assertEqual(history._count(db, "injury_report_clears"), 0)
        # Archive loader skips report rows after the cutoff and never invents
        # team submission metadata.
        import pyarrow as pa
        import pyarrow.parquet as pq
        future_file = self.tmp / "future-report.parquet"
        pq.write_table(pa.Table.from_pylist([
            {"game_id": "g9", "player_id": "p9", "team_id": "9",
             "status": "Out",
             "report_time": dt_mod.datetime(2026, 11, 16, 20, 0,
                                            tzinfo=dt_mod.timezone.utc),
             "detail": "Future"},
            {"game_id": "g9", "player_id": "p8", "team_id": "9",
             "status": "Questionable",
             "report_time": dt_mod.datetime(2026, 11, 15, 20, 0,
                                            tzinfo=dt_mod.timezone.utc),
             "detail": "Old"},
        ]), future_file)
        loaded = sources.load_archive_report_editions(
            {"injury_report": future_file}, cutoff="2026-11-16T00:00:00+00:00",
            observed_at="2026-11-16T01:00:00+00:00", games_by_id={})
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["issued"], "2026-11-15T20:00:00+00:00")
        self.assertEqual(loaded[0]["matchedReports"][0]["playerId"], "p8")
        self.assertEqual(loaded[0]["games"][0]["slots"][0]["status"], "unknown")

    # -- absence provider handoff -------------------------------------------

    def test_absence_report_provider_and_pregame_collection(self):
        self.ingest(make_edition(
            "2026-12-09T18:00:00+00:00",
            observed="2026-12-09T18:01:00+00:00",
            date="2026-12-10", report_date="2026-12-09",
            game_id="g1", home="2", away="1", matchup="BOS@NYK",
            statuses=[
                {"gameId": "g1", "playerId": "p1", "team": "BOS",
                 "status": "Out", "detail": "Ankle", "rawPlayer": "One, Player"},
                {"gameId": "g1", "playerId": "p2", "team": "NYK",
                 "status": "Questionable", "detail": "Knee",
                 "rawPlayer": "Two, Player"},
            ],
            slots={"BOS": "submitted", "NYK": "submitted"}))
        self.ingest(make_edition(
            "2026-12-09T20:00:00+00:00",
            observed="2026-12-09T21:00:00+00:00",
            date="2026-12-10", report_date="2026-12-09",
            game_id="g1", home="2", away="1", matchup="BOS@NYK",
            statuses=[
                {"gameId": "g1", "playerId": "p2", "team": "NYK",
                 "status": "Questionable", "detail": "Knee",
                 "rawPlayer": "Two, Player"},
            ],
            slots={"BOS": "submitted", "NYK": "submitted"}))
        provider = history.absence_report_provider(
            self.db, team_id_lookup={"BOS": "1", "NYK": "2"})
        # Strict at 20:30 excludes the 20:00 report observed at 21:00.
        early_rows = provider({"id": "g1"}, _utc("2026-12-09T20:30:00+00:00"))
        self.assertFalse(any(row["derived"] for row in early_rows))
        self.assertEqual({row["player_id"] for row in early_rows}, {"p1", "p2"})
        published_rows = history.report_rows_as_of(
            self.db, "2026-12-09T20:30:00+00:00",
            availability="published_only",
            team_id_lookup={"BOS": "1", "NYK": "2"}, game_id="g1")
        derived = [row for row in published_rows if row["derived"]]
        self.assertEqual(len(derived), 1)
        self.assertEqual(derived[0]["player_id"], "p1")
        self.assertEqual(derived[0]["status"], "available")
        self.assertEqual(derived[0]["rawStatus"], "not_listed")
        self.assertEqual(derived[0]["team_id"], "1")
        rows = provider({"id": "g1"},
                        _utc("2026-12-10T00:00:00+00:00"))
        self.assertTrue(any(row["derived"] for row in rows))
        self.assertEqual({row["team_id"] for row in rows}, {"1", "2"})
        self.assertEqual({row["game_id"] for row in rows}, {"g1"})
        # Feed the provider into absence_pilot: earlier Out then confirmed
        # absent -> reportWithdrawn; Questionable -> reportedNotOut.
        game = {"id": "g1", "date": "2026-12-10",
                "tipoff": "2026-12-10T03:00:00+00:00",
                "home": "1", "away": "2"}
        histories = {}
        for pid, team in (("p1", "1"), ("p2", "2")):
            histories[pid] = [{
                "game": f"h{i}", "date": f"2026-11-{i + 1:02d}",
                "player": pid, "team": team, "opponent": "other",
                "min": 30.0, "status": "played", "fga": 12, "fgm": 5,
                "fg3a": 4, "fg3m": 1, "fta": 4, "ftm": 3, "oreb": 1,
                "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 2,
                "pf": 2, "tf": 0, "ff": 0, "pts": 14, "starter": True,
            } for i in range(5)]
        store = {
            "histories": histories, "appearanceIndex": {},
            "appearanceVersions": {},
            "games": [game],
            "teamRows": [{"game": "g1", "team": "1"},
                         {"game": "g1", "team": "2"}],
            "pace": {}, "scoring": {
                "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0,
                "blk": 2.0, "to": -1.0, "fg3m": 0.5},
            "snapshotIssued": None,
        }
        pregame = absence_pilot.collect_pregame_absence_cases(
            store, completed_through="2026-12-15",
            report_provider=provider, cutoff_hours=3)
        self.assertEqual(pregame["pregameSelection"]["gamesWithReportBeforeOrigin"], 1)
        self.assertEqual(pregame["coveredTeamGameKeys"], ["g1:1", "g1:2"])
        self.assertEqual(pregame["classificationCounts"].get("reportWithdrawn"), 1)
        self.assertEqual(pregame["classificationCounts"].get("reportedNotOut"), 1)
        self.assertEqual(pregame["pregameSelection"]["reportWithdrawnCount"], 1)

    # -- coverage / restore / real fixtures ---------------------------------

    def test_coverage_report_missing_dates_gaps_and_real_schedule_counts(self):
        for index, (published, status) in enumerate((
                ("2026-11-16T18:00:00+00:00", "Out"),
                ("2026-11-16T19:00:00+00:00", "Questionable"))):
            self.ingest(make_edition(
                published, statuses=[("g1", "p1", status, "BOS")],
                date="2026-11-16", report_date="2026-11-16",
                slots={"BOS": "submitted", "NYK": "not_yet_submitted"}))
        self.ingest(make_edition(
            "2026-11-17T18:00:00+00:00", statuses=[],
            date="2026-11-18", report_date="2026-11-17",
            slots={"BOS": "not_yet_submitted", "NYK": "missing"}))
        games = [
            {"id": "g1", "date": "2026-11-16"},
            {"id": "g2", "date": "2026-11-16"},
            {"id": "g3", "date": "2026-11-18"},
        ]
        coverage = history.coverage_report(
            self.db, games=games, as_of="2026-11-16T19:30:00+00:00")
        self.assertEqual(coverage["editions"]["total"], 2)
        self.assertEqual(coverage["editions"]["excluded"]["futurePublished"], 1)
        self.assertEqual(coverage["teamSubmissions"]["submitted"], 2)
        self.assertEqual(coverage["teamSubmissions"]["notYetSubmitted"], 2)
        self.assertEqual(coverage["schedule"]["scheduleReportDateCount"], 2)
        self.assertEqual(coverage["schedule"]["coveredReportDateCount"], 1)
        self.assertEqual(coverage["schedule"]["missingReportDates"], ["2026-11-18"])
        self.assertEqual(coverage["schedule"]["gameDatesWithReportedGames"],
                         ["2026-11-16"])
        self.assertEqual(coverage["gaps"]["missingReportDateCount"], 1)
        self.assertEqual(coverage["byReportDate"][0]["reportEditionCount"], 2)
        by_date = {item["date"]: item for item in coverage["byReportDate"]}
        self.assertFalse(by_date["2026-11-16"]["missingReportDate"])
        self.assertTrue(by_date["2026-11-18"]["missingReportDate"])
        self.assertEqual(by_date["2026-11-16"]["coveredScheduleGameCount"], 1)
        self.assertEqual(by_date["2026-11-16"]["unreportedScheduleGameCount"], 1)
        self.assertEqual(coverage["legacy"]["futureInjuryRowsKnown"], 0)
        self.assertTrue(coverage["clears"]["neverInferredFromAbsentRow"])
        # Full unscoped report includes the future edition too.
        all_cov = history.coverage_report(self.db, games=games)
        self.assertEqual(all_cov["editions"]["total"], 3)
        self.assertEqual(all_cov["editions"]["summaries"][2]["slotCounts"]["missing"], 1)
        self.assertEqual(history._count(self.db, "injury_report_clears"), 0)

    def test_restored_baseline_copy_migration_twice_and_historical_reads(self):
        baseline, reason = _resolve_baseline_db()
        if baseline is None:
            self.skipTest(reason)
        with TemporaryDirectory(prefix="a14b-restore-") as tmp:
            path = Path(tmp) / "restored.sqlite3"
            shutil.copyfile(baseline, path)
            os.chmod(path, 0o600)
            db = service.connect(path)
            try:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM injury_report_history_migrations").fetchone()[0], 1)
                self.assertEqual(history._count(db, "injury_report_editions"), 0)
                migration = history.migrate(db, now="2026-11-16T09:00:00+00:00")
                self.assertEqual(migration["applied"], [])
                self.assertTrue(migration["alreadyApplied"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM injury_report_history_migrations").fetchone()[0], 1)
                empty = history.status_as_of(
                    db, "2026-11-16T07:15:00+00:00")
                self.assertEqual(empty["provenance"]["status"],
                                 "unavailable_no_report_editions")
                self.assertEqual(empty["provenance"]["editionsKnown"], 0)
                schedule_count = len(history.saved_schedule_games(db))
                self.assertEqual(schedule_count, 1230)
                before = history.coverage_report(db)
                self.assertEqual(before["schedule"]["scheduleReportDateCount"], 162)
                self.assertEqual(before["schedule"]["missingReportDateCount"], 162)
                self.assertEqual(before["legacy"]["futureInjuryRowsKnown"], 0)
                history.ingest_edition(db, make_edition(
                    "2026-11-16T07:15:00+00:00",
                    observed="2026-11-16T08:37:13+00:00",
                    date="2026-11-16", report_date="2026-11-16",
                    statuses=[("g1", "p1", "Out", "BOS")]))
                history.ingest_edition(db, make_edition(
                    "2026-11-16T20:00:00+00:00",
                    observed="2026-11-16T20:01:00+00:00",
                    date="2026-11-16", report_date="2026-11-16",
                    statuses=[]))
                db.commit()
                coverage = history.coverage_report(db)
                self.assertEqual(coverage["schedule"]["scheduleReportDateCount"], 162)
                self.assertEqual(coverage["schedule"]["coveredReportDateCount"], 1)
                self.assertEqual(coverage["schedule"]["missingReportDateCount"], 161)
                self.assertEqual(coverage["schedule"]["coveredReportDates"],
                                 ["2026-11-16"])
                self.assertEqual(coverage["editions"]["total"], 2)
                self.assertEqual(coverage["clears"]["rowCount"], 1)
            finally:
                db.close()
            reopened = service.connect(path)
            try:
                self.assertEqual(
                    reopened.execute("SELECT COUNT(*) FROM injury_report_history_migrations").fetchone()[0], 1)
                self.assertEqual(history._count(reopened, "injury_report_editions"), 2)
                self.assertEqual(history._count(reopened, "injury_report_clears"), 1)
                status = history.status_as_of(
                    reopened, "2026-11-16T20:30:00+00:00")["statusIndex"]["g1|p1"]
                self.assertTrue(status["cleared"])
                self.assertEqual(status["status"], "not_listed")
                original = history.status_as_of(
                    reopened, "2026-11-16T09:00:00+00:00")["statusIndex"]["g1|p1"]
                self.assertEqual(original["status"], "out")
            finally:
                reopened.close()

    def test_real_report_parser_counts_and_latest_injuries_opt_in(self):
        missing = []
        if not REAL_TEXT.is_file():
            missing.append(f"report text not found at {REAL_TEXT}")
        baseline, reason = _resolve_baseline_db()
        if baseline is None:
            missing.append(reason)
        if missing:
            self.skipTest("real local report edition/baseline unavailable: " +
                          "; ".join(missing))
        games = _baseline_schedule_games(baseline)
        names = sources.player_directory()
        text = REAL_TEXT.read_text(encoding="utf-8")
        edition = sources.parse_report_edition(
            text, names, games,
            observed_at="2026-11-16T08:37:13+00:00",
            observed_at_source="real_fixture",
            source_files={"text": {
                "kind": "text", "sha256": hashlib.sha256(
                    REAL_TEXT.read_bytes()).hexdigest()}})
        self.assertEqual(edition["reportDate"], "2026-11-16")
        self.assertEqual(edition["reportDates"], ["2026-11-16", "2026-11-17"])
        self.assertEqual(len(edition["games"]), 13)
        self.assertEqual(edition["playerReportCounts"], {
            "totalStatusRows": 57, "matched": 47, "unmatched": 10,
            "ambiguous": 0, "uniqueMatchedGamePlayerPairs": 47})
        slot_counts = {}
        for game in edition["games"]:
            for slot in game["slots"]:
                slot_counts[slot["status"]] = slot_counts.get(slot["status"], 0) + 1
        self.assertEqual(slot_counts.get("submitted"), 11)
        self.assertEqual(slot_counts.get("not_yet_submitted"), 15)
        self.assertEqual(slot_counts.get("missing", 0), 0)
        self.assertEqual(slot_counts.get("conflict", 0), 0)
        self.assertEqual(len(edition["submittedPairs"]), 11)
        self.assertEqual(len(edition["notYetSubmittedPairs"]), 15)
        self.assertEqual(len(edition["matchedReports"]), 47)
        self.assertEqual(len(edition["unmatchedStatusRows"]), 10)
        issued, reports, submitted = sources.parse_report(
            text, names, games, include_coverage=True)
        self.assertEqual(issued.isoformat(), "2026-11-16T02:15:00-05:00")
        live = {(row["gameId"], row["playerId"]): row["status"]
                for row in edition["matchedReports"]}
        self.assertEqual(set(live), set(reports))
        self.assertTrue(all(reports[key]["status"] == live[key] for key in reports))
        self.assertEqual(submitted, {tuple(pair) for pair in edition["submittedPairs"]})
        if shutil.which("pdftotext") and REAL_PDF.exists():
            base = sources.latest_injuries(
                names, games, REAL_PDF, _utc("2026-11-16T08:37:13+00:00"))
            self.assertEqual(len(base), 3)
            with_edition = sources.latest_injuries(
                names, games, REAL_PDF, _utc("2026-11-16T08:37:13+00:00"),
                include_edition=True, observed_at="2026-11-16T08:37:13+00:00")
            self.assertEqual(len(with_edition), 4)
            parsed = with_edition[3]
            self.assertEqual(parsed["observedAt"], "2026-11-16T08:37:13+00:00")
            self.assertEqual(parsed["sourceFiles"]["pdf"]["bytes"], 93221)
            self.assertEqual(
                parsed["sourceFiles"]["pdf"]["sha256"],
                "f32a598536e830d19dbc79ea40ab45ac147f3e335c93005e826e6497ed94b5e2")

    def test_optional_real_a11b_adapter_payload_dedupes_live_parse(self):
        try:
            from . import source_coverage
        except ImportError:
            self.skipTest("A11b source_coverage module not present in this track")
        missing = []
        if not REAL_PDF.is_file():
            missing.append(f"report PDF not found at {REAL_PDF}")
        if not REAL_TEXT.is_file():
            missing.append(f"report text not found at {REAL_TEXT}")
        baseline, reason = _resolve_baseline_db()
        if baseline is None:
            missing.append(reason)
        if missing:
            self.skipTest("real report/baseline fixtures unavailable: " +
                          "; ".join(missing))
        if not shutil.which("pdftotext"):
            self.skipTest("pdftotext unavailable")
        games = _baseline_schedule_games(baseline)
        names = sources.player_directory()
        observed = "2026-11-16T08:37:13+00:00"
        a11b = source_coverage.build_report_edition(
            pdf_path=REAL_PDF, text_path=REAL_TEXT, names=names, games=games,
            observed_at_override=observed)
        live = sources.parse_report_edition(
            REAL_TEXT.read_text(encoding="utf-8"), names, games,
            observed_at=observed, observed_at_source="test_live")
        first = history.ingest_edition(
            self.db, a11b, source="A11B_REPORT_EDITION",
            source_edition_id=a11b.get("editionId"), observed_at=observed,
            recorded_at=observed)
        second = history.ingest_edition(
            self.db, live, source="NBA_INJURY_REPORT", observed_at=observed,
            recorded_at=observed)
        self.assertEqual(first["status"], "created")
        self.assertEqual(second["status"], "duplicate")
        self.assertEqual(second["editionId"], first["editionId"])
        self.assertTrue(second["observationAdded"])
        self.assertEqual(history._count(self.db, "injury_report_editions"), 1)
        self.assertEqual(history._count(self.db, "injury_report_edition_conflicts"), 0)
        self.assertEqual(history._count(self.db, "injury_report_edition_observations"), 2)
        snapshot = history.status_as_of(self.db, "2026-11-16T09:00:00+00:00")
        self.assertEqual(snapshot["provenance"]["editionsAvailableAtOrigin"], 1)
        self.assertEqual(len(snapshot["statuses"]), 47)


    def test_ingest_result_disposition_contract_and_exception_classification(self):
        published = "2026-11-16T18:00:00+00:00"
        created = self.ingest(make_edition(
            published, observed="2026-11-16T18:00:10+00:00",
            statuses=[("g1", "p1", "Out", "BOS")], source="CONTRACT_A"))
        self.assertEqual(created["disposition"], "accepted")
        self.assertEqual(created["persistenceStatus"], "stored")
        self.assertIsNone(created["failureClass"])
        self.assertFalse(created["retryable"])
        self.assertTrue(created["durableEditionStored"])
        self.assertEqual(created["canonicalEditionId"], created["editionId"])
        duplicate = self.ingest(make_edition(
            published, observed="2026-11-16T18:01:00+00:00",
            statuses=[("g1", "p1", "Out", "BOS")], source="CONTRACT_A"))
        self.assertEqual(duplicate["disposition"], "duplicate")
        self.assertEqual(duplicate["persistenceStatus"], "duplicate")
        self.assertIsNone(duplicate["failureClass"])
        self.assertFalse(duplicate["retryable"])
        self.assertTrue(duplicate["durableEditionStored"])
        self.assertEqual(duplicate["canonicalEditionId"], created["editionId"])
        self.assertTrue(duplicate["observationAdded"])
        conflicting = make_edition(
            published, observed="2026-11-16T18:05:00+00:00",
            statuses=[("g1", "p1", "Questionable", "BOS")],
            source="CONTRACT_B")
        with self.assertRaises(history.ReportEditionConflictError) as caught:
            self.ingest(conflicting, on_conflict="raise")
        summary = history.summarize_ingest_exception(caught.exception)
        self.assertEqual(summary["disposition"], "conflict")
        self.assertEqual(summary["persistenceStatus"], "conflict_rejected")
        self.assertEqual(summary["failureClass"], "same_publication_conflict")
        self.assertFalse(summary["retryable"])
        self.assertTrue(summary["requiresNewerVerifiedCorrection"])
        self.assertTrue(summary["conflict"])
        self.assertTrue(summary["conflictRecorded"])
        self.assertIsNotNone(summary["conflictId"])
        self.assertTrue(summary["durableEditionStored"])
        self.assertEqual(summary["canonicalEditionId"], created["editionId"])
        self.assertNotEqual(summary["incomingEditionId"], created["editionId"])
        kept = self.ingest(conflicting, on_conflict="record_and_keep")
        self.assertEqual(kept["disposition"], "conflict")
        self.assertEqual(kept["persistenceStatus"], "conflict_kept_existing")
        self.assertEqual(kept["failureClass"], "same_publication_conflict")
        self.assertFalse(kept["retryable"])
        self.assertTrue(kept["requiresNewerVerifiedCorrection"])
        self.assertTrue(kept["conflict"])
        self.assertFalse(kept["conflictRecorded"])
        self.assertEqual(kept["conflictId"], summary["conflictId"])
        self.assertEqual(kept["canonicalEditionId"], created["editionId"])
        self.assertEqual(kept["incomingEditionId"], summary["incomingEditionId"])
        self.assertTrue(kept["durableEditionStored"])
        future_payload = make_edition(
            "2026-11-16T21:00:00+00:00",
            observed="2026-11-16T20:00:00+00:00")
        future_result = self.ingest(
            future_payload, refresh_cutoff="2026-11-16T20:00:00+00:00",
            future_policy="record")
        self.assertEqual(future_result["disposition"], "future_rejected")
        self.assertEqual(future_result["persistenceStatus"], "rejected_future")
        self.assertEqual(future_result["failureClass"], "future_report_edition")
        self.assertTrue(future_result["retryable"])
        self.assertEqual(future_result["retryableWhen"], "after_refresh_cutoff")
        self.assertFalse(future_result["durableEditionStored"])
        self.assertIsNone(future_result["canonicalEditionId"])
        self.assertEqual(future_result["incomingEditionId"],
                         future_result["editionId"])
        self.assertIsNotNone(future_result["rejectionId"])
        with self.assertRaises(history.FutureReportError) as future_caught:
            self.ingest(future_payload,
                        refresh_cutoff="2026-11-16T20:00:00+00:00")
        future_summary = history.summarize_ingest_exception(
            future_caught.exception)
        self.assertEqual(future_summary["disposition"], "future_rejected")
        self.assertEqual(future_summary["failureClass"],
                         "future_report_edition")
        self.assertTrue(future_summary["retryable"])
        self.assertEqual(future_summary["retryableWhen"],
                         "after_refresh_cutoff")
        self.assertFalse(future_summary["durableEditionStored"])
        self.assertIsNotNone(future_summary["rejectionId"])
        invalid = history.summarize_ingest_exception(
            ValueError("invalid report edition payload"))
        self.assertEqual(invalid["disposition"], "explicit_error")
        self.assertEqual(invalid["failureClass"], "invalid_report_edition")
        self.assertFalse(invalid["retryable"])
        transient = history.summarize_ingest_exception(
            RuntimeError("fixture persistence failure"))
        self.assertEqual(transient["disposition"], "transient_failure")
        self.assertEqual(transient["failureClass"], "persistence_failure")
        self.assertTrue(transient["retryable"])
        unavailable = history.summarize_ingest_exception(
            sqlite3.OperationalError("no such table: injury_report_editions"))
        self.assertEqual(unavailable["disposition"], "unavailable")
        self.assertEqual(unavailable["failureClass"],
                         "history_schema_unavailable")
        self.assertFalse(unavailable["retryable"])
        locked = history.summarize_ingest_exception(
            sqlite3.OperationalError("database is locked"))
        self.assertEqual(locked["disposition"], "transient_failure")
        self.assertEqual(locked["failureClass"], "storage_error")
        self.assertTrue(locked["retryable"])

    def test_ingest_transaction_failure_rolls_back_partial_edition_rows(self):
        payload = make_edition(
            "2026-11-16T18:00:00+00:00",
            observed="2026-11-16T18:00:10+00:00",
            statuses=[("g1", "p1", "Out", "BOS")],
            slots={"BOS": "submitted", "NYK": "submitted"})
        with mock.patch.object(
                history, "_derive_and_store_clears",
                side_effect=RuntimeError("clear derivation failure")):
            with self.assertRaises(RuntimeError):
                self.ingest(payload)
        for table in ("injury_report_editions",
                      "injury_report_edition_observations",
                      "injury_report_edition_games",
                      "injury_report_team_submissions",
                      "injury_report_player_statuses",
                      "injury_report_clears"):
            self.assertEqual(history._count(self.db, table), 0, table)
        retried = self.ingest(payload)
        self.assertEqual(retried["disposition"], "accepted")
        self.assertEqual(history._count(self.db, "injury_report_editions"), 1)
        self.assertEqual(
            history._count(self.db, "injury_report_edition_observations"), 1)
        self.assertEqual(history._count(self.db, "injury_report_clears"), 0)


class RefreshEntrypointTest(unittest.TestCase):
    """Lightweight refresh path with mocked fit/text extraction, real wiring."""

    @staticmethod
    def _make_row(day, game, player, team, opponent):
        return {
            "game": game, "date": day, "player": player, "team": team,
            "opponent": opponent, "min": 30.0, "starter": True,
            "status": "played", "fga": 16, "fgm": 7, "fg3a": 5, "fg3m": 2,
            "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5, "ast": 4, "stl": 1,
            "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0, "pts": 19,
        }

    def _seed_refresh_fixture(self, db):
        team_id, opponent_id = "1610612743", "1610612747"
        save_time = "2026-12-01T00:00:00+00:00"
        for i in range(16):
            day = (dt_mod.date(2026, 11, 1) + dt_mod.timedelta(days=i * 2)).isoformat()
            game = f"h{i}"
            service._save_appearances(
                db, [self._make_row(day, game, "12345", team_id, opponent_id)],
                save_time)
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
                        "homeTeam": {"teamId": int(team_id), "teamTricode": "DEN",
                                     "teamCity": "Denver", "teamName": "Nuggets"},
                        "awayTeam": {"teamId": int(opponent_id), "teamTricode": "LAL",
                                     "teamCity": "Los Angeles", "teamName": "Lakers"},
                    }]},
                    {"gameDate": "2026-12-11", "games": [{
                        "gameId": "0022600902",
                        "gameDateEst": "2026-12-11T00:00:00",
                        "gameDateTimeUTC": "2026-12-11T00:30:00Z",
                        "gameStatus": 1, "weekNumber": 8,
                        "homeTeam": {"teamId": int(team_id), "teamTricode": "DEN",
                                     "teamCity": "Denver", "teamName": "Nuggets"},
                        "awayTeam": {"teamId": int(opponent_id), "teamTricode": "LAL",
                                     "teamCity": "Los Angeles", "teamName": "Lakers"},
                    }]},
                ],
            },
        }
        service._put(db, "schedule",
                     [nba_schedule, "2026-12-10T17:00:00+00:00"])
        db.commit()
        return {
            "settings": {"season": "2026", "name": "Frozen League",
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

    def _layout(self):
        return (
            "                                         Injury Report: 12/10/26 01:00 PM\n"
            "Game Date    Game Time    Matchup   Team                        Player Name         Current Status   Reason\n"
            "12/11/2026   07:00 (ET)   LAL@DEN   Los Angeles Lakers         No injuries to report.\n"
            "                                    Denver Nuggets             Player, Test        Out              Ankle\n")

    def _refresh(self, db, fixture, now_text, *, layout, pdf_path=None, refit_calibration=True):
        fitted = {
            "through": fixture["coverage"], "modelVersion": service.VERSION,
            "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
            "countStats": [], "boxScoreCountStats": [],
        }
        fit_mock = mock.Mock(return_value=fitted)
        completed = mock.Mock(stdout=layout.encode("utf-8"))
        with mock.patch.object(
                sources, "league_inputs",
                return_value=(fixture["settings"], fixture["rosters"],
                              fixture["directory"], "owner1")), \
                mock.patch.object(sources, "player_directory",
                                  return_value={"12345": "Test Player"}), \
                mock.patch.object(sources, "build_identity",
                                  return_value=(fixture["people"],
                                                fixture["bySleeper"])), \
                mock.patch.object(calibration, "fit_release", fit_mock), \
                mock.patch.object(sources.subprocess, "run",
                                  return_value=completed):
            response = service._refresh(
                db, "L", "tester", offline=True, archive_dir=None,
                pdf=(str(pdf_path) if pdf_path is not None else None),
                roster="7", now=service.ts(now_text), retention_days=None,
                refit_calibration=refit_calibration)
            if not refit_calibration:
                fit_mock.assert_not_called()
            return response

    def test_refresh_reuses_calibration_and_handles_player_without_game_history(self):
        with TemporaryDirectory(prefix="refresh-new-player-") as tmp:
            with closing(service.connect(Path(tmp) / "refresh.sqlite3")) as db:
                fixture = self._seed_refresh_fixture(db)
                fixture["people"]["12346"] = {"id": "12346", "name": "New Player", "team": "DEN"}
                fixture["directory"]["sleeper2"] = {"full_name": "New Player", "team": "DEN"}
                fixture["bySleeper"]["sleeper2"] = "12346"
                fixture["rosters"][0]["players"].append("sleeper2")

                response = self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout=self._layout(), refit_calibration=False)

                players = {player["sleeperId"]: player for player in response["players"]}
                self.assertTrue(players["sleeper1"]["games"])
                games = players["sleeper2"]["games"]
                self.assertTrue(games)
                self.assertTrue(all(game["forecastBasis"] == "unavailable" for game in games))
                self.assertTrue(all(game["projectedFpts"] is None for game in games))

    def _layout_variant(self, *, title="12/10/26 01:00 PM", denver="row",
                        status="Out"):
        lines = [
            "                                         Injury Report: " + title,
            "Game Date    Game Time    Matchup   Team                        Player Name         Current Status   Reason",
            "12/11/2026   07:00 (ET)   LAL@DEN   Los Angeles Lakers         No injuries to report.",
        ]
        if denver == "row":
            lines.append(
                "                                    Denver Nuggets             "
                f"Player, Test        {status:<12}     Ankle")
        elif denver == "no_injuries":
            lines.append(
                "                                    Denver Nuggets             "
                "No injuries to report.")
        elif denver != "missing":
            raise AssertionError(f"unknown denver layout mode: {denver}")
        return "\n".join(lines) + "\n"

    def _forecast_for(self, db, issued, player_id="12345"):
        row = db.execute(
            "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
            "AND issued=?", (issued,)).fetchone()
        self.assertIsNotNone(row)
        snapshot = service.unpack(row[0])
        forecasts = snapshot["forecasts"].get(player_id) or []
        self.assertTrue(forecasts)
        return forecasts[0], snapshot

    def test_normal_refresh_path_ingests_edition_preserves_latest_flow_and_gating(self):
        with TemporaryDirectory(prefix="a14b-refresh-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                response = self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                self.assertEqual(response["sources"]["injuries"]["status"], "ok")
                self.assertEqual(response["sources"]["injuries"]["rows"], 1)
                self.assertEqual(history._count(db, "injury_report_editions"), 1)
                self.assertEqual(
                    history._count(db, "injury_report_edition_observations"), 1)
                edition = history._rows(
                    db, "SELECT * FROM injury_report_editions")[0]
                self.assertEqual(edition["source"], "NBA_INJURY_REPORT")
                self.assertEqual(edition["published_at"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(edition["observed_at"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(history._count(db, "injury_report_team_submissions"), 2)
                self.assertEqual(history._count(db, "injury_report_player_statuses"), 1)
                self.assertEqual(history._count(db, "injury_report_clears"), 0)
                latest = history._get_input_value(db, "future_injuries")
                self.assertEqual(len(latest), 1)
                self.assertEqual(latest[0][0], "0022600902")
                self.assertEqual(latest[0][1], "12345")
                self.assertEqual(latest[0][2]["status"], "Out")
                self.assertEqual(latest[0][2]["statusSource"], "NBA_INJURY_REPORT")
                # Existing Doubtful/Out gating remains unchanged in forecasts.
                snapshot_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", ("2026-12-10T18:00:00+00:00",)).fetchone()
                self.assertIsNotNone(snapshot_row)
                snapshot = service.unpack(snapshot_row[0])
                forecasts = snapshot["forecasts"].get("12345") or []
                self.assertTrue(forecasts)
                forecast = forecasts[0]
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(forecast["forecastBasis"], "official_status_zero")
                self.assertEqual(forecast["reasonCodes"], ["OUT"])
                self.assertTrue(all(value == 0 for value in
                                    (forecast.get("projectedFpts") or {}).values()
                                    if isinstance(value, (int, float))))
                # A second refresh at the same origin keeps one canonical
                # edition; the source-diagnostic change (accepted -> duplicate)
                # publishes a new immutable revision and appends a duplicate
                # observation at the allocated issue timestamp.
                second = self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                self.assertEqual(
                    second["sources"]["injuries"]["historyDisposition"],
                    "duplicate")
                self.assertEqual(history._count(db, "injury_report_editions"), 1)
                self.assertEqual(
                    history._count(db, "injury_report_edition_observations"), 2)
                coverage = history.coverage_report(db)
                self.assertEqual(coverage["editions"]["total"], 1)
                self.assertEqual(coverage["editions"]["bySource"]
                                 ["NBA_INJURY_REPORT"]["editions"], 1)
                self.assertEqual(coverage["teamSubmissions"]["submitted"], 2)
                self.assertEqual(coverage["playerStatuses"]["matched"], 1)
                # Historical read at an earlier origin never sees this report.
                earlier = history.status_as_of(
                    db, "2026-12-10T17:59:59+00:00")
                self.assertEqual(earlier["statuses"], [])
            finally:
                db.close()

    def test_normal_refresh_path_records_future_rejection_and_keeps_latest_error(self):
        with TemporaryDirectory(prefix="a14b-refresh-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "future.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                response = self._refresh(
                    db, fixture, "2026-12-10T17:00:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                self.assertEqual(response["sources"]["injuries"]["status"],
                                 "unavailable")
                self.assertIn("newer than the refresh cutoff",
                              response["sources"]["injuries"]["error"])
                self.assertEqual(
                    response["sources"]["injuries"]["historyDisposition"],
                    "future_rejected")
                future_history = response["sources"]["injuries"]["history"]
                self.assertEqual(future_history["failureClass"],
                                 "future_report_edition")
                self.assertTrue(future_history["retryable"])
                self.assertFalse(future_history["durableEditionStored"])
                self.assertEqual(future_history["durableEditions"], 0)
                self.assertIsNotNone(future_history["rejectionId"])
                self.assertEqual(history._count(db, "injury_report_editions"), 0)
                self.assertEqual(
                    history._count(db, "injury_report_edition_rejections"), 1)
                rejection = history._rows(
                    db, "SELECT * FROM injury_report_edition_rejections")[0]
                self.assertEqual(rejection["reason"], "future_report_edition")
                self.assertEqual(rejection["future_by_seconds"], 3600.0)
                self.assertEqual(history._count(db, "injury_report_clears"), 0)
            finally:
                db.close()


    def test_refresh_persistence_failure_discloses_and_retry_restores_coverage(self):
        with TemporaryDirectory(prefix="b08-refresh-fail-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                now = "2026-12-10T18:00:00+00:00"
                with mock.patch.object(
                        history, "ingest_edition",
                        side_effect=RuntimeError("fixture persistence failure")):
                    response = self._refresh(
                        db, fixture, now, layout=self._layout(),
                        pdf_path=pdf_path)
                source = response["sources"]["injuries"]
                self.assertEqual(source["status"], "ok")
                self.assertEqual(source["rows"], 1)
                self.assertEqual(source["historyDisposition"],
                                 "transient_failure")
                self.assertEqual(source["historyFailureClass"],
                                 "persistence_failure")
                self.assertTrue(source["historyRetryable"])
                self.assertFalse(source["historicalEvidenceVerified"])
                diag = source["history"]
                self.assertEqual(diag["disposition"], "transient_failure")
                self.assertEqual(diag["persistenceStatus"], "failed")
                self.assertEqual(diag["failureClass"], "persistence_failure")
                self.assertTrue(diag["retryable"])
                self.assertFalse(diag["durableEditionStored"])
                self.assertIsNone(diag["canonicalEditionId"])
                self.assertIsNotNone(diag["incomingEditionId"])
                self.assertFalse(diag["verifiedHistoricalEvidence"])
                self.assertTrue(diag["liveOnly"])
                self.assertTrue(diag["liveReportApplied"])
                self.assertTrue(diag["liveGatingApplied"])
                self.assertEqual(diag["durableEditions"], 0)
                self.assertFalse(diag["fallback"]["available"])
                self.assertIn("fixture persistence failure", diag["error"])
                coverage = source["coverage"]
                self.assertEqual(coverage["sourceFetch"], "ok")
                self.assertTrue(coverage["sourceFetchSuccess"])
                self.assertFalse(coverage["historicalEvidenceVerified"])
                self.assertTrue(coverage["liveOnly"])
                self.assertEqual(coverage["durableEditions"], 0)
                self.assertFalse(coverage["fallbackAvailable"])
                for table in (
                        "injury_report_editions",
                        "injury_report_edition_observations",
                        "injury_report_edition_games",
                        "injury_report_team_submissions",
                        "injury_report_player_statuses",
                        "injury_report_clears",
                        "injury_report_edition_conflicts",
                        "injury_report_edition_rejections"):
                    self.assertEqual(history._count(db, table), 0, table)
                latest = history._get_input_value(db, "future_injuries")
                self.assertEqual(len(latest), 1)
                self.assertEqual(latest[0][0], "0022600902")
                self.assertEqual(latest[0][1], "12345")
                self.assertEqual(latest[0][2]["status"], "Out")
                forecast, snapshot = self._forecast_for(db, now)
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["reasonCodes"], ["OUT"])
                self.assertTrue(all(
                    value == 0 for value in
                    (forecast.get("projectedFpts") or {}).values()
                    if isinstance(value, (int, float))))
                stored = snapshot["sources"]["injuries"]
                self.assertEqual(stored["history"]["disposition"],
                                 "transient_failure")
                self.assertTrue(stored["history"]["retryable"])
                self.assertFalse(stored["history"]["verifiedHistoricalEvidence"])
                self.assertEqual(
                    stored["history"]["failureClass"],
                    "persistence_failure")
                # Strict history never treats the live-only Out row as evidence.
                as_of = history.status_as_of(db, now)
                self.assertEqual(as_of["provenance"]["status"],
                                 "unavailable_no_report_editions")
                self.assertEqual(as_of["statuses"], [])
                legacy = history.status_as_of(db, now, include_legacy=True)
                legacy_row = legacy["statusIndex"]["0022600902|12345"]
                self.assertTrue(legacy_row["legacy"])
                self.assertFalse(legacy_row["clearingEvidence"])
                self.assertFalse(legacy_row["clearingEligibleSubmission"])
                self.assertIsNone(legacy_row["editionId"])
                # Retry at a later origin stores the accepted edition and
                # restores verified historical coverage.
                retry = "2026-12-10T18:05:00+00:00"
                response2 = self._refresh(
                    db, fixture, retry, layout=self._layout(),
                    pdf_path=pdf_path)
                source2 = response2["sources"]["injuries"]
                self.assertEqual(source2["status"], "ok")
                self.assertEqual(source2["historyDisposition"], "accepted")
                self.assertFalse(source2["historyRetryable"])
                self.assertTrue(source2["historicalEvidenceVerified"])
                diag2 = source2["history"]
                self.assertEqual(diag2["disposition"], "accepted")
                self.assertTrue(diag2["durableEditionStored"])
                self.assertTrue(diag2["verifiedHistoricalEvidence"])
                self.assertFalse(diag2["liveOnly"])
                self.assertTrue(diag2["liveReportApplied"])
                self.assertEqual(diag2["durableEditions"], 1)
                self.assertIsNotNone(diag2["canonicalEditionId"])
                self.assertEqual(history._count(db, "injury_report_editions"), 1)
                edition = history._rows(
                    db, "SELECT * FROM injury_report_editions")[0]
                self.assertEqual(edition["published_at"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(edition["observed_at"], retry)
                self.assertEqual(edition["edition_id"],
                                 diag2["canonicalEditionId"])
                forecast2, _ = self._forecast_for(db, retry)
                self.assertEqual(forecast2["forecastBasis"],
                                 "official_status_zero")
                # Retry never backfills the edition into the earlier failed origin.
                past = history.status_as_of(db, now)
                self.assertEqual(past["provenance"]["status"],
                                 "unavailable_no_report_editions")
                self.assertEqual(past["statuses"], [])
                at_retry = history.status_as_of(db, retry)
                self.assertEqual(at_retry["provenance"]["status"], "available")
                resolved = at_retry["statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertEqual(resolved["editionId"],
                                 diag2["canonicalEditionId"])
                self.assertFalse(resolved["ambiguous"])
                old_snapshot = service.unpack(db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (now,)).fetchone()[0])
                self.assertEqual(
                    old_snapshot["sources"]["injuries"]["history"]
                    ["disposition"], "transient_failure")
            finally:
                db.close()

    def test_refresh_same_publication_conflict_duplicate_and_later_correction(self):
        with TemporaryDirectory(prefix="b08-refresh-conflict-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                first_now = "2026-12-10T18:00:00+00:00"
                first = self._refresh(
                    db, fixture, first_now, layout=self._layout(),
                    pdf_path=pdf_path)
                edition_id = (first["sources"]["injuries"]["history"]
                              ["canonicalEditionId"])
                self.assertIsNotNone(edition_id)
                conflict_now = "2026-12-10T18:05:00+00:00"
                conflict_layout = self._layout_variant(status="Questionable")
                second = self._refresh(
                    db, fixture, conflict_now, layout=conflict_layout,
                    pdf_path=pdf_path)
                source = second["sources"]["injuries"]
                self.assertEqual(source["status"], "ok")
                self.assertEqual(source["historyDisposition"], "conflict")
                self.assertEqual(source["historyFailureClass"],
                                 "same_publication_conflict")
                self.assertFalse(source["historyRetryable"])
                self.assertTrue(source["historicalEvidenceVerified"])
                diag = source["history"]
                self.assertEqual(diag["persistenceStatus"],
                                 "conflict_kept_existing")
                self.assertTrue(diag["conflict"])
                self.assertTrue(diag["conflictRecorded"])
                self.assertIsNotNone(diag["conflictId"])
                self.assertTrue(diag["requiresNewerVerifiedCorrection"])
                self.assertTrue(diag["durableEditionStored"])
                self.assertEqual(diag["canonicalEditionId"], edition_id)
                self.assertNotEqual(diag["incomingEditionId"], edition_id)
                self.assertEqual(diag["durableEditions"], 1)
                self.assertFalse(diag["liveOnly"])
                self.assertTrue(diag["liveReportApplied"])
                self.assertEqual(history._count(db, "injury_report_editions"), 1)
                self.assertEqual(
                    history._count(db, "injury_report_edition_conflicts"), 1)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                forecast, _ = self._forecast_for(db, conflict_now)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "Out")
                # Replaying the same conflicting content reuses the audit row.
                third = self._refresh(
                    db, fixture, "2026-12-10T18:10:00+00:00",
                    layout=conflict_layout, pdf_path=pdf_path)
                diag3 = third["sources"]["injuries"]["history"]
                self.assertEqual(diag3["disposition"], "conflict")
                self.assertFalse(diag3["conflictRecorded"])
                self.assertEqual(diag3["conflictId"], diag["conflictId"])
                self.assertEqual(
                    history._count(db, "injury_report_edition_conflicts"), 1)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                # An identical canonical edition later is a duplicate and only
                # appends a new observation; accepted live evidence is unchanged.
                duplicate_now = "2026-12-10T18:15:00+00:00"
                fourth = self._refresh(
                    db, fixture, duplicate_now, layout=self._layout(),
                    pdf_path=pdf_path)
                source4 = fourth["sources"]["injuries"]
                self.assertEqual(source4["historyDisposition"], "duplicate")
                self.assertFalse(source4["historyRetryable"])
                diag4 = source4["history"]
                self.assertEqual(diag4["persistenceStatus"], "duplicate")
                self.assertEqual(diag4["canonicalEditionId"], edition_id)
                self.assertTrue(diag4["durableEditionStored"])
                self.assertTrue(diag4["observationAdded"])
                self.assertEqual(diag4["durableEditions"], 1)
                self.assertEqual(history._count(db, "injury_report_editions"), 1)
                self.assertEqual(
                    history._count(db, "injury_report_edition_observations"), 2)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                # A genuine later verified publication supersedes accepted
                # evidence in both live status and strict history.
                later_now = "2026-12-10T22:00:00+00:00"
                later_layout = self._layout_variant(
                    title="12/10/26 04:00 PM", status="Questionable")
                fifth = self._refresh(
                    db, fixture, later_now, layout=later_layout,
                    pdf_path=pdf_path)
                source5 = fifth["sources"]["injuries"]
                self.assertEqual(source5["historyDisposition"], "accepted")
                self.assertTrue(source5["historicalEvidenceVerified"])
                diag5 = source5["history"]
                self.assertNotEqual(diag5["canonicalEditionId"], edition_id)
                self.assertEqual(diag5["durableEditions"], 2)
                self.assertFalse(diag5["liveOnly"])
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Questionable")
                forecast5, _ = self._forecast_for(db, later_now)
                self.assertEqual(forecast5["availability"]["status"],
                                 "Questionable")
                self.assertNotEqual(forecast5["forecastBasis"],
                                    "official_status_zero")
                resolved = history.status_as_of(db, later_now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "questionable")
                self.assertFalse(resolved["ambiguous"])
            finally:
                db.close()

    def test_refresh_newer_submission_clears_but_missing_submission_never_clears(self):
        for mode in ("submitted", "missing"):
            with self.subTest(mode=mode):
                with TemporaryDirectory(prefix=f"b08-refresh-{mode}-") as tmp:
                    tmp = Path(tmp)
                    pdf_path = tmp / "fake-report.pdf"
                    pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
                    db = service.connect(tmp / "refresh.sqlite3")
                    try:
                        fixture = self._seed_refresh_fixture(db)
                        first = self._refresh(
                            db, fixture, "2026-12-10T18:00:00+00:00",
                            layout=self._layout(), pdf_path=pdf_path)
                        first_id = (first["sources"]["injuries"]["history"]
                                    ["canonicalEditionId"])
                        later_now = "2026-12-10T22:00:00+00:00"
                        layout = self._layout_variant(
                            title="12/10/26 04:00 PM",
                            denver=("no_injuries" if mode == "submitted"
                                    else "missing"))
                        response = self._refresh(
                            db, fixture, later_now, layout=layout,
                            pdf_path=pdf_path)
                        source = response["sources"]["injuries"]
                        self.assertEqual(source["historyDisposition"], "accepted")
                        diag = source["history"]
                        self.assertNotEqual(diag["canonicalEditionId"], first_id)
                        self.assertTrue(diag["verifiedHistoricalEvidence"])
                        self.assertFalse(diag["liveOnly"])
                        self.assertEqual(history._count(
                            db, "injury_report_editions"), 2)
                        latest = {(g, p): i for g, p, i in
                                  history._get_input_value(
                                      db, "future_injuries")}
                        live = latest[("0022600902", "12345")]
                        resolved = history.status_as_of(db, later_now)[
                            "statusIndex"]["0022600902|12345"]
                        forecast, _ = self._forecast_for(db, later_now)
                        if mode == "submitted":
                            self.assertEqual(live["status"], "not_listed")
                            self.assertEqual(
                                history._count(db, "injury_report_clears"), 1)
                            self.assertTrue(resolved["cleared"])
                            self.assertEqual(resolved["status"], "not_listed")
                            self.assertEqual(forecast["forecastBasis"],
                                             "assumes_playing")
                            self.assertNotEqual(
                                forecast["forecastBasis"],
                                "official_status_zero")
                        else:
                            self.assertEqual(live["status"], "Out")
                            self.assertEqual(
                                history._count(db, "injury_report_clears"), 0)
                            self.assertFalse(resolved["cleared"])
                            self.assertEqual(resolved["status"], "out")
                            self.assertEqual(forecast["forecastBasis"],
                                             "official_status_zero")
                    finally:
                        db.close()

    def test_refresh_future_report_preserves_previous_edition_identity(self):
        with TemporaryDirectory(prefix="b08-refresh-future-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                first_now = "2026-12-10T18:00:00+00:00"
                first = self._refresh(
                    db, fixture, first_now, layout=self._layout(),
                    pdf_path=pdf_path)
                previous_id = (first["sources"]["injuries"]["history"]
                               ["canonicalEditionId"])
                future_now = "2026-12-10T19:00:00+00:00"
                future_layout = self._layout_variant(
                    title="12/10/26 04:00 PM", status="Questionable")
                second = self._refresh(
                    db, fixture, future_now, layout=future_layout,
                    pdf_path=pdf_path)
                source = second["sources"]["injuries"]
                self.assertEqual(source["status"], "unavailable")
                self.assertIn("newer than the refresh cutoff",
                              source["error"])
                self.assertEqual(source["historyDisposition"],
                                 "future_rejected")
                diag = source["history"]
                self.assertEqual(diag["failureClass"],
                                 "future_report_edition")
                self.assertTrue(diag["retryable"])
                self.assertEqual(diag["retryableWhen"],
                                 "after_refresh_cutoff")
                self.assertFalse(diag["durableEditionStored"])
                self.assertFalse(diag["liveReportApplied"])
                self.assertFalse(diag["verifiedHistoricalEvidence"])
                self.assertIsNotNone(diag["rejectionId"])
                self.assertEqual(diag["durableEditions"], 1)
                self.assertEqual(diag["durableEditionId"], previous_id)
                self.assertEqual(diag["durablePublishedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertTrue(diag["fallback"]["available"])
                self.assertEqual(diag["fallback"]["editionId"], previous_id)
                self.assertEqual(diag["fallback"]["publishedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(history._count(db, "injury_report_editions"), 1)
                self.assertEqual(
                    history._count(db, "injury_report_edition_rejections"), 1)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                forecast, _ = self._forecast_for(db, future_now)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                resolved = history.status_as_of(db, future_now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertEqual(resolved["editionId"], previous_id)
            finally:
                db.close()

    def test_refresh_offline_and_archive_fallback_diagnostics(self):
        with TemporaryDirectory(prefix="b08-refresh-offline-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                with mock.patch.object(
                        history, "ingest_edition",
                        side_effect=RuntimeError("fixture persistence failure")):
                    self._refresh(
                        db, fixture, "2026-12-10T18:00:00+00:00",
                        layout=self._layout(), pdf_path=pdf_path)
                offline = self._refresh(
                    db, fixture, "2026-12-10T18:30:00+00:00",
                    layout=self._layout(), pdf_path=None)
                source = offline["sources"]["injuries"]
                self.assertEqual(source["status"], "saved")
                self.assertEqual(source["historyDisposition"], "unavailable")
                diag = source["history"]
                self.assertFalse(diag["attempted"])
                self.assertFalse(diag["verifiedHistoricalEvidence"])
                self.assertTrue(diag["liveOnly"])
                self.assertFalse(diag["liveReportApplied"])
                self.assertEqual(diag["durableEditions"], 0)
                self.assertEqual(source["coverage"]["sourceFetch"], "saved")
                self.assertFalse(
                    source["coverage"]["historicalEvidenceVerified"])
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                forecast, _ = self._forecast_for(
                    db, "2026-12-10T18:30:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                as_of = history.status_as_of(
                    db, "2026-12-10T18:30:00+00:00")
                self.assertEqual(as_of["provenance"]["status"],
                                 "unavailable_no_report_editions")
                self.assertEqual(history._count(
                    db, "injury_report_editions"), 0)
            finally:
                db.close()
        with TemporaryDirectory(prefix="b08-refresh-archive-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "archive.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                archive_edition = make_edition(
                    "2026-12-10T17:00:00+00:00",
                    observed="2026-12-10T17:00:00+00:00",
                    game_id="0022600902", date="2026-12-11",
                    home="DEN", away="LAL", matchup="LAL@DEN",
                    home_name="Denver Nuggets",
                    away_name="Los Angeles Lakers",
                    tipoff="2026-12-11T00:30:00Z",
                    statuses=[("0022600902", "12345", "Out", "DEN")],
                    slots={"DEN": "unknown", "LAL": "unknown"})
                ingested = history.ingest_edition(
                    db, archive_edition,
                    source="NBA_INJURY_REPORT_ARCHIVE",
                    source_edition_id="archive-test",
                    observed_at="2026-12-10T17:00:00+00:00",
                    recorded_at="2026-12-10T17:00:00+00:00")
                archive_id = ingested["canonicalEditionId"]
                archive_reports = {
                    ("0022600902", "12345"): {
                        "status": "Out",
                        "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
                        "statusPublishedAt": "2026-12-10T17:00:00+00:00",
                        "team": "DEN",
                    },
                }
                archive_states = [{
                    "status": "ok", "season": "2027",
                    "injuryHistory": {
                        "status": "ok", "editions": 1, "ingested": 1,
                        "duplicates": 0, "conflicts": 0,
                        "dispositions": {"accepted": 1},
                        "editionIds": [archive_id],
                    },
                }]
                with mock.patch.object(
                        service, "_import_archive",
                        return_value=(archive_reports, archive_states)):
                    offline = self._refresh(
                        db, fixture, "2026-12-10T18:30:00+00:00",
                        layout=self._layout(), pdf_path=None)
                source = offline["sources"]["injuries"]
                self.assertEqual(source["status"], "archived")
                self.assertEqual(source["historyDisposition"], "accepted")
                diag = source["history"]
                self.assertTrue(diag["attempted"])
                self.assertTrue(diag["verifiedHistoricalEvidence"])
                self.assertFalse(diag["liveOnly"])
                self.assertFalse(diag["liveReportApplied"])
                self.assertEqual(diag["durableEditions"], 1)
                self.assertEqual(diag["durableEditionId"], archive_id)
                self.assertEqual(diag["fallback"]["editionId"], archive_id)
                self.assertEqual(source["coverage"]["sourceFetch"], "archived")
                self.assertTrue(
                    source["coverage"]["historicalEvidenceVerified"])
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                forecast, _ = self._forecast_for(
                    db, "2026-12-10T18:30:00+00:00")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                resolved = history.status_as_of(
                    db, "2026-12-10T18:30:00+00:00")[
                        "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertEqual(resolved["editionId"], archive_id)
            finally:
                db.close()
        with TemporaryDirectory(prefix="b08-refresh-offline-mixed-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "mixed.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                first = self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                first_id = (first["sources"]["injuries"]["history"]
                            ["canonicalEditionId"])
                later_layout = self._layout_variant(
                    title="12/10/26 04:00 PM", status="Questionable")
                with mock.patch.object(
                        history, "ingest_edition",
                        side_effect=RuntimeError("fixture persistence failure")):
                    self._refresh(
                        db, fixture, "2026-12-10T22:00:00+00:00",
                        layout=later_layout, pdf_path=pdf_path)
                offline = self._refresh(
                    db, fixture, "2026-12-10T22:30:00+00:00",
                    layout=self._layout(), pdf_path=None)
                source = offline["sources"]["injuries"]
                self.assertEqual(source["status"], "saved")
                self.assertEqual(source["historyDisposition"], "accepted")
                diag = source["history"]
                self.assertEqual(diag["durableEditions"], 1)
                self.assertEqual(diag["durableEditionId"], first_id)
                # D15: a cutoff-visible durable edition supersedes the stale
                # live-only cache row; the selected live status matches strict
                # history and is verified durable evidence.
                self.assertTrue(diag["verifiedHistoricalEvidence"])
                self.assertFalse(diag["liveOnly"])
                self.assertNotIn("does not independently verify",
                                 diag["coverage"]["note"])
                self.assertEqual(diag["selection"]["policyVersion"],
                                 service.INJURY_REFRESH_SELECTION_POLICY)
                self.assertEqual(
                    diag["selection"]["legacyCache"][
                        "supersededByDurableCount"], 1)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                forecast, _ = self._forecast_for(
                    db, "2026-12-10T22:30:00+00:00")
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                resolved = history.status_as_of(
                    db, "2026-12-10T22:30:00+00:00")[
                        "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertEqual(resolved["editionId"], first_id)
            finally:
                db.close()

    def test_refresh_partial_injury_write_rolls_back_and_preserves_previous_edition(self):
        with TemporaryDirectory(prefix="b08-refresh-partial-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                first = self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout=self._layout(), pdf_path=pdf_path)
                previous_id = (first["sources"]["injuries"]["history"]
                               ["canonicalEditionId"])
                later_now = "2026-12-10T22:00:00+00:00"
                later_layout = self._layout_variant(
                    title="12/10/26 04:00 PM", status="Questionable")
                original = history.ingest_edition

                def partial_write(db_arg, edition, **kwargs):
                    original(db_arg, edition, **kwargs)
                    raise RuntimeError("partial edition write failure")

                with mock.patch.object(
                        history, "ingest_edition", side_effect=partial_write):
                    response = self._refresh(
                        db, fixture, later_now, layout=later_layout,
                        pdf_path=pdf_path)
                source = response["sources"]["injuries"]
                self.assertEqual(source["status"], "ok")
                self.assertEqual(source["historyDisposition"],
                                 "transient_failure")
                diag = source["history"]
                self.assertIn("partial edition write failure", diag["error"])
                self.assertTrue(diag["retryable"])
                self.assertFalse(diag["durableEditionStored"])
                self.assertEqual(diag["durableEditions"], 1)
                self.assertEqual(diag["durableEditionId"], previous_id)
                self.assertEqual(diag["fallback"]["editionId"], previous_id)
                self.assertEqual(diag["fallback"]["publishedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertFalse(diag["verifiedHistoricalEvidence"])
                self.assertTrue(diag["liveOnly"])
                self.assertTrue(diag["liveReportApplied"])
                # No partial rows from the failed second edition survive.
                self.assertEqual(history._count(db, "injury_report_editions"), 1)
                self.assertEqual(
                    history._count(db, "injury_report_edition_observations"), 1)
                self.assertEqual(
                    history._count(db, "injury_report_player_statuses"), 1)
                self.assertEqual(
                    history._count(db, "injury_report_team_submissions"), 2)
                self.assertEqual(history._count(db, "injury_report_clears"), 0)
                self.assertEqual(
                    history._count(db, "injury_report_edition_conflicts"), 0)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Questionable")
                forecast, _ = self._forecast_for(db, later_now)
                self.assertEqual(forecast["availability"]["status"],
                                 "Questionable")
                self.assertNotEqual(forecast["forecastBasis"],
                                    "official_status_zero")
                # Strict history still resolves the preserved previous edition.
                resolved = history.status_as_of(db, later_now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertEqual(resolved["editionId"], previous_id)
                # Retry accepts the second edition; earlier origin still sees
                # only the previous accepted edition.
                retry_now = "2026-12-10T22:05:00+00:00"
                retried = self._refresh(
                    db, fixture, retry_now, layout=later_layout,
                    pdf_path=pdf_path)
                source2 = retried["sources"]["injuries"]
                self.assertEqual(source2["historyDisposition"], "accepted")
                self.assertTrue(source2["historicalEvidenceVerified"])
                diag2 = source2["history"]
                self.assertNotEqual(diag2["canonicalEditionId"], previous_id)
                self.assertEqual(diag2["durableEditions"], 2)
                self.assertEqual(history._count(db, "injury_report_editions"), 2)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Questionable")
                before = history.status_as_of(db, later_now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(before["status"], "out")
                self.assertEqual(before["editionId"], previous_id)
                after = history.status_as_of(db, retry_now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(after["status"], "questionable")
                self.assertEqual(after["editionId"],
                                 diag2["canonicalEditionId"])
            finally:
                db.close()

    def test_refresh_explicit_ingest_error_reports_and_retry_accepts(self):
        with TemporaryDirectory(prefix="b08-refresh-explicit-") as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                fixture = self._seed_refresh_fixture(db)
                now = "2026-12-10T18:00:00+00:00"
                with mock.patch.object(
                        history, "ingest_edition",
                        side_effect=ValueError("invalid report edition payload")):
                    response = self._refresh(
                        db, fixture, now, layout=self._layout(),
                        pdf_path=pdf_path)
                source = response["sources"]["injuries"]
                self.assertEqual(source["status"], "ok")
                self.assertEqual(source["historyDisposition"], "explicit_error")
                self.assertEqual(source["historyFailureClass"],
                                 "invalid_report_edition")
                self.assertFalse(source["historyRetryable"])
                diag = source["history"]
                self.assertEqual(diag["persistenceStatus"], "failed")
                self.assertEqual(diag["errorType"], "ValueError")
                self.assertIn("invalid report edition payload", diag["error"])
                self.assertFalse(diag["retryable"])
                self.assertFalse(diag["durableEditionStored"])
                self.assertEqual(diag["durableEditions"], 0)
                self.assertFalse(diag["verifiedHistoricalEvidence"])
                self.assertTrue(diag["liveOnly"])
                self.assertTrue(diag["liveReportApplied"])
                self.assertTrue(diag["coverage"]["liveGatingApplied"])
                self.assertEqual(history._count(db, "injury_report_editions"), 0)
                forecast, snapshot = self._forecast_for(db, now)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(
                    snapshot["sources"]["injuries"]["history"]["errorType"],
                    "ValueError")
                as_of = history.status_as_of(db, now)
                self.assertEqual(as_of["provenance"]["status"],
                                 "unavailable_no_report_editions")
                retry = "2026-12-10T18:05:00+00:00"
                retried = self._refresh(
                    db, fixture, retry, layout=self._layout(),
                    pdf_path=pdf_path)
                self.assertEqual(
                    retried["sources"]["injuries"]["historyDisposition"],
                    "accepted")
                self.assertTrue(
                    retried["sources"]["injuries"]
                    ["historicalEvidenceVerified"])
                self.assertEqual(history._count(db, "injury_report_editions"), 1)
                resolved = history.status_as_of(db, retry)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
