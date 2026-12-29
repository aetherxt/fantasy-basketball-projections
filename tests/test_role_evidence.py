"""Regression tests for role evidence."""
from __future__ import annotations

from datetime import date
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import unittest

from . import calibration
from . import form
from . import player_outputs
from . import replay_origin
from . import revision_store
from . import role_events
from . import service
from .context import TeamHistory
from .service import add_role_event
from .service import connect
from .service import pack
from .service import unpack
from .test_replay_origin import make_row
from .test_replay_origin import team_fixture_rows


# Role event revisions

PID = "1627750"
TEAM = "1610612743"
OPP = "1610612747"

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
BASELINE_DB_ENV = "FANTASY_PROJECTIONS_BASELINE_DB"
DEFAULT_BASELINE_DB = (
    PROJECT_ROOT / "data" / "backups" /
    "player-projections-main-backup-20261224-183136.sqlite3")
LEGACY_ROLE_EVENT_COLUMNS = (
    "player", "effective_date", "event_type", "known_from", "body")
C17_SIDECAR_TABLES = (
    "role_event_versions", "role_event_conflicts",
    "role_event_rejections", "role_event_migrations")
_BASELINE_FINGERPRINTS = {}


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


def _baseline_fixture_problem(path):
    """Return None for a usable pre-C17 role-event baseline, else the cause."""
    path = Path(path)
    if not path.exists():
        return "broken symlink" if path.is_symlink() else "missing"
    if not path.is_file():
        return "not a regular file"
    try:
        _baseline_fingerprint(path)
    except OSError as error:
        return f"unreadable: {error}"
    try:
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        connection = sqlite3.connect(uri, uri=True)
        try:
            tables = {
                str(row[0]) for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
            if "role_events" not in tables:
                return "missing legacy role_events table"
            sidecars = sorted(set(C17_SIDECAR_TABLES) & tables)
            if sidecars:
                return (
                    "already contains C17 role-event sidecar tables "
                    f"({', '.join(sidecars)}); expected a pre-C17 fixture")
            columns = tuple(
                str(row[1]) for row in connection.execute(
                    "PRAGMA table_info(role_events)"))
            missing = [
                column for column in LEGACY_ROLE_EVENT_COLUMNS
                if column not in columns]
            if missing:
                return (
                    "legacy role_events table lacks columns "
                    f"({', '.join(missing)}); found ({', '.join(columns)})")
        finally:
            connection.close()
    except sqlite3.Error as error:
        return f"invalid or unreadable SQLite database: {error}"
    return None


def _resolve_baseline_db():
    """Resolve the retained pre-C17 role-event migration baseline.

    Uses the `FANTASY_PROJECTIONS_BASELINE_DB` override convention first, then
    the durable project-relative pre-C backup. A set override is authoritative:
    when it is unusable the returned reason reports its path and cause instead
    of silently substituting the default. Returns (path, None) on success or
    (None, reason) when no usable retained fixture exists.
    """
    explicit = os.environ.get(BASELINE_DB_ENV)
    if explicit and explicit.strip():
        path = Path(explicit).expanduser()
        problem = _baseline_fixture_problem(path)
        if problem is not None:
            return None, (
                f"{BASELINE_DB_ENV} override unusable at {path}: {problem}")
        return path, None
    path = DEFAULT_BASELINE_DB
    problem = _baseline_fixture_problem(path)
    if problem is not None:
        return None, (
            "usable retained pre-C17 role-event baseline unavailable: "
            f"retained baseline backup unusable at {path}: {problem}")
    return path, None


def _restriction(known_from="2026-12-09T12:00:00+00:00",
                 end_date="2026-12-10", note="one day", **kwargs):
    return add_role_event(
        None, player=PID, event_type="minutes_restriction",
        effective_date="2026-12-10", known_from=known_from,
        end_date=end_date, note=note, **kwargs)


def _snapshot(issued, *, pid=PID, team="DEN", team_id=TEAM):
    return {
        "schemaVersion": 1, "modelVersion": "quarter-role-closing-6",
        "scoringVersion": "s1", "issuedAt": issued,
        "dataThrough": "2026-12-18", "leagueId": "1", "leagueName": "L",
        "rosterId": "7", "username": "u", "currentWeek": 10,
        "sources": {}, "state": "complete", "validation": None,
        "scoringWeights": {"pts": 1.0},
        "scheduleWeeksByDate": {},
        "people": {pid: {"id": pid, "name": "Test Player", "team": team,
                         "nbaTeamId": team_id}},
        "roster": [{"playerId": pid, "sleeperId": "1", "name": "Test Player"}],
        "forecasts": {pid: []}, "results": {pid: []}, "forms": {},
    }


class RoleEventRevisionReproductionTest(unittest.TestCase):
    def test_same_key_restriction_correction_does_not_change_earlier_origin(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "c17.db")
            try:
                first = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="one day",
                    observed_at="2026-12-09T12:05:00+00:00")
                self.assertEqual(first["availableFrom"],
                                 "2026-12-09T12:05:00+00:00")
                self.assertFalse(first["verified"])
                self.assertEqual(first["evidenceQuality"], "recorded_observation")

                index = replay_origin.EvidenceIndex(db)
                early_dt = replay_origin.parse_timestamp(
                    "2026-12-11T12:00:00+00:00")
                early_events, early_meta = index._role_events_at(early_dt)
                self.assertEqual(early_events[PID][0]["endDate"], "2026-12-10")
                self.assertEqual(early_events[PID][0]["note"], "one day")
                early_revision = early_meta["selectedEventRevisionIds"][0]

                corrected = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-20", note="extended",
                    observed_at="2026-12-23T12:00:00+00:00")
                self.assertEqual(corrected["availableFrom"],
                                 "2026-12-23T12:00:00+00:00")
                self.assertEqual(corrected["observedAt"],
                                 "2026-12-23T12:00:00+00:00")
                self.assertEqual(corrected["knownFrom"],
                                 "2026-12-09T12:00:00+00:00")
                self.assertNotEqual(corrected["revisionId"], early_revision)

                history = role_events.revision_history(db)
                self.assertEqual(len(history), 2)
                by_note = {item["note"]: item for item in history}
                self.assertEqual(by_note["one day"]["endDate"], "2026-12-10")
                self.assertEqual(by_note["one day"]["availableUntil"],
                                 "2026-12-23T12:00:00+00:00")
                self.assertEqual(by_note["extended"]["endDate"], "2026-12-20")
                self.assertIsNone(by_note["extended"]["availableUntil"])

                # The legacy table mirrors one current row, never the whole
                # history, while both bodies remain available in the sidecar.
                legacy_rows = db.execute(
                    "SELECT body FROM role_events").fetchall()
                self.assertEqual(len(legacy_rows), 1)
                self.assertEqual(unpack(legacy_rows[0][0])["endDate"],
                                 "2026-12-20")

                index2 = replay_origin.EvidenceIndex(db)
                early_events2, early_meta2 = index2._role_events_at(early_dt)
                self.assertEqual(early_events2[PID][0]["endDate"], "2026-12-10")
                self.assertEqual(early_events2[PID][0]["note"], "one day")
                self.assertEqual(early_meta2["selectedEventRevisionIds"],
                                 [early_revision])
                boundary = replay_origin.parse_timestamp(
                    "2026-12-23T12:00:00+00:00")
                boundary_events, boundary_meta = index2._role_events_at(boundary)
                self.assertEqual(boundary_events[PID][0]["endDate"], "2026-12-20")
                self.assertEqual(boundary_events[PID][0]["note"], "extended")
                self.assertEqual(boundary_meta["selectedEventRevisionIds"],
                                 [corrected["revisionId"]])
                just_before = replay_origin.parse_timestamp(
                    "2026-12-23T11:59:59+00:00")
                before_events, _ = index2._role_events_at(just_before)
                self.assertEqual(before_events[PID][0]["endDate"], "2026-12-10")
            finally:
                db.close()

    def test_evidence_and_contract_provenance_track_selected_versions(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "evidence.db")
            try:
                first = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="one day",
                    observed_at="2026-12-09T12:05:00+00:00")
                weights = {"pts": 1.0}
                early_origin = "2026-12-11T12:00:00+00:00"
                index = replay_origin.EvidenceIndex(db)
                early = index.evidence(
                    early_origin, target_date="2026-12-11", policy="strict",
                    scoring_weights=weights, scoring_provenance="explicit",
                    model_version="m1", calibration_mode="none",
                    include_team=False, include_role_events=True,
                    include_injuries=False)
                source = early["sources"]["roleEvents"]
                self.assertEqual(source["selectedEventRevisionIds"],
                                 [first["revisionId"]])
                self.assertEqual(source["eventVersions"][0]["revisionId"],
                                 first["revisionId"])
                self.assertEqual(source["eventVersions"][0]["availableFrom"],
                                 "2026-12-09T12:05:00+00:00")
                self.assertEqual(source["eventVersions"][0]["observedAt"],
                                 "2026-12-09T12:05:00+00:00")
                early_digest = source["selectedEventVersionDigest"]

                corrected = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-20", note="extended",
                    observed_at="2026-12-23T12:00:00+00:00")
                later = replay_origin.EvidenceIndex(db).evidence(
                    "2026-12-24T12:00:00+00:00", target_date="2026-12-24",
                    policy="strict", scoring_weights=weights,
                    scoring_provenance="explicit", model_version="m1",
                    calibration_mode="none", include_team=False,
                    include_role_events=True, include_injuries=False)
                later_source = later["sources"]["roleEvents"]
                self.assertEqual(later_source["selectedEventRevisionIds"],
                                 [corrected["revisionId"]])
                self.assertNotEqual(later_source["selectedEventVersionDigest"],
                                    early_digest)
                self.assertEqual(later["roleEvents"][PID][0]["endDate"],
                                 "2026-12-20")
                # Earlier origin with the new EvidenceIndex still selects the
                # original revision and stable digest.
                again = replay_origin.EvidenceIndex(db).evidence(
                    early_origin, target_date="2026-12-11", policy="strict",
                    scoring_weights=weights, scoring_provenance="explicit",
                    model_version="m1", calibration_mode="none",
                    include_team=False, include_role_events=True,
                    include_injuries=False)
                self.assertEqual(
                    again["sources"]["roleEvents"]["selectedEventVersionDigest"],
                    early_digest)
            finally:
                db.close()


class RoleEventObservationSemanticsTest(unittest.TestCase):
    def test_duplicate_same_observation_is_idempotent_and_conflict_is_audited(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "dups.db")
            try:
                first = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="one day",
                    observed_at="2026-12-09T12:05:00+00:00")
                retry = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="one day",
                    observed_at="2026-12-09T12:05:00+00:00")
                self.assertTrue(retry["idempotent"])
                self.assertEqual(retry["revisionId"], first["revisionId"])
                self.assertEqual(len(role_events.revision_history(db)), 1)

                # Same availability instant, differing content is rejected and
                # audited without replacing the original body.
                with self.assertRaises(role_events.RoleEventConflictError):
                    add_role_event(
                        db, player=PID, event_type="minutes_restriction",
                        effective_date="2026-12-10",
                        known_from="2026-12-09T12:00:00+00:00",
                        end_date="2026-12-20", note="conflict",
                        observed_at="2026-12-09T12:05:00+00:00")
                history = role_events.revision_history(db)
                self.assertEqual(len(history), 1)
                self.assertEqual(history[0]["endDate"], "2026-12-10")
                conflict = db.execute(
                    """SELECT resolution,existing_sha256,incoming_sha256
                       FROM role_event_conflicts""").fetchone()
                self.assertEqual(conflict[0],
                                 "rejected_same_timestamp_conflict")
                self.assertNotEqual(conflict[1], conflict[2])

                # A later identical retry with the same changed body remains
                # idempotent once the correction has been appended.
                corrected = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-20", note="extended",
                    observed_at="2026-12-23T12:00:00+00:00")
                retry2 = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-20", note="extended",
                    observed_at="2026-12-24T12:00:00+00:00")
                self.assertTrue(retry2["idempotent"])
                self.assertEqual(retry2["revisionId"], corrected["revisionId"])
                self.assertEqual(len(role_events.revision_history(db)), 2)
            finally:
                db.close()

    def test_observed_times_future_publication_and_initial_compatibility(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "times.db")
            try:
                # Initial user-documented event without an observed time keeps
                # the documented knownFrom interval but is marked unverified.
                initial = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="compat")
                self.assertEqual(initial["availableFrom"],
                                 "2026-12-09T12:00:00+00:00")
                self.assertEqual(initial["provenanceStatus"],
                                 "documented_claim_unverified")
                self.assertFalse(initial["verified"])
                self.assertIsNone(initial["observedAt"])
                self.assertIsNotNone(initial["recordedAt"])

                # Explicit observation later than claimed publication becomes
                # available only at the actual observation time.
                late_observed = add_role_event(
                    db, player="1627751", event_type="minutes_cap",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="late observation",
                    observed_at="2026-12-23T12:00:00+00:00")
                self.assertEqual(late_observed["availableFrom"],
                                 "2026-12-23T12:00:00+00:00")
                idx = replay_origin.EvidenceIndex(db)
                early_events, _ = idx._role_events_at(
                    replay_origin.parse_timestamp("2026-12-11T12:00:00+00:00"))
                self.assertNotIn("1627751", early_events)
                later_events, _ = idx._role_events_at(
                    replay_origin.parse_timestamp("2026-12-23T12:00:00+00:00"))
                self.assertIn("1627751", later_events)

                # Future claimed publication remains hidden until that time
                # even when recorded earlier.
                future = add_role_event(
                    db, player="1627752", event_type="starter",
                    effective_date="2026-12-20",
                    known_from="2026-12-20T12:00:00+00:00",
                    observed_at="2026-12-15T12:00:00+00:00")
                self.assertEqual(future["availableFrom"],
                                 "2026-12-20T12:00:00+00:00")
                before, _ = replay_origin.EvidenceIndex(db)._role_events_at(
                    replay_origin.parse_timestamp("2026-12-20T11:59:59+00:00"))
                self.assertNotIn("1627752", before)
                at_time, _ = replay_origin.EvidenceIndex(db)._role_events_at(
                    replay_origin.parse_timestamp("2026-12-20T12:00:00+00:00"))
                self.assertIn("1627752", at_time)

                # Effective date earlier than the later observation is valid
                # when the documented publication claim precedes it.
                observed_later = add_role_event(
                    db, player="1627753", event_type="minutes_cap",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="effective before observation",
                    observed_at="2026-12-23T13:00:00+00:00")
                self.assertEqual(observed_later["availableFrom"],
                                 "2026-12-23T13:00:00+00:00")
                events, _ = replay_origin.EvidenceIndex(db)._role_events_at(
                    replay_origin.parse_timestamp("2026-12-11T12:00:00+00:00"))
                self.assertNotIn("1627753", events)
                events, _ = replay_origin.EvidenceIndex(db)._role_events_at(
                    replay_origin.parse_timestamp("2026-12-23T13:00:00+00:00"))
                self.assertIn("1627753", events)
            finally:
                db.close()

    def test_backdated_unverified_rejected_verified_populates_interval(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "backdate.db")
            try:
                later = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-20", note="later",
                    observed_at="2026-12-23T12:00:00+00:00")
                with self.assertRaises(role_events.RoleEventBackdatedError):
                    add_role_event(
                        db, player=PID, event_type="minutes_restriction",
                        effective_date="2026-12-10",
                        known_from="2026-12-09T12:00:00+00:00",
                        end_date="2026-12-10", note="earlier unverified",
                        observed_at="2026-12-09T12:05:00+00:00")
                self.assertEqual(len(role_events.revision_history(db)), 1)
                rejection = db.execute(
                    "SELECT reason,current_known_from FROM role_event_rejections"
                ).fetchone()
                self.assertEqual(rejection[0], "unverified_backdated_role_event")
                self.assertEqual(rejection[1], "2026-12-23T12:00:00+00:00")

                # Explicitly verified earlier observation may populate an
                # earlier interval while preserving the later version.
                verified = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="earlier verified",
                    observed_at="2026-12-23T13:00:00+00:00",
                    verified_backdated=True,
                    source="verified_backdated_source")
                self.assertTrue(verified["verified"])
                self.assertEqual(verified["availableFrom"],
                                 "2026-12-09T12:00:00+00:00")
                history = role_events.revision_history(db)
                self.assertEqual(len(history), 2)
                self.assertEqual(history[0]["note"], "earlier verified")
                self.assertEqual(history[0]["availableUntil"],
                                 "2026-12-23T12:00:00+00:00")
                self.assertEqual(history[1]["note"], "later")
                self.assertEqual(history[1]["availableFrom"],
                                 "2026-12-23T12:00:00+00:00")
                # Current legacy projection still points at the later body.
                legacy = unpack(db.execute(
                    "SELECT body FROM role_events").fetchone()[0])
                self.assertEqual(legacy["note"], "later")
                early, meta = replay_origin.EvidenceIndex(db)._role_events_at(
                    replay_origin.parse_timestamp("2026-12-10T00:00:00+00:00"))
                self.assertEqual(early[PID][0]["note"], "earlier verified")
                self.assertTrue(early[PID][0]["verified"])
                self.assertEqual(meta["eventsVerified"], 1)
            finally:
                db.close()

    def test_unknown_legacy_missing_time_is_preserved_and_not_authoritative(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy.db")
            try:
                legacy_body = pack({
                    "player": PID, "type": "minutes_cap",
                    "effectiveDate": "2026-12-11", "knownFrom": None,
                    "endDate": None, "note": "legacy missing time",
                    "source": "documented_role_event"})
                db.execute(
                    "INSERT INTO role_events VALUES (?,?,?,?,?)",
                    (PID, "2026-12-11", "minutes_cap", "", legacy_body))
                db.commit()
                # A read-only resolver pass must not mutate or drop legacy rows.
                before = db.execute(
                    "SELECT player,effective_date,event_type,known_from,body "
                    "FROM role_events").fetchall()
                index = replay_origin.EvidenceIndex(db)
                events, meta = index._role_events_at(
                    replay_origin.parse_timestamp("2026-12-01T12:00:00+00:00"))
                self.assertEqual(events, {})
                self.assertEqual(meta["manualEventsMissingKnownFrom"], 1)
                self.assertFalse(meta["strictPointInTime"])
                self.assertEqual(meta["reason"],
                                 "ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY")
                after = db.execute(
                    "SELECT player,effective_date,event_type,known_from,body "
                    "FROM role_events").fetchall()
                self.assertEqual(before, after)
                migrated = role_events.migrate(db)
                db.commit()
                self.assertEqual(migrated["legacyRowsImported"], 1)
                row = db.execute(
                    """SELECT known_from,legacy_blank,provenance,body
                       FROM role_event_versions""").fetchone()
                self.assertEqual(row[0], "")
                self.assertEqual(row[1], 1)
                self.assertIn("unknown_time", row[2])
                self.assertEqual(row[3], legacy_body)
                # No invented predecessor/availability interval.
                self.assertEqual(role_events.revision_history(db)[0][
                    "availableFrom"], None)
                evidence = replay_origin.EvidenceIndex(db).evidence(
                    "2026-12-01T12:00:00+00:00", target_date="2026-12-01",
                    policy="strict", scoring_weights={"pts": 1.0},
                    scoring_provenance="explicit", model_version="m1",
                    calibration_mode="none", include_team=False,
                    include_role_events=True, include_injuries=False)
                self.assertFalse(
                    evidence["sources"]["roleEvents"]["strictPointInTime"])
                self.assertFalse(evidence["strictProspective"])
                self.assertIn("ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY",
                              evidence["approximations"])
            finally:
                db.close()

    def test_validation_identity_dates_and_same_date_rules(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "validation.db")
            try:
                saved = add_role_event(
                    db, player=PID, event_type="minutes_cap",
                    effective_date="2026-12-18",
                    known_from="2026-12-18T12:00:00+00:00",
                    end_date="2026-12-18", note="same date")
                self.assertEqual(saved["effectiveDate"], "2026-12-18")
                self.assertEqual(saved["endDate"], "2026-12-18")
                cases = [
                    dict(player="not-a-player", event_type="minutes_cap",
                         effective_date="2026-12-18",
                         known_from="2026-12-17T12:00:00+00:00"),
                    dict(player=PID, event_type="unknown",
                         effective_date="2026-12-18",
                         known_from="2026-12-17T12:00:00+00:00"),
                    dict(player=PID, event_type="starter",
                         effective_date="2026-12-18",
                         known_from="2026-12-19T12:00:00+00:00"),
                    dict(player=PID, event_type="starter",
                         effective_date="2026-12-18",
                         known_from="2026-12-17T12:00:00"),
                    dict(player=PID, event_type="starter",
                         effective_date="2026-12-18",
                         known_from="2026-12-17T12:00:00+00:00",
                         end_date="2026-12-17"),
                    dict(player=PID, event_type="starter",
                         effective_date="2026-13-40",
                         known_from="2026-12-17T12:00:00+00:00"),
                ]
                for kwargs in cases:
                    with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                        add_role_event(db, **kwargs)
                # Trades may be reported after the effective date when they
                # are observed later.
                trade = add_role_event(
                    db, player=PID, event_type="trade",
                    effective_date="2026-12-10",
                    known_from="2026-12-12T12:00:00+00:00",
                    observed_at="2026-12-11T12:00:00+00:00", team="LAL",
                    note="trade later")
                self.assertEqual(trade["availableFrom"],
                                 "2026-12-12T12:00:00+00:00")
                self.assertEqual(trade["endDate"], None)
            finally:
                db.close()


class RoleEventConsumerTest(unittest.TestCase):
    def test_weekly_highs_floor_and_role_comparison_change_only_when_correction_available(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "consumers.db")
            try:
                dates = [
                    "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04",
                    "2026-12-05", "2026-12-07", "2026-12-08", "2026-12-09",
                    "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15",
                    "2026-12-17",
                ]
                rows = []
                for index, day in enumerate(dates):
                    minutes = 40.0 if day in {"2026-12-15"} else 24.0
                    points = {"2026-12-15": 45,
                              "2026-12-17": 26}.get(day, 10 + index)
                    # Keep complete box evidence consistent (D33):
                    # pts == 2*fgm + fg3m + ftm.
                    fg3m = 2
                    fgm = (points - fg3m) // 2
                    ftm = points - fg3m - 2 * fgm
                    row = make_row(
                        day, game=f"c17-{index}", player=PID, team=TEAM,
                        opponent=OPP, minutes=minutes, starter=True,
                        fgm=fgm, fga=max(16, fgm + 5), fg3m=fg3m, fg3a=5,
                        ftm=ftm, fta=max(4, ftm + 1))
                    rows.append(row)
                service._save_appearances(
                    db, rows, "2026-12-01T00:00:00+00:00")
                db.commit()
                original = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-10", note="one day",
                    observed_at="2026-12-09T12:05:00+00:00")
                early_snapshot = _snapshot("2026-12-20T12:00:00+00:00")
                early = service.player_history(
                    db, early_snapshot, PID, 10, "appearances")
                self.assertEqual(early["weeklyHighs"]["restrictionExclusions"], 1)
                self.assertEqual(
                    early["roleComparison"]["recent"]["restrictedGames"], 1)
                early_restricted_dates = {
                    row["date"] for row in early["games"]
                    if row.get("minutesRestricted")}
                self.assertEqual(early_restricted_dates, {"2026-12-10"})
                self.assertEqual(
                    early["roleEventProvenance"]["selectedEventRevisionIds"],
                    [original["revisionId"]])

                # Floor reference: earlier cutoff sees Dec15 as unrestricted
                # prior minutes; later correction excludes it.
                floor_rows = [
                    make_row("2026-12-14", game="floor-14", player=PID,
                             team=TEAM, opponent=OPP, minutes=20.0,
                             starter=True),
                    make_row("2026-12-15", game="floor-15", player=PID,
                             team=TEAM, opponent=OPP, minutes=40.0,
                             starter=True),
                ]
                early_restrictions = list(
                    role_events.resolve_model(
                        db, early_snapshot["issuedAt"])["events"])
                early_floor = player_outputs.weekly_floor_details(
                    floor_rows, early_restrictions, week_key="9",
                    week_start="2026-12-17", variant="default")
                self.assertEqual(early_floor["priorAppearances"], 2)
                self.assertEqual(early_floor["usualMinutes"], 30.0)
                self.assertEqual(early_floor["floor"], 18.0)

                correction = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-10",
                    known_from="2026-12-09T12:00:00+00:00",
                    end_date="2026-12-15", note="extended",
                    observed_at="2026-12-25T12:00:00+00:00")
                # Before the correction observation time, the earlier snapshot
                # still resolves exactly the original restriction.
                still_early = service.player_history(
                    db, _snapshot("2026-12-25T11:59:59+00:00"), PID, 10,
                    "appearances")
                self.assertEqual(
                    still_early["weeklyHighs"]["restrictionExclusions"], 1)
                self.assertEqual(
                    still_early["roleEventProvenance"]
                    ["selectedEventRevisionIds"], [original["revisionId"]])

                late_snapshot = _snapshot("2026-12-25T12:00:00+00:00")
                late = service.player_history(
                    db, late_snapshot, PID, 10, "appearances")
                self.assertGreater(
                    late["weeklyHighs"]["restrictionExclusions"], 1)
                self.assertGreater(
                    late["roleComparison"]["recent"]["restrictedGames"], 1)
                restricted_dates = {
                    row["date"] for row in late["games"]
                    if row.get("minutesRestricted")}
                self.assertIn("2026-12-15", restricted_dates)
                self.assertNotIn("2026-12-17", restricted_dates)
                self.assertEqual(
                    late["roleEventProvenance"]["selectedEventRevisionIds"],
                    [correction["revisionId"]])
                late_restrictions = list(
                    role_events.resolve_model(db, late_snapshot["issuedAt"])["events"])
                # Dec14/Dec15 are now excluded from the prior-minutes floor
                # pool; with no unrestricted prior appearances the documented
                # 10-minute lower bound applies.
                late_floor = player_outputs.weekly_floor_details(
                    floor_rows, late_restrictions, week_key="9",
                    week_start="2026-12-17", variant="default")
                self.assertEqual(late_floor["priorAppearances"], 0)
                self.assertIsNone(late_floor["usualMinutes"])
                self.assertEqual(late_floor["floor"], 10.0)
            finally:
                db.close()

    def test_derived_team_change_uses_corrected_appearance_revision_availability(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "derived-trade.db")
            try:
                g1 = make_row("2026-12-01", game="g1", player=PID, team=TEAM,
                              opponent=OPP, minutes=30)
                g2_old = make_row("2026-12-03", game="g2", player=PID,
                                  team=TEAM, opponent=OPP, minutes=30)
                g2_new = make_row("2026-12-03", game="g2", player=PID,
                                  team="1610612747", opponent=TEAM,
                                  minutes=30)
                service._save_appearances(
                    db, [g1, g2_old], "2026-12-01T06:00:00+00:00")
                service._save_appearances(
                    db, [g2_new], "2026-12-10T12:00:00+00:00")
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                early = index.evidence(
                    "2026-12-05T12:00:00+00:00", target_date="2026-12-06",
                    policy="strict", scoring_weights={"pts": 1.0},
                    scoring_provenance="explicit", model_version="m1",
                    calibration_mode="none", include_team=False,
                    include_role_events=True, include_injuries=False)
                self.assertEqual(early["histories"][PID][1]["team"], TEAM)
                self.assertFalse(any(
                    event.get("source") == "derived_from_team_change"
                    for event in early["roleEvents"].get(PID, [])))

                just_before = index.evidence(
                    "2026-12-10T11:59:59+00:00", target_date="2026-12-11",
                    policy="strict", scoring_weights={"pts": 1.0},
                    scoring_provenance="explicit", model_version="m1",
                    calibration_mode="none", include_team=False,
                    include_role_events=True, include_injuries=False)
                self.assertEqual(just_before["histories"][PID][1]["team"], TEAM)
                self.assertFalse(any(
                    event.get("source") == "derived_from_team_change"
                    for event in just_before["roleEvents"].get(PID, [])))

                later = replay_origin.EvidenceIndex(db).evidence(
                    "2026-12-11T12:00:00+00:00", target_date="2026-12-12",
                    policy="strict", scoring_weights={"pts": 1.0},
                    scoring_provenance="explicit", model_version="m1",
                    calibration_mode="none", include_team=False,
                    include_role_events=True, include_injuries=False)
                derived = [
                    event for event in later["roleEvents"].get(PID, [])
                    if event.get("source") == "derived_from_team_change"]
                self.assertEqual(len(derived), 1)
                self.assertEqual(derived[0]["effectiveDate"], "2026-12-03")
                # Conservative next-day-noon bound is raised to the actual
                # appearance revision observation time (2026-12-10T12:00Z).
                self.assertEqual(derived[0]["knownFrom"],
                                 "2026-12-10T12:00:00+00:00")
                self.assertEqual(derived[0]["availableFrom"],
                                 "2026-12-10T12:00:00+00:00")
                self.assertEqual(derived[0]["observedAt"],
                                 "2026-12-10T12:00:00+00:00")
                self.assertEqual(derived[0]["provenanceStatus"],
                                 "derived_conservative_bound")
                self.assertEqual(derived[0]["evidenceQuality"],
                                 "derived_conservative_bound")
                self.assertFalse(derived[0]["verified"])
                self.assertTrue(derived[0]["sourceRevisionId"])
                source_meta = later["sources"]["roleEvents"]
                self.assertIn(derived[0]["revisionId"],
                              source_meta["selectedEventRevisionIds"])
            finally:
                db.close()

    def test_hmm_role_context_and_revision_rows_ignore_future_known_correction(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "hmm.db")
            try:
                rows = []
                for index in range(14):
                    day = (replay_origin._date("2026-11-25")
                           + replay_origin.timedelta(days=index * 2)).isoformat()
                    rows.append(make_row(
                        day, game=f"hmm-{index}", player=PID, team=TEAM,
                        opponent=OPP, minutes=30.0, starter=True))
                service._save_appearances(
                    db, rows, "2026-11-20T00:00:00+00:00")
                db.commit()
                initial = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-18",
                    known_from="2026-12-17T12:00:00+00:00",
                    end_date="2026-12-18", note="initial",
                    observed_at="2026-12-17T12:05:00+00:00")
                corrected = add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-18",
                    known_from="2026-12-17T12:00:00+00:00",
                    end_date="2026-12-20", note="extended",
                    observed_at="2026-12-23T12:00:00+00:00")
                hmm = form.fit_hmm({PID: rows},
                                    replay_origin._date("2026-12-20"))
                self.assertIsNotNone(hmm)
                correction_event = role_events.resolve_model(
                    db, "2026-12-24T12:00:00+00:00")["events"]
                self.assertEqual(correction_event[0]["endDate"], "2026-12-20")
                contextual = form.role_forecast_context(
                    rows, {"id": PID, "team": TEAM},
                    as_of="2026-12-20T12:00:00+00:00", hmm_params=hmm,
                    cutoff_date="2026-12-20", target_date="2026-12-19",
                    events=[], draws=16)
                leaked = form.role_forecast_context(
                    rows, {"id": PID, "team": TEAM},
                    as_of="2026-12-20T12:00:00+00:00", hmm_params=hmm,
                    cutoff_date="2026-12-20", target_date="2026-12-19",
                    events=correction_event, draws=16)
                self.assertEqual(leaked["expectedMinutes"],
                                 contextual["expectedMinutes"])
                self.assertEqual(leaked["appliedEvents"], [])
                visible = form.role_forecast_context(
                    rows, {"id": PID, "team": TEAM},
                    as_of="2026-12-24T12:00:00+00:00", hmm_params=hmm,
                    cutoff_date="2026-12-20", target_date="2026-12-19",
                    events=correction_event, draws=16)
                self.assertTrue(any(
                    event.get("endDate") == "2026-12-20"
                    for event in visible["appliedEvents"]))
                self.assertNotEqual(visible["expectedMinutes"],
                                    contextual["expectedMinutes"])
                # Shared resolver also accepts flat revision_history rows for
                # C10b/C11 in-memory timeline use.
                history_rows = role_events.revision_history(db)
                early_rows = role_events.resolve_rows(
                    history_rows, "2026-12-20T12:00:00+00:00")["events"]
                late_rows = role_events.resolve_rows(
                    history_rows, "2026-12-24T12:00:00+00:00")["events"]
                self.assertEqual(early_rows[0]["endDate"], "2026-12-18")
                self.assertEqual(early_rows[0]["revisionId"],
                                 initial["revisionId"])
                self.assertEqual(late_rows[0]["endDate"], "2026-12-20")
                self.assertEqual(late_rows[0]["revisionId"],
                                 corrected["revisionId"])
            finally:
                db.close()

    def test_calibration_case_origins_use_only_applicable_event_versions(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "calibration.db")
            try:
                rows = []
                team_rows = []
                start = date(2026, 11, 1)
                for index in range(26):
                    day = (start + timedelta(days=index * 2)).isoformat()
                    rows.append(make_row(
                        day, game=f"cal-{index}", player=PID, team=TEAM,
                        opponent=OPP, minutes=30.0, starter=True))
                    team_rows.extend(team_fixture_rows(f"cal-{index}", day))
                service._save_appearances(
                    db, rows, "2026-10-30T00:00:00+00:00")
                service._save_team_games(
                    db, team_rows, "2026-10-30T00:00:00+00:00")
                db.commit()
                add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-07",
                    known_from="2026-12-06T12:00:00+00:00",
                    end_date="2026-12-07", note="initial",
                    observed_at="2026-12-06T12:05:00+00:00")
                add_role_event(
                    db, player=PID, event_type="minutes_restriction",
                    effective_date="2026-12-07",
                    known_from="2026-12-06T12:00:00+00:00",
                    end_date="2026-12-10", note="extended",
                    observed_at="2026-12-15T12:00:00+00:00")
                histories = {PID: rows}
                team_history = TeamHistory(sorted(
                    team_rows,
                    key=lambda row: (row["date"], row["game"], row["team"])))
                revision_map = {
                    PID: role_events.revision_history(db)}
                captured = []

                def capture(*args, **kwargs):
                    captured.append((
                        kwargs.get("as_of"),
                        [event.get("endDate")
                         for event in (kwargs.get("events") or [])]))
                    return None

                with mock.patch.object(
                        form, "role_forecast_context", side_effect=capture):
                    cases = calibration.replay_cases(
                        histories, team_history, {"pts": 1.0},
                        "2026-12-19", max_cases=100, production=True,
                        role_events=revision_map, pace_by_game={})
                self.assertTrue(cases)
                self.assertTrue(captured)
                for origin, end_dates in captured:
                    if origin < "2026-12-15T12:00:00+00:00":
                        self.assertNotIn("2026-12-10", end_dates, origin)
                        if origin >= "2026-12-07T12:00:00+00:00":
                            self.assertEqual(end_dates, ["2026-12-07"], origin)
                    else:
                        self.assertEqual(end_dates, ["2026-12-10"], origin)
                self.assertTrue(any(
                    origin == "2026-12-15T12:00:00+00:00"
                    for origin, _ in captured))
            finally:
                db.close()

    def test_cli_role_event_records_observed_and_verified_versions(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli.db"
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["OMP_NUM_THREADS"] = "2"
            env["OPENBLAS_NUM_THREADS"] = "2"
            root = Path(__file__).resolve().parents[1]
            base = [sys.executable, "-m", "fantasy_projections",
                    "--db", str(db_path)]
            first = subprocess.run(
                base + [
                    "role-event", "--player", PID,
                    "--type", "minutes_restriction",
                    "--effective-date", "2026-12-10",
                    "--known-from", "2026-12-09T12:00:00+00:00",
                    "--end-date", "2026-12-10", "--note", "one day",
                    "--observed-at", "2026-12-09T12:05:00+00:00",
                ], cwd=str(root), env=env, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            first_payload = json.loads(first.stdout)
            self.assertEqual(first_payload["availableFrom"],
                             "2026-12-09T12:05:00+00:00")
            second = subprocess.run(
                base + [
                    "role-event", "--player", PID,
                    "--type", "minutes_restriction",
                    "--effective-date", "2026-12-10",
                    "--known-from", "2026-12-09T12:00:00+00:00",
                    "--end-date", "2026-12-20", "--note", "extended",
                    "--observed-at", "2026-12-23T12:00:00+00:00",
                ], cwd=str(root), env=env, capture_output=True, text=True)
            self.assertEqual(second.returncode, 0, second.stderr)
            second_payload = json.loads(second.stdout)
            self.assertEqual(second_payload["availableFrom"],
                             "2026-12-23T12:00:00+00:00")
            conflict = subprocess.run(
                base + [
                    "role-event", "--player", PID,
                    "--type", "minutes_restriction",
                    "--effective-date", "2026-12-10",
                    "--known-from", "2026-12-09T12:00:00+00:00",
                    "--end-date", "2026-12-25", "--note", "conflict",
                    "--observed-at", "2026-12-23T12:00:00+00:00",
                ], cwd=str(root), env=env, capture_output=True, text=True)
            self.assertNotEqual(conflict.returncode, 0)
            self.assertIn("error", json.loads(conflict.stderr))
            db = connect(db_path)
            try:
                events, _ = replay_origin.EvidenceIndex(db)._role_events_at(
                    replay_origin.parse_timestamp("2026-12-11T12:00:00+00:00"))
                self.assertEqual(events[PID][0]["endDate"], "2026-12-10")
                events, _ = replay_origin.EvidenceIndex(db)._role_events_at(
                    replay_origin.parse_timestamp("2026-12-23T12:00:00+00:00"))
                self.assertEqual(events[PID][0]["endDate"], "2026-12-20")
                self.assertEqual(len(role_events.revision_history(db)), 2)
            finally:
                db.close()


class RoleEventMigrationTest(unittest.TestCase):
    def test_restored_db_migration_twice_preserves_legacy_rows_and_notes(self):
        baseline, reason = _resolve_baseline_db()
        if baseline is None:
            self.skipTest(reason)
        baseline_size = baseline.stat().st_size
        baseline_hash = hashlib.sha256(baseline.read_bytes()).hexdigest()
        with TemporaryDirectory(prefix="c17-role-events-") as tmp:
            copy_path = Path(tmp) / "restored.db"
            shutil.copyfile(baseline, copy_path)
            os.chmod(copy_path, 0o600)
            conn = sqlite3.connect(copy_path)
            try:
                # Simulate existing documented restrictions/legacy notes on a
                # pre-C17 database.
                original_bodies = []
                for player, day, kind, known, end, note in (
                        (PID, "2026-12-10", "minutes_restriction",
                         "2026-12-09T12:00:00+00:00", "2026-12-10", "one day"),
                        ("1627751", "2026-12-11", "minutes_cap",
                         "2026-12-10T12:00:00+00:00", "2026-12-11", "legacy cap")):
                    body = {
                        "player": player, "type": kind,
                        "effectiveDate": day, "knownFrom": known,
                        "endDate": end, "team": None, "note": note,
                        "source": "documented_role_event",
                    }
                    blob = pack(body)
                    original_bodies.append(blob)
                    conn.execute(
                        "INSERT INTO role_events VALUES (?,?,?,?,?)",
                        (player, day, kind, known, blob))
                conn.commit()
            finally:
                conn.close()

            # First service.connect runs the conservative migration.
            db = connect(copy_path)
            db.close()
            conn = sqlite3.connect(copy_path)
            try:
                legacy_after = list(conn.execute(
                    "SELECT player,effective_date,event_type,known_from,body "
                    "FROM role_events ORDER BY player"))
                self.assertEqual(len(legacy_after), 2)
                self.assertEqual([row[4] for row in legacy_after],
                                 original_bodies)
                versions_first = list(conn.execute(
                    "SELECT player,claimed_known_from,known_from,known_until,"
                    "observed_at,legacy,provenance,body_sha256,body "
                    "FROM role_event_versions ORDER BY player"))
                self.assertEqual(len(versions_first), 2)
                self.assertTrue(all(row[5] == 1 for row in versions_first))
                self.assertTrue(all(row[4] == "" for row in versions_first))
                self.assertEqual(
                    [row[7] for row in versions_first],
                    [revision_store.body_digest(blob)
                     for blob in original_bodies])
                self.assertEqual([row[8] for row in versions_first],
                                 original_bodies)
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM role_event_migrations"
                                 ).fetchone()[0], 1)
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                self.assertEqual(integrity, "ok")
                self.assertEqual(
                    conn.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                conn.close()

            # Second open/migration produces identical rows and no duplicate
            # migration audit.
            db = connect(copy_path)
            try:
                again = role_events.migrate(db)
                self.assertFalse(again["applied"])
                self.assertEqual(again["legacyRowsImported"], 0)
                db.commit()
            finally:
                db.close()
            conn = sqlite3.connect(copy_path)
            try:
                versions_second = list(conn.execute(
                    "SELECT player,claimed_known_from,known_from,known_until,"
                    "observed_at,legacy,provenance,body_sha256,body "
                    "FROM role_event_versions ORDER BY player"))
                self.assertEqual(versions_second, versions_first)
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM role_event_migrations"
                                 ).fetchone()[0], 1)
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM role_events").fetchone()[0],
                    2)
            finally:
                conn.close()
        self.assertEqual(hashlib.sha256(baseline.read_bytes()).hexdigest(),
                         baseline_hash)
        self.assertEqual(baseline.stat().st_size, baseline_size)


# Role event migration fixture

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
           if key != BASELINE_DB_ENV}
    if override is not MISSING:
        env[BASELINE_DB_ENV] = override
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
    test = RoleEventMigrationTest(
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
        self.assertEqual(BASELINE_DB_ENV,
                         "FANTASY_PROJECTIONS_BASELINE_DB")
        project = Path(__file__).resolve().parents[1]
        expected = (project / "data" / "backups" /
                    "player-projections-main-backup-20261224-183136.sqlite3")
        self.assertEqual(DEFAULT_BASELINE_DB, expected)
        self.assertNotIn(
            "fantasy-projections-baseline-goal-corrective-c-20261223-180348",
            DEFAULT_BASELINE_DB.as_posix())

    def test_default_fixture_is_used_when_override_is_unset(self):
        default = _pre_c17_fixture(self.tmp / "data" / "backups" / "backup.db")
        with _env(), mock.patch.object(
                sys.modules[__name__], "DEFAULT_BASELINE_DB", default):
            path, reason = _resolve_baseline_db()
        self.assertEqual(path, default)
        self.assertIsNone(reason)
        self.assertIsNone(_baseline_fixture_problem(default))

    def test_explicit_override_takes_precedence_over_default(self):
        default = _pre_c17_fixture(self.tmp / "default.db")
        override = _pre_c17_fixture(self.tmp / "override.db")
        with _env(str(override)), mock.patch.object(
                sys.modules[__name__], "DEFAULT_BASELINE_DB", default):
            path, reason = _resolve_baseline_db()
        self.assertEqual(path, override)
        self.assertIsNone(reason)

    def test_blank_override_is_treated_as_unset(self):
        default = _pre_c17_fixture(self.tmp / "default.db")
        for value in ("", "   "):
            with self.subTest(value=value), _env(value), mock.patch.object(
                    sys.modules[__name__], "DEFAULT_BASELINE_DB", default):
                path, reason = _resolve_baseline_db()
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
                    sys.modules[__name__], "DEFAULT_BASELINE_DB", default):
                path, reason = _resolve_baseline_db()
            self.assertIsNone(path)
            self.assertIn(BASELINE_DB_ENV, reason)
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
                    sys.modules[__name__], "DEFAULT_BASELINE_DB", default):
                path, reason = _resolve_baseline_db()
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
                    sys.modules[__name__], "DEFAULT_BASELINE_DB", default):
                path, reason = _resolve_baseline_db()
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
                sys.modules[__name__], "DEFAULT_BASELINE_DB", self.tmp / "missing.db"):
            path, reason = _resolve_baseline_db()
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
                sys.modules[__name__], "DEFAULT_BASELINE_DB", fixture):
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
                sys.modules[__name__], "DEFAULT_BASELINE_DB", default):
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
                sys.modules[__name__], "DEFAULT_BASELINE_DB", missing):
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
                sys.modules[__name__], "DEFAULT_BASELINE_DB", default):
            result = _run_migration_test()
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(result.failures, [])
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.skipped), 1)
        reason = result.skipped[0][1]
        self.assertIn(BASELINE_DB_ENV, reason)
        self.assertIn(str(bad), reason)
        self.assertIn("invalid or unreadable SQLite", reason)
        self.assertNotIn(str(default), reason)
        self.assertEqual(hashlib.sha256(default.read_bytes()).hexdigest(),
                         default_digest)


if __name__ == "__main__":
    unittest.main()
