"""Regression tests for schedule import."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import copy
import hashlib
import importlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from . import calibration
from . import evaluation as evaluate_module
from . import final_resolution
from . import import_integrity
from . import lock_in
from . import player_schedule
from . import replay_origin
from . import revision_store
from . import schedule
from . import scorecard as scorecard_module
from . import service
from . import sources
from . import test_projections as tp
from . import weekly_validation
from .service import connect


# Recurring schedule content

T1 = "2026-12-01T00:00:00+00:00"
T2 = "2026-12-02T00:00:00+00:00"
T3 = "2026-12-03T00:00:00+00:00"
TIPOFF_A = "2026-12-01T23:00:00+00:00"
TIPOFF_B = "2026-12-02T01:00:00+00:00"
GAME_ID = "0022600805"


def tempdir():
    return TemporaryDirectory(prefix="d25a-test-")


def _connect_recurring_schedule(path):
    db = sqlite3.connect(path)
    schedule.migrate(db)
    return db


def payload(tipoff=TIPOFF_A, *, game_id=GAME_ID, postponed=False, season="2026"):
    game = {
        "gameId": game_id,
        "week": 8,
        "date": (tipoff or "2026-12-02")[:10],
        "home": "DEN",
        "away": "LAL",
        "homeTeamId": "DEN",
        "awayTeamId": "LAL",
        "status": 1,
    }
    if postponed:
        game.update({
            "tipoff": None,
            "scheduledTipoff": None,
            "date": "2026-12-02",
            "postponed": True,
            "postponedStatus": "P",
            "statusText": "Postponed",
        })
    else:
        game.update({
            "tipoff": tipoff,
            "scheduledTipoff": tipoff,
            "postponedStatus": "N",
        })
    return {
        "season": season,
        "source": "synthetic_local_fixture",
        "games": [game],
        "teams": {"DEN": "DEN", "LAL": "LAL"},
        "nbaWeeks": [{"week": 8, "startAt": "2026-11-30T00:00:00+00:00",
                      "endAt": "2026-12-07T00:00:00+00:00"}],
    }


def store(db, raw, known_from, **kwargs):
    kwargs.setdefault("source", "synthetic_local_fixture")
    kwargs.setdefault("season", "2026")
    return schedule.store_schedule_revision(
        db, raw, known_from=known_from, **kwargs)


def _make_row(day, *, player, team, opponent):
    minute = 30.0
    cells = [{"seconds": minute * 60 / 4, "attempts": [0, 0, 0],
              "makes": [0, 0, 0]} for _ in range(4)]
    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    cells[3]["attempts"] = [11, 5, 4]
    cells[3]["makes"] = [5, 2, 3]
    return {
        "game": f"hist-{player}-{day}", "date": day, "player": player,
        "team": team, "opponent": opponent, "min": minute, "starter": True,
        "status": "played", "fga": 16, "fgm": 7, "fg3a": 5, "fg3m": 2,
        "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5, "ast": 4, "stl": 1,
        "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
        "pts": 2 * (7 - 2) + 3 * 2 + 3, "quarter": cells,
    }


class RecurringNBAScheduleContentTest(unittest.TestCase):
    def test_a_b_a_tipoff_correction_retains_three_observations_and_cutoffs(self):
        with tempdir() as tmp:
            db = _connect_recurring_schedule(Path(tmp) / "aba.db")
            try:
                raw_a = payload(TIPOFF_A)
                raw_b = payload(TIPOFF_B)
                a1 = store(db, raw_a, T1)
                b1 = store(db, raw_b, T2)
                a2 = store(db, raw_a, T3)

                self.assertTrue(a1["created"])
                self.assertTrue(b1["created"])
                self.assertTrue(a2["created"])
                self.assertFalse(a1["duplicate"])
                self.assertFalse(a2["duplicate"])
                # Content identity is shared by the recurring A observations,
                # while observation identity and availability are distinct.
                self.assertEqual(a1["payloadHash"], a2["payloadHash"])
                self.assertEqual(a1["contentId"], a2["contentId"])
                self.assertNotEqual(a1["payloadHash"], b1["payloadHash"])
                self.assertNotEqual(a1["revisionId"], b1["revisionId"])
                self.assertNotEqual(b1["revisionId"], a2["revisionId"])
                self.assertNotEqual(a1["revisionId"], a2["revisionId"])
                self.assertEqual(a1["knownFrom"], T1)
                self.assertEqual(a2["knownFrom"], T3)
                # Legacy default ID shape is preserved for the first
                # observation; later observations use a deterministic suffix.
                expected_base = f"sched-2026-{a1['payloadHash'][:16]}"
                self.assertEqual(a1["revisionId"], expected_base)
                expected_suffix = hashlib.sha256(T3.encode()).hexdigest()[:8]
                self.assertEqual(a2["revisionId"], f"{expected_base}-{expected_suffix}")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions "
                               "WHERE kind='nba_schedule'").fetchone()[0], 3)

                # True duplicate imports/retries dedupe to the same immutable
                # observation, including equivalent UTC offset spellings.
                retried_a2 = store(db, raw_a, "2026-12-03T01:00:00+01:00")
                self.assertTrue(retried_a2["duplicate"])
                self.assertFalse(retried_a2["created"])
                self.assertEqual(retried_a2["revisionId"], a2["revisionId"])
                self.assertEqual(retried_a2["knownFrom"], T3)
                retried_a1 = store(db, raw_a, T1)
                self.assertEqual(retried_a1["revisionId"], a1["revisionId"])
                self.assertTrue(retried_a1["duplicate"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions "
                               "WHERE kind='nba_schedule'").fetchone()[0], 3)

                observations = [
                    ("2026-11-30T23:59:59Z", None),
                    (T1, a1),
                    ("2026-12-01T12:00:00Z", a1),
                    ("2026-12-01T23:59:59Z", a1),
                    (T2, b1),
                    ("2026-12-02T12:00:00Z", b1),
                    (T3, a2),
                    ("2026-12-03T12:00:00Z", a2),
                ]
                for cutoff, expected in observations:
                    latest = schedule.latest_schedule_revision(
                        db, season="2026", cutoff=cutoff)
                    resolved_games = schedule.resolved_schedule_games(
                        db, league="1", season="2026", cutoff=cutoff)
                    if expected is None:
                        self.assertIsNone(latest)
                        self.assertIsNone(resolved_games)
                    else:
                        self.assertEqual(latest["revisionId"], expected["revisionId"])
                        self.assertEqual(latest["knownFrom"], expected["knownFrom"])
                        self.assertEqual(
                            latest["payload"]["games"][0]["tipoff"],
                            expected["payload"]["games"][0]["tipoff"])
                        self.assertEqual(
                            resolved_games["scheduleVersion"],
                            expected["revisionId"])
                        self.assertEqual(
                            resolved_games["knownFrom"], expected["knownFrom"])
                        self.assertEqual(
                            resolved_games["games"][0]["tipoff"],
                            expected["payload"]["games"][0]["tipoff"])

                    expected_tipoff = (
                        expected["payload"]["games"][0]["tipoff"]
                        if expected is not None else TIPOFF_A)
                    expected_day = (
                        expected["payload"]["games"][0]["date"]
                        if expected is not None else "2026-12-01")
                    resolved = schedule.resolve_game(
                        db, "1", GAME_ID, season="2026", cutoff=cutoff,
                        saved={"date": expected_day, "week": 8,
                               "tipoff": expected_tipoff})
                    if expected is None:
                        self.assertIsNone(resolved["revisionId"])
                        self.assertIsNone(resolved["revisionKnownFrom"])
                        self.assertEqual(resolved["resolutionStatus"],
                                         "saved_snapshot_fallback")
                        self.assertEqual(resolved["tipoff"], expected_tipoff)
                    else:
                        self.assertEqual(resolved["revisionId"],
                                         expected["revisionId"])
                        self.assertEqual(resolved["revisionKnownFrom"],
                                         expected["knownFrom"])
                        self.assertEqual(resolved["tipoff"], expected_tipoff)
                        self.assertEqual(resolved["date"], expected_day)
                        self.assertEqual(resolved["resolutionStatus"],
                                         "scheduled_time_fallback")
                        self.assertFalse(resolved["timingVerified"])

                # Old revision references and saved snapshot schedule links
                # continue to return their immutable edition at any later time.
                old_fixture = schedule.schedule_fixture_for_snapshot(
                    db, league="1", schedule_version=a1["revisionId"],
                    timestamp="2026-12-03T12:00:00Z")
                self.assertEqual(old_fixture["scheduleVersion"], a1["revisionId"])
                self.assertEqual(old_fixture["knownFrom"], T1)
                self.assertEqual(old_fixture["games"][0]["tipoff"], TIPOFF_A)
                middle_fixture = schedule.schedule_fixture_for_snapshot(
                    db, league="1", schedule_version=b1["revisionId"],
                    timestamp="2026-12-03T12:00:00Z")
                self.assertEqual(middle_fixture["scheduleVersion"], b1["revisionId"])
                self.assertEqual(middle_fixture["games"][0]["tipoff"], TIPOFF_B)
                for stamp, expected in (
                        (T2, b1), (T3, a2)):
                    timed = schedule.schedule_fixture_for_snapshot(
                        db, league="1", timestamp=stamp)
                    self.assertEqual(timed["scheduleVersion"],
                                     expected["revisionId"])
                    self.assertEqual(timed["games"][0]["tipoff"],
                                     expected["payload"]["games"][0]["tipoff"])
                self.assertIsNone(schedule.schedule_fixture_for_snapshot(
                    db, league="1", timestamp="2026-11-30T12:00:00Z"))

                state = schedule.schedule_state(
                    db, league="1", season="2026",
                    cutoff="2026-12-03T12:00:00Z", game_id=GAME_ID)
                self.assertEqual(state["scheduleVersion"], a2["revisionId"])
                self.assertEqual(state["resolution"]["revisionId"],
                                 a2["revisionId"])
                self.assertEqual(state["actualResolution"]["revisionId"],
                                 a2["revisionId"])
                self.assertEqual(state["resolution"]["tipoff"], TIPOFF_A)
                schedule_revisions = [
                    row for row in state["revisions"]
                    if row["kind"] == "nba_schedule"]
                self.assertEqual(
                    [row["revisionId"] for row in schedule_revisions],
                    [a2["revisionId"], b1["revisionId"], a1["revisionId"]])
                self.assertEqual(
                    [row["contentId"] for row in schedule_revisions],
                    [a2["contentId"], b1["contentId"], a1["contentId"]])
            finally:
                db.close()

    def test_explicit_revision_id_retries_duplicates_and_conflicts(self):
        with tempdir() as tmp:
            db = _connect_recurring_schedule(Path(tmp) / "conflicts.db")
            try:
                raw_a = payload(TIPOFF_A)
                raw_b = payload(TIPOFF_B)
                first = store(db, raw_a, "2026-11-30T19:00:00-05:00")
                self.assertEqual(first["knownFrom"], T1)
                # Same content/instant with another UTC spelling is a retry.
                retry = store(db, raw_a, T1)
                self.assertTrue(retry["duplicate"])
                self.assertEqual(retry["revisionId"], first["revisionId"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions "
                               "WHERE kind='nba_schedule'").fetchone()[0], 1)

                explicit = store(db, raw_a, T2, revision_id="sched-explicit-v1")
                self.assertTrue(explicit["created"])
                repeated = store(
                    db, raw_a, "2026-12-01T19:00:00-05:00",
                    revision_id="sched-explicit-v1")
                self.assertTrue(repeated["duplicate"])
                self.assertEqual(repeated["revisionId"], "sched-explicit-v1")
                self.assertEqual(repeated["knownFrom"], T2)
                with self.assertRaises(ValueError) as conflict_payload:
                    store(db, raw_b, T2, revision_id="sched-explicit-v1")
                self.assertIn("different payload", str(conflict_payload.exception))
                with self.assertRaises(ValueError) as conflict_known:
                    store(db, raw_a, T3, revision_id="sched-explicit-v1")
                self.assertIn("different knownFrom", str(conflict_known.exception))
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions "
                               "WHERE kind='nba_schedule'").fetchone()[0], 2)
                # Explicit references remain stable and immutable on conflict.
                preserved = schedule.schedule_fixture_for_snapshot(
                    db, league="1", schedule_version="sched-explicit-v1",
                    timestamp="2026-12-10T00:00:00Z")
                self.assertEqual(preserved["scheduleVersion"], "sched-explicit-v1")
                self.assertEqual(preserved["games"][0]["tipoff"], TIPOFF_A)

                # A distinct new explicit ID is a caller-owned alias reference;
                # it never rewrites an existing revision.
                alias = store(
                    db, raw_a, T2, revision_id="sched-alias-v2")
                self.assertTrue(alias["created"])
                self.assertEqual(alias["revisionId"], "sched-alias-v2")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions "
                               "WHERE kind='nba_schedule'").fetchone()[0], 3)
            finally:
                db.close()

    def test_legacy_offset_timestamps_exact_utc_cutoffs_and_reader_agreement(self):
        with tempdir() as tmp:
            db = _connect_recurring_schedule(Path(tmp) / "offsets.db")
            try:
                raw_a = payload(TIPOFF_A)
                raw_c = payload("2026-12-01T20:00:00+00:00")
                raw_b = payload(TIPOFF_B)
                a = store(db, raw_a, "2026-12-01T23:00:00+00:00")
                c = store(db, raw_c, "2026-12-01T22:45:00+00:00")
                b = store(db, raw_b, "2026-12-02T00:30:00+00:00")
                # Simulate older rows whose stored timestamp strings carry UTC
                # offsets that sort differently from their actual UTC instants.
                db.execute("UPDATE schedule_revisions SET known_from=?, recorded_at=? "
                           "WHERE revision_id=?",
                           ("2026-12-01T18:00:00-05:00",
                            "2026-12-01T18:05:00-05:00", a["revisionId"]))
                db.execute("UPDATE schedule_revisions SET known_from=?, recorded_at=? "
                           "WHERE revision_id=?",
                           ("2026-12-01T17:45:00-05:00",
                            "2026-12-01T17:50:00-05:00", c["revisionId"]))
                db.commit()
                # 18:00-05:00 is 23:00Z; 17:45-05:00 is 22:45Z. Lexically the
                # 18:00 string would rank later; canonical UTC must select C
                # until the exact 23:00Z instant and then A.
                cases = [
                    ("2026-12-01T22:44:59+00:00", None),
                    ("2026-12-01T22:45:00+00:00", c),
                    ("2026-12-01T17:59:59-05:00", c),
                    ("2026-12-01T23:00:00+00:00", a),
                    ("2026-12-01T18:00:00-05:00", a),
                    ("2026-12-02T00:29:59+00:00", a),
                    ("2026-12-02T00:30:00+00:00", b),
                    ("2026-12-01T19:30:00-05:00", b),
                ]
                for cutoff, expected in cases:
                    latest = schedule.latest_schedule_revision(
                        db, season="2026", cutoff=cutoff)
                    if expected is None:
                        self.assertIsNone(latest)
                        continue
                    self.assertEqual(latest["revisionId"], expected["revisionId"])
                    self.assertEqual(latest["knownFrom"], expected["knownFrom"])
                    resolved = schedule.resolve_game(
                        db, "1", GAME_ID, season="2026", cutoff=cutoff)
                    self.assertEqual(resolved["revisionId"],
                                     expected["revisionId"])
                    self.assertEqual(resolved["tipoff"],
                                     expected["payload"]["games"][0]["tipoff"])
                    self.assertEqual(
                        schedule.resolved_schedule_games(
                            db, league="1", season="2026",
                            cutoff=cutoff)["scheduleVersion"],
                        expected["revisionId"])

                # Later readers agree on the active observed edition.
                cutoff = "2026-12-01T23:30:00+00:00"
                latest = schedule.latest_schedule_revision(
                    db, season="2026", cutoff=cutoff)
                self.assertEqual(latest["revisionId"], a["revisionId"])
                self.assertEqual(latest["knownFrom"], a["knownFrom"])
                self.assertEqual(latest["recordedAt"],
                                 "2026-12-01T23:05:00+00:00")
                index = replay_origin.EvidenceIndex(db)
                replay_schedule = index.schedule_at(
                    cutoff, league="1", season="2026")
                self.assertEqual(replay_schedule["scheduleVersion"],
                                 a["revisionId"])
                self.assertEqual(replay_schedule["knownFrom"],
                                 a["knownFrom"])
                self.assertEqual(
                    replay_schedule["games"][0]["effectiveTipoff"], TIPOFF_A)
                self.assertEqual(
                    weekly_validation._read_task5_revision(
                        db, origin=cutoff)["revisionId"], a["revisionId"])
                context = player_schedule.context_from_db(
                    db, league="1", season="2026", as_of=cutoff)
                self.assertTrue(context["available"])
                self.assertEqual(context["scheduleVersion"], a["revisionId"])
                self.assertEqual(context["knownFrom"], a["knownFrom"])
                before = player_schedule.context_from_db(
                    db, league="1", season="2026",
                    as_of="2026-12-01T22:00:00+00:00")
                self.assertFalse(before["available"])
                self.assertEqual(before["reason"],
                                 "SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF")
                self.assertEqual(before["scheduleVersion"], b["revisionId"])

                # Retrying the legacy offset row at its canonical UTC spelling
                # dedupes instead of inserting another observation.
                retried = store(db, raw_a, "2026-12-01T23:00:00+00:00")
                self.assertTrue(retried["duplicate"])
                self.assertEqual(retried["revisionId"], a["revisionId"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions "
                               "WHERE kind='nba_schedule'").fetchone()[0], 3)

                # A future-only legacy offset row still reports unavailable
                # with its canonical instant instead of a lexical comparison.
                db2 = _connect_recurring_schedule(Path(tmp) / "offset-future.db")
                try:
                    future_a = store(db2, raw_a, "2026-12-01T23:00:00+00:00")
                    db2.execute(
                        "UPDATE schedule_revisions SET known_from=? WHERE revision_id=?",
                        ("2026-12-01T18:00:00-05:00", future_a["revisionId"]))
                    db2.commit()
                    future_context = player_schedule.context_from_db(
                        db2, league="1", season="2026",
                        as_of="2026-12-01T22:00:00+00:00")
                    self.assertFalse(future_context["available"])
                    self.assertEqual(future_context["reason"],
                                     "SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF")
                    self.assertEqual(future_context["scheduleVersion"],
                                     future_a["revisionId"])
                finally:
                    db2.close()
            finally:
                db.close()

    def test_simultaneous_conflicts_and_late_backfill_are_deterministic(self):
        with tempdir() as tmp:
            db = _connect_recurring_schedule(Path(tmp) / "simultaneous.db")
            try:
                raw_1 = payload("2026-12-01T23:00:00+00:00")
                raw_2 = payload("2026-12-01T23:30:00+00:00")
                raw_3 = payload("2026-12-01T23:45:00+00:00")
                conflict_time = "2026-12-02T00:00:00+00:00"
                r1 = store(db, raw_1, conflict_time,
                           recorded_at="2026-12-02T00:00:01+00:00")
                r2 = store(db, raw_2, "2026-12-01T19:00:00-05:00",
                           recorded_at="2026-12-02T00:00:02+00:00")
                r3 = store(db, raw_3, conflict_time,
                           recorded_at="2026-12-02T00:00:02+00:00")
                self.assertTrue(r1["created"] and r2["created"] and r3["created"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions "
                               "WHERE kind='nba_schedule'").fetchone()[0], 3)
                # Later recordedAt wins; equal recordedAt falls back to the
                # lexicographically greatest revision_id deterministically.
                expected_winner = max([r2, r3], key=lambda row: row["revisionId"])
                latest = schedule.latest_schedule_revision(
                    db, season="2026", cutoff=conflict_time)
                self.assertEqual(latest["revisionId"],
                                 expected_winner["revisionId"])
                self.assertTrue(latest["simultaneousConflict"])
                self.assertEqual(
                    latest["competingRevisionIds"],
                    sorted(r["revisionId"] for r in (r1, r2, r3)
                           if r["revisionId"] != expected_winner["revisionId"]))
                self.assertEqual(
                    schedule.resolve_game(
                        db, "1", GAME_ID, season="2026",
                        cutoff=conflict_time)["revisionId"],
                    expected_winner["revisionId"])

                # Retrying an older simultaneous payload keeps its original
                # immutable ingestion metadata and cannot displace the winner.
                retry = store(db, raw_1, conflict_time,
                              recorded_at="2026-12-02T00:00:09+00:00")
                self.assertTrue(retry["duplicate"])
                self.assertEqual(retry["revisionId"], r1["revisionId"])
                self.assertEqual(retry["recordedAt"],
                                 "2026-12-02T00:00:01+00:00")
                self.assertEqual(
                    schedule.latest_schedule_revision(
                        db, season="2026",
                        cutoff=conflict_time)["revisionId"],
                    expected_winner["revisionId"])

                # A genuinely late backfill is recorded with its declared
                # effective availability and actual ingestion timestamp; it
                # wins historical cutoffs at/after its availability but does
                # not overwrite the already-later-known observation.
                backfill_time = "2026-12-01T06:00:00+00:00"
                backfill = store(
                    db, raw_1, backfill_time,
                    recorded_at="2026-12-05T00:00:00+00:00")
                self.assertTrue(backfill["created"])
                self.assertTrue(backfill["lateBackfill"])
                self.assertEqual(backfill["knownFrom"], backfill_time)
                self.assertEqual(backfill["recordedAt"],
                                 "2026-12-05T00:00:00+00:00")
                self.assertNotEqual(backfill["revisionId"], r1["revisionId"])
                self.assertEqual(backfill["contentId"], r1["contentId"])
                early = schedule.latest_schedule_revision(
                    db, season="2026",
                    cutoff="2026-12-01T12:00:00+00:00")
                self.assertEqual(early["revisionId"], backfill["revisionId"])
                at_conflict = schedule.latest_schedule_revision(
                    db, season="2026", cutoff=conflict_time)
                self.assertEqual(at_conflict["revisionId"],
                                 expected_winner["revisionId"])
                state = schedule.schedule_state(
                    db, league="1", season="2026",
                    cutoff="2026-12-06T00:00:00+00:00")
                rows = {row["revisionId"]: row
                        for row in state["revisions"]
                        if row["kind"] == "nba_schedule"}
                self.assertEqual(rows[backfill["revisionId"]]["knownFrom"],
                                 backfill_time)
                self.assertEqual(rows[backfill["revisionId"]]["recordedAt"],
                                 "2026-12-05T00:00:00+00:00")
                self.assertEqual(state["scheduleVersion"],
                                 expected_winner["revisionId"])
            finally:
                db.close()

    def test_postponed_game_recurrence_and_offset_tipoff(self):
        with tempdir() as tmp:
            db = _connect_recurring_schedule(Path(tmp) / "postponed.db")
            try:
                raw_scheduled = payload("2026-12-02T23:00:00-05:00")
                raw_postponed = payload(postponed=True)
                first = store(db, raw_scheduled, T1)
                postponed = store(db, raw_postponed, T2)
                restored = store(db, raw_scheduled, T3)
                self.assertEqual(first["payloadHash"], restored["payloadHash"])
                self.assertNotEqual(first["payloadHash"],
                                    postponed["payloadHash"])
                self.assertNotEqual(first["revisionId"],
                                    restored["revisionId"])
                # Offset tipoff normalizes to the exact UTC instant.
                self.assertEqual(
                    first["payload"]["games"][0]["tipoff"],
                    "2026-12-03T04:00:00+00:00")

                at_first = schedule.resolve_game(
                    db, "1", GAME_ID, season="2026", cutoff=T1)
                self.assertEqual(at_first["revisionId"], first["revisionId"])
                self.assertEqual(at_first["tipoff"],
                                 "2026-12-03T04:00:00+00:00")
                self.assertFalse(at_first["postponed"])
                self.assertTrue(at_first["gradingEligible"])
                self.assertEqual(at_first["resolutionStatus"],
                                 "scheduled_time_fallback")

                at_postponed = schedule.resolve_game(
                    db, "1", GAME_ID, season="2026", cutoff=T2)
                self.assertEqual(at_postponed["revisionId"],
                                 postponed["revisionId"])
                self.assertTrue(at_postponed["postponed"])
                self.assertTrue(at_postponed["rescheduleUnresolved"])
                self.assertFalse(at_postponed["gradingEligible"])
                self.assertEqual(at_postponed["resolutionStatus"],
                                 "postponed_unresolved")
                self.assertIn("GAME_POSTPONED", at_postponed["coverageGaps"])
                self.assertIn("RESCHEDULE_UNRESOLVED",
                              at_postponed["coverageGaps"])

                at_restored = schedule.resolve_game(
                    db, "1", GAME_ID, season="2026", cutoff=T3)
                self.assertEqual(at_restored["revisionId"],
                                 restored["revisionId"])
                self.assertEqual(at_restored["tipoff"],
                                 "2026-12-03T04:00:00+00:00")
                self.assertFalse(at_restored["postponed"])
                self.assertTrue(at_restored["gradingEligible"])
                self.assertEqual(at_restored["resolutionStatus"],
                                 "scheduled_time_fallback")
            finally:
                db.close()

    def test_cli_import_nba_recurrence_duplicate_and_cutoff_show(self):
        with tempdir() as tmp:
            root = Path(__file__).resolve().parent.parent
            db_path = Path(tmp) / "cli.db"
            raw_a = payload(TIPOFF_A)
            raw_b = payload(TIPOFF_B)
            a_path = Path(tmp) / "a.json"
            b_path = Path(tmp) / "b.json"
            a_path.write_text(json.dumps(raw_a))
            b_path.write_text(json.dumps(raw_b))
            env = dict(os.environ)
            env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")

            def run(*args):
                completed = subprocess.run(
                    [sys.executable, "-m", "fantasy_projections",
                     "--db", str(db_path), "schedule", *args],
                    cwd=str(root), env=env, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                return json.loads(completed.stdout)

            import_args = ["import-nba", "--source", "synthetic_local_fixture",
                           "--season", "2026"]
            a1 = run(*import_args, "--file", str(a_path),
                     "--known-from", "2026-12-01T00:00:00Z")
            self.assertTrue(a1["created"])
            self.assertEqual(a1["knownFrom"], T1)
            self.assertNotIn("payload", a1)
            duplicate = run(*import_args, "--file", str(a_path),
                            "--known-from", T1)
            self.assertTrue(duplicate["duplicate"])
            self.assertEqual(duplicate["revisionId"], a1["revisionId"])
            b1 = run(*import_args, "--file", str(b_path),
                     "--known-from", "2026-12-02T00:00:00Z")
            a2 = run(*import_args, "--file", str(a_path),
                     "--known-from", "2026-12-03T00:00:00Z")
            self.assertEqual(a2["payloadHash"], a1["payloadHash"])
            self.assertEqual(a2["contentId"], a1["contentId"])
            self.assertNotEqual(a2["revisionId"], a1["revisionId"])
            self.assertNotEqual(b1["revisionId"], a2["revisionId"])

            shown = run("show", "--league", "1", "--season", "2026",
                        "--cutoff", "2026-12-03T12:00:00Z",
                        "--game-id", GAME_ID)
            self.assertEqual(shown["scheduleVersion"], a2["revisionId"])
            self.assertEqual(shown["resolution"]["revisionId"],
                             a2["revisionId"])
            self.assertEqual(shown["resolution"]["tipoff"], TIPOFF_A)
            db = sqlite3.connect(db_path)
            try:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions "
                               "WHERE kind='nba_schedule'").fetchone()[0], 3)
            finally:
                db.close()

    def test_normal_refresh_and_later_readers_agree_and_preserve_snapshots(self):
        league = "1411448359499075584"
        username = "aetherxt"
        game_id = "0022601229"
        raw_a = sources.read_json(
            sources.WORKSPACE_ROOT / "data" / "schedule.json")
        raw_b = copy.deepcopy(raw_a)
        changed = False
        for group in raw_b["leagueSchedule"]["gameDates"]:
            for game in group.get("games") or []:
                if str(game.get("gameId")) == game_id:
                    game["gameDateTimeUTC"] = "2026-12-09T02:00:00Z"
                    changed = True
        self.assertTrue(changed)
        with tempdir() as tmp:
            db = service.connect(Path(tmp) / "refresh.db")
            try:
                settings, rosters, directory, owner = sources.saved_inputs(
                    league, username)
                chosen = [
                    row for row in rosters
                    if str(row.get("owner_id")) == str(owner)
                    or str(owner) in (row.get("co_owners") or [])]
                if not chosen:
                    chosen = rosters[:1]
                roster = str(chosen[0]["roster_id"])
                all_names = sources.player_directory()
                name_lookup = {}
                for nba_id, name in all_names.items():
                    name_lookup.setdefault(" ".join(name.lower().split()), []).append(nba_id)
                rows = []
                seeded_ids = set()
                start = date(2026, 10, 22)
                for sleeper_key in chosen[0]["players"][:4]:
                    info = directory.get(str(sleeper_key)) or {}
                    name = info.get("full_name")
                    matches = name_lookup.get(" ".join(name.lower().split())) if name else None
                    if not matches:
                        continue
                    nba_id = matches[0]
                    seeded_ids.add(nba_id)
                    team = info.get("team") or "DEN"
                    opponent = "LAL" if team != "LAL" else "DEN"
                    for index in range(20):
                        row = _make_row(
                            (start + timedelta(days=index * 2)).isoformat(),
                            player=nba_id, team=team, opponent=opponent)
                        row["disciplineVerified"] = True
                        rows.append(row)
                self.assertTrue(rows)
                service._save_appearances(
                    db, rows, "2026-12-01T00:00:00+00:00")
                db.commit()
                fixture_directory = {
                    key: value for key, value in directory.items()
                    if " ".join((value.get("full_name") or "").lower().split())
                    in {" ".join(all_names[nba_id].lower().split())
                        for nba_id in seeded_ids}}
                names = {nba_id: all_names[nba_id] for nba_id in seeded_ids}
                self.assertIsNotNone(settings)

                def refresh_at(now, raw_schedule, known_from):
                    service._put(db, "schedule", [raw_schedule, known_from])
                    db.commit()
                    with mock.patch.object(
                            sources, "player_directory", return_value=names), \
                            mock.patch.object(
                                sources, "league_inputs",
                                return_value=(settings, rosters, fixture_directory,
                                              owner)):
                        service.refresh(
                            db, league, username, offline=True,
                            roster=roster, now=now)
                    snapshot = service.snapshot(db, league, roster)
                    return snapshot

                snapshot1 = refresh_at(
                    datetime(2026, 12, 2, 12, tzinfo=timezone.utc),
                    raw_a, "2026-12-02T11:00:00+00:00")
                rows_after_first = db.execute(
                    "SELECT issued,body FROM snapshots WHERE league=? AND roster=? "
                    "ORDER BY issued", (league, roster)).fetchall()
                snapshot2 = refresh_at(
                    datetime(2026, 12, 3, 12, tzinfo=timezone.utc),
                    raw_b, "2026-12-03T11:00:00+00:00")
                rows_after_second = db.execute(
                    "SELECT issued,body FROM snapshots WHERE league=? AND roster=? "
                    "ORDER BY issued", (league, roster)).fetchall()
                snapshot3 = refresh_at(
                    datetime(2026, 12, 4, 12, tzinfo=timezone.utc),
                    raw_a, "2026-12-04T11:00:00+00:00")
                rows_after_third = db.execute(
                    "SELECT issued,body FROM snapshots WHERE league=? AND roster=? "
                    "ORDER BY issued", (league, roster)).fetchall()
                self.assertEqual(len(rows_after_third), 3)
                self.assertEqual(rows_after_third[:2], rows_after_second)
                self.assertEqual(rows_after_second[:1], rows_after_first)

                expected = [
                    (snapshot1, "2026-12-02T11:00:00+00:00",
                     "2026-12-02T12:00:00+00:00",
                     "2026-12-09T00:00:00+00:00",
                     "2026-12-09T00:00:00+00:00"),
                    (snapshot2, "2026-12-03T11:00:00+00:00",
                     "2026-12-03T12:00:00+00:00",
                     "2026-12-09T02:00:00+00:00",
                     "2026-12-09T02:00:00+00:00"),
                    (snapshot3, "2026-12-04T11:00:00+00:00",
                     "2026-12-04T12:00:00+00:00",
                     "2026-12-09T00:00:00+00:00",
                     "2026-12-09T00:00:00+00:00"),
                ]
                for index, (snapshot, known, issued, expected_tipoff,
                            resolved_tipoff) in enumerate(expected):
                    self.assertEqual(snapshot["scheduleKnownFrom"], known)
                    self.assertEqual(snapshot["issuedAt"], issued)
                    version = snapshot["scheduleVersion"]
                    latest = schedule.latest_schedule_revision(
                        db, season="2026", cutoff=issued)
                    self.assertEqual(latest["revisionId"], version)
                    self.assertEqual(latest["knownFrom"], known)
                    resolved = schedule.resolve_game(
                        db, league, game_id, season="2026", cutoff=issued)
                    self.assertEqual(resolved["revisionId"], version)
                    self.assertEqual(resolved["tipoff"], resolved_tipoff)
                    fixture = schedule.schedule_fixture_for_snapshot(
                        db, league=league, schedule_version=version,
                        timestamp=issued)
                    self.assertEqual(fixture["scheduleVersion"], version)
                    game = next(row for row in fixture["games"]
                                if str(row["gameId"]) == game_id)
                    self.assertEqual(game["tipoff"], expected_tipoff)
                    replay_schedule = replay_origin.EvidenceIndex(db).schedule_at(
                        issued, league=league, season="2026")
                    self.assertEqual(replay_schedule["scheduleVersion"], version)
                    context = player_schedule.context_from_db(
                        db, league=league, season="2026", as_of=issued)
                    self.assertTrue(context["available"])
                    self.assertEqual(context["scheduleVersion"], version)
                    self.assertEqual(context["knownFrom"], known)
                self.assertNotEqual(
                    snapshot1["scheduleVersion"], snapshot2["scheduleVersion"])
                self.assertNotEqual(
                    snapshot2["scheduleVersion"], snapshot3["scheduleVersion"])
                self.assertNotEqual(
                    snapshot1["scheduleVersion"], snapshot3["scheduleVersion"])
                rows = db.execute(
                    "SELECT revision_id,known_from,payload_hash "
                    "FROM schedule_revisions WHERE kind='nba_schedule' "
                    "ORDER BY known_from").fetchall()
                self.assertEqual(len(rows), 3)
                self.assertEqual(rows[0][2], rows[2][2])
                self.assertNotEqual(rows[0][0], rows[2][0])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots WHERE league=? "
                               "AND roster=?", (league, roster)).fetchone()[0], 3)
                # Later evaluation/resolution agrees with the latest refresh's
                # active observed edition and its immutable saved reference.
                later_state = schedule.schedule_state(
                    db, league=league, season="2026",
                    cutoff="2026-12-05T00:00:00Z", game_id=game_id)
                self.assertEqual(later_state["scheduleVersion"],
                                 snapshot3["scheduleVersion"])
                self.assertEqual(later_state["resolution"]["revisionId"],
                                 snapshot3["scheduleVersion"])
                self.assertEqual(later_state["actualResolution"]["revisionId"],
                                 snapshot3["scheduleVersion"])
                actual = schedule.resolve_game(
                    db, league, game_id, season="2026", actual=True)
                self.assertEqual(actual["revisionId"],
                                 snapshot3["scheduleVersion"])
                self.assertEqual(actual["tipoff"],
                                 "2026-12-09T00:00:00+00:00")
            finally:
                db.close()


# Schedule scope identity

def _scoped_schedule_game(game_id, *, date="2026-12-11", tipoff="2026-12-11T22:00:00Z",
          verified=None, week=8, home="MIA", away="CHI",
          home_team="1610612748", away_team="1610612741", **extra):
    game = {
        "gameId": game_id, "date": date, "week": week,
        "tipoff": tipoff, "scheduledTipoff": tipoff,
        "verifiedTipoff": verified,
        "home": home, "away": away,
        "homeTeamId": home_team, "awayTeamId": away_team,
    }
    game.update(extra)
    return game


class D27ScheduleScopeIdentityTest(unittest.TestCase):
    def _db(self, name="d27.db"):
        tmp = TemporaryDirectory(prefix="d27-")
        self.addCleanup(tmp.cleanup)
        db = connect(Path(tmp.name) / name)
        self.addCleanup(db.close)
        return db

    def _boundaries(self, db, *, season="2026", known_from="2026-12-01T00:00:00Z",
                    rows=None):
        rows = rows or [
            {"week": 8, "startAt": "2026-12-07T00:00:00Z",
             "endAt": "2026-12-14T00:00:00Z", "verified": True},
            {"week": 9, "startAt": "2026-12-14T00:00:00Z",
             "endAt": "2026-12-21T00:00:00Z", "verified": True},
        ]
        return schedule.import_boundaries(
            db, league="1", season=season, boundaries=rows,
            known_from=known_from, source="sleeper_matchup_calendar",
            verified=True)

    def test_explicit_season_never_resolves_foreign_season_verified_game(self):
        db = self._db("explicit-season.db")
        schedule.import_boundaries(
            db, league="1", season="2025",
            boundaries=[{"week": 8, "startAt": "2025-12-08T00:00:00Z",
                         "endAt": "2025-12-15T00:00:00Z", "verified": True}],
            known_from="2025-12-01T00:00:00Z",
            source="sleeper_matchup_calendar", verified=True)
        schedule.store_schedule_revision(
            db, {"season": "2025", "games": [
                _scoped_schedule_game("0022500801", date="2025-12-11",
                      tipoff="2025-12-11T22:00:00Z",
                      verified="2025-12-11T22:10:00Z")]},
            source="nba_official_record", known_from="2025-12-01T00:00:00Z",
            season="2025")
        saved = {"date": "2026-12-11", "week": 8,
                 "tipoff": "2026-12-11T22:00:00Z"}
        mismatch = schedule.resolve_game(
            db, "1", "0022500801", season="2026", saved=saved, actual=True)
        self.assertEqual(mismatch["season"], "2026")
        self.assertIsNone(mismatch["revisionId"])
        self.assertFalse(mismatch["identityVerified"])
        self.assertEqual(mismatch["identityStatus"], "season_scope_mismatch")
        self.assertEqual(mismatch["resolutionStatus"], "identity_unverified")
        self.assertFalse(mismatch["gradingEligible"])
        self.assertFalse(mismatch["timingVerified"])
        self.assertIsNone(mismatch["verifiedTipoff"])
        self.assertNotEqual(mismatch["resolvedTipoff"],
                            "2025-12-11T22:10:00+00:00")
        self.assertEqual(mismatch["seasonScope"], "explicit")
        self.assertFalse(mismatch["seasonMatched"])
        self.assertTrue(mismatch["seasonMismatch"])
        self.assertEqual(mismatch["availableGameSeasons"], ["2025"])
        self.assertIn("SEASON_SCOPE_MISMATCH", mismatch["coverageGaps"])
        self.assertIn("GAME_FOUND_IN_OTHER_SEASON", mismatch["coverageGaps"])
        self.assertTrue(mismatch["provenance"]["season"]["mismatch"])
        self.assertNotIn("GAME_NOT_IN_SCHEDULE_REVISION",
                         mismatch["coverageGaps"])

        control = schedule.resolve_game(
            db, "1", "0022500801", season="2025", saved=saved, actual=True)
        self.assertEqual(control["season"], "2025")
        self.assertTrue(control["identityVerified"])
        self.assertTrue(control["timingVerified"])
        self.assertEqual(control["verifiedTipoff"],
                         "2025-12-11T22:10:00+00:00")
        self.assertTrue(control["gradingEligible"])
        self.assertTrue(control["seasonMatched"])
        self.assertFalse(control["seasonMismatch"])

        # Alternate season formatting normalizes before the scope check.
        formatted = schedule.resolve_game(
            db, "1", "0022500801", season="2026-27", saved=saved, actual=True)
        self.assertEqual(formatted["season"], "2026")
        self.assertFalse(formatted["identityVerified"])
        self.assertFalse(formatted["gradingEligible"])

        # The public schedule state / historical lookup exposes the same
        # refusal for both forecast-time and actual resolutions.
        state = schedule.schedule_state(
            db, league="1", season="2026", cutoff="2026-12-12T00:00:00Z",
            game_id="0022500801")
        for key in ("resolution", "actualResolution"):
            resolution = state[key]
            self.assertFalse(resolution["identityVerified"])
            self.assertEqual(resolution["identityStatus"],
                             "season_scope_mismatch")
            self.assertEqual(resolution["resolutionStatus"],
                             "identity_unverified")
            self.assertFalse(resolution["gradingEligible"])
            self.assertTrue(resolution["seasonMismatch"])
            self.assertEqual(resolution["availableGameSeasons"], ["2025"])
            self.assertNotEqual(resolution["resolvedTipoff"],
                                "2025-12-11T22:10:00+00:00")

    def test_conflicting_official_aliases_are_order_independent_and_unverified(self):
        results = {}
        for label, order in (("ab", ["0022600898", "0022600899"]),
                             ("ba", ["0022600899", "0022600898"])):
            db = self._db(f"conflicting-alias-{label}.db")
            payload = {
                "season": "2026", "source": "nba_official_schedule",
                "games": [
                    _scoped_schedule_game(order[0], verified="2026-12-11T22:00:00Z"),
                    _scoped_schedule_game(order[1], verified="2026-12-11T22:00:00Z"),
                ],
                "gameIdAliases": [
                    {"fromGameId": "0022600805", "toGameId": order[0],
                     "identitySource": "nba_official_schedule"},
                    {"fromGameId": "0022600805", "toGameId": order[1],
                     "identitySource": "nba_official_schedule"},
                ],
            }
            schedule.store_schedule_revision(
                db, payload, source="nba_official_schedule",
                known_from="2026-12-12T00:00:00Z", season="2026")
            resolved = schedule.resolve_game(
                db, "1", "0022600805", actual=True,
                saved={"date": "2026-12-11", "week": 8,
                       "tipoff": "2026-12-11T22:00:00Z"})
            self.assertIsNone(resolved["resolvedGameId"])
            self.assertFalse(resolved["identityVerified"])
            self.assertEqual(resolved["identityStatus"], "conflicting_alias")
            self.assertEqual(resolved["resolutionStatus"], "identity_unverified")
            self.assertFalse(resolved["gradingEligible"])
            self.assertTrue(resolved["identityConflict"])
            self.assertEqual(resolved["candidateGameIds"],
                             ["0022600898", "0022600899"])
            self.assertEqual(
                resolved["identityEvidence"]["conflictReason"],
                "multiple_distinct_replacements")
            self.assertIn("CONFLICTING_ALIAS_IDENTITY", resolved["coverageGaps"])
            self.assertIn("IDENTITY_CONFLICT", resolved["coverageGaps"])
            results[label] = {
                key: resolved[key] for key in (
                    "resolvedGameId", "identityVerified", "identityStatus",
                    "resolutionStatus", "gradingEligible", "identityConflict",
                    "candidateGameIds", "identityEvidence")
            }
        self.assertEqual(results["ab"], results["ba"])

        # Conflicting explicit replacements on separate games in one payload.
        db = self._db("conflicting-replaces.db")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game("0022600898", verified="2026-12-11T22:00:00Z",
                      replacesGameId="0022600805"),
                _scoped_schedule_game("0022600899", verified="2026-12-11T22:00:00Z",
                      replacesGameId="0022600805"),
            ]}, source="nba_official_record",
            known_from="2026-12-12T00:00:00Z", season="2026")
        replaces = schedule.resolve_game(
            db, "1", "0022600805", actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T22:00:00Z"})
        self.assertIsNone(replaces["resolvedGameId"])
        self.assertFalse(replaces["identityVerified"])
        self.assertEqual(replaces["identityStatus"], "conflicting_alias")
        self.assertEqual(replaces["resolutionStatus"], "identity_unverified")
        self.assertFalse(replaces["gradingEligible"])

        # Distinct replacement claims across independently stored revisions
        # are also reported as a conflict instead of taking the newest.
        db = self._db("conflicting-cross-revision.db")
        for seed, target, known in (
                ("a", "0022600898", "2026-12-12T00:00:00Z"),
                ("b", "0022600899", "2026-12-13T00:00:00Z")):
            schedule.store_schedule_revision(
                db, {"season": "2026", "games": [
                    _scoped_schedule_game(target, verified="2026-12-11T22:00:00Z")],
                    "identityAliases": [
                        {"oldGameId": "0022600805", "newGameId": target,
                         "identitySource": "nba_official_record"}],
                    "seed": seed},
                source="nba_official_record", known_from=known, season="2026")
        cross = schedule.resolve_game(
            db, "1", "0022600805", actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T22:00:00Z"})
        self.assertFalse(cross["identityVerified"])
        self.assertEqual(cross["identityStatus"], "conflicting_alias")
        self.assertEqual(cross["resolutionStatus"], "identity_unverified")
        self.assertEqual(cross["candidateGameIds"],
                         ["0022600898", "0022600899"])
        self.assertFalse(cross["gradingEligible"])

    def test_single_and_repeated_equivalent_verified_aliases_resolve(self):
        db = self._db("single-alias.db")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game("0022600799", verified="2026-12-11T22:00:00Z",
                      replacesGameId="0022600700")],
                "gameIdAliases": {
                    "0022600700": {
                        "toGameId": "0022600799",
                        "identitySource": "nba_official_record"}}},
            source="nba_official_record", known_from="2026-12-12T00:00:00Z",
            season="2026")
        single = schedule.resolve_game(
            db, "1", "0022600700", actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T22:00:00Z"})
        self.assertEqual(single["resolvedGameId"], "0022600799")
        self.assertTrue(single["changedGameId"])
        self.assertTrue(single["identityVerified"])
        self.assertEqual(single["identityStatus"], "verified_alias")
        self.assertEqual(single["resolutionStatus"], "verified")
        self.assertTrue(single["timingVerified"])
        self.assertTrue(single["gradingEligible"])

        db = self._db("repeated-alias.db")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game("0022600798", verified="2026-12-11T22:00:00Z")],
                "identityAliases": [
                    {"fromGameId": "0022600701", "toGameId": "0022600798",
                     "identitySource": "nba_official_schedule"},
                    {"fromGameId": "0022600701", "toGameId": "0022600798",
                     "identitySource": "nba_official_schedule"},
                    {"oldGameId": "0022600701", "newGameId": "0022600798",
                     "identitySource": "nba_official_schedule"},
                ],
                "gameIdAliases": {"0022600701": "0022600798"}},
            source="nba_official_schedule", known_from="2026-12-12T00:00:00Z",
            season="2026")
        repeated = schedule.resolve_game(
            db, "1", "0022600701", actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T22:00:00Z"})
        self.assertEqual(repeated["resolvedGameId"], "0022600798")
        self.assertTrue(repeated["identityVerified"])
        self.assertEqual(repeated["identityStatus"], "verified_alias")
        self.assertEqual(repeated["resolutionStatus"], "verified")
        self.assertFalse(repeated["identityConflict"])
        self.assertTrue(repeated["gradingEligible"])
        self.assertNotIn("IDENTITY_CONFLICT", repeated["coverageGaps"])

    def test_allow_verified_false_suppresses_normalized_and_raw_verified_starts(self):
        db = self._db("allow-verified.db")
        payload = {"season": "2026", "games": [
            _scoped_schedule_game("0022600877", tipoff="2026-12-11T22:00:00Z",
                  verified="2026-12-11T22:05:00Z",
                  verifiedTipoffSource="nba_official_record"),
            {"gameId": "0022600878", "week": 8,
             "tipoff": "2026-12-12T22:00:00Z",
             "verifiedTipoff": "2026-12-13T00:05:00Z",
             "home": "BOS", "away": "NYK",
             "homeTeamId": "14", "awayTeamId": "15"},
        ]}
        stored = schedule.store_schedule_revision(
            db, payload, source="nba_official_record",
            known_from="2026-12-12T00:00:00Z", season="2026",
            allow_verified=False)
        stored_games = {game["gameId"]: game
                        for game in stored["payload"]["games"]}
        self.assertIsNone(stored_games["0022600877"]["verifiedTipoff"])
        self.assertEqual(stored_games["0022600877"]["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        self.assertTrue(stored_games["0022600877"]["verifiedTipoffSuppressed"])
        # Date is derived from the scheduled start, never the suppressed
        # proposed actual start.
        self.assertEqual(stored_games["0022600878"]["date"], "2026-12-12")
        self.assertIsNone(stored_games["0022600878"]["verifiedTipoff"])
        resolved = schedule.resolve_game(db, "1", "0022600877", actual=True)
        self.assertIsNone(resolved["verifiedTipoff"])
        self.assertEqual(resolved["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        self.assertEqual(resolved["tipoff"],
                         "2026-12-11T22:00:00+00:00")
        self.assertFalse(resolved["timingVerified"])
        self.assertTrue(resolved["scheduledTimeFallback"])
        self.assertEqual(resolved["tipoffSource"], "scheduled_time_fallback")
        self.assertEqual(resolved["resolutionStatus"],
                         "scheduled_time_fallback")

        # With verification enabled the official start remains separate from
        # the suggested scheduled time.
        db = self._db("allow-verified-control.db")
        control = schedule.store_schedule_revision(
            db, copy.deepcopy(payload), source="nba_official_record",
            known_from="2026-12-12T00:00:00Z", season="2026",
            allow_verified=True)
        control_game = next(game for game in control["payload"]["games"]
                            if game["gameId"] == "0022600877")
        self.assertEqual(control_game["verifiedTipoff"],
                         "2026-12-11T22:05:00+00:00")
        self.assertEqual(control_game["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        control_resolved = schedule.resolve_game(
            db, "1", "0022600877", actual=True)
        self.assertTrue(control_resolved["timingVerified"])
        self.assertEqual(control_resolved["tipoffSource"],
                         "verified_actual_start")
        self.assertEqual(control_resolved["verifiedTipoff"],
                         "2026-12-11T22:05:00+00:00")
        self.assertEqual(control_resolved["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        self.assertEqual(control_resolved["tipoff"],
                         "2026-12-11T22:05:00+00:00")

        # The raw NBA parser already honors the switch; the suppressed flag is
        # recorded only when a proposed verified start was discarded.
        raw = {"leagueSchedule": {
            "seasonYear": "2026-27", "weeks": [],
            "gameDates": [{"games": [{
                "gameId": "0022600879",
                "gameDateTimeUTC": "2026-12-11T22:00:00Z",
                "gameDateEst": "2026-12-11T00:00:00Z",
                "weekNumber": 8, "verifiedTipoff": "2026-12-11T22:05:00Z",
                "homeTeam": {"teamId": 1, "teamTricode": "MIA"},
                "awayTeam": {"teamId": 2, "teamTricode": "CHI"},
            }]}]}}
        raw_disabled = schedule.parse_nba_schedule(
            raw, source="nba_official_record", allow_verified=False)
        self.assertIsNone(raw_disabled["games"][0]["verifiedTipoff"])
        self.assertTrue(raw_disabled["games"][0]["verifiedTipoffSuppressed"])
        self.assertEqual(raw_disabled["games"][0]["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        raw_enabled = schedule.parse_nba_schedule(
            raw, source="nba_official_record", allow_verified=True)
        self.assertEqual(raw_enabled["games"][0]["verifiedTipoff"],
                         "2026-12-11T22:05:00+00:00")
        self.assertNotIn("verifiedTipoffSuppressed",
                         raw_enabled["games"][0])

    def test_conflicting_duplicate_game_ids_rejected_and_exact_duplicates_kept(self):
        db = self._db("duplicate-games.db")
        # Duplicate gameId rows describing different team matchups are
        # rejected before any revision is stored.
        with self.assertRaisesRegex(ValueError, "conflicting duplicate gameId"):
            schedule.store_schedule_revision(
                db, {"season": "2026", "games": [
                    _scoped_schedule_game("0022600888", tipoff="2026-12-11T22:00:00Z"),
                    _scoped_schedule_game("0022600888", tipoff="2026-12-11T23:30:00Z",
                          home="BOS", away="NYK",
                          home_team="1610612738", away_team="1610612752"),
                ]}, source="nba_official_schedule",
                known_from="2026-12-12T00:00:00Z", season="2026")
        self.assertEqual(0, db.execute(
            "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0])

        # The raw NBA parser applies the same conflict validation.
        duplicate_raw = {"leagueSchedule": {
            "seasonYear": "2026-27", "weeks": [],
            "gameDates": [{"games": [
                {"gameId": "0022600889",
                 "gameDateTimeUTC": "2026-12-11T22:00:00Z",
                 "gameDateEst": "2026-12-11T00:00:00Z",
                 "weekNumber": 8,
                 "homeTeam": {"teamId": 1, "teamTricode": "MIA"},
                 "awayTeam": {"teamId": 2, "teamTricode": "CHI"}},
                {"gameId": "0022600889",
                 "gameDateTimeUTC": "2026-12-12T01:00:00Z",
                 "gameDateEst": "2026-12-12T00:00:00Z",
                 "weekNumber": 8,
                 "homeTeam": {"teamId": 3, "teamTricode": "BOS"},
                 "awayTeam": {"teamId": 4, "teamTricode": "NYK"}},
            ]}]}}
        with self.assertRaisesRegex(ValueError, "conflicting duplicate gameId"):
            schedule.parse_nba_schedule(duplicate_raw,
                                        source="nba_official_schedule")

        # Same-matchup duplicate rows remain the established reschedule
        # representation (deduped by player-schedule readers), but the
        # canonical reader refuses to pick one by array order.
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game("0022600893", date="2026-12-11",
                      tipoff="2026-12-11T22:00:00Z", week=8),
                _scoped_schedule_game("0022600893", date="2026-12-15",
                      tipoff="2026-12-15T22:00:00Z", week=9),
            ]}, source="nba_official_schedule",
            known_from="2026-12-12T00:00:00Z", season="2026")
        duplicate_resolution = schedule.resolve_game(
            db, "1", "0022600893", actual=True)
        self.assertFalse(duplicate_resolution["identityVerified"])
        self.assertEqual(duplicate_resolution["identityStatus"],
                         "conflicting_duplicate_game_id")
        self.assertEqual(duplicate_resolution["resolutionStatus"],
                         "identity_unverified")
        self.assertFalse(duplicate_resolution["gradingEligible"])
        self.assertIsNone(duplicate_resolution["resolvedGameId"])
        self.assertTrue(duplicate_resolution["identityConflict"])
        self.assertIn("CONFLICTING_DUPLICATE_GAME_ID",
                      duplicate_resolution["coverageGaps"])

        # Exact repeated rows are accepted unchanged (the existing duplicate
        # reporting/dedup contract for task3 fixtures depends on them being
        # retained) and resolve to the same verified identity.
        exact_game = _scoped_schedule_game("0022600890")
        stored = schedule.store_schedule_revision(
            db, {"season": "2026", "games": [exact_game, copy.deepcopy(exact_game)]},
            source="nba_official_schedule",
            known_from="2026-12-12T00:00:00Z", season="2026")
        self.assertEqual(2, len(stored["payload"]["games"]))
        exact_resolution = schedule.resolve_game(
            db, "1", "0022600890", actual=True)
        self.assertTrue(exact_resolution["identityVerified"])
        self.assertFalse(exact_resolution["identityConflict"])
        self.assertEqual(exact_resolution["identityStatus"], "unchanged")

        # Structural alias validation rejects missing targets and bad shapes.
        with self.assertRaisesRegex(ValueError, "references no game"):
            schedule.store_schedule_revision(
                db, {"season": "2026", "games": [
                    _scoped_schedule_game("0022600891")],
                    "gameIdAliases": {"0022600700": "0022699999"}},
                source="nba_official_schedule",
                known_from="2026-12-12T00:00:00Z", season="2026")
        with self.assertRaisesRegex(ValueError, "must be an object or list"):
            schedule.store_schedule_revision(
                db, {"season": "2026", "games": [
                    _scoped_schedule_game("0022600892")], "gameIdAliases": "bad"},
                source="nba_official_schedule",
                known_from="2026-12-12T00:00:00Z", season="2026")

    def test_inferred_rollover_and_ambiguous_inferred_scope(self):
        db = self._db("rollover.db")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game("0022600805", date="2026-12-11",
                      tipoff="2026-12-11T22:00:00Z",
                      verified="2026-12-11T22:00:00Z")]},
            source="nba_official_record", known_from="2026-12-01T00:00:00Z",
            season="2026")
        schedule.store_schedule_revision(
            db, {"season": "2027", "games": [
                _scoped_schedule_game("0022700001", date="2027-10-19",
                      tipoff="2027-10-19T23:00:00Z",
                      verified="2027-10-19T23:00:00Z")]},
            source="nba_official_record", known_from="2027-06-01T00:00:00Z",
            season="2027")
        self._boundaries(db, season="2027", known_from="2027-06-01T00:00:00Z",
                         rows=[{"week": 1, "startAt": "2027-10-18T00:00:00Z",
                                "endAt": "2027-10-25T00:00:00Z",
                                "verified": True}])
        rollover = schedule.resolve_game(
            db, "1", "0022700001", cutoff="2027-06-02T00:00:00Z",
            saved={"date": "2027-10-19", "week": 1,
                   "tipoff": "2027-10-19T23:00:00Z"})
        self.assertEqual(rollover["season"], "2027")
        self.assertTrue(rollover["identityVerified"])
        self.assertTrue(rollover["gradingEligible"])
        self.assertEqual(rollover["seasonScope"], "inferred")
        self.assertFalse(rollover["seasonAmbiguous"])
        self.assertFalse(rollover["seasonMismatch"])

        # Unique inferred fallback into a new season remains supported and is
        # explicitly labelled when no inference candidate matched.
        fallback = schedule.resolve_game(
            db, "1", "0022700001", cutoff="2027-06-02T00:00:00Z")
        self.assertEqual(fallback["season"], "2027")
        self.assertTrue(fallback["identityVerified"])
        self.assertTrue(fallback["inferredSeasonFallback"])

        # Ambiguous inferred scope: saved date and cutoff disagree while both
        # seasons contain the same game identity -> report ambiguity instead of
        # selecting by array/SQL order.  The saved date alone would pick 2027
        # and the cutoff alone would pick 2026.
        ambiguous_db = self._db("ambiguous-scope.db")
        for season, day, tip, known in (
                ("2026", "2026-12-11", "2026-12-11T22:00:00Z",
                 "2026-12-01T00:00:00Z"),
                ("2027", "2027-10-19", "2027-10-19T23:00:00Z",
                 "2027-06-01T00:00:00Z")):
            schedule.store_schedule_revision(
                ambiguous_db, {"season": season, "games": [
                    _scoped_schedule_game("g-ambiguous", date=day, tipoff=tip,
                          verified=tip)]},
                source="nba_official_record", known_from=known,
                season=season)
        ambiguous = schedule.resolve_game(
            ambiguous_db, "1", "g-ambiguous", actual=True,
            as_of="2027-06-02T00:00:00Z",
            saved={"date": "2027-10-19", "week": 1,
                   "tipoff": "2027-10-19T23:00:00Z"})
        self.assertIsNone(ambiguous["revisionId"])
        self.assertFalse(ambiguous["identityVerified"])
        self.assertEqual(ambiguous["identityStatus"], "season_scope_ambiguous")
        self.assertEqual(ambiguous["resolutionStatus"], "identity_unverified")
        self.assertFalse(ambiguous["gradingEligible"])
        self.assertTrue(ambiguous["seasonAmbiguous"])
        self.assertFalse(ambiguous["seasonMismatch"])
        self.assertEqual(ambiguous["availableGameSeasons"], ["2026", "2027"])
        self.assertIn("AMBIGUOUS_SCHEDULE_SEASON_SCOPE",
                      ambiguous["coverageGaps"])
        self.assertFalse(ambiguous["timingVerified"])

        # With no saved/cutoff inference signal, two matching seasons are also
        # ambiguous instead of choosing the newest revision row.
        ambiguous_plain = schedule.resolve_game(
            ambiguous_db, "1", "g-ambiguous", actual=True)
        self.assertFalse(ambiguous_plain["identityVerified"])
        self.assertTrue(ambiguous_plain["seasonAmbiguous"])
        self.assertEqual(ambiguous_plain["resolutionStatus"],
                         "identity_unverified")
        self.assertFalse(ambiguous_plain["gradingEligible"])

    def test_schedule_lookup_and_scorecard_refuse_conflicting_identity_without_dnp(self):
        db = self._db("integration-identity.db")
        self._boundaries(db)
        old_id = "0022600805"
        new_a = "0022600898"
        new_b = "0022600899"
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game(old_id)]},
            source="nba_official_schedule",
            known_from="2026-12-01T00:00:00Z", season="2026")
        stamp = "2026-12-10T10:00:00+00:00"
        tp.lock_save_snapshot(db, stamp, tp.lock_snapshot(stamp, {
            "p1": [tp.lock_game(old_id, week=8, day="2026-12-11",
                                tipoff="2026-12-11T22:00:00Z",
                                draws=(10, 30), issued_at=stamp)],
        }))
        decision = lock_in.record(
            db, league="1", roster="7", player="p1", week=8,
            decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
            game_ids=old_id, eligibility_source="sleeper_verified",
            now="2026-12-10T12:00:00+00:00")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game(new_a, verified="2026-12-11T22:00:00Z"),
                _scoped_schedule_game(new_b, verified="2026-12-11T22:00:00Z")],
                "gameIdAliases": [
                    {"fromGameId": old_id, "toGameId": new_a,
                     "identitySource": "nba_official_schedule"},
                    {"fromGameId": old_id, "toGameId": new_b,
                     "identitySource": "nba_official_schedule"}]},
            source="nba_official_schedule",
            known_from="2026-12-12T00:00:00Z", season="2026")
        # Seed DNP rows only for the two conflicting replacement IDs; the old
        # game itself has no appearance.  A buggy reader that picked either
        # replacement would fabricate a DNP for the old game.
        tp._save_appearances(db, [
            tp.lock_appearance(new_a, "2026-12-11", player="p1",
                               status="dnp"),
            tp.lock_appearance(new_b, "2026-12-11", player="p1",
                               status="dnp"),
        ], "2026-12-13T00:00:00+00:00")

        # Public schedule state / historical lookup reports the conflict.
        state = schedule.schedule_state(
            db, league="1", season="2026",
            cutoff="2026-12-13T00:00:00Z", game_id=old_id)
        for key in ("resolution", "actualResolution"):
            resolution = state[key]
            self.assertFalse(resolution["identityVerified"])
            self.assertEqual(resolution["identityStatus"], "conflicting_alias")
            self.assertEqual(resolution["resolutionStatus"],
                             "identity_unverified")
            self.assertFalse(resolution["gradingEligible"])
            self.assertIsNone(resolution["resolvedGameId"])
            self.assertTrue(resolution["identityConflict"])

        updated = scorecard_module.update_scorecard(
            db, "1", now="2026-12-20T12:00:00+00:00")
        self.assertEqual(updated["written"], 0)
        card = scorecard_module.scorecard(
            db, "1", as_of="2026-12-20T12:00:00+00:00")
        evaluated = evaluate_module.evaluate(
            db, "1", as_of="2026-12-20T12:00:00+00:00")
        self.assertEqual(card["recordCount"], 0)
        self.assertEqual(card["exclusionReasons"], {"identity_unverified": 1})
        self.assertEqual(evaluated["exclusionReasons"],
                         {"identity_unverified": 1})
        self.assertNotIn("non_appearance", card["exclusionReasons"])
        self.assertEqual(card["nonAppearancesExcluded"], 0)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)

        # Weekly gate (Lock-In finalization) refuses the unverified identity
        # and does not classify either replacement's DNP as the old game's DNP.
        finalized = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-13T01:00:00+00:00")
        self.assertEqual(finalized["gradeStatus"], "pending")
        self.assertEqual(finalized["reason"], "identity_unverified")
        self.assertEqual(finalized["identityUnverifiedGameIds"], [old_id])
        self.assertTrue(finalized["flags"]["identityUnverified"])
        self.assertFalse(finalized["flags"]["nonAppearance"])
        self.assertEqual(finalized["dnpGameIds"], [])
        self.assertEqual(finalized["playedGameIds"], [])
        game = finalized["games"][0]
        self.assertNotEqual(game["status"], "dnp")
        self.assertFalse(game["identityVerified"])
        self.assertEqual(game["resolutionStatus"], "identity_unverified")
        self.assertEqual(game["resolutionReason"], "identity_unverified")
        self.assertEqual(game["singleGameGradeStatus"], "pending")
        self.assertEqual(game["singleGameReason"], "identity_unverified")
        history = final_resolution.resolve_final_game(
            db, decision_output(db, decision["decisionId"]),
            {"gameId": old_id, "date": "2026-12-11", "week": 8,
             "tipoff": "2026-12-11T22:00:00Z"},
            "2026-12-13T01:00:00+00:00")
        self.assertFalse(history["identityVerified"])
        self.assertNotEqual(history["status"], "dnp")
        self.assertTrue(history["reschedulePendingVerification"])
        self.assertEqual(history["resolutionStatus"], "identity_unverified")

    def test_weekly_gate_and_scorecard_refuse_suppressed_timing_without_dnp(self):
        db = self._db("integration-timing.db")
        self._boundaries(db)
        game_id = "0022600806"
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game(game_id, date="2026-12-11",
                      tipoff="2026-12-11T23:00:00Z")]},
            source="nba_official_schedule",
            known_from="2026-12-01T00:00:00Z", season="2026")
        stamp = "2026-12-10T10:00:00+00:00"
        tp.lock_save_snapshot(db, stamp, tp.lock_snapshot(stamp, {
            "p1": [tp.lock_game(game_id, week=8, day="2026-12-11",
                                tipoff="2026-12-11T23:00:00Z",
                                draws=(10, 30), issued_at=stamp)],
        }))
        decision = lock_in.record(
            db, league="1", roster="7", player="p1", week=8,
            decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
            game_ids=game_id, eligibility_source="sleeper_verified",
            now="2026-12-10T12:00:00+00:00")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _scoped_schedule_game(game_id, date="2026-12-15", week=9,
                      tipoff="2026-12-15T22:00:00Z",
                      verified="2026-12-15T22:05:00Z",
                      verifiedTipoffSource="nba_official_record")]},
            source="nba_official_record",
            known_from="2026-12-14T12:00:00Z", season="2026",
            allow_verified=False)
        tp._save_appearances(db, [
            tp.lock_appearance(game_id, "2026-12-15", player="p1", pts=25),
        ], "2026-12-16T00:00:00+00:00")
        resolved = schedule.resolve_game(
            db, "1", game_id, actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T23:00:00Z"})
        self.assertTrue(resolved["rescheduled"])
        self.assertFalse(resolved["timingVerified"])
        self.assertIsNone(resolved["verifiedTipoff"])
        self.assertEqual(resolved["scheduledTipoff"],
                         "2026-12-15T22:00:00+00:00")
        self.assertEqual(resolved["resolutionStatus"],
                         "scheduled_time_fallback")

        updated = scorecard_module.update_scorecard(
            db, "1", now="2026-12-20T12:00:00+00:00")
        self.assertEqual(updated["written"], 0)
        card = scorecard_module.scorecard(
            db, "1", as_of="2026-12-20T12:00:00+00:00")
        evaluated = evaluate_module.evaluate(
            db, "1", as_of="2026-12-20T12:00:00+00:00")
        self.assertEqual(card["recordCount"], 0)
        self.assertEqual(card["exclusionReasons"],
                         {"scheduled_time_fallback_move": 1})
        self.assertEqual(evaluated["exclusionReasons"],
                         {"scheduled_time_fallback_move": 1})
        self.assertNotIn("non_appearance", card["exclusionReasons"])
        self.assertEqual(card["nonAppearancesExcluded"], 0)

        finalized = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-17T00:00:00+00:00")
        self.assertEqual(finalized["gradeStatus"], "pending")
        self.assertIn(finalized["reason"], {
            "scheduled_time_fallback_move", "reschedule_pending_verification"})
        self.assertFalse(finalized["flags"]["nonAppearance"])
        self.assertEqual(finalized["dnpGameIds"], [])
        self.assertEqual(finalized["singleGame"][0]["gradeStatus"], "pending")
        self.assertIn(finalized["singleGame"][0]["reason"], {
            "scheduled_time_fallback_move", "reschedule_pending_verification"})
        self.assertEqual(finalized["games"][0]["resolutionReason"],
                         "scheduled_time_fallback_move")
        self.assertFalse(finalized["games"][0]["timingVerified"])
        self.assertIsNone(finalized["games"][0]["verifiedTipoff"])


def decision_output(db, decision_id):
    listed = lock_in.list_decisions(db, league="1", roster="7",
                                    decision_id=decision_id)
    return listed["decisions"][0]


# Atomic schedule import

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
