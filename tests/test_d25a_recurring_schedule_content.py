"""D25a regression tests: retain later observations of recurring NBA schedule content.

All schedule fixtures are synthetic contract data unless a test explicitly
exercises the local workspace refresh fixture.  They establish code behaviour
for content identity versus observation availability, point-in-time selection
and immutable revision/snapshot preservation; they are not real schedule
evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import player_schedule, replay_origin, schedule, service, sources
from . import weekly_validation


T1 = "2026-12-01T00:00:00+00:00"
T2 = "2026-12-02T00:00:00+00:00"
T3 = "2026-12-03T00:00:00+00:00"
TIPOFF_A = "2026-12-01T23:00:00+00:00"
TIPOFF_B = "2026-12-02T01:00:00+00:00"
GAME_ID = "0022600805"


def tempdir():
    return TemporaryDirectory(prefix="d25a-test-")


def connect(path):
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
            db = connect(Path(tmp) / "aba.db")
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
            db = connect(Path(tmp) / "conflicts.db")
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
            db = connect(Path(tmp) / "offsets.db")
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
                db2 = connect(Path(tmp) / "offset-future.db")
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
            db = connect(Path(tmp) / "simultaneous.db")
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
            db = connect(Path(tmp) / "postponed.db")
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


if __name__ == "__main__":
    unittest.main()
