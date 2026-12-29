"""Regression tests for archive imports."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from datetime import datetime
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from tempfile import gettempdir
from unittest import mock
import copy
import json
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from . import final_coverage
from . import final_coverage as fc
from . import import_integrity
from . import result_evidence as re
from . import service
from . import sources


# Archive chronology

def _dt(day, hour=12, minute=0, second=0):
    return datetime(2026, 12, day, hour, minute, second,
                    tzinfo=timezone.utc)


def _chronology_player_row(game, player="p1", team="1", opponent="2", *, pts=2,
                date="2026-12-01"):
    return {
        "game": game, "player": player, "date": date, "team": team,
        "opponent": opponent, "min": 30.0, "status": "played",
        "statusSource": "player_game_logs", "statusRaw": "played",
        "pts": pts, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0, "ftm": 0,
        "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0, "blk": 0,
        "tov": 0, "pf": 0,
        "periodEvidence": {
            "featureVersion": "quarter-period-1",
            "quarter": {"status": "missing"},
            "periodCounts": {"status": "missing"},
        },
    }


def _rows(game, *, pts=2):
    rows = [_chronology_player_row(game, "p1", "1", "2", pts=pts),
            _chronology_player_row(game, "p2", "2", "1", pts=pts)]
    for team, opponent in (("1", "2"), ("2", "1")):
        rows.extend(_chronology_player_row(game, f"bench-{team}-{index}", team, opponent)
                    for index in range(4))
    for row in rows:
        row["min"] = 48.0
        row["fgm"] = row["fga"] = row["pts"] // 2
        row["ftm"] = row["fta"] = row["pts"] % 2
    return rows


def _team_rows(game, pace=100.0):
    return [{
        "game": game, "date": "2026-12-01", "team": team, "opponent": "2" if team == "1" else "1",
        "pace": pace, "off_rating": 110.0, "def_rating": 108.0,
        "opp_tov_per100": 12.0, "opp_misses_per100": 20.0,
        "opp_fta_per100": 10.0,
    } for team in ("1", "2")]


def _success(db, *, season=2027, rows, team_rows, now, closing=None,
             available=None, required=None, missing=None):
    return fc.record_archive_success(
        db, season=season, rows=rows, team_rows=team_rows,
        closing_evidence=closing if closing is not None else [],
        now=now,
        available_partitions=(available if available is not None
                              else ["player_game_logs", "team_game_logs"]),
        required_partitions=(required if required is not None
                             else ["player_game_logs", "team_game_logs"]),
        missing_partitions=(missing if missing is not None else []))


def _details(row):
    return fc._json_dict(row.get("details"))


def _summary(row):
    return {key: row.get(key) for key in (
        "status", "source_revision", "payload_hash", "observed_at",
        "known_from", "available_at", "available_partitions",
        "missing_partitions", "attempts", "last_success_revision",
        "last_success_payload_hash", "last_success_known_from",
        "last_success_at")}


@contextmanager
def _fake_archive_files(season, supplied=None):
    yield {"player_game_logs": Path("fake.parquet"),
           "team_game_logs": Path("fake-team.parquet")}


def _fake_archive_loader(rows, team_rows, closing=None):
    def load(paths, cutoff, same_day_finals=(), *, return_evidence=False):
        return rows, {}, team_rows, list(closing or [])
    return load


def _import_via_service(db, now, rows, team_rows, closing=None,
                        tmp=Path(gettempdir())):
    with mock.patch.object(sources, "archive_files", _fake_archive_files), \
            mock.patch.object(
                sources, "load_archive",
                _fake_archive_loader(rows, team_rows, closing)):
        return service._import_archive(
            db, (2027,), now, tmp, False, set())


class D32bArchiveObservationChronologyTest(unittest.TestCase):

    def _db(self, tmp):
        return service.connect(Path(tmp) / "d32b.db")

    def test_corrected_content_binds_availability_to_first_observation(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                rows = _rows("G1")
                first = _success(db, rows=rows, team_rows=_team_rows("G1", 100.0),
                                 now=_dt(5))
                obs5 = fc.load_observation(db, "archive:2027")
                self.assertEqual(first["disposition"], "current")
                self.assertEqual(first["knownFrom"], _dt(5).isoformat())
                self.assertEqual(obs5["status"], "ok")
                self.assertEqual(obs5["known_from"], _dt(5).isoformat())
                self.assertEqual(obs5["available_at"], _dt(5).isoformat())
                self.assertEqual(obs5["last_success_known_from"],
                                 _dt(5).isoformat())
                claim_before = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-05T23:59:59+00:00")
                self.assertTrue(claim_before["visible"])
                self.assertEqual(claim_before["status"], "ok")
                self.assertEqual(claim_before["payloadHash"],
                                 obs5["payload_hash"])
                self.assertEqual(claim_before["knownFrom"], _dt(5).isoformat())

                second = _success(
                    db, rows=rows, team_rows=_team_rows("G1", 96.5),
                    now=_dt(6))
                obs6 = fc.load_observation(db, "archive:2027")
                self.assertEqual(second["disposition"], "current")
                self.assertEqual(second["knownFrom"], _dt(6).isoformat())
                self.assertNotEqual(obs6["payload_hash"], obs5["payload_hash"])
                self.assertNotEqual(obs6["source_revision"],
                                    obs5["source_revision"])
                self.assertEqual(obs6["status"], "ok")
                self.assertEqual(obs6["observed_at"], _dt(6).isoformat())
                self.assertEqual(obs6["known_from"], _dt(6).isoformat())
                self.assertEqual(obs6["available_at"], _dt(6).isoformat())
                self.assertEqual(obs6["last_success_known_from"],
                                 _dt(6).isoformat())
                self.assertEqual(obs6["attempts"], 2)

                just_before = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-06T11:59:59+00:00")
                self.assertEqual(just_before["payloadHash"],
                                 obs5["payload_hash"])
                self.assertEqual(just_before["knownFrom"], _dt(5).isoformat())
                at_instant = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-06T12:00:00+00:00")
                self.assertEqual(at_instant["payloadHash"],
                                 obs6["payload_hash"])
                self.assertEqual(at_instant["knownFrom"], _dt(6).isoformat())
                after = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-06T12:00:01+00:00")
                self.assertEqual(after["payloadHash"], obs6["payload_hash"])
                self.assertEqual(after["knownFrom"], _dt(6).isoformat())
                self.assertEqual(after["status"], "ok")
                with self.assertRaises(ValueError):
                    fc.archive_source_claim(db, 2027, as_of="not-a-time")
            finally:
                db.close()

    def test_reobserving_unchanged_content_preserves_first_availability(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                rows = _rows("G1")
                team_rows = _team_rows("G1")
                _success(db, rows=rows, team_rows=team_rows, now=_dt(5))
                obs5 = fc.load_observation(db, "archive:2027")
                # Later re-observation of identical content: availability and
                # identity stay bound to Dec 5 while attempts advance.
                _success(db, rows=rows, team_rows=team_rows, now=_dt(7))
                obs7 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs7["payload_hash"], obs5["payload_hash"])
                self.assertEqual(obs7["source_revision"],
                                 obs5["source_revision"])
                self.assertEqual(obs7["known_from"], _dt(5).isoformat())
                self.assertEqual(obs7["available_at"], _dt(5).isoformat())
                self.assertEqual(obs7["observed_at"], _dt(7).isoformat())
                self.assertEqual(obs7["attempts"], 2)
                # D34 contract-only stub: reordered-equivalent payload returns
                # the canonical logical revision/hash; first availability stays.
                with mock.patch.object(
                        fc, "archive_source_revision",
                        return_value=(obs5["payload_hash"],
                                      obs5["source_revision"])):
                    _success(db, rows=list(reversed(rows)),
                             team_rows=list(reversed(team_rows)),
                             now=_dt(8))
                obs8 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs8["payload_hash"], obs5["payload_hash"])
                self.assertEqual(obs8["source_revision"],
                                 obs5["source_revision"])
                self.assertEqual(obs8["known_from"], _dt(5).isoformat())
                self.assertEqual(obs8["last_success_revision"],
                                 obs5["source_revision"])
                self.assertEqual(obs8["observed_at"], _dt(8).isoformat())
                self.assertEqual(obs8["attempts"], 3)
                claim = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-09T00:00:00+00:00")
                self.assertEqual(claim["knownFrom"], _dt(5).isoformat())
                self.assertEqual(claim["payloadHash"], obs5["payload_hash"])
            finally:
                db.close()

    def test_closing_only_correction_and_volatile_timestamps(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                rows = _rows("G1")
                team_rows = _team_rows("G1")
                closing5 = [{"game": "G1", "closeMargin": 8, "status": "complete",
                             "availableFrom": _dt(5).isoformat(),
                             "observedAt": _dt(5).isoformat()}]
                _success(db, rows=rows, team_rows=team_rows, now=_dt(5),
                         closing=closing5)
                obs5 = fc.load_observation(db, "archive:2027")
                # Same closing content with refreshed observation timestamps is
                # not a new release: first availability is preserved.
                closing7 = [{"game": "G1", "closeMargin": 8,
                             "status": "complete",
                             "availableFrom": _dt(7).isoformat(),
                             "observedAt": _dt(7).isoformat()}]
                _success(db, rows=rows, team_rows=team_rows, now=_dt(7),
                         closing=closing7)
                obs7 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs7["payload_hash"], obs5["payload_hash"])
                self.assertEqual(obs7["source_revision"],
                                 obs5["source_revision"])
                self.assertEqual(obs7["known_from"], _dt(5).isoformat())
                self.assertEqual(obs7["available_at"], _dt(5).isoformat())
                self.assertEqual(obs7["observed_at"], _dt(7).isoformat())
                # A closing-only correction changes the accepted content: the
                # correction gets its own availability instant.
                closing8 = [{"game": "G1", "closeMargin": 9,
                             "status": "complete",
                             "availableFrom": _dt(8).isoformat(),
                             "observedAt": _dt(8).isoformat()}]
                _success(db, rows=rows, team_rows=team_rows, now=_dt(8),
                         closing=closing8)
                obs8 = fc.load_observation(db, "archive:2027")
                self.assertNotEqual(obs8["payload_hash"], obs7["payload_hash"])
                self.assertNotEqual(obs8["source_revision"],
                                    obs7["source_revision"])
                self.assertEqual(obs8["known_from"], _dt(8).isoformat())
                self.assertEqual(obs8["available_at"], _dt(8).isoformat())
                self.assertEqual(obs8["last_success_revision"],
                                 obs8["source_revision"])
                before = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-07T23:59:59+00:00")
                self.assertEqual(before["payloadHash"], obs7["payload_hash"])
                self.assertEqual(before["knownFrom"], _dt(5).isoformat())
                after = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-08T12:00:01+00:00")
                self.assertEqual(after["payloadHash"], obs8["payload_hash"])
                self.assertEqual(after["knownFrom"], _dt(8).isoformat())
            finally:
                db.close()

    def test_partition_only_transition_tracks_separate_evidence(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                rows = _rows("G1")
                team_rows = _team_rows("G1")
                required = ["player_game_logs", "team_game_logs", "game_events"]
                _success(
                    db, rows=rows, team_rows=team_rows, now=_dt(5),
                    available=["player_game_logs", "team_game_logs"],
                    required=required, missing=["game_events"])
                obs5 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs5["status"], "partial")
                self.assertIn("game_events", json.loads(
                    obs5["missing_partitions"]))
                self.assertEqual(obs5["known_from"], _dt(5).isoformat())
                before = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-05T23:59:59+00:00")
                self.assertTrue(before["visible"])
                self.assertEqual(before["status"], "partial")
                self.assertEqual(before["availablePartitions"],
                                 ["player_game_logs", "team_game_logs"])
                self.assertEqual(before["missingPartitions"],
                                 ["game_events"])
                self.assertEqual(before["knownFrom"], _dt(5).isoformat())
                self.assertEqual(
                    before["partitionAvailability"]["game_events"]["knownFrom"],
                    None)
                self.assertTrue(
                    before["partitionAvailability"]["game_events"]["missing"])
                self.assertEqual(
                    before["partitionAvailability"]["player_game_logs"]
                    ["knownFrom"], _dt(5).isoformat())

                _success(db, rows=rows, team_rows=team_rows, now=_dt(6),
                         available=required, required=required, missing=[])
                obs6 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs6["status"], "ok")
                self.assertEqual(json.loads(obs6["missing_partitions"]), [])
                self.assertEqual(obs6["payload_hash"], obs5["payload_hash"])
                self.assertEqual(obs6["source_revision"],
                                 obs5["source_revision"])
                self.assertEqual(obs6["known_from"], _dt(5).isoformat())
                self.assertEqual(obs6["available_at"], _dt(5).isoformat())
                self.assertEqual(obs6["observed_at"], _dt(6).isoformat())
                details = _details(obs6)
                # The changed partition readiness is separate observed evidence.
                game_events = details["partitionAvailability"]["game_events"]
                self.assertTrue(game_events["available"])
                self.assertFalse(game_events["missing"])
                self.assertEqual(game_events["knownFrom"], _dt(6).isoformat())
                self.assertEqual(game_events["lastAvailableAt"],
                                 _dt(6).isoformat())
                self.assertEqual(
                    details["partitionAvailability"]["player_game_logs"]
                    ["knownFrom"], _dt(5).isoformat())
                self.assertEqual(len(details["history"]), 2)
                self.assertEqual(details["history"][1]["payloadHash"],
                                 obs5["payload_hash"])
                self.assertEqual(details["history"][1]["knownFrom"],
                                 _dt(5).isoformat())
                # Immediately before Dec 6 only partial readiness is visible.
                still_before = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-06T11:59:59+00:00")
                self.assertEqual(still_before["status"], "partial")
                self.assertEqual(still_before["missingPartitions"],
                                 ["game_events"])
                at = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-06T12:00:00+00:00")
                self.assertEqual(at["status"], "ok")
                self.assertEqual(at["missingPartitions"], [])
                self.assertEqual(at["knownFrom"], _dt(5).isoformat())
                self.assertEqual(
                    at["partitionAvailability"]["game_events"]["knownFrom"],
                    _dt(6).isoformat())
            finally:
                db.close()

    def test_later_failed_refetch_preserves_success_and_retry(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                rows = _rows("G1")
                team_rows = _team_rows("G1")
                _success(db, rows=rows, team_rows=team_rows, now=_dt(6))
                success = fc.load_observation(db, "archive:2027")
                self.assertTrue(fc.archive_source_settled(db, 2027))
                failed = fc.record_archive_failure(
                    db, 2027, TimeoutError("timeout"), _dt(7),
                    available_partitions=[],
                    required_partitions=["player_game_logs",
                                         "team_game_logs"],
                    missing_partitions=["player_game_logs",
                                        "team_game_logs"])
                self.assertEqual(failed["status"], "failed")
                obs7 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs7["status"], "failed")
                self.assertEqual(obs7["observed_at"], _dt(7).isoformat())
                self.assertEqual(obs7["error"], "timeout")
                self.assertEqual(obs7["attempts"], 2)
                self.assertEqual(obs7["source_revision"],
                                 success["source_revision"])
                self.assertEqual(obs7["payload_hash"],
                                 success["payload_hash"])
                self.assertEqual(obs7["known_from"], _dt(6).isoformat())
                self.assertEqual(obs7["available_at"], _dt(6).isoformat())
                self.assertEqual(obs7["available_partitions"],
                                 success["available_partitions"])
                self.assertEqual(obs7["missing_partitions"],
                                 success["missing_partitions"])
                for key in ("last_success_revision",
                            "last_success_payload_hash",
                            "last_success_known_from", "last_success_at"):
                    self.assertEqual(obs7[key], success[key])
                self.assertFalse(fc.archive_source_settled(db, 2027))
                details = _details(obs7)
                self.assertTrue(details["lastFailedAttempt"]["current"])
                self.assertTrue(details["lastFailedAttempt"]["retryPending"])
                self.assertFalse(details["lastFailedAttempt"]["superseded"])
                self.assertEqual(details["lastFailedAttempt"]["observedAt"],
                                 _dt(7).isoformat())
                self.assertEqual(details["lastSuccess"]["payloadHash"],
                                 success["payload_hash"])
                self.assertEqual(details["lastSuccess"]["knownFrom"],
                                 _dt(6).isoformat())
                self.assertEqual(
                    details["partitionAvailability"]["player_game_logs"]
                    ["knownFrom"], _dt(6).isoformat())
                claim = fc.archive_source_claim(db, 2027)
                self.assertEqual(claim["status"], "failed")
                self.assertEqual(claim["lastSuccessPayloadHash"],
                                 success["payload_hash"])
                self.assertEqual(claim["lastSuccessKnownFrom"],
                                 _dt(6).isoformat())
                before_failure = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-06T23:59:59+00:00")
                self.assertEqual(before_failure["status"], "ok")

                # Retry of unchanged content restores success and keeps the
                # original Dec 6 availability as the first observation.
                _success(db, rows=rows, team_rows=team_rows, now=_dt(8))
                obs8 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs8["status"], "ok")
                self.assertTrue(fc.archive_source_settled(db, 2027))
                self.assertEqual(obs8["known_from"], _dt(6).isoformat())
                self.assertEqual(obs8["available_at"], _dt(6).isoformat())
                self.assertEqual(obs8["observed_at"], _dt(8).isoformat())
                self.assertEqual(obs8["last_success_at"], _dt(8).isoformat())
                self.assertEqual(obs8["last_success_known_from"],
                                 _dt(6).isoformat())
                self.assertEqual(obs8["attempts"], 3)
                last_failed = _details(obs8)["lastFailedAttempt"]
                self.assertTrue(last_failed["superseded"])
                self.assertFalse(last_failed["current"])
                self.assertFalse(last_failed["retryPending"])
            finally:
                db.close()

    def test_out_of_order_failure_never_rewinds_current_status(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                rows = _rows("G1")
                team_rows = _team_rows("G1")
                _success(db, rows=rows, team_rows=team_rows, now=_dt(6))
                before = fc.load_observation(db, "archive:2027")
                rejected = fc.record_archive_failure(
                    db, 2027, TimeoutError("timeout"), _dt(5),
                    source_revision="archive:2027:rejected00000000",
                    available_partitions=["player_game_logs"],
                    required_partitions=["player_game_logs",
                                         "team_game_logs"],
                    missing_partitions=["team_game_logs"])
                self.assertEqual(rejected["status"], "ok")
                after = fc.load_observation(db, "archive:2027")
                self.assertEqual(_summary(after), _summary(before))
                self.assertTrue(fc.archive_source_settled(db, 2027))
                details = _details(after)
                self.assertEqual(len(details["history"]), 2)
                rejected_events = [event for event in details["history"]
                                   if event["kind"] == "rejected"]
                self.assertEqual(len(rejected_events), 1)
                self.assertEqual(rejected_events[0]["observedAt"],
                                 _dt(5).isoformat())
                self.assertIsInstance(details["lastFailedAttempt"], dict)
                last_failed = details["lastFailedAttempt"]
                self.assertEqual(last_failed["observedAt"], _dt(5).isoformat())
                self.assertEqual(last_failed["error"], "timeout")
                self.assertTrue(last_failed["superseded"])
                self.assertFalse(last_failed["current"])
                self.assertFalse(last_failed["retryPending"])
                self.assertEqual(last_failed["attemptedRevision"],
                                 "archive:2027:rejected00000000")
                self.assertEqual(len(details["rejectedAttempts"]), 1)
                entry = details["rejectedAttempts"][0]
                self.assertEqual(entry["disposition"], "reject_out_of_order")
                self.assertEqual(entry["reason"], "observation_out_of_order")
                self.assertEqual(entry["attemptedRevision"],
                                 "archive:2027:rejected00000000")
                self.assertEqual(entry["observedAt"], _dt(5).isoformat())
                self.assertEqual(entry["currentStatus"], "ok")
                self.assertEqual(entry["currentObservedAt"],
                                 _dt(6).isoformat())
                # Repeating the same rejected attempt is idempotent.
                fc.record_archive_failure(
                    db, 2027, TimeoutError("timeout"), _dt(5),
                    source_revision="archive:2027:rejected00000000",
                    available_partitions=["player_game_logs"],
                    required_partitions=["player_game_logs",
                                         "team_game_logs"],
                    missing_partitions=["team_game_logs"])
                repeat = fc.load_observation(db, "archive:2027")
                self.assertEqual(len(_details(repeat)["rejectedAttempts"]), 1)
                self.assertEqual(len(_details(repeat)["history"]), 2)
                claim = fc.archive_source_claim(db, 2027)
                self.assertEqual(claim["status"], "ok")
                self.assertEqual(claim["observedAt"], _dt(6).isoformat())
                self.assertEqual(len(claim["rejectedAttempts"]), 1)

                # A genuinely later timeout becomes the current failure and
                # reopens the retry state; a still older failure stays rejected.
                fc.record_archive_failure(
                    db, 2027, TimeoutError("later timeout"), _dt(7))
                later = fc.load_observation(db, "archive:2027")
                self.assertEqual(later["status"], "failed")
                self.assertEqual(later["observed_at"], _dt(7).isoformat())
                self.assertFalse(fc.archive_source_settled(db, 2027))
                fc.record_archive_failure(
                    db, 2027, TimeoutError("older again"), _dt(5))
                still_later = fc.load_observation(db, "archive:2027")
                self.assertEqual(still_later["status"], "failed")
                self.assertEqual(still_later["observed_at"], _dt(7).isoformat())
                self.assertEqual(still_later["last_success_revision"],
                                 before["last_success_revision"])
                self.assertEqual(
                    len(_details(still_later)["rejectedAttempts"]), 2)
            finally:
                db.close()

    def test_later_failure_revision_never_joins_previous_success_evidence(self):
        with TemporaryDirectory() as tmp:
            rows = _rows("G1")
            team_rows = _team_rows("G1")
            supplied_revision = "archive:2027:deadbeefdeadbeef"

            for label, supplied in (("supplied", supplied_revision),
                                    ("omitted", None)):
                with self.subTest(case=label):
                    db = service.connect(Path(tmp) / f"{label}.db")
                    try:
                        _success(db, rows=rows, team_rows=team_rows,
                                 now=_dt(6))
                        success = fc.load_observation(db, "archive:2027")
                        fc.record_archive_failure(
                            db, 2027, TimeoutError("timeout"), _dt(7),
                            source_revision=supplied,
                            available_partitions=[],
                            required_partitions=["player_game_logs",
                                                 "team_game_logs"],
                            missing_partitions=["player_game_logs",
                                                "team_game_logs"])
                        failed = fc.load_observation(db, "archive:2027")
                        self.assertEqual(failed["status"], "failed")
                        self.assertEqual(failed["observed_at"],
                                         _dt(7).isoformat())
                        self.assertEqual(failed["attempts"], 2)
                        # The rejected/attempted revision is never joined to
                        # the previous success payload hash, availability or
                        # partition evidence.
                        self.assertEqual(failed["source_revision"],
                                         success["source_revision"])
                        if supplied:
                            self.assertNotEqual(failed["source_revision"],
                                                supplied)
                        self.assertEqual(failed["payload_hash"],
                                         success["payload_hash"])
                        self.assertEqual(failed["known_from"],
                                         success["known_from"])
                        self.assertEqual(failed["available_at"],
                                         success["available_at"])
                        self.assertEqual(failed["available_partitions"],
                                         success["available_partitions"])
                        self.assertEqual(failed["missing_partitions"],
                                         success["missing_partitions"])
                        for key in ("last_success_revision",
                                    "last_success_payload_hash",
                                    "last_success_known_from",
                                    "last_success_at"):
                            self.assertEqual(failed[key], success[key])
                        details = _details(failed)
                        failure_event = details["history"][-1]
                        self.assertEqual(failure_event["kind"], "failure")
                        self.assertEqual(failure_event["attemptedRevision"],
                                         supplied)
                        self.assertEqual(
                            failure_event["missingPartitions"],
                            ["player_game_logs", "team_game_logs"])
                        success_event = details["history"][0]
                        self.assertEqual(success_event["payloadHash"],
                                         success["payload_hash"])
                        self.assertEqual(success_event["knownFrom"],
                                         success["known_from"])
                        self.assertEqual(
                            details["lastFailedAttempt"]["attemptedRevision"],
                            supplied)
                        self.assertEqual(
                            details["lastSuccess"]["sourceRevision"],
                            success["source_revision"])
                        self.assertEqual(details["lastSuccess"]["knownFrom"],
                                         success["known_from"])
                        self.assertEqual(
                            details["lastSuccess"]["availablePartitions"],
                            ["player_game_logs", "team_game_logs"])
                        claim = fc.archive_source_claim(db, 2027)
                        self.assertEqual(claim["sourceRevision"],
                                         success["source_revision"])
                        self.assertEqual(claim["payloadHash"],
                                         success["payload_hash"])
                        self.assertEqual(claim["knownFrom"],
                                         success["known_from"])
                        self.assertEqual(claim["lastSuccessPayloadHash"],
                                         success["payload_hash"])
                        self.assertEqual(claim["lastSuccessKnownFrom"],
                                         success["known_from"])
                        self.assertEqual(
                            claim["lastFailedAttempt"]["attemptedRevision"],
                            supplied)
                    finally:
                        db.close()

    def test_refresh_failure_adapter_omitted_revision_stays_coherent(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                rows = _rows("G1")
                team_rows = _team_rows("G1")
                _success(db, rows=rows, team_rows=team_rows, now=_dt(6))
                success = fc.load_observation(db, "archive:2027")
                returned = import_integrity.record_archive_failure_if_available(
                    db, 2027, TimeoutError("refresh timeout"), _dt(7),
                    available_partitions=[],
                    missing_partitions=["player_game_logs",
                                        "team_game_logs"],
                    required_partitions=["player_game_logs",
                                         "team_game_logs"])
                self.assertIsNotNone(returned)
                failed = fc.load_observation(db, "archive:2027")
                self.assertEqual(failed["status"], "failed")
                self.assertEqual(failed["observed_at"], _dt(7).isoformat())
                self.assertEqual(failed["source_revision"],
                                 success["source_revision"])
                self.assertEqual(failed["payload_hash"],
                                 success["payload_hash"])
                self.assertEqual(failed["known_from"], success["known_from"])
                self.assertEqual(failed["available_at"],
                                 success["available_at"])
                self.assertEqual(failed["available_partitions"],
                                 success["available_partitions"])
                for key in ("last_success_revision",
                            "last_success_payload_hash",
                            "last_success_known_from", "last_success_at"):
                    self.assertEqual(failed[key], success[key])
                details = _details(failed)
                self.assertIsNone(details["lastFailedAttempt"]
                                  ["attemptedRevision"])
                self.assertEqual(details["lastSuccess"]["payloadHash"],
                                 success["payload_hash"])
                self.assertEqual(details["lastSuccess"]["knownFrom"],
                                 success["known_from"])
                claim = fc.archive_source_claim(db, 2027)
                self.assertEqual(claim["lastSuccessRevision"],
                                 success["source_revision"])
                self.assertEqual(claim["lastSuccessPayloadHash"],
                                 success["payload_hash"])
                self.assertEqual(claim["lastSuccessKnownFrom"],
                                 success["known_from"])
                self.assertEqual(claim["lastSuccessAt"], success["last_success_at"])
                # The adapter also forwards a supplied attempted revision ID.
                db2 = service.connect(Path(tmp) / "supplied.db")
                try:
                    _success(db2, rows=rows, team_rows=team_rows, now=_dt(6))
                    import_integrity.record_archive_failure_if_available(
                        db2, 2027, TimeoutError("refresh timeout"), _dt(7),
                        source_revision="archive:2027:adapterrev00000")
                    forwarded = fc.load_observation(db2, "archive:2027")
                    self.assertEqual(
                        _details(forwarded)["lastFailedAttempt"]
                        ["attemptedRevision"],
                        "archive:2027:adapterrev00000")
                    self.assertEqual(forwarded["source_revision"],
                                     success["source_revision"])
                finally:
                    db2.close()
            finally:
                db.close()

    def test_out_of_order_disjoint_games_keep_current_season_observation(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                _success(db, rows=_rows("G1"), team_rows=_team_rows("G1"),
                         now=_dt(6))
                obs_a = fc.load_observation(db, "archive:2027")
                cov_a = fc.load_coverage(db, "G1")
                rows_b = _rows("G2")
                team_b = _team_rows("G2")
                expected_b = fc.archive_source_revision(2027, rows_b, team_b, [])
                result = _success(db, rows=rows_b, team_rows=team_b,
                                  now=_dt(5))
                self.assertEqual(result["disposition"],
                                 "historical_disjoint_accepted")
                self.assertTrue(result["historical"])
                self.assertEqual(result["sourceRevision"], expected_b[1])
                self.assertEqual(result["currentSourceRevision"],
                                 obs_a["source_revision"])
                obs = fc.load_observation(db, "archive:2027")
                self.assertEqual(_summary(obs), _summary(obs_a))
                self.assertTrue(fc.archive_source_settled(db, 2027))
                details = _details(obs)
                self.assertEqual(len(details["historicalImports"]), 1)
                historical = details["historicalImports"][0]
                self.assertEqual(historical["disposition"],
                                 "historical_disjoint_accepted")
                self.assertEqual(historical["gameIds"], ["G2"])
                self.assertEqual(historical["observedAt"], _dt(5).isoformat())
                self.assertEqual(historical["sourceRevision"], expected_b[1])
                self.assertEqual(historical["payloadHash"], expected_b[0])
                self.assertEqual(historical["knownFrom"], _dt(5).isoformat())
                # The accepted historical content is not the current claim.
                self.assertEqual(obs["source_revision"], obs_a["source_revision"])
                self.assertEqual(len(details["history"]), 2)
                dispositions = [event["disposition"]
                                for event in details["history"]]
                self.assertIn("historical_disjoint_accepted", dispositions)
                # Existing supported historical-import policy for Game B:
                # its per-game coverage is recorded at its historical instant.
                cov_b = fc.load_coverage(db, "G2")
                self.assertEqual(cov_b["final_source"],
                                 fc.FINAL_SOURCE_ARCHIVE)
                self.assertEqual(cov_b["final_known_from"], _dt(5).isoformat())
                self.assertEqual(cov_b["final_revision"], expected_b[1])
                # The Dec 6 Game A coverage is untouched.
                for key in ("final_known_from", "final_observed_at",
                            "final_revision", "final_payload_hash"):
                    self.assertEqual(fc.load_coverage(db, "G1")[key],
                                     cov_a[key])
                claim = fc.archive_source_claim(db, 2027)
                self.assertEqual(claim["sourceRevision"],
                                 obs_a["source_revision"])
                self.assertEqual(len(claim["historicalImports"]), 1)
                cutoff_before = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-05T23:59:59+00:00")
                # Historical import is separate evidence; it is not promoted to
                # the accepted season observation claim at the older cutoff.
                self.assertIsNone(cutoff_before["status"])
                self.assertIsNone(cutoff_before["payloadHash"])
                self.assertEqual(len(cutoff_before["historicalImports"]), 1)
            finally:
                db.close()

    def test_out_of_order_and_same_instant_conflicts_are_explicit(self):
        with TemporaryDirectory() as tmp:
            db = self._db(tmp)
            try:
                rows = _rows("G1")
                team_rows = _team_rows("G1")
                _success(db, rows=rows, team_rows=team_rows, now=_dt(6))
                before = fc.load_observation(db, "archive:2027")
                cov_before = dict(fc.load_coverage(db, "G1"))
                revisions_before = len(
                    fc.coverage_history(db, game="G1")["game"])
                # Older overlapping changed content is rejected explicitly and
                # cannot partially update current coverage.
                changed = _rows("G1", pts=4)
                expected_changed = fc.archive_source_revision(
                    2027, changed, team_rows, [])
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    _success(db, rows=changed, team_rows=team_rows,
                             now=_dt(5))
                self.assertEqual(raised.exception.code,
                                 "final_coverage_out_of_order_observation")
                after = fc.load_observation(db, "archive:2027")
                self.assertEqual(_summary(after), _summary(before))
                cov_after = fc.load_coverage(db, "G1")
                for key in ("final_known_from", "final_observed_at",
                            "final_revision", "final_payload_hash"):
                    self.assertEqual(cov_after[key], cov_before[key], key)
                self.assertEqual(
                    len(fc.coverage_history(db, game="G1")["game"]),
                    revisions_before)
                rejected = _details(after)["rejectedAttempts"]
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected[0]["attemptKind"], "success")
                self.assertEqual(rejected[0]["disposition"],
                                 "reject_out_of_order")
                self.assertEqual(rejected[0]["reason"],
                                 "observation_out_of_order")
                self.assertEqual(rejected[0]["conflictReason"],
                                 "final_coverage_out_of_order_observation")
                self.assertEqual(rejected[0]["payloadHash"],
                                 expected_changed[0])
                self.assertEqual(rejected[0]["observedAt"], _dt(5).isoformat())
                conflict_rows = db.execute(
                    "SELECT available_from, detail FROM final_coverage_conflicts"
                ).fetchall()
                self.assertTrue(any(
                    row[0] == "2026-12-05T12:00:00+00:00"
                    for row in conflict_rows))
                # Same-instant differing content is an explicit conflict too.
                with self.assertRaises(fc.FinalCoverageError) as conflict:
                    _success(db, rows=changed, team_rows=team_rows,
                             now=_dt(6))
                self.assertEqual(conflict.exception.code,
                                 "final_coverage_same_timestamp_conflict")
                same_time = fc.load_observation(db, "archive:2027")
                self.assertEqual(_summary(same_time), _summary(before))
                rejected = _details(same_time)["rejectedAttempts"]
                self.assertEqual(len(rejected), 2)
                self.assertEqual(rejected[1]["disposition"],
                                 "reject_same_timestamp_conflict")
                self.assertEqual(rejected[1]["reason"],
                                 "observation_same_timestamp_conflict")
                # Same-instant identical re-observation is idempotent.
                repeat = _success(db, rows=rows, team_rows=team_rows,
                                  now=_dt(6))
                self.assertTrue(repeat["idempotent"])
                idempotent = fc.load_observation(db, "archive:2027")
                self.assertEqual(idempotent["attempts"], 1)
                self.assertEqual(_summary(idempotent), _summary(before))
                # Same-instant failure against current success is rejected.
                fc.record_archive_failure(
                    db, 2027, TimeoutError("same instant"), _dt(6))
                rejected_failure = fc.load_observation(db, "archive:2027")
                self.assertEqual(_summary(rejected_failure), _summary(before))
                entries = _details(rejected_failure)["rejectedAttempts"]
                self.assertEqual(len(entries), 3)
                self.assertEqual(entries[2]["attemptKind"], "failure")
                self.assertEqual(entries[2]["disposition"],
                                 "reject_same_timestamp_conflict")
            finally:
                db.close()

    def test_service_transaction_boundary_and_archive_failure_adapter(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "integration.db")
            try:
                rows = _rows("G1")
                _, states = _import_via_service(
                    db, _dt(5), rows, _team_rows("G1", 100.0), tmp=tmp)
                self.assertEqual(states[0]["status"], "ok")
                obs5 = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs5["known_from"], _dt(5).isoformat())
                self.assertEqual(obs5["attempts"], 1)
                cov5 = dict(fc.load_coverage(db, "G1"))

                _, states = _import_via_service(
                    db, _dt(6), rows, _team_rows("G1", 96.5), tmp=tmp)
                self.assertEqual(states[0]["status"], "ok")
                obs6 = fc.load_observation(db, "archive:2027")
                self.assertNotEqual(obs6["payload_hash"], obs5["payload_hash"])
                self.assertEqual(obs6["known_from"], _dt(6).isoformat())
                self.assertEqual(obs6["available_at"], _dt(6).isoformat())
                self.assertEqual(obs6["observed_at"], _dt(6).isoformat())
                self.assertEqual(obs6["attempts"], 2)
                cov6 = dict(fc.load_coverage(db, "G1"))
                self.assertEqual(cov6["final_observed_at"], _dt(6).isoformat())
                revisions = len(fc.coverage_history(db, game="G1")["game"])

                # An older changed package for the same game fails inside the
                # real atomic import unit (backdated revision rejection).  The
                # refresh failure adapter records only a rejected attempt.
                changed = _rows("G1", pts=4)
                _, states = _import_via_service(
                    db, _dt(4), changed, _team_rows("G1", 100.0), tmp=tmp)
                self.assertEqual(states[0]["status"], "unavailable")
                self.assertIn("unverified backdated", states[0]["error"])
                obs = fc.load_observation(db, "archive:2027")
                self.assertEqual(_summary(obs), _summary(obs6))
                details = _details(obs)
                self.assertEqual(len(details["rejectedAttempts"]), 1)
                entry = details["rejectedAttempts"][0]
                self.assertEqual(entry["disposition"], "reject_out_of_order")
                self.assertEqual(entry["errorCode"],
                                 "unverified_backdated_import")
                self.assertEqual(entry["observedAt"], _dt(4).isoformat())
                self.assertIsNone(entry["attemptedRevision"])
                self.assertEqual(_details(obs)["lastFailedAttempt"]
                                 ["attemptedRevision"], None)
                self.assertTrue(fc.archive_source_settled(db, 2027))
                self.assertEqual(_details(obs)["lastSuccess"]["payloadHash"],
                                 obs6["payload_hash"])
                # Coverage and accepted appearance evidence are untouched.
                cov_after = fc.load_coverage(db, "G1")
                for key in ("final_known_from", "final_observed_at",
                            "final_revision", "final_payload_hash",
                            "coverage_status"):
                    self.assertEqual(cov_after[key], cov6[key], key)
                self.assertEqual(
                    len(fc.coverage_history(db, game="G1")["game"]),
                    revisions)
                body = service.unpack(db.execute(
                    "SELECT body FROM appearances WHERE game='G1' AND "
                    "player='p1'").fetchone()[0])
                self.assertEqual(body["pts"], 2)
                # Same-game older package at an existing timestamp conflicts
                # with that revision and is rejected without partial updates.
                _, states = _import_via_service(
                    db, _dt(5), changed, _team_rows("G1", 100.0), tmp=tmp)
                self.assertEqual(states[0]["status"], "unavailable")
                self.assertIn("conflicting appearance bodies",
                              states[0]["error"])
                obs_conflict = fc.load_observation(db, "archive:2027")
                self.assertEqual(_summary(obs_conflict), _summary(obs6))
                latest_entry = _details(obs_conflict)["rejectedAttempts"][-1]
                self.assertEqual(latest_entry["errorCode"],
                                 "rejected_same_timestamp_conflict")
                self.assertEqual(latest_entry["observedAt"], _dt(5).isoformat())
                # Cutoff-scoped claim shows the first package before Dec 6 and
                # the corrected package from Dec 6 onward.
                before = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-05T23:59:59+00:00")
                self.assertEqual(before["payloadHash"], obs5["payload_hash"])
                self.assertEqual(before["knownFrom"], _dt(5).isoformat())
                after = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-06T12:00:01+00:00")
                self.assertEqual(after["payloadHash"], obs6["payload_hash"])
                self.assertEqual(after["knownFrom"], _dt(6).isoformat())
            finally:
                db.close()

    def test_legacy_observation_rows_remain_compatible(self):
        with TemporaryDirectory() as tmp:
            rows = _rows("G1")
            team_rows = _team_rows("G1")
            payload_hash, source_revision = fc.archive_source_revision(
                2027, rows, team_rows, [])
            legacy_details = fc._dumps({
                "games": 1, "teamRows": 2, "completeGames": 1,
                "incompleteGames": 0, "incompleteReasons": {},
                "optionalGaps": {},
            })
            db = service.connect(Path(tmp) / "legacy-ok.db")
            try:
                fc._replace_row(db, "final_source_observations",
                                fc._observation_row(
                    unit_id="archive:2027", season="2027", kind="archive",
                    source=fc.ARCHIVE_SOURCE, status="ok",
                    observation_state="available",
                    source_revision=source_revision, payload_hash=payload_hash,
                    observed_at=_dt(5).isoformat(),
                    known_from=_dt(5).isoformat(),
                    available_at=_dt(5).isoformat(),
                    required_partitions=json.dumps(
                        ["player_game_logs", "team_game_logs"]),
                    available_partitions=json.dumps(
                        ["player_game_logs", "team_game_logs"]),
                    missing_partitions="[]", row_count=2, attempts=2,
                    details=legacy_details,
                    last_success_revision=source_revision,
                    last_success_payload_hash=payload_hash,
                    last_success_known_from=_dt(5).isoformat(),
                    last_success_at=_dt(5).isoformat(),
                    first_attempt_at=_dt(5).isoformat(),
                    last_attempt_at=_dt(5).isoformat(),
                    updated_at=_dt(5).isoformat()))
                db.commit()
                self.assertFalse(fc.archive_source_settled(db, 2027))
                claim = fc.archive_source_claim(db, 2027)
                self.assertTrue(claim["visible"])
                self.assertEqual(claim["status"], "ok")
                self.assertEqual(claim["sourceRevision"], source_revision)
                self.assertEqual(claim["payloadHash"], payload_hash)
                self.assertEqual(claim["knownFrom"], _dt(5).isoformat())
                self.assertEqual(claim["attempts"], 2)
                self.assertEqual(claim["counts"]["completeGames"], 1)
                _success(db, rows=rows, team_rows=team_rows, now=_dt(7))
                obs = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs["status"], "ok")
                self.assertEqual(obs["known_from"], _dt(5).isoformat())
                self.assertEqual(obs["observed_at"], _dt(7).isoformat())
                self.assertEqual(obs["attempts"], 3)
                details = _details(obs)
                self.assertEqual(len(details["history"]), 2)
                self.assertEqual(details["history"][0]["disposition"], "legacy")
                self.assertEqual(details["history"][1]["disposition"], "current")
            finally:
                db.close()

            db = service.connect(Path(tmp) / "legacy-failed.db")
            try:
                fc._replace_row(db, "final_source_observations",
                                fc._observation_row(
                    unit_id="archive:2027", season="2027", kind="archive",
                    source=fc.ARCHIVE_SOURCE, status="failed",
                    observation_state="failed",
                    source_revision="archive:2027:attempted",
                    payload_hash=payload_hash,
                    observed_at=_dt(7).isoformat(),
                    known_from=_dt(5).isoformat(),
                    available_at=_dt(5).isoformat(),
                    required_partitions=json.dumps(
                        ["player_game_logs", "team_game_logs"]),
                    available_partitions=json.dumps(
                        ["player_game_logs", "team_game_logs"]),
                    missing_partitions="[]", row_count=2, attempts=2,
                    error="stage failure",
                    details=fc._dumps({"errorCode": "stage_failure",
                                       "error": "stage failure"}),
                    last_success_revision=source_revision,
                    last_success_payload_hash=payload_hash,
                    last_success_known_from=_dt(5).isoformat(),
                    last_success_at=_dt(6).isoformat(),
                    first_attempt_at=_dt(5).isoformat(),
                    last_attempt_at=_dt(7).isoformat(),
                    updated_at=_dt(7).isoformat()))
                db.commit()
                self.assertFalse(fc.archive_source_settled(db, 2027))
                claim = fc.archive_source_claim(db, 2027)
                self.assertEqual(claim["status"], "failed")
                self.assertEqual(claim["observedAt"], _dt(7).isoformat())
                self.assertEqual(claim["lastSuccessRevision"], source_revision)
                self.assertEqual(claim["lastSuccessPayloadHash"], payload_hash)
                self.assertEqual(claim["lastSuccessKnownFrom"],
                                 _dt(5).isoformat())
                self.assertEqual(claim["lastSuccessAt"], _dt(6).isoformat())
                self.assertTrue(claim["lastFailedAttempt"]["current"])
                self.assertTrue(claim["lastFailedAttempt"]["retryPending"])
                self.assertEqual(claim["lastFailedAttempt"]["error"],
                                 "stage failure")
                before_failure = fc.archive_source_claim(
                    db, 2027, as_of="2026-12-06T12:00:00+00:00")
                self.assertEqual(before_failure["status"], "ok")
                self.assertEqual(before_failure["payloadHash"], payload_hash)
                _success(db, rows=rows, team_rows=team_rows, now=_dt(8))
                obs = fc.load_observation(db, "archive:2027")
                self.assertEqual(obs["status"], "ok")
                self.assertEqual(obs["known_from"], _dt(5).isoformat())
                self.assertEqual(obs["last_success_at"], _dt(8).isoformat())
                self.assertEqual(obs["attempts"], 3)
            finally:
                db.close()


# Raw box validation

CUTOFF = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
SCHEDULE = {"id": "0022600001", "date": "2026-12-01"}
MATCH_SCHEDULE = {
    "gameId": "g1", "date": "2026-12-01", "tipoff": "2026-12-01T23:00:00Z",
    "status": 3, "homeTeamId": "teamA", "awayTeamId": "teamB",
    "home": "H", "away": "A", "postponed": False, "cancelled": False,
    "source": "nba_official_schedule",
}


def _tempdir():
    return tempfile.TemporaryDirectory(prefix="d33-")


def _stats(**overrides):
    base = {
        "minutes": "PT30M", "points": 10, "fieldGoalsMade": 4,
        "fieldGoalsAttempted": 8, "threePointersMade": 1,
        "threePointersAttempted": 3, "freeThrowsMade": 1,
        "freeThrowsAttempted": 2, "reboundsOffensive": 1,
        "reboundsDefensive": 2, "assists": 2, "steals": 1, "blocks": 0,
        "turnovers": 1, "foulsPersonal": 2,
    }
    base.update(overrides)
    return base


def _zero_stats(minutes="PT0M"):
    base = {"minutes": minutes, "points": 0, "fieldGoalsMade": 0,
            "fieldGoalsAttempted": 0, "threePointersMade": 0,
            "threePointersAttempted": 0, "freeThrowsMade": 0,
            "freeThrowsAttempted": 0, "reboundsOffensive": 0,
            "reboundsDefensive": 0, "assists": 0, "steals": 0, "blocks": 0,
            "turnovers": 0, "foulsPersonal": 0}
    return base


def _played(pid="p1", *, starter="1", **overrides):
    return {"personId": pid, "played": "1", "starter": starter,
            "statistics": _stats(**overrides)}


def _dnp(pid="p2", reason="Coach's Decision", **extra):
    value = {"personId": pid, "played": "0",
             "notPlayingDescription": reason}
    value.update(extra)
    return value


def _payload(home_players=None, away_players=None, game_status=3,
             game_id="0022600001", home_team="teamA", away_team="teamB"):
    if home_players is None:
        home_players = [_played("p1")]
    if away_players is None:
        away_players = [_dnp("p2")]
    return {"game": {
        "gameId": game_id, "gameStatus": game_status,
        "homeTeam": {"teamId": home_team, "players": home_players},
        "awayTeam": {"teamId": away_team, "players": away_players},
    }}


def _archive_box(**overrides):
    base = {"tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
            "ftm": 0, "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0,
            "blk": 0, "pf": 0}
    base.update(overrides)
    return base


def _player_row(player="p1", team="1", opp="2", day=date(2026, 12, 1),
                game="0022600001", minutes=48.0, **box_overrides):
    return {"game_id": game, "player_id": player, "team_id": team,
            "game_date": day, "opp_team_id": opp, "min": minutes,
            **_archive_box(**box_overrides)}


def _two_player_rows(**first_overrides):
    return [_player_row("p1", "1", "2", **first_overrides),
            _player_row("p2", "2", "1", minutes=43.0,
                        **{key: 0 for key in _archive_box()})]


def _complete_player_rows(**first_overrides):
    """A coordinated five-per-team regulation archive box (240 minutes each)."""
    zeros = {key: 0 for key in _archive_box()}
    rows = [_player_row("p1", "1", "2", minutes=48.0, **first_overrides)]
    rows.extend(_player_row(player, "1", "2", minutes=48.0, **zeros)
                for player in ("p3", "p4", "p5", "p6"))
    rows.extend(_player_row(player, "2", "1", minutes=48.0, **zeros)
                for player in ("p2", "p7", "p8", "p9", "p10"))
    return rows


def _official_players(first, *, first_minutes="PT30M", first_overrides=None,
                      others=()):
    """A coherent six-player official roster (30 + 5*42 = 240 minutes)."""
    players = [_played(first, minutes=first_minutes,
                       **(first_overrides or {}))]
    zero_counts = {
        "points": 0, "fieldGoalsMade": 0, "fieldGoalsAttempted": 0,
        "threePointersMade": 0, "threePointersAttempted": 0,
        "freeThrowsMade": 0, "freeThrowsAttempted": 0,
        "reboundsOffensive": 0, "reboundsDefensive": 0, "assists": 0,
        "steals": 0, "blocks": 0, "turnovers": 0, "foulsPersonal": 0,
    }
    players.extend(_played(player, starter="0", minutes="PT42M",
                           **zero_counts) for player in others)
    return players


def _team_row(team="1", opp="2", day=date(2026, 12, 1),
              game="0022600001", **overrides):
    value = {"game_id": game, "team_id": team, "opp_team_id": opp,
             "game_date": day, "pace": 100.0, "off_rating": 110.0,
             "def_rating": 108.0, "poss": 100.0, "fga": 45.0, "fgm": 20.0,
             "fta": 10.0, "tov": 12.0}
    value.update(overrides)
    return value


def _two_team_rows(**first_overrides):
    return [_team_row("1", "2", **first_overrides),
            _team_row("2", "1", off_rating=108.0, def_rating=110.0)]


def _status_row(player="p1", team="1", game="0022600001", played=True,
                in_box_score=True, starter=True, status="played", reason=None):
    return {"game_id": game, "player_id": player, "team_id": team,
            "played": played, "in_box_score": in_box_score,
            "starter": starter, "status": status, "reason": reason}


def _write_table(directory, table, rows, season=2027):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows),
                   directory / f"fantasy-{table}-{season}.parquet")
    return directory


def _archive_paths(directory, season=2027):
    directory = Path(directory)
    return {table: directory / f"fantasy-{table}-{season}.parquet"
            for table in sources.TABLES
            if (directory / f"fantasy-{table}-{season}.parquet").is_file()}


def _load(directory, cutoff=CUTOFF, same_day_finals=()):
    return sources.load_archive(_archive_paths(directory), cutoff,
                                set(same_day_finals))


def _write_archive(directory, season=2027, *, player_rows=None,
                   team_rows=None, status_rows=None,
                   omit_player_column=None):
    rows = list(player_rows if player_rows is not None
                else _two_player_rows())
    if omit_player_column:
        rows = [{key: value for key, value in row.items()
                 if key != omit_player_column} for row in rows]
    _write_table(directory, "player_game_logs", rows, season)
    if team_rows is not None:
        _write_table(directory, "team_game_logs", list(team_rows), season)
    if status_rows is not None:
        _write_table(directory, "player_game_status", list(status_rows), season)
    return directory


class OfficialBoxValidationTests(unittest.TestCase):
    def test_valid_official_final_control_and_fractional_minutes(self):
        rows = sources.final_box_records(
            _payload(home_players=[_played("p1", minutes="PT30M12.5S")]),
            dict(SCHEDULE))
        self.assertEqual([row["player"] for row in rows], ["p1", "p2"])
        played = rows[0]
        self.assertEqual(played["status"], "played")
        self.assertEqual(played["pts"], 10)
        self.assertEqual(played["fgm"], 4)
        self.assertEqual(played["ast"], 2)
        self.assertAlmostEqual(played["min"], 30 + 12.5 / 60.0, places=6)
        self.assertEqual(played["starter"], True)
        dnp = rows[1]
        self.assertEqual(dnp["status"], "dnp")
        self.assertEqual(dnp["min"], 0)
        self.assertNotIn("pts", dnp)
        # Fractional minutes and permitted numeric source representations.
        fractional = sources.final_box_records(
            _payload(home_players=[_played(
                "p1", minutes="PT30.5M", points="10",
                fieldGoalsMade=4.0, fieldGoalsAttempted="8",
                assists=0)]), dict(SCHEDULE))
        self.assertEqual(fractional[0]["min"], 30.5)
        self.assertEqual(fractional[0]["pts"], 10)
        self.assertEqual(fractional[0]["assists"] if "assists" in fractional[0]
                         else fractional[0]["ast"], 0)
        # Fractional seconds are preserved without imposing a 60s bound.
        long_seconds = sources.final_box_records(
            _payload(home_players=[_played("p1", minutes="PT0M90.5S")]),
            dict(SCHEDULE))
        self.assertAlmostEqual(long_seconds[0]["min"], 90.5 / 60.0, places=6)

    def test_official_fractional_boolean_negative_and_nonfinite_counts_rejected(self):
        for label, overrides in (
                ("fractional_assists", {"assists": 4.9}),
                ("boolean_steals", {"steals": True}),
                ("negative_blocks", {"blocks": -1}),
                ("nan_turnovers", {"turnovers": float("nan")}),
                ("infinite_fouls", {"foulsPersonal": float("inf")}),
                ("fractional_text", {"assists": "4.9"})):
            with self.subTest(label):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(
                        _payload(home_players=[_played("p1", **overrides)]),
                        dict(SCHEDULE))
                self.assertEqual(raised.exception.code, "corrupt_player_evidence")
                self.assertEqual(raised.exception.details.get("reason"),
                                 "invalid_count")
                self.assertIn("rawValue", raised.exception.details)

    def test_official_impossible_shooting_totals_rejected(self):
        cases = (
            {"points": 20},  # 10-point identity broken
            {"fieldGoalsMade": 9, "fieldGoalsAttempted": 8},
            {"threePointersMade": 4, "threePointersAttempted": 3},
            {"threePointersAttempted": 9, "fieldGoalsAttempted": 8},
            {"freeThrowsMade": 3, "freeThrowsAttempted": 2},
        )
        for overrides in cases:
            with self.subTest(overrides):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(
                        _payload(home_players=[_played("p1", **overrides)]),
                        dict(SCHEDULE))
                self.assertEqual(raised.exception.code, "invalid_box_totals")
                self.assertTrue(raised.exception.details.get("reasons"))

    def test_official_dnp_positive_exposure_and_counts_rejected(self):
        positive_minutes = _dnp("p2", statistics=_stats(minutes="PT30M"))
        with self.assertRaises(sources.SourceValidationError) as raised:
            sources.final_box_records(
                _payload(away_players=[positive_minutes]), dict(SCHEDULE))
        self.assertEqual(raised.exception.code, "corrupt_player_evidence")
        self.assertEqual(raised.exception.details.get("reason"),
                         "positive_exposure")
        positive_points = _dnp("p2", statistics=_stats(
            minutes="PT0M", points=2, fieldGoalsMade=1, fieldGoalsAttempted=1,
            threePointersMade=0, threePointersAttempted=0, freeThrowsMade=0,
            freeThrowsAttempted=0))
        with self.assertRaises(sources.SourceValidationError) as raised:
            sources.final_box_records(
                _payload(away_players=[positive_points]), dict(SCHEDULE))
        self.assertEqual(raised.exception.code, "corrupt_player_evidence")
        self.assertEqual(raised.exception.details.get("reason"),
                         "positive_count")
        self.assertEqual(raised.exception.details.get("field"), "pts")

    def test_official_dnp_valid_empty_and_zero_minutes_controls(self):
        for dnp_player in (
                _dnp("p2"),
                _dnp("p2", statistics={}),
                _dnp("p2", statistics=_zero_stats("PT0M")),
                _dnp("p2", statistics=_zero_stats("")),
                _dnp("p2", statistics=_zero_stats("PT00M00.0S"))):
            with self.subTest(dnp_player=dnp_player):
                rows = sources.final_box_records(
                    _payload(away_players=[dnp_player]), dict(SCHEDULE))
                self.assertEqual(rows[1]["status"], "dnp")
                self.assertEqual(rows[1]["min"], 0)
                self.assertNotIn("pts", rows[1])
                # These are valid archived normalized DNP rows too.
                fc.validate_archive_rows([rows[1]])

    def test_official_dnp_invalid_minutes_rejected(self):
        for raw_minutes in ("bad", False, float("nan"), -1, "PT-1M"):
            with self.subTest(raw_minutes=raw_minutes):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(
                        _payload(away_players=[_dnp(
                            "p2", statistics=_stats(minutes=raw_minutes))]),
                        dict(SCHEDULE))
                self.assertEqual(raised.exception.code, "corrupt_player_evidence")
                self.assertEqual(raised.exception.details.get("reason"),
                                 "invalid_minutes")

    def test_official_game_status_must_be_exact_final(self):
        for status in (3.9, 2, 1, 0, None, "3.9", "abc", float("nan")):
            with self.subTest(status=status):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(_payload(game_status=status),
                                              dict(SCHEDULE))
                self.assertEqual(raised.exception.code, "invalid_final_identity")
        # Exact supported representations of final/in-progress statuses.
        self.assertEqual(re.parse_exact_game_status(3), 3)
        self.assertEqual(re.parse_exact_game_status(3.0), 3)
        self.assertEqual(re.parse_exact_game_status("3"), 3)
        self.assertEqual(re.parse_exact_game_status(2.0), 2)
        self.assertIsNone(re.parse_exact_game_status(3.9))
        self.assertIsNone(re.parse_exact_game_status(True))

    def test_official_invalid_player_and_team_identities_rejected(self):
        for bad_id in (None, False, 0, "   ", "", "false"):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(sources.SourceValidationError) as raised:
                    sources.final_box_records(
                        _payload(home_players=[_played(bad_id)]),
                        dict(SCHEDULE))
                self.assertEqual(raised.exception.code,
                                 "incomplete_status_roster")
        # Numeric NBA IDs and internal fixture aliases remain valid.
        rows = sources.final_box_records(
            _payload(home_players=[_played(1627750),
                                   _played("p3", assists=0)]),
            dict(SCHEDULE))
        self.assertEqual(rows[0]["player"], "1627750")
        self.assertEqual(rows[1]["player"], "p3")

    def test_roster_validator_and_box_parser_agree_on_invalid_inputs(self):
        for payload in (
                _payload(game_status=3.9),
                _payload(home_players=[_played("p1", assists=4.9)]),
                _payload(home_players=[_played(False)])):
            with self.subTest(payload=payload):
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.validate_official_final_payload(None, dict(MATCH_SCHEDULE),
                                                       payload)
                self.assertIn(raised.exception.code,
                              {"invalid_final_identity",
                               "corrupt_player_evidence",
                               "incomplete_status_roster"})
                self.assertIsInstance(raised.exception.details, dict)


def _classifier_row(**overrides):
    row = {"game": "g1", "player": "p1", "date": "2026-12-01", "min": 20.0,
           "status": "played", "disciplineVerified": True,
           "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0, "ftm": 0,
           "fta": 0, "oreb": 0, "dreb": 0, "ast": 0, "stl": 0, "blk": 0,
           "tov": 0, "pf": 0, "tf": 0, "ff": 0}
    row.update(overrides)
    return row


class ClassifierBoxConsistencyTests(unittest.TestCase):
    WEIGHTS = {"pts": 1.0}

    def test_one_point_per_point_valid_control_is_authoritative_2(self):
        result = re.classify_result(_classifier_row(),
                                    scoring_weights=self.WEIGHTS)
        self.assertEqual(result["resultState"], "verified_played")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["scoring"]["authoritativeFpts"], 2.0)
        self.assertTrue(result["grade"]["authoritativeEligible"])
        grade = re.authoritative_grade(result)
        self.assertTrue(grade["available"])
        self.assertTrue(grade["authoritative"])
        self.assertEqual(grade["fpts"], 2.0)
        self.assertTrue(result["boxConsistency"]["valid"])
        self.assertFalse(result["boxConsistency"]["partial"])

    def test_changed_total_20_withholds_score_and_grade(self):
        result = re.classify_result(_classifier_row(pts=20),
                                    scoring_weights=self.WEIGHTS)
        self.assertEqual(result["resultState"], "corrupt_contradictory")
        self.assertIn("BOX_CONSISTENCY_FAILED", result["reasons"])
        self.assertEqual(result["boxConsistency"]["reasons"],
                         ["points_identity_failed"])
        self.assertFalse(result["boxConsistency"]["valid"])
        self.assertIsNone(result["scoring"]["authoritativeFpts"])
        self.assertIsNone(result["scoring"]["provisionalFpts"])
        self.assertFalse(result["grade"]["authoritativeEligible"])
        self.assertEqual(result["grade"]["availability"],
                         "unavailable_corrupt_contradictory")
        grade = re.authoritative_grade(result)
        self.assertFalse(grade["available"])
        self.assertFalse(grade["authoritative"])

    def test_zero_minute_dnp_with_positive_counts_is_conflicted(self):
        record = {"game": "g1", "player": "p1", "date": "2026-12-01",
                  "min": 0.0, "status": "dnp", "reason": "Coach's Decision",
                  "pts": 2, "fgm": 1, "fga": 1}
        result = re.classify_result(record, scoring_weights=self.WEIGHTS)
        self.assertEqual(result["resultState"], "corrupt_contradictory")
        self.assertIn("NONAPPEARANCE_STATUS_POSITIVE_COUNTS",
                      result["reasons"])
        self.assertEqual(result["boxConsistency"]["reasons"],
                         ["nonappearance_positive_counts"])
        self.assertIn("pts", result["boxConsistency"]["positiveFields"])
        self.assertFalse(result["grade"]["excludedNonappearance"])
        self.assertEqual(result["grade"]["availability"],
                         "unavailable_corrupt_contradictory")
        self.assertNotEqual(result["resultState"], "verified_dnp")

    def test_verified_dnp_and_played_controls_remain_valid(self):
        empty_dnp = {"game": "g1", "player": "p1", "date": "2026-12-01",
                     "min": 0.0, "status": "dnp", "reason": "Coach's Decision"}
        zero_dnp = dict(empty_dnp, pts=0, fgm=0, fga=0, fg3m=0, fg3a=0,
                        ftm=0, fta=0, oreb=0, dreb=0, ast=0, stl=0, blk=0,
                        tov=0, pf=0)
        for record in (empty_dnp, zero_dnp):
            result = re.classify_result(record, scoring_weights=self.WEIGHTS)
            self.assertEqual(result["resultState"], "verified_dnp")
            self.assertTrue(result["grade"]["excludedNonappearance"])
            self.assertEqual(result["grade"]["status"], "excluded")
        played_zero = re.classify_result(
            _classifier_row(pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0),
            scoring_weights=self.WEIGHTS)
        self.assertEqual(played_zero["resultState"], "verified_played")
        self.assertEqual(played_zero["scoring"]["authoritativeFpts"], 0.0)
        self.assertTrue(played_zero["grade"]["authoritativeEligible"])

    def test_dnp_minutes_states_agree_between_classifier_and_validator(self):
        base = {"game": "g1", "player": "p1", "date": "2026-12-01",
                "team": "1", "opponent": "2", "status": "dnp",
                "statusSource": "player_game_logs", "statusRaw": "dnp"}
        valid_minutes = [("omitted", None), ("zero", 0.0)]
        invalid_minutes = [("malformed", "bad"), ("boolean_false", False),
                           ("nan", float("nan")), ("negative", -1.0)]
        for label, minutes in valid_minutes:
            with self.subTest(valid=label):
                record = dict(base)
                if minutes is not None:
                    record["min"] = minutes
                result = re.classify_result(record,
                                            scoring_weights=self.WEIGHTS)
                self.assertEqual(result["resultState"], "verified_dnp")
                # Omitted min is accepted as missing minutes evidence.
                fc.validate_archive_rows([dict(record, min=(
                    0.0 if minutes is None else minutes))])
        for label, minutes in invalid_minutes:
            with self.subTest(invalid=label):
                record = dict(base, min=minutes)
                result = re.classify_result(record,
                                            scoring_weights=self.WEIGHTS)
                self.assertEqual(result["resultState"], "corrupt_contradictory")
                self.assertIn("INVALID_MINUTES", result["reasons"])
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.validate_archive_rows([dict(record)])
                self.assertEqual(raised.exception.code, "corrupt_player_evidence")
                self.assertEqual(raised.exception.details.get("reason"),
                                 "invalid_minutes")

    def test_invalid_counts_and_partial_field_handling(self):
        for overrides in ({"ast": 4.9}, {"stl": True}, {"ast": -1},
                          {"ast": float("nan")}):
            with self.subTest(overrides=overrides):
                result = re.classify_result(_classifier_row(**overrides),
                                            scoring_weights=self.WEIGHTS)
                self.assertEqual(result["resultState"], "corrupt_contradictory")
                self.assertIn("INVALID_COUNT_EVIDENCE", result["reasons"])
                self.assertTrue(result["countEvidence"]["invalidFields"])
        partial_row = _classifier_row()
        del partial_row["ast"]
        partial = re.classify_result(partial_row, scoring_weights=self.WEIGHTS)
        self.assertEqual(partial["resultState"], "unknown_incomplete")
        self.assertIn("MISSING_REQUIRED_SCORING_EVIDENCE", partial["reasons"])
        evidence = re.box_consistency_evidence({"pts": 2, "fgm": 1})
        self.assertTrue(evidence["valid"])
        self.assertTrue(evidence["partial"])
        self.assertIn("pts==2*fgm+fg3m+ftm",
                      evidence["skippedRelationships"])


class ArchiveValidatorNormalizedBoundaryTests(unittest.TestCase):
    def _row(self, **overrides):
        row = {"game": "g1", "player": "p1", "date": "2026-12-01",
               "team": "1", "opponent": "2", "min": 30.0,
               "status": "played", "statusSource": "player_game_logs",
               "statusRaw": "played", **_archive_box()}
        row.update(overrides)
        return row

    def test_valid_played_and_dnp_rows_accepted(self):
        fc.validate_archive_rows([self._row()])
        empty_dnp = {"game": "g1", "player": "p1", "date": "2026-12-01",
                     "team": "1", "opponent": "2", "min": 0.0,
                     "status": "dnp", "statusSource": "player_game_logs",
                     "statusRaw": "dnp"}
        fc.validate_archive_rows([empty_dnp])
        dnp_counts = self._row(status="dnp", min=0.0, statusRaw="dnp")
        for field in _archive_box():
            dnp_counts[field] = 0
        fc.validate_archive_rows([dnp_counts])

    def test_fractional_count_and_impossible_shooting_rejected(self):
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([self._row(ast=4.9)])
        self.assertEqual(raised.exception.code, "corrupt_player_evidence")
        self.assertEqual(raised.exception.details.get("field"), "ast")
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([self._row(pts=4, fgm=2, fga=1)])
        self.assertEqual(raised.exception.code, "invalid_box_totals")
        self.assertIn("makes_exceed_attempts",
                      raised.exception.details.get("reasons"))
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([self._row(pts=20, fgm=1, fga=1)])
        self.assertEqual(raised.exception.code, "invalid_box_totals")
        self.assertIn("points_identity_failed",
                      raised.exception.details.get("reasons"))
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([self._row(fg3m=2, fgm=1, fg3a=2)])
        self.assertIn("three_point_fields_exceed_totals",
                      raised.exception.details.get("reasons"))

    def test_dnp_positive_counts_and_invalid_identity_rejected(self):
        dnp_positive = self._row(status="dnp", min=0.0, statusRaw="dnp",
                                 pts=2, fgm=1, fga=1)
        with self.assertRaises(fc.FinalCoverageError) as raised:
            fc.validate_archive_rows([dnp_positive])
        self.assertEqual(raised.exception.code, "corrupt_player_evidence")
        self.assertEqual(raised.exception.details.get("reason"),
                         "nonappearance_positive_counts")
        for overrides in ({"game": None}, {"game": False}, {"game": 0},
                          {"game": "   "}, {"player": None},
                          {"player": False}, {"team": " "},
                          {"opponent": 0}, {"date": "not-a-date"}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.validate_archive_rows([self._row(**overrides)])
                self.assertEqual(raised.exception.code, "invalid_archive_row")
                self.assertTrue(raised.exception.details.get("field"))
        for overrides in ({"ast": -1.0}, {"ast": float("nan")},
                          {"stl": True}):
            with self.subTest(invalid_counts=overrides):
                with self.assertRaises(fc.FinalCoverageError) as raised:
                    fc.validate_archive_rows([self._row(**overrides)])
                self.assertEqual(raised.exception.code, "corrupt_player_evidence")
                self.assertTrue(raised.exception.details.get("invalidFields"))


class ArchiveLoaderIdentityAndCountTests(unittest.TestCase):
    def test_valid_archive_and_integer_valued_floats(self):
        with _tempdir() as tmp:
            directory = _write_archive(
                tmp, player_rows=[
                    _player_row("p1", "1", "2", minutes=30.5, pts=2.0,
                                fgm=1.0, fga=3.0, ast=0.0, stl=1.0),
                    _player_row("p2", "2", "1", minutes=43.0,
                                **{key: 0.0 for key in _archive_box()})],
                team_rows=_two_team_rows())
            rows, injuries, teams = _load(directory)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["pts"], 2)
            self.assertIsInstance(rows[0]["pts"], int)
            self.assertEqual(rows[0]["min"], 30.5)
            self.assertEqual(rows[0]["stl"], 1)
            self.assertEqual(len(teams), 2)
            self.assertEqual(teams[0]["opp_tov_per100"], 12.0)
            self.assertEqual(teams[0]["opp_misses_per100"], 25.0)
            self.assertEqual(teams[0]["opp_fta_per100"], 10.0)
            self.assertTrue(all(isinstance(v, int)
                                for k, v in rows[0].items()
                                if k in _archive_box()))
            fc.validate_archive_rows(rows)

    def test_invalid_archive_counts_and_shooting_rejected(self):
        cases = (
            ({"ast": 4.9}, "invalid_archive_count", "ast"),
            ({"ast": -1.0}, "invalid_archive_count", "ast"),
            ({"ast": float("nan")}, "invalid_archive_count", "ast"),
            ({"ast": float("inf")}, "invalid_archive_count", "ast"),
            ({"pts": 20}, "invalid_archive_box", "box"),
            ({"fgm": 2, "fga": 1, "pts": 4}, "invalid_archive_box", "box"),
            ({"fg3m": 2, "fgm": 1, "pts": 5}, "invalid_archive_box", "box"),
        )
        for overrides, code, field in cases:
            with self.subTest(overrides=overrides):
                with _tempdir() as tmp:
                    _write_archive(
                        tmp, player_rows=[_player_row("p1", "1", "2",
                                                      **overrides),
                                          _player_row("p2", "2", "1",
                                                      minutes=43.0,
                                                      **{k: 0 for k in _archive_box()})])
                    with self.assertRaises(sources.SourceValidationError) as raised:
                        _load(tmp)
                    self.assertEqual(raised.exception.code, code)
                    self.assertEqual(raised.exception.details.get("partition"),
                                     "player_game_logs")
                    self.assertEqual(raised.exception.details.get("rowIndex"), 0)
                    self.assertEqual(raised.exception.details.get("field"), field)
        # Boolean count column transported as Parquet booleans is rejected.
        with _tempdir() as tmp:
            rows = _two_player_rows()
            for row in rows:
                row["stl"] = True
            _write_archive(tmp, player_rows=rows)
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(tmp)
            self.assertEqual(raised.exception.code, "invalid_archive_count")
            self.assertEqual(raised.exception.details.get("field"), "stl")

    def test_archive_null_identity_and_date_and_missing_column(self):
        for field, bad_value, code in (
                ("game_id", None, "invalid_archive_identity"),
                ("player_id", None, "invalid_archive_identity"),
                ("team_id", None, "invalid_archive_identity"),
                ("opp_team_id", None, "invalid_archive_identity"),
                ("game_date", None, "invalid_archive_date")):
            with self.subTest(field=field):
                with _tempdir() as tmp:
                    rows = _two_player_rows()
                    rows[1][field] = bad_value
                    _write_archive(tmp, player_rows=rows)
                    with self.assertRaises(sources.SourceValidationError) as raised:
                        _load(tmp)
                    self.assertEqual(raised.exception.code, code)
                    self.assertEqual(raised.exception.details.get("partition"),
                                     "player_game_logs")
                    self.assertEqual(raised.exception.details.get("rowIndex"), 1)
                    self.assertEqual(raised.exception.details.get("field"), field)
                    self.assertIn("rowIndex", raised.exception.details)
        with _tempdir() as tmp:
            _write_archive(tmp, omit_player_column="ast")
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(tmp)
            self.assertEqual(raised.exception.code, "missing_archive_column")
            self.assertEqual(raised.exception.details.get("table"),
                             "player_game_logs")
            self.assertEqual(raised.exception.details.get("missingColumns"),
                             ["ast"])


class TeamMetricsValidationTests(unittest.TestCase):
    def test_invalid_team_metrics_rejected(self):
        cases = (
            ({"pace": float("nan")}, "pace"),
            ({"pace": 0.0}, "pace"),
            ({"poss": -100.0}, "poss"),
            ({"poss": 0.0}, "poss"),
            ({"fgm": 40.0, "fga": 30.0}, "fgm"),
            ({"off_rating": float("inf")}, "off_rating"),
            ({"def_rating": float("nan")}, "def_rating"),
            ({"off_rating": -5.0}, "off_rating"),
            ({"tov": -10.0}, "tov"),
            ({"fta": -20.0}, "fta"),
            ({"fga": 4.5}, "fga"),
        )
        for overrides, field in cases:
            with self.subTest(overrides=overrides):
                with _tempdir() as tmp:
                    _write_archive(tmp, player_rows=_two_player_rows(),
                                   team_rows=_two_team_rows(**overrides))
                    with self.assertRaises(sources.SourceValidationError) as raised:
                        _load(tmp)
                    self.assertEqual(raised.exception.code,
                                     "invalid_archive_team_metric")
                    self.assertEqual(raised.exception.details.get("partition"),
                                     "team_game_logs")
                    self.assertEqual(raised.exception.details.get("field"), field)
        # Boolean metric transported as Parquet boolean row.
        with _tempdir() as tmp:
            _write_table(tmp, "player_game_logs", _two_player_rows())
            _write_table(tmp, "team_game_logs", [_team_row("1", "2", pace=True)])
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(tmp)
            self.assertEqual(raised.exception.code, "invalid_archive_team_metric")
            self.assertEqual(raised.exception.details.get("field"), "pace")

    def test_valid_reciprocal_and_zero_count_team_control(self):
        with _tempdir() as tmp:
            _write_archive(tmp, player_rows=_two_player_rows(),
                           team_rows=_two_team_rows())
            _, _, teams = _load(tmp)
            by_team = {row["team"]: row for row in teams}
            self.assertEqual(set(by_team), {"1", "2"})
            self.assertEqual(by_team["1"]["opp_tov_per100"], 12.0)
            self.assertEqual(by_team["2"]["opp_fta_per100"], 10.0)
        with _tempdir() as tmp:
            zero_rows = [_team_row(
                "1", "2", pace=100.0, poss=100.0, off_rating=0.0,
                def_rating=0.0, fga=0.0, fgm=0.0, fta=0.0, tov=0.0),
                _team_row("2", "1", pace=100.0, poss=100.0, off_rating=0.0,
                          def_rating=0.0, fga=0.0, fgm=0.0, fta=0.0, tov=0.0)]
            _write_archive(tmp, player_rows=_two_player_rows(),
                           team_rows=zero_rows)
            _, _, teams = _load(tmp)
            self.assertEqual(len(teams), 2)
            for row in teams:
                self.assertEqual(row["off_rating"], 0.0)
                self.assertEqual(row["def_rating"], 0.0)
                self.assertEqual(row["opp_tov_per100"], 0.0)
                self.assertEqual(row["opp_misses_per100"], 0.0)
                self.assertEqual(row["opp_fta_per100"], 0.0)


class ArchiveStatusReconciliationTests(unittest.TestCase):
    def test_matched_played_status_and_idempotent_repeat_attach_starter(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p1", "1", played=True,
                                         in_box_score=True, starter=True,
                                         status="played"),
                             _status_row("p1", "1", played=True,
                                         in_box_score=True, starter=True,
                                         status="played")])
            rows, _, _ = _load(tmp)
            by_player = {row["player"]: row for row in rows}
            self.assertIs(by_player["p1"]["starter"], True)
            self.assertEqual(by_player["p1"]["min"], 48.0)
            self.assertNotIn("statusConflicts", by_player["p1"])
            fc.validate_archive_rows(rows)

    def test_genuine_standalone_dnp_row_preserved(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p3", "2", played=False,
                                         in_box_score=True, starter=False,
                                         status="DNP", reason="Coach's Decision")])
            rows, _, _ = _load(tmp)
            by_player = {row["player"]: row for row in rows}
            self.assertIn("p3", by_player)
            dnp = by_player["p3"]
            self.assertEqual(dnp["min"], 0)
            self.assertEqual(dnp["statusCanonical"], "dnp")
            self.assertTrue(dnp["statusDocumented"])
            self.assertEqual(dnp["date"], "2026-12-01")
            fc.validate_archive_rows(rows)

    def test_documented_dnp_paired_with_positive_box_minutes_conflicts(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p1", "1", played=False,
                                         in_box_score=True, starter=False,
                                         status="DNP", reason="Rest")])
            with self.assertRaises(sources.SourceValidationError) as raised:
                _load(tmp)
            self.assertEqual(raised.exception.code,
                             "conflicting_archive_participation")
            details = raised.exception.details
            self.assertEqual(details.get("partition"), "player_game_status")
            self.assertEqual((details.get("game"), details.get("player")),
                             ("0022600001", "p1"))
            self.assertEqual(details.get("boxMinutes"), 48.0)
            self.assertEqual(details.get("field"), "played")

    def test_conflicting_status_duplicates_conflict_in_both_orders(self):
        results = []
        for order in ((False, True), (True, False)):
            with _tempdir() as tmp:
                played, dnp = order
                statuses = [
                    _status_row("p3", "2", played=played, in_box_score=True,
                                starter=False, status="played"),
                    _status_row("p3", "2", played=dnp, in_box_score=True,
                                starter=False, status="DNP"),
                ]
                _write_archive(tmp, player_rows=_two_player_rows(),
                               status_rows=statuses)
                with self.assertRaises(sources.SourceValidationError) as raised:
                    _load(tmp)
                self.assertEqual(raised.exception.code,
                                 "conflicting_archive_participation")
                details = raised.exception.details
                self.assertEqual(details.get("reason"),
                                 "conflicting_status_participation")
                results.append((details.get("rowIndexes"),
                                details.get("game"), details.get("player")))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0][0], [0, 1])

    def test_starter_team_mismatch_withheld_and_reported(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p1", "2", played=True,
                                         in_box_score=True, starter=True,
                                         status="played")])
            rows, _, _ = _load(tmp)
            row = next(item for item in rows if item["player"] == "p1")
            self.assertEqual(row["team"], "1")
            self.assertNotIn("starter", row)
            self.assertEqual(row["starterEvidenceStatus"], "conflict")
            self.assertEqual(row["statusConflicts"][0]["reason"],
                             "status_team_mismatch")
            self.assertEqual(row["statusConflicts"][0]["statusTeam"], "2")
            self.assertEqual(row["statusConflicts"][0]["boxTeam"], "1")
            self.assertEqual(row["pts"], 2)
            fc.validate_archive_rows(rows)

    def test_same_team_opposing_starter_flags_withheld_both_orders(self):
        exported = []
        for order in ((True, False), (False, True)):
            with _tempdir() as tmp:
                statuses = [
                    _status_row("p1", "1", played=True, in_box_score=True,
                                starter=order[0], status="played"),
                    _status_row("p1", "1", played=True, in_box_score=True,
                                starter=order[1], status="played"),
                ]
                _write_archive(tmp, player_rows=_two_player_rows(),
                               status_rows=statuses)
                rows, _, _ = _load(tmp)
                row = next(item for item in rows if item["player"] == "p1")
                self.assertNotIn("starter", row)
                self.assertEqual(row["starterEvidenceStatus"], "conflict")
                conflict = next(c for c in row["statusConflicts"]
                                if c["reason"] == "conflicting_starter_evidence")
                self.assertEqual(conflict["values"], [False, True])
                self.assertEqual(conflict["rowIndexes"], [0, 1])
                self.assertEqual(row["pts"], 2)
                self.assertEqual(row["min"], 48.0)
                fc.validate_archive_rows(rows)
                exported.append(row["statusConflicts"])
        self.assertEqual(exported[0], exported[1])

    def test_malformed_typed_flags_rejected_for_status_only_and_box_player(self):
        for with_box_player in (False, True):
            for field, bad_value in (("in_box_score", "false"),
                                     ("played", "false"),
                                     ("starter", "yes")):
                with self.subTest(with_box_player=with_box_player,
                                  field=field):
                    with _tempdir() as tmp:
                        if not with_box_player:
                            _write_table(tmp, "player_game_logs",
                                         _two_player_rows())
                        else:
                            _write_table(tmp, "player_game_logs",
                                         _two_player_rows())
                        status = {"game_id": "0022600001",
                                  "player_id": "p3" if not with_box_player else "p1",
                                  "team_id": "2" if not with_box_player else "1",
                                  "played": True, "in_box_score": True,
                                  "starter": False, "status": "played",
                                  "reason": None}
                        status[field] = bad_value
                        # Single-row boolean/string column preserves raw type.
                        _write_table(tmp, "player_game_status", [status])
                        with self.assertRaises(sources.SourceValidationError) as raised:
                            _load(tmp)
                        self.assertEqual(raised.exception.code,
                                         "invalid_archive_flag")
                        self.assertEqual(
                            raised.exception.details.get("partition"),
                            "player_game_status")
                        self.assertEqual(raised.exception.details.get("rowIndex"), 0)
                        self.assertEqual(raised.exception.details.get("field"), field)
                        self.assertEqual(
                            raised.exception.details.get("reason"),
                            "malformed_flag")

    def test_genuine_boolean_false_in_box_flag_is_out_of_box_evidence(self):
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p3", "2", played=False,
                                         in_box_score=False, starter=False,
                                         status="DNP", reason="Rest")])
            rows, _, _ = _load(tmp)
            self.assertNotIn("p3", {row["player"] for row in rows})
            self.assertEqual(len(rows), 2)
        with _tempdir() as tmp:
            _write_archive(
                tmp, player_rows=_two_player_rows(),
                status_rows=[_status_row("p1", "1", played=True,
                                         in_box_score=False, starter=True,
                                         status="played")])
            rows, _, _ = _load(tmp)
            row = next(item for item in rows if item["player"] == "p1")
            self.assertNotIn("starter", row)
            self.assertNotIn("statusConflicts", row)
            self.assertEqual(row["min"], 48.0)


class D33EntryPointIntegrationTests(unittest.TestCase):
    def _connect(self, tmp, name):
        db = service.connect(Path(tmp) / name)
        self.addCleanup(db.close)
        return db

    def _write_full_archive(self, directory, season=2027, **first_overrides):
        player_rows = _complete_player_rows(**first_overrides)
        return _write_archive(directory, season=season,
                              player_rows=player_rows,
                              team_rows=_two_team_rows())

    def test_refresh_archive_import_rejects_corrupt_and_preserves_prior_rows(self):
        with _tempdir() as tmp:
            root = Path(tmp)
            db = self._connect(tmp, "archive.db")
            good = self._write_full_archive(root / "good")
            _, states = service._import_archive(
                db, (2027,), datetime(2026, 12, 3, 12, tzinfo=timezone.utc),
                good, offline=True, same_day_finals=set())
            self.assertEqual(states[0]["status"], "ok")
            before = {
                (row[0], row[1]): service.unpack(row[2])
                for row in db.execute(
                    "SELECT game, player, body FROM appearances")}
            self.assertEqual(sorted(before), sorted(
                ("0022600001", player) for player in (
                    "p1", "p2", "p3", "p4", "p5", "p6",
                    "p7", "p8", "p9", "p10")))
            self.assertEqual(before[("0022600001", "p1")]["pts"], 2)
            self.assertTrue(fc.archive_source_settled(db, 2027))

            bad = self._write_full_archive(root / "bad", ast=4.9)
            _, states = service._import_archive(
                db, (2027,), datetime(2026, 12, 3, 13, tzinfo=timezone.utc),
                bad, offline=True, same_day_finals=set())
            self.assertEqual(states[0]["status"], "unavailable")
            self.assertIn("player_game_logs row 0 field ast", states[0]["error"])
            state = import_integrity.load_state(db, "archive:2027")
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["last_error_code"], "invalid_archive_count")
            self.assertTrue(state["retry_pending"])
            observation = fc.load_observation(db, "archive:2027")
            self.assertEqual(observation["status"], "failed")
            details = json.loads(observation["details"])
            self.assertEqual(details.get("errorCode"), "invalid_archive_count")
            self.assertIn("row 0 field ast", details.get("error", ""))
            self.assertFalse(fc.archive_source_settled(db, 2027))
            after = {
                (row[0], row[1]): service.unpack(row[2])
                for row in db.execute(
                    "SELECT game, player, body FROM appearances")}
            self.assertEqual(after, before)
            for body in after.values():
                self.assertEqual(body["ast"], 0)
                self.assertIsInstance(body["pts"], int)

    def test_historical_closing_extraction_reports_structured_identity_failure(self):
        with _tempdir() as tmp:
            root = Path(tmp)
            db = self._connect(tmp, "closing.db")
            malformed = root / "malformed"
            rows = _two_player_rows()
            rows[0]["game_id"] = None
            _write_table(malformed, "player_game_logs", rows)
            result = service.backfill_closing_evidence(
                db, seasons=[2027], archive_dir=malformed,
                now=datetime(2026, 12, 3, 12, tzinfo=timezone.utc),
                offline=True)
            entry = result["seasons"][0]
            self.assertEqual(entry["status"], "unavailable")
            self.assertIn("player_game_logs row 0 field game_id",
                          entry["error"])
            self.assertNotIn("AttributeError", entry["error"])

    def test_official_final_writer_rejects_malformed_status_and_bad_counts(self):
        with _tempdir() as tmp:
            db = self._connect(tmp, "official.db")
            now = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)
            with self.assertRaises(fc.FinalCoverageError) as raised:
                fc.apply_official_final(
                    db, dict(MATCH_SCHEDULE),
                    _payload(game_id="g1", home_players=[_played("p1")],
                             game_status=3.9), now)
            self.assertEqual(raised.exception.code, "invalid_final_identity")
            self.assertIsNone(fc.load_coverage(db, "g1"))
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM appearances").fetchone()[0], 0)

            result = fc.catch_up_finals(
                db, [dict(MATCH_SCHEDULE)], now,
                fetch=lambda game: _payload(
                    game_id="g1", away_players=[_dnp("p2")],
                    home_players=[_played("p1", assists=4.9)]))
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["missing"][0]["reason"],
                             "corrupt_player_evidence")
            self.assertEqual(result["missing"][0]["stage"], "ingest")
            cov = fc.load_coverage(db, "g1")
            self.assertEqual(cov["verified_final"], 0)
            self.assertNotEqual(cov["coverage_status"], "complete")
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM appearances WHERE game='g1'").fetchone()[0], 0)
            self.assertEqual(fc.load_backlog(db, "g1")["state"], "pending")

            good = fc.catch_up_finals(
                db, [dict(MATCH_SCHEDULE)], now.replace(hour=13),
                fetch=lambda game: _payload(
                    game_id="g1",
                    home_players=_official_players(
                        "p1", first_minutes="PT30M12.5S",
                        others=("p3", "p4", "p5", "p6", "p7")),
                    away_players=_official_players(
                        "p2", others=("p8", "p9", "p10", "p11", "p12"))))
            self.assertEqual(good["status"], "ok")
            cov = fc.load_coverage(db, "g1")
            self.assertEqual(cov["verified_final"], 1)
            self.assertEqual(cov["coverage_status"], "complete")
            stored = service.unpack(db.execute(
                "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
            ).fetchone()[0])
            self.assertEqual(stored["pts"], 10)
            self.assertIsInstance(stored["pts"], int)
            classification = re.classify_result(stored,
                                                scoring_weights={"pts": 1.0})
            self.assertEqual(classification["resultState"], "verified_played")
            self.assertEqual(classification["scoring"]["authoritativeFpts"], 10.0)

            corrupt = fc.catch_up_finals(
                db, [dict(MATCH_SCHEDULE)], now.replace(hour=14),
                fetch=lambda game: _payload(
                    game_id="g1",
                    home_players=_official_players(
                        "p1", first_overrides={"assists": 4.9},
                        others=("p3", "p4", "p5", "p6", "p7")),
                    away_players=_official_players(
                        "p2", others=("p8", "p9", "p10", "p11", "p12"))))
            self.assertEqual(corrupt["status"], "partial")
            self.assertEqual(corrupt["missing"][0]["reason"],
                             "corrupt_player_evidence")
            stored_after = service.unpack(db.execute(
                "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
            ).fetchone()[0])
            self.assertEqual(stored_after, stored)
            self.assertEqual(stored_after["ast"], 2)
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM appearances WHERE game='g1'").fetchone()[0],
                12)


# Archive row conflicts

SEASON = 2027
BOX_FIELDS = ("tov", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
              "oreb", "dreb", "ast", "stl", "blk", "pf")
ARCHIVE_CONFLICT_CUTOFF = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def _conflict_player_row(game, player, team, opponent, day, *, minutes=48.0, **values):
    row = {"game_id": game, "player_id": player, "team_id": team,
           "game_date": day, "opp_team_id": opponent, "min": minutes}
    row.update({field: 0 for field in BOX_FIELDS})
    row.update(values)
    return row


def _conflict_team_row(game, team, opponent, day, *, pace=100.0, tov=12.0, off=110.0,
              dfn=108.0, poss=100.0, fga=45.0, fgm=20.0, fta=10.0, **values):
    row = {"game_id": game, "team_id": team, "opp_team_id": opponent,
           "game_date": day, "pace": pace, "off_rating": off,
           "def_rating": dfn, "poss": poss, "fga": fga, "fgm": fgm,
           "fta": fta, "tov": tov}
    row.update(values)
    return row


def _team_pair(game, day, home="1", away="2", *, home_overrides=None,
               away_overrides=None):
    return [
        _conflict_team_row(game, home, away, day, off=110.0, dfn=108.0,
                  **(home_overrides or {})),
        _conflict_team_row(game, away, home, day, off=108.0, dfn=110.0,
                  **(away_overrides or {})),
    ]


def _events(game, home="1", away="2", *, p1_pts=2):
    common = {"game_id": game, "home_team_id": home, "away_team_id": away,
              "matches_box_score": True, "description": "", "sub_type": None,
              "is_field_goal": False, "shot_value": None, "person_id": None,
              "shot_result": None, "pts": 0}
    return [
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
         "time": 2600.0, "home_score": p1_pts, "away_score": 0,
         "action_type": "Made Shot", "person_id": "p1",
         "shot_result": "Made", "shot_value": 2, "pts": p1_pts,
         "is_field_goal": True},
        {**common, "action_id": 7, "action_number": 7, "period": 4,
         "time": 2880.0, "home_score": p1_pts, "away_score": 0,
         "action_type": "period"},
    ]


def _rotations(game, *, p1_minutes=48.0, p2_minutes=48.0, players=None):
    minutes = {"p1": p1_minutes, "p2": p2_minutes}
    players = players or ("p1", "p3", "p4", "p5", "p6",
                          "p2", "p7", "p8", "p9", "p10")
    return [
        {"game_id": game, "player_id": player, "in_time": 0.0,
         "out_time": minutes.get(player, 48.0) * 60.0,
         "matches_box_score": True}
        for player in players
    ]


def _standard_game(game, day, home="1", away="2", *, p1_ast=0):
    players = [
        _conflict_player_row(game, "p1", home, away, day, pts=2, fgm=1, fga=1,
                    oreb=1, ast=p1_ast),
        _conflict_player_row(game, "p3", home, away, day, minutes=48.0),
        _conflict_player_row(game, "p4", home, away, day, minutes=48.0),
        _conflict_player_row(game, "p5", home, away, day, minutes=48.0),
        _conflict_player_row(game, "p6", home, away, day, minutes=48.0),
        _conflict_player_row(game, "p2", away, home, day, minutes=48.0),
        _conflict_player_row(game, "p7", away, home, day, minutes=48.0),
        _conflict_player_row(game, "p8", away, home, day, minutes=48.0),
        _conflict_player_row(game, "p9", away, home, day, minutes=48.0),
        _conflict_player_row(game, "p10", away, home, day, minutes=48.0),
    ]
    return {"players": players, "teams": _team_pair(game, day, home, away),
            "events": _events(game, home, away),
            "rotations": _rotations(game)}


def _write_tables(directory, season, tables):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for table, rows in tables.items():
        if not rows:
            continue
        pq.write_table(pa.Table.from_pylist(rows),
                       directory / f"fantasy-{table}-{season}.parquet")
    return directory


def _conflict_archive_paths(directory, season):
    directory = Path(directory)
    return {table: directory / f"fantasy-{table}-{season}.parquet"
            for table in sources.TABLES
            if (directory / f"fantasy-{table}-{season}.parquet").is_file()}


def _load_conflict_archive(directory, cutoff=ARCHIVE_CONFLICT_CUTOFF, same_day_finals=(), season=SEASON):
    return sources.load_archive(
        _conflict_archive_paths(directory, season), cutoff, set(same_day_finals),
        return_evidence=True, return_diagnostics=True)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _rejected_view(diagnostics):
    return {"rejected": diagnostics["rejected"],
            "blockedGames": diagnostics["blockedGames"]}


class ArchivePlayerConflictTest(unittest.TestCase):
    def _duplicate_fixture(self, directory, first_ast=0, second_ast=7,
                           order="zero_first", **second_values):
        day = date(2026, 12, 1)
        game = "0022600001"
        first = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                            oreb=1, ast=first_ast)
        second = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                             oreb=1, ast=second_ast, **second_values)
        opponent = _conflict_player_row(game, "p2", "2", "1", day, minutes=43.0)
        players = ([first, second, opponent] if order == "zero_first"
                   else [second, first, opponent])
        return _write_tables(directory, SEASON, {"player_game_logs": players})

    def test_player_duplicate_conflict_same_diagnosis_both_orders(self):
        results = {}
        with TemporaryDirectory() as tmp:
            for order in ("zero_first", "seven_first"):
                directory = self._duplicate_fixture(
                    Path(tmp) / order, order=order)
                rows, _injuries, teams, evidence, diagnostics = _load_conflict_archive(directory)
                results[order] = {
                    "players": {r["player"]: r["ast"] for r in rows},
                    "teams": teams, "evidence": evidence,
                    "diagnostics": _rejected_view(diagnostics),
                }
        self.assertEqual(results["zero_first"]["diagnostics"],
                         results["seven_first"]["diagnostics"])
        rejected = results["zero_first"]["diagnostics"]["rejected"]
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry["code"], "conflicting_archive_player_rows")
        self.assertEqual(entry["partition"], "player_game_logs")
        self.assertEqual(entry["game"], "0022600001")
        self.assertEqual(entry["player"], "p1")
        self.assertEqual(entry["fields"], ["ast"])
        self.assertEqual(entry["values"], {"ast": ["0", "7"]})
        self.assertEqual(entry["copies"], 2)
        self.assertEqual(results["zero_first"]["diagnostics"]["blockedGames"],
                         ["0022600001"])
        for order in ("zero_first", "seven_first"):
            self.assertEqual(results[order]["players"], {"p2": 0})
            self.assertEqual(results[order]["teams"], [])
            self.assertEqual(results[order]["evidence"], [])
        self.assertEqual(_canonical(results["zero_first"]["diagnostics"]),
                         _canonical(results["seven_first"]["diagnostics"]))

    def test_player_equivalent_repeats_collapse_without_diagnostics(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        base = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                           oreb=1, ast=4)
        opponent = _conflict_player_row(game, "p2", "2", "1", day, minutes=43.0)
        with TemporaryDirectory() as tmp:
            single = _write_tables(Path(tmp) / "single", SEASON, {
                "player_game_logs": [base, opponent]})
            repeated = _write_tables(Path(tmp) / "repeat", SEASON, {
                "player_game_logs": [copy.deepcopy(base), copy.deepcopy(base),
                                     opponent]})
            reversed_repeat = _write_tables(Path(tmp) / "reversed", SEASON, {
                "player_game_logs": [base, copy.deepcopy(base),
                                     copy.deepcopy(opponent)]})
            base_loaded = _load_conflict_archive(single)
            for directory in (repeated, reversed_repeat):
                rows, _injuries, _teams, _evidence, diagnostics = _load_conflict_archive(directory)
                self.assertEqual(diagnostics["rejected"], [])
                self.assertEqual(diagnostics["blockedGames"], [])
                self.assertEqual(len(rows), 2)
                self.assertEqual(_canonical(rows), _canonical(base_loaded[0]))
                self.assertEqual(
                    final_coverage.archive_source_revision(
                        SEASON, rows, [], [])[1],
                    final_coverage.archive_source_revision(
                        SEASON, base_loaded[0], [], [])[1])

    def test_player_malformed_duplicate_reaches_diagnostics(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        for label, bad in (("null_ast", {"ast": None}),
                           ("zero_minutes", {"min": 0.0})):
            with self.subTest(label), TemporaryDirectory() as tmp:
                values = {"pts": 2, "fgm": 1, "fga": 1, "oreb": 1, "ast": 3}
                values.update(bad)
                valid = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                    fga=1, oreb=1, ast=3)
                malformed = _conflict_player_row(game, "p1", "1", "2", day, **values)
                opponent = _conflict_player_row(game, "p2", "2", "1", day, minutes=43.0)
                directories = [
                    _write_tables(Path(tmp) / "valid_first", SEASON, {
                        "player_game_logs": [valid, malformed, opponent]}),
                    _write_tables(Path(tmp) / "bad_first", SEASON, {
                        "player_game_logs": [malformed, valid, opponent]}),
                ]
                results = []
                for directory in directories:
                    rows, _injuries, _teams, evidence, diagnostics = _load_conflict_archive(directory)
                    results.append((rows, evidence, _rejected_view(diagnostics)))
                self.assertEqual(_canonical(results[0][2]), _canonical(results[1][2]))
                rejected = results[0][2]["rejected"]
                self.assertEqual(len(rejected), 1)
                entry = rejected[0]
                self.assertEqual(entry["code"], "malformed_archive_player_row")
                self.assertEqual(entry["partition"], "player_game_logs")
                self.assertEqual(entry["game"], game)
                self.assertEqual(entry["player"], "p1")
                self.assertTrue(entry["duplicate"])
                self.assertIn("ast" if label == "null_ast" else "min",
                              entry["fields"])
                self.assertEqual(results[0][2]["blockedGames"], [game])
                self.assertEqual([r["player"] for r in results[0][0]], ["p2"])
                self.assertEqual(results[0][1], [])

    def test_player_duplicate_disagreements_on_participation_team_and_opponent(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        cases = (
            ("participation_minutes", {"min": 43.0}, ["min"]),
            ("team_identity", {"team_id": "3"}, ["team"]),
            ("opponent_identity", {"opp_team_id": "3"}, ["opponent"]),
        )
        for label, second_values, expected_fields in cases:
            with self.subTest(label), TemporaryDirectory() as tmp:
                first = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                    fga=1, oreb=1, ast=0)
                second = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                     fga=1, oreb=1, ast=0, **second_values)
                directory = _write_tables(Path(tmp), SEASON, {
                    "player_game_logs": [first, second]})
                rows, _injuries, _teams, _evidence, diagnostics = _load_conflict_archive(directory)
                self.assertEqual(rows, [])
                self.assertEqual(len(diagnostics["rejected"]), 1)
                entry = diagnostics["rejected"][0]
                self.assertEqual(entry["code"], "conflicting_archive_player_rows")
                self.assertEqual(entry["fields"], expected_fields)
                self.assertEqual(diagnostics["blockedGames"], [game])


class ArchiveTeamConflictTest(unittest.TestCase):
    def _team_fixture(self, directory, *, conflict_order="100_first",
                      extra_game=True):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        players = [
            _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1, oreb=1),
            _conflict_player_row(game, "p2", "2", "1", day, minutes=43.0),
        ]
        teams100 = _conflict_team_row(game, "1", "2", day, pace=100.0, tov=10.0)
        teams90 = _conflict_team_row(game, "1", "2", day, pace=90.0, tov=20.0)
        opponent = _conflict_team_row(game, "2", "1", day, pace=100.0, tov=10.0,
                             off=108.0, dfn=110.0)
        team_rows = ([teams100, teams90, opponent]
                     if conflict_order == "100_first"
                     else [teams90, teams100, opponent])
        if extra_game:
            standard = _standard_game(other, day)
            players.extend(standard["players"])
            team_rows.extend(standard["teams"])
        return _write_tables(directory, SEASON, {
            "player_game_logs": players, "team_game_logs": team_rows})

    def test_team_duplicate_conflict_both_orders_withholds_pair(self):
        results = {}
        with TemporaryDirectory() as tmp:
            for order in ("100_first", "90_first"):
                directory = self._team_fixture(Path(tmp) / order,
                                               conflict_order=order)
                rows, _injuries, teams, _evidence, diagnostics = _load_conflict_archive(directory)
                results[order] = {
                    "players": sorted(r["player"] for r in rows),
                    "teams": teams,
                    "diagnostics": _rejected_view(diagnostics),
                }
        self.assertEqual(_canonical(results["100_first"]["diagnostics"]),
                         _canonical(results["90_first"]["diagnostics"]))
        rejected = results["100_first"]["diagnostics"]["rejected"]
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry["code"], "conflicting_archive_team_rows")
        self.assertEqual(entry["partition"], "team_game_logs")
        self.assertEqual(entry["game"], "0022600001")
        self.assertEqual(entry["team"], "1")
        self.assertEqual(entry["fields"], ["pace", "tov"])
        self.assertEqual(entry["values"], {"pace": ["100.0", "90.0"],
                                           "tov": ["10", "20"]})
        self.assertEqual(entry["copies"], 2)
        self.assertEqual(results["100_first"]["diagnostics"]["blockedGames"],
                         ["0022600001"])
        for order in ("100_first", "90_first"):
            compact = results[order]["teams"]
            self.assertEqual([(r["game"], r["team"]) for r in compact],
                             [("0022600002", "1"), ("0022600002", "2")])
            for row in compact:
                self.assertEqual(row["opp_tov_per100"], 12.0)
                self.assertEqual(row["opp_misses_per100"], 25.0)
                self.assertEqual(row["opp_fta_per100"], 10.0)
        self.assertEqual(sorted(results["100_first"]["players"]),
                         sorted(["p1", "p1", "p2", "p2",
                                 "p3", "p4", "p5", "p6",
                                 "p7", "p8", "p9", "p10"]))

    def test_team_exact_duplicates_collapse_without_diagnostics(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        players = [
            _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1, oreb=1),
            _conflict_player_row(game, "p2", "2", "1", day, minutes=43.0),
        ]
        pair = _team_pair(game, day)
        with TemporaryDirectory() as tmp:
            single = _write_tables(Path(tmp) / "single", SEASON, {
                "player_game_logs": players, "team_game_logs": pair})
            repeated = _write_tables(Path(tmp) / "repeat", SEASON, {
                "player_game_logs": players,
                "team_game_logs": [copy.deepcopy(pair[0]),
                                   copy.deepcopy(pair[0]), pair[1]]})
            base_loaded = _load_conflict_archive(single)
            for directory in (single, repeated):
                rows, _injuries, teams, _evidence, diagnostics = _load_conflict_archive(directory)
                self.assertEqual(diagnostics["rejected"], [])
                self.assertEqual(diagnostics["blockedGames"], [])
                self.assertEqual(len(teams), 2)
                self.assertEqual(_canonical(teams),
                                 _canonical(base_loaded[2]))
                self.assertEqual(_canonical(rows),
                                 _canonical(base_loaded[0]))

    def test_team_malformed_duplicate_is_diagnosed(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        players = [
            _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1, oreb=1),
            _conflict_player_row(game, "p2", "2", "1", day, minutes=43.0),
        ]
        valid = _conflict_team_row(game, "1", "2", day)
        malformed = _conflict_team_row(game, "1", "2", day, pace=None)
        opponent = _conflict_team_row(game, "2", "1", day, off=108.0, dfn=110.0)
        with TemporaryDirectory() as tmp:
            directory = _write_tables(Path(tmp), SEASON, {
                "player_game_logs": players,
                "team_game_logs": [valid, malformed, opponent]})
            _rows, _injuries, teams, _evidence, diagnostics = _load_conflict_archive(directory)
        self.assertEqual(teams, [])
        self.assertEqual(len(diagnostics["rejected"]), 1)
        entry = diagnostics["rejected"][0]
        self.assertEqual(entry["code"], "malformed_archive_team_row")
        self.assertEqual(entry["partition"], "team_game_logs")
        self.assertEqual(entry["game"], game)
        self.assertEqual(entry["team"], "1")
        self.assertTrue(entry["duplicate"])
        self.assertIn("pace", entry["fields"])
        self.assertEqual(diagnostics["blockedGames"], [game])

    def test_team_pair_reciprocal_opponents_and_shared_date_validation(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        players = [
            _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1, oreb=1),
            _conflict_player_row(game, "p2", "2", "1", day, minutes=43.0),
        ]
        with TemporaryDirectory() as tmp:
            reciprocal = _write_tables(Path(tmp) / "reciprocal", SEASON, {
                "player_game_logs": players,
                "team_game_logs": [
                    _conflict_team_row(game, "1", "2", day),
                    _conflict_team_row(game, "2", "3", day, off=108.0, dfn=110.0)]})
            _rows, _injuries, teams, _evidence, diagnostics = _load_conflict_archive(reciprocal)
            self.assertEqual(teams, [])
            self.assertEqual(len(diagnostics["rejected"]), 1)
            entry = diagnostics["rejected"][0]
            self.assertEqual(entry["code"], "opponent_not_reciprocal")
            self.assertEqual(entry["partition"], "team_game_logs")
            self.assertEqual(entry["game"], game)
            self.assertEqual(entry["team"], "1")
            self.assertEqual(entry["opponent"], "2")
            self.assertEqual(entry["opponentOpponent"], "3")
            self.assertEqual(diagnostics["blockedGames"], [game])
            dated = _write_tables(Path(tmp) / "dated", SEASON, {
                "player_game_logs": players,
                "team_game_logs": [
                    _conflict_team_row(game, "1", "2", day),
                    _conflict_team_row(game, "2", "1", date(2026, 12, 2),
                              off=108.0, dfn=110.0)]})
            rows, _injuries, teams, evidence, diagnostics = _load_conflict_archive(dated)
            self.assertEqual(teams, [])
            self.assertEqual(rows, [])
            self.assertEqual(evidence, [])
            self.assertEqual(len(diagnostics["rejected"]), 1)
            entry = diagnostics["rejected"][0]
            self.assertEqual(entry["code"], "conflicting_archive_game_date")
            self.assertEqual(entry["game"], game)
            self.assertEqual(entry["partitions"],
                             ["player_game_logs", "team_game_logs"])
            self.assertEqual(entry["dates"], ["2026-12-01", "2026-12-02"])
            self.assertEqual(diagnostics["blockedGames"], [game])


class ArchiveGameDateConflictTest(unittest.TestCase):
    def _date_conflict_fixture(self, directory, *, order="dec1_first",
                               first_day=date(2026, 12, 1),
                               second_day=date(2026, 12, 2), with_events=True):
        game, other = "0022600001", "0022600002"
        first = _conflict_player_row(game, "p1", "1", "2", first_day, pts=2, fgm=1,
                            fga=1, oreb=1)
        second = _conflict_player_row(game, "p2", "2", "1", second_day, minutes=43.0)
        unaffected = _standard_game(other, first_day)
        players = ([first, second] if order == "dec1_first" else [second, first])
        players.extend(unaffected["players"])
        teams = _team_pair(game, first_day) + unaffected["teams"]
        events = list(unaffected["events"])
        rotations = list(unaffected["rotations"])
        if with_events:
            events = _events(game) + events
            rotations = _rotations(game, players=("p1", "p2")) + rotations
        status = [{"game_id": game, "player_id": "p3", "team_id": "1",
                   "played": False, "starter": False, "status": "Out",
                   "reason": "Injury", "in_box_score": True}]
        return _write_tables(directory, SEASON, {
            "player_game_logs": players, "team_game_logs": teams,
            "game_events": events, "game_rotations": rotations,
            "player_game_status": status})

    def test_game_date_conflict_withholds_game_evidence_both_orders(self):
        results = {}
        with TemporaryDirectory() as tmp:
            for order in ("dec1_first", "dec2_first"):
                directory = self._date_conflict_fixture(Path(tmp) / order,
                                                        order=order)
                rows, _injuries, teams, evidence, diagnostics = _load_conflict_archive(directory)
                results[order] = {
                    "players": [(r["game"], r["player"], r["date"]) for r in rows],
                    "teams": [(r["game"], r["team"], r["date"]) for r in teams],
                    "evidence": [(e["game"], e["date"]) for e in evidence],
                    "diagnostics": _rejected_view(diagnostics),
                }
        self.assertEqual(_canonical(results["dec1_first"]["diagnostics"]),
                         _canonical(results["dec2_first"]["diagnostics"]))
        rejected = results["dec1_first"]["diagnostics"]["rejected"]
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry["code"], "conflicting_archive_game_date")
        self.assertEqual(entry["game"], "0022600001")
        self.assertEqual(entry["partition"], "player_game_logs")
        self.assertEqual(entry["partitions"],
                         ["player_game_logs", "team_game_logs"])
        self.assertEqual(entry["dates"], ["2026-12-01", "2026-12-02"])
        self.assertEqual(entry["playerDates"], ["2026-12-01", "2026-12-02"])
        self.assertEqual(entry["teamDates"], ["2026-12-01"])
        self.assertEqual(results["dec1_first"]["diagnostics"]["blockedGames"],
                         ["0022600001"])
        unaffected_players = sorted(
            ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10"))
        for order in ("dec1_first", "dec2_first"):
            self.assertEqual(results[order]["players"], [
                ("0022600002", player, "2026-12-01")
                for player in unaffected_players])
            self.assertEqual([item[:2] for item in results[order]["teams"]],
                             [("0022600002", "1"), ("0022600002", "2")])
            self.assertEqual(results[order]["evidence"],
                             [("0022600002", "2026-12-01")])

    def test_game_date_conflict_straddling_cutoff_is_not_hidden(self):
        cutoff = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
        results = {}
        with TemporaryDirectory() as tmp:
            for order in ("dec1_first", "dec2_first"):
                directory = self._date_conflict_fixture(
                    Path(tmp) / order, order=order,
                    first_day=date(2026, 12, 2),
                    second_day=date(2026, 12, 4), with_events=False)
                rows, _injuries, teams, evidence, diagnostics = _load_conflict_archive(
                    directory, cutoff=cutoff)
                results[order] = {
                    "players": [(r["game"], r["player"], r["date"]) for r in rows],
                    "teams": [(r["game"], r["team"]) for r in teams],
                    "evidence": [(e["game"], e["date"]) for e in evidence],
                    "diagnostics": _rejected_view(diagnostics),
                }
        self.assertEqual(_canonical(results["dec1_first"]["diagnostics"]),
                         _canonical(results["dec2_first"]["diagnostics"]))
        entry = results["dec1_first"]["diagnostics"]["rejected"][0]
        self.assertEqual(entry["code"], "conflicting_archive_game_date")
        self.assertEqual(entry["dates"], ["2026-12-02", "2026-12-04"])
        self.assertEqual(results["dec1_first"]["diagnostics"]["blockedGames"],
                         ["0022600001"])
        unaffected_players = sorted(
            ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10"))
        for order in ("dec1_first", "dec2_first"):
            self.assertEqual(results[order]["players"], [
                ("0022600002", player, "2026-12-02")
                for player in unaffected_players])
            self.assertEqual([team for _game, team in results[order]["teams"]],
                             ["1", "2"])
            self.assertTrue(all(game == "0022600002"
                                for game, _date in results[order]["evidence"]))
            self.assertTrue(all(date == "2026-12-02"
                                for _game, date in results[order]["evidence"]))


class ArchiveImportServiceIntegrationTest(unittest.TestCase):
    def _import(self, db, archive, now):
        reports, states = service._import_archive(
            db, (SEASON,), now, archive, False, set())
        db.commit()
        return reports, states

    def _write_games(self, archive, games):
        players, teams, events, rotations, status = [], [], [], [], []
        for game, spec in games.items():
            players.extend(spec["players"])
            teams.extend(spec["teams"])
            events.extend(spec.get("events", []))
            rotations.extend(spec.get("rotations", []))
            status.extend(spec.get("status", []))
        return _write_tables(archive, SEASON, {
            "player_game_logs": players, "team_game_logs": teams,
            "game_events": events, "game_rotations": rotations,
            "player_game_status": status})

    def test_player_conflict_partial_import_preserves_prior_evidence(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        prior_games = {"0022600001": _standard_game(game, day),
                       "0022600002": _standard_game(other, day)}
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", prior_games)
            db = service.connect(tmp / "player-conflict.db")
            try:
                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                t2 = datetime(2026, 12, 2, 12, 10, tzinfo=timezone.utc)
                _, states = self._import(db, archive, t1)
                self.assertEqual(states[0]["status"], "ok")
                prior_body = db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0]
                prior_known_from = db.execute(
                    "SELECT known_from FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0]
                prior_revisions = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game=? AND player='p1'", (game,)).fetchone()[0]
                prior_coverage = final_coverage.load_coverage(db, game)
                self.assertEqual(prior_coverage["coverage_status"], "complete")
                self.assertEqual(service.unpack(prior_body)["ast"], 0)
                prior_closing = db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0]

                conflict = copy.deepcopy(prior_games)
                first = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                    fga=1, oreb=1, ast=0)
                second = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                     fga=1, oreb=1, ast=7)
                conflict[game]["players"] = [first, second] + \
                    conflict[game]["players"][1:]
                self._write_games(archive, conflict)
                _, states = self._import(db, archive, t2)
                self.assertEqual(states[0]["status"], "partial")
                self.assertEqual(states[0]["diagnostics"]["blockedGames"], [game])
                self.assertEqual(states[0]["diagnostics"]["rejected"][0]["code"],
                                 "conflicting_archive_player_rows")

                state = import_integrity.load_state(db, "archive:2027")
                self.assertEqual(state["status"], "partial")
                self.assertTrue(state["retry_pending"])
                self.assertEqual(
                    state["metadata"]["diagnostics"]["rejected"][0]["player"], "p1")
                audit = service.import_integrity_audit(db)
                unit_state = next(item for item in audit["state"]
                                  if item["unit_id"] == "archive:2027")
                self.assertEqual(unit_state["status"], "partial")
                self.assertIn("diagnostics", unit_state["metadata"])

                observation = final_coverage.load_observation(db, "archive:2027")
                self.assertEqual(observation["status"], "partial")
                details = json.loads(observation["details"])
                self.assertEqual(details["blockedGames"], [game])
                self.assertEqual(details["rejected"][0]["partition"],
                                 "player_game_logs")
                self.assertEqual(details["rejected"][0]["fields"], ["ast"])
                final_audit = service.final_coverage_audit(db)
                self.assertGreaterEqual(
                    final_audit["observations"]["byStatus"].get("partial", 0), 1)

                # Previously accepted evidence and coverage are untouched.
                self.assertEqual(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0], prior_body)
                self.assertEqual(db.execute(
                    "SELECT known_from FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0], prior_known_from)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions "
                    "WHERE game=? AND player='p1'", (game,)).fetchone()[0],
                    prior_revisions)
                self.assertEqual(final_coverage.load_coverage(db, game),
                                 prior_coverage)
                self.assertEqual(final_coverage.load_coverage(
                    db, other)["coverage_status"], "complete")
                self.assertEqual(db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0], prior_closing)
            finally:
                db.close()

    def test_conflict_fresh_import_withholds_disputed_game_but_imports_unrelated(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        games = {"0022600001": _standard_game(game, day),
                 "0022600002": _standard_game(other, day)}
        first = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                            oreb=1, ast=0)
        second = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                             oreb=1, ast=7)
        games[game]["players"] = [first, second] + games[game]["players"][1:]
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", games)
            db = service.connect(tmp / "fresh-conflict.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = self._import(db, archive, now)
                self.assertEqual(states[0]["status"], "partial")
                self.assertEqual(states[0]["rows"], 19)
                self.assertEqual(states[0]["diagnostics"]["blockedGames"], [game])
                self.assertIsNone(final_coverage.load_coverage(db, game))
                other_cov = final_coverage.load_coverage(db, other)
                self.assertEqual(other_cov["coverage_status"], "complete")
                self.assertEqual(other_cov["verified_final"], 1)
                players = sorted(
                    player for (player,) in db.execute(
                        "SELECT player FROM appearances WHERE game=?", (game,)))
                self.assertEqual(players, sorted(
                    ("p2", "p3", "p4", "p5", "p6",
                     "p7", "p8", "p9", "p10")))
                self.assertEqual(sorted(
                    player for (player,) in db.execute(
                        "SELECT player FROM appearances WHERE game=?", (other,))),
                    sorted(("p1", "p2", "p3", "p4", "p5",
                            "p6", "p7", "p8", "p9", "p10")))
                closing_games = [row[0] for row in db.execute(
                    "SELECT game FROM closing_evidence")]
                self.assertNotIn(game, closing_games)
                self.assertIn(other, closing_games)
                observation = final_coverage.load_observation(db, "archive:2027")
                self.assertEqual(observation["status"], "partial")
                self.assertEqual(json.loads(observation["details"])["blockedGames"],
                                 [game])
                self.assertFalse(final_coverage.archive_source_settled(
                    db, str(SEASON)))
            finally:
                db.close()

    def test_team_conflict_service_preserves_prior_and_partial_policy(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        prior_games = {"0022600001": _standard_game(game, day),
                       "0022600002": _standard_game(other, day)}
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", prior_games)
            db = service.connect(tmp / "team-conflict.db")
            try:
                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                t2 = datetime(2026, 12, 2, 12, 10, tzinfo=timezone.utc)
                _, states = self._import(db, archive, t1)
                self.assertEqual(states[0]["status"], "ok")
                prior_team_bodies = {
                    team: db.execute(
                        "SELECT body FROM team_games WHERE game=? AND team=?",
                        (game, team)).fetchone()[0]
                    for team in ("1", "2")}
                prior_team_revisions = db.execute(
                    "SELECT COUNT(*) FROM team_game_revisions WHERE game=?",
                    (game,)).fetchone()[0]
                prior_coverage = final_coverage.load_coverage(db, game)

                conflict = copy.deepcopy(prior_games)
                conflict[game]["teams"] = [
                    _conflict_team_row(game, "1", "2", day, pace=100.0, tov=10.0),
                    _conflict_team_row(game, "1", "2", day, pace=90.0, tov=20.0),
                    _conflict_team_row(game, "2", "1", day, pace=100.0, tov=10.0,
                              off=108.0, dfn=110.0),
                ]
                self._write_games(archive, conflict)
                _, states = self._import(db, archive, t2)
                self.assertEqual(states[0]["status"], "partial")
                rejected = states[0]["diagnostics"]["rejected"]
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected[0]["code"],
                                 "conflicting_archive_team_rows")
                self.assertEqual(rejected[0]["partition"], "team_game_logs")
                self.assertEqual(rejected[0]["team"], "1")
                self.assertEqual(rejected[0]["fields"], ["pace", "tov"])
                self.assertEqual(states[0]["diagnostics"]["blockedGames"], [game])
                for team in ("1", "2"):
                    self.assertEqual(db.execute(
                        "SELECT body FROM team_games WHERE game=? AND team=?",
                        (game, team)).fetchone()[0],
                        prior_team_bodies[team])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_game_revisions WHERE game=?",
                    (game,)).fetchone()[0], prior_team_revisions)
                self.assertEqual(final_coverage.load_coverage(db, game),
                                 prior_coverage)
                self.assertEqual(final_coverage.load_coverage(
                    db, other)["coverage_status"], "complete")
                observation = final_coverage.load_observation(db, "archive:2027")
                self.assertEqual(observation["status"], "partial")
                details = json.loads(observation["details"])
                self.assertEqual(details["rejected"][0]["partition"],
                                 "team_game_logs")
                self.assertEqual(details["blockedGames"], [game])
            finally:
                db.close()

    def test_team_conflict_fresh_import_withholds_pair_and_certification(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        games = {"0022600001": _standard_game(game, day),
                 "0022600002": _standard_game(other, day)}
        games[game]["teams"] = [
            _conflict_team_row(game, "1", "2", day, pace=100.0, tov=10.0),
            _conflict_team_row(game, "1", "2", day, pace=90.0, tov=20.0),
            _conflict_team_row(game, "2", "1", day, pace=100.0, tov=10.0,
                      off=108.0, dfn=110.0),
        ]
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", games)
            db = service.connect(tmp / "team-fresh.db")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _, states = self._import(db, archive, now)
                self.assertEqual(states[0]["status"], "partial")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games WHERE game=?",
                    (game,)).fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games WHERE game=?",
                    (other,)).fetchone()[0], 2)
                self.assertIsNone(final_coverage.load_coverage(db, game))
                self.assertEqual(final_coverage.load_coverage(
                    db, other)["coverage_status"], "complete")
                self.assertEqual(json.loads(final_coverage.load_observation(
                    db, "archive:2027")["details"])["blockedGames"], [game])
            finally:
                db.close()

    def test_game_date_conflict_service_withholds_all_game_evidence(self):
        day = date(2026, 12, 1)
        game, other = "0022600001", "0022600002"
        unaffected = _standard_game(other, day)
        status = [{"game_id": game, "player_id": "p3", "team_id": "1",
                   "played": False, "starter": False, "status": "Out",
                   "reason": "Injury", "in_box_score": True}]
        games = {
            game: {
                "players": [
                    _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1,
                                fga=1, oreb=1),
                    _conflict_player_row(game, "p2", "2", "1", date(2026, 12, 2),
                                minutes=43.0)],
                "teams": _team_pair(game, day),
                "events": _events(game),
                "rotations": _rotations(game, players=("p1", "p2")),
                "status": status,
            },
            other: unaffected,
        }
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = self._write_games(tmp / "archive", games)
            db = service.connect(tmp / "game-date-conflict.db")
            try:
                now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                _, states = self._import(db, archive, now)
                self.assertEqual(states[0]["status"], "partial")
                rejected = states[0]["diagnostics"]["rejected"]
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected[0]["code"],
                                 "conflicting_archive_game_date")
                self.assertEqual(rejected[0]["game"], game)
                self.assertEqual(rejected[0]["dates"],
                                 ["2026-12-01", "2026-12-02"])
                self.assertEqual(states[0]["diagnostics"]["blockedGames"], [game])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances WHERE game=?",
                    (game,)).fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games WHERE game=?",
                    (game,)).fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0], 0)
                self.assertIsNone(final_coverage.load_coverage(db, game))
                other_rows = db.execute(
                    "SELECT player, date FROM appearances WHERE game=? "
                    "ORDER BY player", (other,)).fetchall()
                self.assertEqual(other_rows, [
                    (player, "2026-12-01") for player in sorted(
                        ("p1", "p2", "p3", "p4", "p5",
                         "p6", "p7", "p8", "p9", "p10"))])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM team_games WHERE game=?",
                    (other,)).fetchone()[0], 2)
                other_cov = final_coverage.load_coverage(db, other)
                self.assertEqual(other_cov["coverage_status"], "complete")
                self.assertEqual(other_cov["date"], "2026-12-01")
                other_closing = db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (other,)).fetchone()
                self.assertIsNotNone(other_closing)
                self.assertEqual(service.unpack(other_closing[0])["date"],
                                 "2026-12-01")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearances "
                    "WHERE player='p3' AND game=?", (game,)
                ).fetchone()[0], 0)
            finally:
                db.close()


class ArchiveRevisionCanonicalizationTest(unittest.TestCase):
    def _player_dict(self, game, player, ast=0):
        row = {field: 0 for field in BOX_FIELDS}
        row.update(game=game, player=player, team="1", opponent="2",
                   date="2026-12-01", min=48.0, ast=ast, status="played",
                   statusSource="player_game_logs", statusRaw="played",
                   statusCanonical="played", statusDocumented=True, tf=0, ff=0)
        return row

    def _team_dict(self, game, team, pace=100.0):
        return {"game": game, "date": "2026-12-01", "team": team,
                "pace": pace, "off_rating": 110.0, "def_rating": 108.0,
                "opp_tov_per100": 12.0, "opp_misses_per100": 25.0,
                "opp_fta_per100": 10.0}

    def test_archive_source_revision_permutations_dedup_and_nested_order(self):
        rows = [self._player_dict("0022600002", "p2"),
                self._player_dict("0022600001", "p1", ast=3)]
        teams = [self._team_dict("0022600002", "2"),
                 self._team_dict("0022600001", "1")]
        closing = [
            {"game": "0022600002", "status": "incomplete",
             "timeline": [{"t": 1, "x": 2}, {"t": 2, "x": 3}]},
            {"game": "0022600001", "status": "reconciled",
             "timeline": [{"t": 1, "x": 2}, {"t": 2, "x": 3}]},
        ]
        base = final_coverage.archive_source_revision(
            SEASON, rows, teams, closing)
        self.assertTrue(base[1].startswith(f"archive:{SEASON}:"))
        permuted = final_coverage.archive_source_revision(
            SEASON, list(reversed(rows)), list(reversed(teams)),
            list(reversed(closing)))
        self.assertEqual(permuted, base)
        deduplicated = final_coverage.archive_source_revision(
            SEASON, [rows[0], rows[0], rows[1]],
            teams + [copy.deepcopy(teams[0])],
            closing + [copy.deepcopy(closing[1])])
        self.assertEqual(deduplicated, base)
        changed_rows = copy.deepcopy(rows)
        changed_rows[1]["ast"] = 7
        self.assertNotEqual(final_coverage.archive_source_revision(
            SEASON, changed_rows, teams, closing), base)
        changed_team = copy.deepcopy(teams)
        changed_team[0]["pace"] = 99.0
        self.assertNotEqual(final_coverage.archive_source_revision(
            SEASON, rows, changed_team, closing), base)
        changed_closing = copy.deepcopy(closing)
        changed_closing[0]["status"] = "reconciled"
        self.assertNotEqual(final_coverage.archive_source_revision(
            SEASON, rows, teams, changed_closing), base)
        reobserved = copy.deepcopy(closing)
        reobserved[0]["observedAt"] = "2026-12-09T12:00:00+00:00"
        reobserved[0]["availableFrom"] = "2026-12-09T12:00:00+00:00"
        self.assertEqual(final_coverage.archive_source_revision(
            SEASON, rows, teams, reobserved), base)
        reordered_nested = copy.deepcopy(closing)
        reordered_nested[0]["timeline"] = [{"x": 2, "t": 1}, {"x": 3, "t": 2}]
        self.assertEqual(final_coverage.archive_source_revision(
            SEASON, rows, teams, reordered_nested), base)
        reversed_nested = copy.deepcopy(closing)
        reversed_nested[0]["timeline"] = [{"t": 2, "x": 3}, {"t": 1, "x": 2}]
        self.assertNotEqual(final_coverage.archive_source_revision(
            SEASON, rows, teams, reversed_nested), base)

    def test_archive_source_revision_from_load_duplicates_and_changed_value(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        p1 = _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                         oreb=1, ast=0)
        p2 = _conflict_player_row(game, "p2", "2", "1", day, minutes=43.0)
        teams = _team_pair(game, day)
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            single = self._write(tmp / "single", [p1, p2], teams)
            duplicate = self._write(tmp / "dup", [p1, copy.deepcopy(p1), p2],
                                    teams)
            reversed_rows = self._write(tmp / "rev", [p2, p1], list(reversed(teams)))
            changed = self._write(tmp / "changed", [
                _conflict_player_row(game, "p1", "1", "2", day, pts=2, fgm=1, fga=1,
                            oreb=1, ast=7), p2], teams)
            base_rows, _inj, base_teams, base_ev, _diag = _load_conflict_archive(single)
            reference = final_coverage.archive_source_revision(
                SEASON, base_rows, base_teams, base_ev)
            for directory in (duplicate, reversed_rows):
                rows, _inj, loaded_teams, evidence, diagnostics = _load_conflict_archive(directory)
                self.assertEqual(diagnostics["rejected"], [])
                self.assertEqual(final_coverage.archive_source_revision(
                    SEASON, rows, loaded_teams, evidence), reference)
            rows, _inj, loaded_teams, evidence, _diag = _load_conflict_archive(changed)
            self.assertNotEqual(final_coverage.archive_source_revision(
                SEASON, rows, loaded_teams, evidence), reference)

    def _write(self, directory, players, teams):
        return _write_tables(directory, SEASON, {
            "player_game_logs": players, "team_game_logs": teams})

    def test_observation_stable_across_next_day_permutation(self):
        day = date(2026, 12, 1)
        game = "0022600001"
        standard = _standard_game(game, day)
        players = standard["players"]
        p1 = next(row for row in players if row["player_id"] == "p1")
        p2 = next(row for row in players if row["player_id"] == "p2")
        teams = standard["teams"]
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = _write_tables(tmp / "archive", SEASON, {
                "player_game_logs": players, "team_game_logs": teams,
                "game_events": standard["events"],
                "game_rotations": standard["rotations"]})
            db = service.connect(tmp / "stable.db")
            try:
                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                t2 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
                t3 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
                _, states = service._import_archive(
                    db, (SEASON,), t1, archive, False, set())
                db.commit()
                self.assertEqual(states[0]["status"], "ok")
                first = final_coverage.load_observation(db, "archive:2027")
                first_coverage = final_coverage.load_coverage(db, game)
                first_provider = states[0]["providerFiles"]["player_game_logs"]
                self.assertGreater(first_provider["bytes"], 0)

                # Next day: same logical rows with reversed Parquet order.
                _write_tables(tmp / "archive", SEASON, {
                    "player_game_logs": list(reversed(players)),
                    "team_game_logs": list(reversed(teams)),
                    "game_events": standard["events"],
                    "game_rotations": standard["rotations"]})
                _, states2 = service._import_archive(
                    db, (SEASON,), t2, archive, False, set())
                db.commit()
                self.assertEqual(states2[0]["status"], "ok")
                second = final_coverage.load_observation(db, "archive:2027")
                second_coverage = final_coverage.load_coverage(db, game)
                for field in ("source_revision", "last_success_revision",
                              "known_from", "last_success_known_from",
                              "payload_hash"):
                    self.assertEqual(second[field], first[field], field)
                self.assertEqual(second["observed_at"], t2.isoformat())
                self.assertEqual(second_coverage["final_revision"],
                                 first_coverage["final_revision"])
                self.assertEqual(second_coverage["final_known_from"],
                                 first_coverage["final_known_from"])
                self.assertEqual(states2[0]["sourceRevision"],
                                 states[0]["sourceRevision"])
                second_provider = states2[0]["providerFiles"]["player_game_logs"]
                self.assertNotEqual(second_provider["sha256"],
                                    first_provider["sha256"])
                provider = sources.archive_provider_fingerprint(
                    _conflict_archive_paths(archive, SEASON))
                self.assertEqual(provider["player_game_logs"]["sha256"],
                                 second_provider["sha256"])

                # Next day: an equivalent repeated row adds no logical revision.
                _write_tables(tmp / "archive", SEASON, {
                    "player_game_logs": list(reversed(players))
                    + [copy.deepcopy(p1)],
                    "team_game_logs": teams,
                    "game_events": standard["events"],
                    "game_rotations": standard["rotations"]})
                _, states3 = service._import_archive(
                    db, (SEASON,), t3, archive, False, set())
                db.commit()
                self.assertEqual(states3[0]["status"], "ok")
                self.assertNotIn("diagnostics", states3[0])
                third = final_coverage.load_observation(db, "archive:2027")
                for field in ("source_revision", "last_success_revision",
                              "known_from", "last_success_known_from",
                              "payload_hash"):
                    self.assertEqual(third[field], first[field], field)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0], 0)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
