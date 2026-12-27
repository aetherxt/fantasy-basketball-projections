"""D32b regression tests: archive-season observation chronology and provenance.

All fixtures are synthetic contract-only temporary SQLite databases and
payloads; no real archive data is used.
"""
from __future__ import annotations

from tempfile import gettempdir
import json
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import final_coverage as fc
from . import import_integrity
from . import service
from . import sources


def _dt(day, hour=12, minute=0, second=0):
    return datetime(2026, 12, day, hour, minute, second,
                    tzinfo=timezone.utc)


def _player_row(game, player="p1", team="1", opponent="2", *, pts=2,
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
    rows = [_player_row(game, "p1", "1", "2", pts=pts),
            _player_row(game, "p2", "2", "1", pts=pts)]
    for team, opponent in (("1", "2"), ("2", "1")):
        rows.extend(_player_row(game, f"bench-{team}-{index}", team, opponent)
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


if __name__ == "__main__":
    unittest.main()
