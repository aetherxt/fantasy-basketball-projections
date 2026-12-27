"""C06 historical replay result response ordering and authority semantics.

Synthetic temporary databases only; no real evidence or baseline rows are
written.  The immediate finalize response must match the canonical
``_result_history`` order/authority used by dedup and list for every newly
persisted result row (earlier replay, middle insert, same-cutoff revision,
current insert, DNP correction), including concurrent writes and rollback.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import lock_in, service
from .service import _save_appearances, connect
from .test_finalization_asof import (
    LEAGUE, ROSTER, _dnp, _played, _record, _store_schedule,
)


def _utc_stamp():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _parse(value):
    from datetime import datetime, timezone
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc)


def _authority_snapshot(result):
    keys = (
        "appended", "changed", "persisted", "historicalReplay",
        "authoritativeCurrent", "authoritativeAsOf",
        "supersededByLaterResult", "resultOrder", "resultMode",
        "resultIdentity", "recordedAt", "executedAt", "finalizationCutoff",
        "evaluatedCutoff", "gradeStatus", "beat",
    )
    snapshot = {key: result.get(key) for key in keys}
    games = result.get("games") or []
    snapshot["realizedFpts"] = (
        games[0].get("realizedFpts") if games else None)
    return snapshot


def _list_snapshot(item):
    return [
        {
            "realizedFpts": (
                (entry.get("games") or [{}])[0].get("realizedFpts")),
            "resultOrder": entry.get("resultOrder"),
            "supersededByLaterResult": entry.get("supersededByLaterResult"),
            "authoritativeCurrent": entry.get("authoritativeCurrent"),
            "authoritativeAsOf": entry.get("authoritativeAsOf"),
            "resultMode": entry.get("resultMode"),
            "recordedAt": entry.get("recordedAt"),
            "resultIdentity": entry.get("resultIdentity"),
        }
        for entry in (item.get("results") or [])
    ]


class ReplayResponseOrderTest(unittest.TestCase):
    def test_immediate_historical_replay_response_matches_dedup_and_list(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "c06-earlier-replay.db")
            try:
                game_id = "0022601201"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
                current = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(current["appended"])
                self.assertEqual(current["resultOrder"], 0)
                self.assertFalse(current["supersededByLaterResult"])
                self.assertTrue(current["authoritativeCurrent"])
                self.assertTrue(current["authoritativeAsOf"])
                self.assertEqual(current["resultMode"], "current")

                persisted = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00",
                    persist_replay=True)
                self.assertTrue(persisted["appended"])
                self.assertTrue(persisted["persisted"])
                self.assertTrue(persisted["historicalReplay"])
                self.assertEqual(persisted["resultOrder"], 0)
                self.assertTrue(persisted["supersededByLaterResult"])
                self.assertFalse(persisted["authoritativeCurrent"])
                self.assertTrue(persisted["authoritativeAsOf"])
                self.assertEqual(persisted["resultMode"], "historical_replay")
                self.assertEqual(
                    persisted["games"][0]["realizedFpts"], 20.0)
                self.assertFalse(persisted["beat"])
                self.assertEqual(persisted["recordedAt"],
                                 persisted["executedAt"])
                self.assertEqual(persisted["recordedTimeSemantics"],
                                 "execution_time")
                self.assertNotEqual(persisted["recordedAt"],
                                    persisted["finalizationCutoff"])
                self.assertGreater(
                    _parse(persisted["recordedAt"]),
                    _parse(current["recordedAt"]))

                retry = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00",
                    persist_replay=True)
                self.assertFalse(retry["appended"])
                self.assertFalse(retry["changed"])
                self.assertTrue(retry["persisted"])
                self.assertTrue(retry["historicalReplay"])
                expected = _authority_snapshot(persisted)
                expected.update(appended=False, changed=False)
                self.assertEqual(_authority_snapshot(retry), expected)

                rows = db.execute(
                    "SELECT decision_id, recorded_at, grade_status, reason, "
                    "result_mode, result_revision FROM lock_in_decision_results "
                    "WHERE decision_id=? ORDER BY recorded_at",
                    (decision_id,)).fetchall()
                self.assertEqual(len(rows), 2)
                self.assertEqual(
                    [row[1] for row in rows],
                    [current["recordedAt"], persisted["recordedAt"]])
                self.assertEqual(
                    [row[4] for row in rows], ["current", "historical_replay"])

                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)["decisions"][0]
                self.assertEqual(
                    _list_snapshot(listed),
                    [
                        {
                            "realizedFpts": 20.0,
                            "resultOrder": 0,
                            "supersededByLaterResult": True,
                            "authoritativeCurrent": False,
                            "authoritativeAsOf": False,
                            "resultMode": "historical_replay",
                            "recordedAt": persisted["recordedAt"],
                            "resultIdentity": persisted["resultIdentity"],
                        },
                        {
                            "realizedFpts": 25.0,
                            "resultOrder": 1,
                            "supersededByLaterResult": False,
                            "authoritativeCurrent": True,
                            "authoritativeAsOf": True,
                            "resultMode": "current",
                            "recordedAt": current["recordedAt"],
                            "resultIdentity": current["resultIdentity"],
                        },
                    ])
                self.assertEqual(
                    listed["latestResult"]["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(listed["latestResult"]["authoritativeCurrent"])

                # The immediate historical response matches list as of its own
                # cutoff (cutoff-relative authority is separate from global
                # current authority).
                as_of_d12 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-12T12:00:00+00:00")["decisions"][0]
                self.assertEqual(len(as_of_d12["results"]), 1)
                self.assertEqual(as_of_d12["hiddenFutureResultCount"], 1)
                self.assertEqual(
                    [entry["resultOrder"]
                     for entry in as_of_d12["results"]], [0])
                self.assertTrue(
                    as_of_d12["latestResult"]["authoritativeAsOf"])
                self.assertFalse(
                    as_of_d12["latestResult"]["authoritativeCurrent"])
                self.assertTrue(
                    as_of_d12["latestResult"]["supersededByLaterResult"])
                self.assertEqual(
                    as_of_d12["latestResult"]["resultIdentity"],
                    persisted["resultIdentity"])
                as_of_d13 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-13T12:00:00+00:00")["decisions"][0]
                self.assertEqual(
                    [entry["authoritativeAsOf"]
                     for entry in as_of_d13["results"]], [False, True])
                self.assertEqual(
                    as_of_d13["latestResult"]["games"][0]["realizedFpts"],
                    25.0)
            finally:
                db.close()

    def test_middle_historical_insert_between_two_stored_grades(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "c06-middle-insert.db")
            try:
                game_id = "0022601202"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=30)],
                    "2026-12-14T06:00:00+00:00")
                first = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                self.assertTrue(first["appended"])
                self.assertEqual(first["resultOrder"], 0)
                self.assertTrue(first["authoritativeCurrent"])
                last = lock_in.finalize(
                    db, decision_id, now="2026-12-14T12:00:00+00:00")
                self.assertTrue(last["appended"])
                self.assertEqual(last["resultOrder"], 1)
                self.assertTrue(last["authoritativeCurrent"])
                self.assertTrue(last["authoritativeAsOf"])
                self.assertEqual(last["games"][0]["realizedFpts"], 30.0)

                middle = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00",
                    persist_replay=True)
                self.assertTrue(middle["appended"])
                self.assertTrue(middle["historicalReplay"])
                self.assertTrue(middle["persisted"])
                self.assertEqual(middle["resultOrder"], 1)
                self.assertTrue(middle["supersededByLaterResult"])
                self.assertFalse(middle["authoritativeCurrent"])
                self.assertTrue(middle["authoritativeAsOf"])
                self.assertEqual(middle["resultMode"], "historical_replay")
                self.assertEqual(middle["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(middle["beat"])

                retry = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00",
                    persist_replay=True)
                self.assertFalse(retry["appended"])
                self.assertEqual(retry["resultOrder"], 1)
                self.assertTrue(retry["supersededByLaterResult"])
                self.assertFalse(retry["authoritativeCurrent"])
                self.assertTrue(retry["authoritativeAsOf"])
                self.assertEqual(retry["resultIdentity"],
                                 middle["resultIdentity"])
                self.assertEqual(retry["recordedAt"], middle["recordedAt"])
                self.assertEqual(retry["resultRevision"],
                                 middle["resultRevision"])

                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 3)
                item = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)["decisions"][0]
                self.assertEqual(
                    [row["realizedFpts"] for row in _list_snapshot(item)],
                    [20.0, 25.0, 30.0])
                self.assertEqual(
                    [row["resultOrder"] for row in _list_snapshot(item)],
                    [0, 1, 2])
                self.assertEqual(
                    [row["supersededByLaterResult"]
                     for row in _list_snapshot(item)],
                    [True, True, False])
                self.assertEqual(
                    [row["authoritativeCurrent"]
                     for row in _list_snapshot(item)],
                    [False, False, True])
                self.assertEqual(
                    [row["authoritativeAsOf"]
                     for row in _list_snapshot(item)],
                    [False, False, True])
                self.assertEqual(
                    item["results"][1]["resultIdentity"],
                    middle["resultIdentity"])
                self.assertEqual(
                    item["latestResult"]["games"][0]["realizedFpts"], 30.0)
                self.assertTrue(item["latestResult"]["authoritativeCurrent"])

                as_of_middle = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-13T12:00:00+00:00")["decisions"][0]
                self.assertEqual(
                    [row["realizedFpts"] for row in _list_snapshot(as_of_middle)],
                    [20.0, 25.0])
                self.assertEqual(
                    [row["resultOrder"] for row in _list_snapshot(as_of_middle)],
                    [0, 1])
                self.assertEqual(
                    [row["authoritativeAsOf"]
                     for row in _list_snapshot(as_of_middle)],
                    [False, True])
                self.assertEqual(as_of_middle["hiddenFutureResultCount"], 1)
                self.assertEqual(
                    as_of_middle["latestResult"]["games"][0]["realizedFpts"],
                    25.0)
                self.assertFalse(
                    as_of_middle["latestResult"]["authoritativeCurrent"])
            finally:
                db.close()

    def test_same_cutoff_distinct_correction_and_equivalent_cutoff(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "c06-same-cutoff.db")
            try:
                game_id = "0022601203"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(
                    db, game_id, score=20.0,
                    stamp="2026-12-10T10:00:00+00:00",
                    decision_at="2026-12-10T12:00:00+00:00",
                    now="2026-12-10T12:05:00+00:00")
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                first = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(first["appended"])
                self.assertEqual(first["resultRevision"], 1)
                self.assertEqual(first["resultOrder"], 0)
                self.assertTrue(first["authoritativeCurrent"])
                self.assertFalse(first["supersededByLaterResult"])
                self.assertTrue(first["authoritativeAsOf"])
                self.assertEqual(first["beat"], True)

                evidence = lock_in.import_evidence(db, {
                    "source": "sleeper_verified",
                    "sourceEvidenceId": "c06-evidence-record-1",
                    "observedAt": "2026-12-10T12:02:00+00:00",
                    "decisionAt": "2026-12-10T12:00:00+00:00",
                    "leagueId": LEAGUE, "rosterId": ROSTER,
                    "season": "2026", "matchupId": "1:2026:8",
                    "week": 8, "playerId": "p1",
                    "gameIds": [game_id], "scoreToBeat": 20,
                    "verifiedFields": [
                        "score", "eligibility", "decisionTime", "games"],
                    "detail": {"provider": "c06-synthetic-fixture"},
                }, now="2026-12-10T12:03:00+00:00")
                self.assertTrue(evidence["evidenceId"])
                attached = lock_in.attach_evidence(
                    db, decision_id, evidence_ids=[evidence["evidenceId"]],
                    now="2026-12-10T12:04:00+00:00")
                self.assertGreater(attached["evidenceRevision"],
                                   decision["evidenceRevision"])

                # Same evidence cutoff but a legitimate new evidence revision
                # is a distinct canonical result sorted after the first row.
                second = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(second["appended"])
                self.assertFalse(second["historicalReplay"])
                self.assertEqual(second["resultRevision"], 2)
                self.assertNotEqual(second["resultIdentity"],
                                    first["resultIdentity"])
                self.assertEqual(second["resultOrder"], 1)
                self.assertFalse(second["supersededByLaterResult"])
                self.assertTrue(second["authoritativeCurrent"])
                self.assertTrue(second["authoritativeAsOf"])
                self.assertEqual(second["resultMode"], "current")
                self.assertEqual(second["beat"], True)

                repeat = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertFalse(repeat["appended"])
                self.assertEqual(repeat["resultOrder"], 1)
                self.assertFalse(repeat["supersededByLaterResult"])
                self.assertTrue(repeat["authoritativeCurrent"])
                self.assertTrue(repeat["authoritativeAsOf"])
                self.assertEqual(repeat["resultIdentity"],
                                 second["resultIdentity"])
                self.assertEqual(repeat["recordedAt"], second["recordedAt"])

                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 2)
                item = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)["decisions"][0]
                self.assertEqual(
                    [row["resultOrder"] for row in _list_snapshot(item)],
                    [0, 1])
                self.assertEqual(
                    [row["supersededByLaterResult"]
                     for row in _list_snapshot(item)],
                    [True, False])
                self.assertEqual(
                    [row["authoritativeCurrent"]
                     for row in _list_snapshot(item)],
                    [False, True])
                self.assertEqual(
                    [row["authoritativeAsOf"]
                     for row in _list_snapshot(item)],
                    [False, True])
                as_of = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-13T12:00:00+00:00")["decisions"][0]
                self.assertEqual(
                    [row["authoritativeAsOf"] for row in _list_snapshot(as_of)],
                    [False, True])
                self.assertEqual(
                    as_of["latestResult"]["resultIdentity"],
                    second["resultIdentity"])

                # Equivalent UTC spellings are the same cutoff identity.
                other_game = "0022601204"
                _store_schedule(db, other_game,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                other = _record(
                    db, other_game, score=20.0,
                    stamp="2026-12-10T10:05:00+00:00",
                    decision_at="2026-12-10T12:00:00+00:00",
                    now="2026-12-10T12:10:00+00:00")
                _save_appearances(
                    db, [_played(other_game, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                zulu = lock_in.finalize(
                    db, other["decisionId"],
                    now="2026-12-13T12:00:00Z")
                self.assertTrue(zulu["appended"])
                offset = lock_in.finalize(
                    db, other["decisionId"],
                    now="2026-12-13T07:00:00-05:00")
                self.assertFalse(offset["appended"])
                self.assertEqual(offset["resultOrder"], 0)
                self.assertFalse(offset["supersededByLaterResult"])
                self.assertTrue(offset["authoritativeCurrent"])
                self.assertTrue(offset["authoritativeAsOf"])
                self.assertEqual(offset["resultIdentity"],
                                 zulu["resultIdentity"])
                self.assertEqual(offset["recordedAt"], zulu["recordedAt"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (other["decisionId"],)
                    ).fetchone()[0], 1)
            finally:
                db.close()

    def test_dnp_correction_read_only_and_persisted_historical_replay(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "c06-dnp-replay.db")
            try:
                game_id = "0022601205"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                _save_appearances(
                    db, [_dnp(game_id, "2026-12-10", status="OUT")],
                    "2026-12-13T06:00:00+00:00")
                # Only the later DNP correction is stored first.
                dnp = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(dnp["appended"])
                self.assertEqual(dnp["resultOrder"], 0)
                self.assertTrue(dnp["authoritativeCurrent"])
                self.assertFalse(dnp["supersededByLaterResult"])
                self.assertTrue(dnp["authoritativeAsOf"])
                self.assertEqual(dnp["gradeStatus"], "excluded")
                self.assertEqual(dnp["reason"], "non_appearance")
                self.assertIsNone(dnp["beat"])
                self.assertEqual(dnp["games"][0]["status"], "dnp")
                self.assertEqual(dnp["games"][0]["resultState"],
                                 "verified_dnp")

                # Default historical replay is read-only, invents no stored
                # order and never marks the earlier grade current.
                before = _utc_stamp()
                read_only = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                after = _utc_stamp()
                self.assertFalse(read_only["appended"])
                self.assertFalse(read_only["persisted"])
                self.assertFalse(read_only["changed"])
                self.assertTrue(read_only["historicalReplay"])
                self.assertEqual(read_only["resultMode"], "as_of_read_only")
                self.assertIsNone(read_only["resultOrder"])
                self.assertTrue(read_only["supersededByLaterResult"])
                self.assertFalse(read_only["authoritativeCurrent"])
                self.assertFalse(read_only["storedResultPresent"])
                self.assertNotIn("authoritativeAsOf", read_only)
                self.assertEqual(read_only["gradeStatus"], "graded")
                self.assertEqual(read_only["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(read_only["beat"])
                self.assertGreaterEqual(
                    _parse(read_only["computedAt"]), _parse(before))
                self.assertLessEqual(
                    _parse(read_only["computedAt"]), _parse(after))
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 1)

                persisted = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00",
                    persist_replay=True)
                self.assertTrue(persisted["appended"])
                self.assertTrue(persisted["historicalReplay"])
                self.assertEqual(persisted["resultMode"], "historical_replay")
                self.assertEqual(persisted["resultOrder"], 0)
                self.assertTrue(persisted["supersededByLaterResult"])
                self.assertFalse(persisted["authoritativeCurrent"])
                self.assertTrue(persisted["authoritativeAsOf"])
                self.assertEqual(persisted["resultIdentity"],
                                 read_only["resultIdentity"])
                self.assertEqual(persisted["gradeStatus"], "graded")
                self.assertTrue(persisted["beat"])
                self.assertEqual(
                    persisted["games"][0]["realizedFpts"], 25.0)
                # Equivalent UTC timestamp dedups to the same row/fields.
                repeat = lock_in.finalize(
                    db, decision_id, now="2026-12-12T07:00:00-05:00",
                    persist_replay=True)
                self.assertFalse(repeat["appended"])
                self.assertEqual(repeat["recordedAt"],
                                 persisted["recordedAt"])
                self.assertEqual(repeat["resultOrder"], 0)
                self.assertTrue(repeat["supersededByLaterResult"])
                self.assertFalse(repeat["authoritativeCurrent"])
                self.assertTrue(repeat["authoritativeAsOf"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 2)
                item = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)["decisions"][0]
                snapshot = _list_snapshot(item)
                self.assertEqual(
                    [row["realizedFpts"] for row in snapshot], [25.0, None])
                self.assertEqual(
                    [row["resultOrder"] for row in snapshot], [0, 1])
                self.assertEqual(
                    [row["supersededByLaterResult"] for row in snapshot],
                    [True, False])
                self.assertEqual(
                    [row["authoritativeCurrent"] for row in snapshot],
                    [False, True])
                self.assertEqual(
                    item["latestResult"]["gradeStatus"], "excluded")
                self.assertIsNone(item["latestResult"]["beat"])
                self.assertTrue(item["latestResult"]["authoritativeCurrent"])
                # A played current correction then DNP still yields canonical
                # order and DNP remains excluded/no fabricated zero.
                other_game = "0022601206"
                _store_schedule(db, other_game,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                other = _record(
                    db, other_game, score=20.0,
                    stamp="2026-12-10T10:05:00+00:00",
                    decision_at="2026-12-10T12:05:00+00:00",
                    now="2026-12-10T12:10:00+00:00")
                _save_appearances(
                    db, [_played(other_game, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                played = lock_in.finalize(
                    db, other["decisionId"],
                    now="2026-12-12T12:00:00+00:00")
                self.assertTrue(played["appended"])
                self.assertTrue(played["beat"])
                _save_appearances(
                    db, [_dnp(other_game, "2026-12-10", status="OUT")],
                    "2026-12-13T06:00:00+00:00")
                corrected = lock_in.finalize(
                    db, other["decisionId"],
                    now="2026-12-13T12:00:00+00:00")
                self.assertTrue(corrected["appended"])
                self.assertEqual(corrected["resultOrder"], 1)
                self.assertTrue(corrected["authoritativeCurrent"])
                self.assertFalse(corrected["supersededByLaterResult"])
                self.assertTrue(corrected["authoritativeAsOf"])
                self.assertEqual(corrected["gradeStatus"], "excluded")
                self.assertIsNone(corrected["beat"])
            finally:
                db.close()

    def test_transaction_rollback_on_post_insert_failure(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "c06-rollback.db")
            try:
                game_id = "0022601207"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=30)],
                    "2026-12-14T06:00:00+00:00")
                current = lock_in.finalize(
                    db, decision_id, now="2026-12-14T12:00:00+00:00")
                self.assertTrue(current["appended"])
                before = db.execute(
                    "SELECT decision_id, recorded_at, grade_status, reason, "
                    "payload, finalization_cutoff, result_identity, "
                    "result_mode, cutoff_source, result_revision "
                    "FROM lock_in_decision_results ORDER BY recorded_at"
                ).fetchall()
                self.assertEqual(len(before), 1)
                self.assertFalse(db.in_transaction)

                with mock.patch.object(
                        lock_in, "_inserted_result_view",
                        side_effect=RuntimeError("injected post-insert")):
                    with self.assertRaises(RuntimeError):
                        lock_in.finalize(
                            db, decision_id,
                            now="2026-12-12T12:00:00+00:00",
                            persist_replay=True)
                self.assertFalse(db.in_transaction)
                self.assertEqual(
                    db.execute(
                        "SELECT decision_id, recorded_at, grade_status, "
                        "reason, payload, finalization_cutoff, "
                        "result_identity, result_mode, cutoff_source, "
                        "result_revision FROM lock_in_decision_results "
                        "ORDER BY recorded_at").fetchall(),
                    before)

                # The same failure inside an outer transaction uses the
                # savepoint path and leaves the outer transaction intact.
                db.execute("BEGIN")
                with mock.patch.object(
                        lock_in, "_inserted_result_view",
                        side_effect=RuntimeError("injected savepoint")):
                    with self.assertRaises(RuntimeError):
                        lock_in.finalize(
                            db, decision_id,
                            now="2026-12-13T12:00:00+00:00",
                            persist_replay=True)
                self.assertTrue(db.in_transaction)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 1)
                db.rollback()
                self.assertFalse(db.in_transaction)
                self.assertEqual(
                    db.execute(
                        "SELECT decision_id, recorded_at, grade_status, "
                        "reason, payload, finalization_cutoff, "
                        "result_identity, result_mode, cutoff_source, "
                        "result_revision FROM lock_in_decision_results "
                        "ORDER BY recorded_at").fetchall(),
                    before)

                retry = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00",
                    persist_replay=True)
                self.assertTrue(retry["appended"])
                self.assertEqual(retry["resultOrder"], 0)
                self.assertTrue(retry["supersededByLaterResult"])
                self.assertFalse(retry["authoritativeCurrent"])
                self.assertTrue(retry["authoritativeAsOf"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 2)
                self.assertFalse(db.in_transaction)
            finally:
                db.close()

    def test_concurrent_distinct_historical_inserts_and_retries(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "c06-concurrent.db"
            db = connect(path)
            try:
                game_id = "0022601208"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=30)],
                    "2026-12-14T06:00:00+00:00")
                current = lock_in.finalize(
                    db, decision_id, now="2026-12-14T12:00:00+00:00")
                self.assertTrue(current["appended"])
            finally:
                db.close()

            barrier = threading.Barrier(2)
            before = _utc_stamp()

            def worker(now):
                conn = sqlite3.connect(str(path), timeout=60)
                try:
                    barrier.wait(timeout=10)
                    return lock_in.finalize(
                        conn, decision_id, now=now, persist_replay=True)
                finally:
                    conn.close()

            cuts = (
                "2026-12-12T12:00:00+00:00",
                "2026-12-13T12:00:00+00:00",
            )
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(worker, cutoff) for cutoff in cuts]
                results = [future.result(timeout=30) for future in futures]
            by_cutoff = {
                result["finalizationCutoff"]: result for result in results}
            self.assertEqual(set(by_cutoff), {
                "2026-12-12T12:00:00.000000+00:00",
                "2026-12-13T12:00:00.000000+00:00",
            })
            for result in results:
                self.assertTrue(result["appended"])
                self.assertTrue(result["historicalReplay"])
                self.assertEqual(result["resultMode"], "historical_replay")
                self.assertTrue(result["supersededByLaterResult"])
                self.assertFalse(result["authoritativeCurrent"])
                self.assertTrue(result["authoritativeAsOf"])
                self.assertIn(result["resultOrder"], (0, 1))
                self.assertGreaterEqual(
                    _parse(result["recordedAt"]), _parse(before))
            self.assertEqual(
                by_cutoff["2026-12-12T12:00:00.000000+00:00"]
                ["games"][0]["realizedFpts"], 20.0)
            self.assertEqual(
                by_cutoff["2026-12-13T12:00:00.000000+00:00"]
                ["games"][0]["realizedFpts"], 25.0)
            self.assertNotEqual(
                by_cutoff["2026-12-12T12:00:00.000000+00:00"]
                ["resultIdentity"],
                by_cutoff["2026-12-13T12:00:00.000000+00:00"]
                ["resultIdentity"])

            db = connect(path)
            try:
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 3)
                item = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)["decisions"][0]
                snapshot = _list_snapshot(item)
                self.assertEqual(
                    [row["realizedFpts"] for row in snapshot],
                    [20.0, 25.0, 30.0])
                self.assertEqual(
                    [row["resultOrder"] for row in snapshot], [0, 1, 2])
                self.assertEqual(
                    [row["supersededByLaterResult"] for row in snapshot],
                    [True, True, False])
                self.assertEqual(
                    [row["authoritativeCurrent"] for row in snapshot],
                    [False, False, True])
                self.assertTrue(item["latestResult"]["authoritativeCurrent"])

                # Sequential dedup retries return the canonical final order
                # and authority (any earlier order was subject only to the
                # later concurrent insert).
                for cutoff, order, fpts in (
                        (cuts[0], 0, 20.0), (cuts[1], 1, 25.0)):
                    retry = lock_in.finalize(
                        db, decision_id, now=cutoff, persist_replay=True)
                    self.assertFalse(retry["appended"])
                    self.assertEqual(retry["resultOrder"], order)
                    self.assertTrue(retry["supersededByLaterResult"])
                    self.assertFalse(retry["authoritativeCurrent"])
                    self.assertTrue(retry["authoritativeAsOf"])
                    self.assertEqual(retry["games"][0]["realizedFpts"], fpts)
                    self.assertEqual(
                        retry["resultIdentity"],
                        by_cutoff[
                            "2026-12-12T12:00:00.000000+00:00"
                            if order == 0 else
                            "2026-12-13T12:00:00.000000+00:00"
                        ]["resultIdentity"])
                    self.assertEqual(
                        retry["recordedAt"],
                        by_cutoff[
                            "2026-12-12T12:00:00.000000+00:00"
                            if order == 0 else
                            "2026-12-13T12:00:00.000000+00:00"
                        ]["recordedAt"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 3)
            finally:
                db.close()

            # Concurrent retries of the earliest historical result all dedup
            # to the same stored identity/order/authority.
            barrier = threading.Barrier(2)

            def retry_worker():
                conn = sqlite3.connect(str(path), timeout=60)
                try:
                    barrier.wait(timeout=10)
                    return lock_in.finalize(
                        conn, decision_id, now=cuts[0],
                        persist_replay=True)
                finally:
                    conn.close()

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(retry_worker) for _ in range(2)]
                retries = [future.result(timeout=30) for future in futures]
            for retry in retries:
                self.assertFalse(retry["appended"])
                self.assertEqual(retry["resultOrder"], 0)
                self.assertTrue(retry["supersededByLaterResult"])
                self.assertFalse(retry["authoritativeCurrent"])
                self.assertTrue(retry["authoritativeAsOf"])
                self.assertEqual(
                    retry["resultIdentity"],
                    by_cutoff["2026-12-12T12:00:00.000000+00:00"]
                    ["resultIdentity"])
                self.assertEqual(
                    retry["recordedAt"],
                    by_cutoff["2026-12-12T12:00:00.000000+00:00"]
                    ["recordedAt"])

    def test_cli_immediate_persisted_replay_json_response(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "c06-cli.db"
            db = connect(path)
            try:
                game_id = "0022601209"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
            finally:
                db.close()
            root = Path(__file__).resolve().parent.parent
            env = {**os.environ,
                   "PYTHONPATH": str(root),
                   "OMP_NUM_THREADS": "2",
                   "OPENBLAS_NUM_THREADS": "2",
                   "MKL_NUM_THREADS": "2"}

            def run(*args):
                return subprocess.run(
                    [sys.executable, "-m", "fantasy_projections",
                     "--db", str(path), *args],
                    cwd=str(root), capture_output=True, text=True,
                    env=env, check=False)

            current = run(
                "lock-in", "finalize", "--decision-id", decision_id,
                "--as-of", "2026-12-13T12:00:00Z")
            self.assertEqual(current.returncode, 0, current.stderr)
            current_payload = json.loads(current.stdout)
            self.assertTrue(current_payload["appended"])
            self.assertEqual(current_payload["resultOrder"], 0)
            self.assertFalse(current_payload["supersededByLaterResult"])
            self.assertTrue(current_payload["authoritativeCurrent"])
            self.assertTrue(current_payload["authoritativeAsOf"])
            self.assertEqual(current_payload["resultMode"], "current")
            self.assertEqual(
                current_payload["games"][0]["realizedFpts"], 25.0)
            self.assertTrue(current_payload["beat"])

            persisted = run(
                "lock-in", "finalize", "--decision-id", decision_id,
                "--as-of", "2026-12-12T12:00:00Z", "--persist-replay")
            self.assertEqual(persisted.returncode, 0, persisted.stderr)
            persisted_payload = json.loads(persisted.stdout)
            self.assertTrue(persisted_payload["appended"])
            self.assertTrue(persisted_payload["persisted"])
            self.assertTrue(persisted_payload["historicalReplay"])
            self.assertEqual(persisted_payload["resultOrder"], 0)
            self.assertTrue(
                persisted_payload["supersededByLaterResult"])
            self.assertFalse(persisted_payload["authoritativeCurrent"])
            self.assertTrue(persisted_payload["authoritativeAsOf"])
            self.assertEqual(persisted_payload["resultMode"],
                             "historical_replay")
            self.assertEqual(
                persisted_payload["games"][0]["realizedFpts"], 20.0)
            self.assertFalse(persisted_payload["beat"])
            self.assertEqual(persisted_payload["recordedAt"],
                             persisted_payload["executedAt"])
            self.assertGreater(
                _parse(persisted_payload["recordedAt"]),
                _parse(current_payload["recordedAt"]))

            repeat = run(
                "lock-in", "finalize", "--decision-id", decision_id,
                "--as-of", "2026-12-12T12:00:00Z", "--persist-replay")
            self.assertEqual(repeat.returncode, 0, repeat.stderr)
            repeat_payload = json.loads(repeat.stdout)
            self.assertFalse(repeat_payload["appended"])
            self.assertEqual(repeat_payload["resultOrder"], 0)
            self.assertTrue(repeat_payload["supersededByLaterResult"])
            self.assertFalse(repeat_payload["authoritativeCurrent"])
            self.assertTrue(repeat_payload["authoritativeAsOf"])
            self.assertEqual(repeat_payload["recordedAt"],
                             persisted_payload["recordedAt"])
            self.assertEqual(repeat_payload["resultIdentity"],
                             persisted_payload["resultIdentity"])

            listed = run(
                "lock-in", "list", "--league", LEAGUE, "--roster", ROSTER,
                "--decision-id", decision_id)
            self.assertEqual(listed.returncode, 0, listed.stderr)
            list_payload = json.loads(listed.stdout)
            item = list_payload["decisions"][0]
            self.assertEqual(
                [entry["resultOrder"] for entry in item["results"]], [0, 1])
            self.assertEqual(
                [entry["supersededByLaterResult"]
                 for entry in item["results"]], [True, False])
            self.assertEqual(
                [entry["authoritativeCurrent"]
                 for entry in item["results"]], [False, True])
            self.assertEqual(
                item["latestResult"]["games"][0]["realizedFpts"], 25.0)
            self.assertTrue(item["latestResult"]["authoritativeCurrent"])
            conn = sqlite3.connect(str(path))
            try:
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 2)
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
