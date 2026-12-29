"""Regression tests for replay context."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import copy
import gc
import inspect
import json
import os
import sqlite3
import subprocess
import sys
import threading
import unittest

import numpy as np

from . import calibration
from . import calibration_origin
from . import closing as closing_model
from . import form
from . import lock_in
from . import replay_origin
from . import schedule
from . import service
from . import sources
from .context import TeamHistory
from .model import VERSION
from .model import score
from .model import scoring_version
from .service import _save_appearances
from .service import connect
from .test_finalization_asof import LEAGUE
from .test_finalization_asof import ROSTER
from .test_finalization_asof import _dnp
from .test_finalization_asof import _played
from .test_finalization_asof import _record
from .test_finalization_asof import _store_schedule
from .test_injury_report_history import make_edition
from .test_replay_origin import STANDARD_WEIGHTS
from .test_replay_origin import make_row
from .test_replay_origin import team_fixture_rows
from .test_revision_store import app_row
from .test_revision_store import team_row


# Replay response order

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


# Origin context

TEAM_DEN = "1610612743"
TEAM_LAL = "1610612747"
WEIGHTS = {str(key): float(value) for key, value in STANDARD_WEIGHTS.items()}
START = date(2026, 10, 1)
FIT_CUTOFF = "2026-11-10T12:00:00+00:00"


def _day(offset):
    return (START + timedelta(days=offset)).isoformat()


def _game_entry(index, *, home_id=TEAM_DEN, away_id=TEAM_LAL, day=None,
                tipoff=None, week=None):
    day = day or _day(index * 2)
    game_id = f"g{index}"
    tricode = {TEAM_DEN: "DEN", TEAM_LAL: "LAL"}
    return {
        "gameId": game_id,
        "date": day,
        "tipoff": tipoff or (day + "T23:00:00Z"),
        "home": tricode[home_id],
        "away": tricode[away_id],
        "homeTeamId": home_id,
        "awayTeamId": away_id,
        "week": week if week is not None else 1 + index // 7,
        "status": 1,
        "source": "fixture_origin_schedule",
    }


def _team_rows(game, day, *, pace=100.0, home_id=TEAM_DEN,
               away_id=TEAM_LAL):
    rows = []
    for own, opponent in ((home_id, away_id), (away_id, home_id)):
        rows.append({
            "game": game, "date": day, "team": own, "opponent": opponent,
            "pace": pace, "off_rating": 114.0, "def_rating": 108.0,
            "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
            "opp_fta_per100": 20.0,
        })
    return rows


def _snapshot_body(issued, people, *, weights=None):
    weights = WEIGHTS if weights is None else weights
    return {
        "issuedAt": issued,
        "season": "2026",
        "leagueId": "L",
        "rosterId": "7",
        "scoringWeights": dict(weights),
        "scoringVersion": scoring_version(weights),
        "people": copy.deepcopy(people),
        "forecasts": {},
        "results": {},
    }


def _build_origin_db(
        path, *, schedule_games, appearance_entries, team_game_entries,
        snapshots, schedule_known="2026-09-30T00:00:00+00:00",
        boundaries=None, boundary_known="2026-09-30T00:00:00+00:00",
        league="L", season="2026", roster="7", raw_extra_rows=None):
    db = service.connect(path)
    schedule.migrate(db)
    payload = {
        "season": season,
        "source": "fixture_origin_schedule",
        "games": copy.deepcopy(schedule_games),
        "teams": {TEAM_DEN: "DEN", TEAM_LAL: "LAL"},
    }
    schedule.store_schedule_revision(
        db, payload, source="fixture_origin_schedule",
        known_from=schedule_known, season=season)
    if boundaries:
        schedule.import_boundaries(
            db, league=league, season=season, boundaries=boundaries,
            known_from=boundary_known, source="sleeper_matchup_calendar",
            verified=True)
    for snap in snapshots:
        db.execute(
            "INSERT INTO snapshots(league, roster, issued, body) "
            "VALUES (?,?,?,?)",
            (snap.get("league", league), snap.get("roster", roster),
             snap["issued"], replay_origin.pack(snap["body"])))
    for row, known_from in appearance_entries:
        service._save_appearances(
            db, [copy.deepcopy(row)], known_from, source="fixture")
    for rows, known_from in team_game_entries:
        service._save_team_games(
            db, copy.deepcopy(rows), known_from, source="fixture")
    for sql, params in raw_extra_rows or ():
        db.execute(sql, params)
    db.commit()
    return db


def _twenty_game_fixture(path, *, g19_team=TEAM_DEN, g19_opp=TEAM_LAL,
                         save_g19=True, include_snapshot=True,
                         schedule_games=None):
    rows = []
    generate_schedule = schedule_games is None
    schedule_games = list(schedule_games) if schedule_games is not None else []
    appearance_entries = []
    team_entries = []
    for index in range(20):
        day = _day(index * 2)
        game = f"g{index}"
        if index < 10:
            team, opponent = TEAM_DEN, TEAM_LAL
            home_id, away_id = TEAM_DEN, TEAM_LAL
            minutes, fgm, fga = 20.0, 3, 8
        elif index < 19:
            team, opponent = TEAM_LAL, TEAM_DEN
            home_id, away_id = TEAM_LAL, TEAM_DEN
            minutes, fgm, fga = 40.0, 12, 25
        else:
            team, opponent = g19_team, g19_opp
            home_id, away_id = TEAM_DEN, TEAM_LAL
            minutes, fgm, fga = 40.0, 12, 25
        row = make_row(
            day, game=game, player="1627750", team=team, opponent=opponent,
            minutes=minutes, fgm=fgm, fga=fga, fg3a=3, fg3m=1, fta=2, ftm=2)
        rows.append(row)
        if generate_schedule:
            schedule_games.append(_game_entry(
                index, home_id=home_id, away_id=away_id))
        known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
            "T05:00:00+00:00"
        if index != 19 or save_g19:
            appearance_entries.append((row, known))
        team_entries.append(
            (_team_rows(game, day, home_id=home_id, away_id=away_id), known))
    snapshots = []
    if include_snapshot:
        issued = "2026-09-30T12:00:00+00:00"
        snapshots.append({
            "issued": issued,
            "body": _snapshot_body(issued, {
                "1627750": {"id": "1627750", "team": "DEN",
                       "nbaTeamId": TEAM_DEN}}),
        })
    db = _build_origin_db(
        path, schedule_games=schedule_games,
        appearance_entries=appearance_entries,
        team_game_entries=team_entries, snapshots=snapshots)
    return db, rows


def _outcome_rows(rows, *, overrides=None):
    out = []
    for index, row in enumerate(rows):
        item = copy.deepcopy(row)
        known_day = date.fromisoformat(str(row["date"])[:10]) + timedelta(
            days=1)
        item["_known_from"] = known_day.isoformat() + "T05:00:00+00:00"
        item["_current"] = True
        if overrides:
            item.update(overrides.get(index, {}))
        out.append(item)
    return out


def _row_copy_with_known(row, known_from):
    item = copy.deepcopy(row)
    item["_known_from"] = known_from
    item["_current"] = True
    return item


class C10bOriginOpportunityTestBase(unittest.TestCase):
    def _opportunities(self, index, dates, *, origins=None, **kwargs):
        return calibration_origin.build_pregame_opportunities(
            index, target_dates=dates, origins=origins, league="L",
            season="2026", roster="7", fallback_weights=WEIGHTS,
            **kwargs)


class C10bTargetIdentityTest(C10bOriginOpportunityTestBase):
    def test_legacy_actual_identity_mutation_labelled_diagnostic(self):
        rows_den = []
        for index in range(20):
            day = _day(index * 2)
            if index < 10:
                team, opponent, minutes, fgm, fga = (
                    "DEN", "LAL", 20.0, 3, 8)
            elif index < 19:
                team, opponent, minutes, fgm, fga = (
                    "LAL", "DEN", 40.0, 12, 25)
            else:
                team, opponent, minutes, fgm, fga = (
                    "DEN", "LAL", 40.0, 12, 25)
            rows_den.append(make_row(
                day, game=f"g{index}", player="1627750", team=team,
                opponent=opponent, minutes=minutes, fgm=fgm, fga=fga,
                fg3a=3, fg3m=1, fta=2, ftm=2))
        rows_lal = [dict(row) for row in rows_den]
        rows_lal[-1]["team"] = "LAL"
        rows_lal[-1]["opponent"] = "DEN"
        team_rows = []
        for row in rows_den:
            team_rows.extend(team_fixture_rows(row["game"], row["date"]))
        team_history = TeamHistory(team_rows)
        through = rows_den[-1]["date"]
        means = {}
        for label, rows in (("DEN", rows_den), ("LAL", rows_lal)):
            cases = calibration.replay_cases(
                {"1627750": rows}, team_history, STANDARD_WEIGHTS, through,
                max_cases=20, production=False)
            target = [case for case in cases if case.game == "g19"]
            self.assertEqual(len(target), 1)
            means[label] = float(target[0].base.mean())
            provenance = target[0].provenance
            self.assertEqual(
                provenance["opportunitySource"],
                "legacy_outcome_row_retrospective")
            self.assertFalse(provenance["opportunityFixedPregame"])
            self.assertTrue(provenance["opportunityDiagnosticOnly"])
            self.assertFalse(provenance["opportunityAuthoritative"])
            self.assertIn(
                "OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE",
                provenance["opportunityApproximationLabels"])
            self.assertEqual(provenance["labelStatus"],
                             "legacy_diagnostic")
        self.assertAlmostEqual(means["DEN"], 26.382291666666664, places=7)
        self.assertAlmostEqual(means["LAL"], 39.189583333333324, places=7)
        self.assertAlmostEqual(
            score(rows_den[-1], STANDARD_WEIGHTS), 41.7, places=6)
        self.assertAlmostEqual(
            score(rows_lal[-1], STANDARD_WEIGHTS), 41.7, places=6)

    def test_fixed_origin_opportunity_identity_and_draws_are_mutation_invariant(self):
        with TemporaryDirectory(prefix="c10b-target-") as tmp:
            db, rows = _twenty_game_fixture(Path(tmp) / "target.sqlite3")
            try:
                index = replay_origin.EvidenceIndex(db)
                dates = [_day(i * 2) for i in range(20)]
                opportunity_report = self._opportunities(index, dates)
                self.assertEqual(
                    opportunity_report["contractVersion"],
                    calibration_origin.ORIGIN_OPPORTUNITY_VERSION)
                self.assertEqual(
                    len(opportunity_report["opportunities"]), 19)
                self.assertEqual(
                    opportunity_report["diagnosticCandidates"][0]["gameId"],
                    "g0")
                for item in opportunity_report["opportunities"]:
                    self.assertEqual(
                        item["opportunitySource"],
                        calibration_origin.ORIGIN_OPPORTUNITY_SOURCE)
                    self.assertTrue(item["fixedPregame"])
                    self.assertTrue(item["authoritative"])
                    self.assertFalse(item["diagnosticOnly"])
                    self.assertLess(
                        replay_origin.parse_timestamp(
                            item["predictionOrigin"]),
                        replay_origin.parse_timestamp(item["tipoff"]))
                    self.assertIn(item["team"], {TEAM_DEN, TEAM_LAL})
                    self.assertIn(item["opponent"], {TEAM_DEN, TEAM_LAL})
                    self.assertNotEqual(item["team"], item["opponent"])
                g19_opportunity = next(
                    item for item in opportunity_report["opportunities"]
                    if item["gameId"] == "g19")
                self.assertEqual(g19_opportunity["targetDate"], "2026-11-08")
                self.assertEqual(g19_opportunity["predictionOrigin"],
                                 "2026-11-08T12:00:00+00:00")
                self.assertEqual(g19_opportunity["team"], TEAM_LAL)
                self.assertEqual(g19_opportunity["opponent"], TEAM_DEN)
                self.assertEqual(g19_opportunity["home"], TEAM_DEN)
                self.assertEqual(g19_opportunity["away"], TEAM_LAL)
                self.assertEqual(
                    g19_opportunity["opportunityEvidence"]["revisionId"],
                    opportunity_report["origins"][-1]["schedule"][
                        "revisionId"])
                # Repeated builds are deterministic and outcome-independent.
                again = self._opportunities(index, dates)
                self.assertEqual(
                    again["opportunitySetDigest"],
                    opportunity_report["opportunitySetDigest"])
                original_outcomes = _outcome_rows(rows)
                mutated_outcomes = _outcome_rows(rows, overrides={
                    19: {"team": TEAM_LAL, "opponent": TEAM_DEN}})
                reports = {}
                for label, outcome_rows in (
                        ("original", original_outcomes),
                        ("mutated", mutated_outcomes)):
                    report = calibration_origin.replay_cases_origin_report(
                        index=index, outcome_rows=outcome_rows,
                        through="2026-11-08", max_cases=20,
                        production=False, fit_information_cutoff=FIT_CUTOFF,
                        target_dates=dates, league="L", season="2026",
                        fallback_weights=WEIGHTS)
                    reports[label] = report
                    self.assertEqual(
                        report["provenance"]["opportunityReport"][
                            "opportunitySetDigest"],
                        opportunity_report["opportunitySetDigest"])
                    self.assertEqual(
                        report["counts"]["candidateOpportunities"], 19)
                    self.assertEqual(
                        [case.game for case in report["cases"]],
                        ["g14", "g15", "g16", "g17", "g18", "g19"])
                original_g19 = next(
                    case for case in reports["original"]["cases"]
                    if case.game == "g19")
                mutated_g19 = next(
                    case for case in reports["mutated"]["cases"]
                    if case.game == "g19")
                for key in ("team", "opponent", "home", "away", "origin",
                            "predictionOrigin", "caseId"):
                    self.assertEqual(
                        original_g19.provenance.get("originIdentity", {}).get(
                            key) if key in (
                                "team", "opponent", "home", "away")
                        else original_g19.provenance.get(key),
                        mutated_g19.provenance.get("originIdentity", {}).get(
                            key) if key in (
                                "team", "opponent", "home", "away")
                        else mutated_g19.provenance.get(key))
                self.assertEqual(
                    original_g19.provenance["seed"],
                    mutated_g19.provenance["seed"])
                self.assertEqual(
                    original_g19.provenance["profileSourceDigest"],
                    mutated_g19.provenance["profileSourceDigest"])
                self.assertTrue(np.array_equal(
                    original_g19.base, mutated_g19.base))
                self.assertTrue(np.array_equal(
                    original_g19.empirical, mutated_g19.empirical))
                self.assertEqual(
                    original_g19.provenance["outcomeAttachment"]["status"],
                    "out_of_universe")
                self.assertEqual(
                    mutated_g19.provenance["outcomeAttachment"]["status"],
                    "matched")
                self.assertEqual(
                    original_g19.provenance["labelStatus"],
                    "legacy_diagnostic")
                self.assertEqual(
                    mutated_g19.provenance["labelStatus"], "authoritative")
                self.assertEqual(
                    reports["original"]["counts"]["authoritativeCases"], 5)
                self.assertEqual(
                    reports["mutated"]["counts"]["authoritativeCases"], 6)
                # Removed or corrected outcome: universe/prediction inputs are
                # unchanged; only label attachment differs.
                no_g19 = _outcome_rows(
                    [row for index, row in enumerate(rows) if index != 19])
                removed_report = calibration_origin.replay_cases_origin_report(
                    index=index, outcome_rows=no_g19, through="2026-11-08",
                    max_cases=20, production=False,
                    fit_information_cutoff=FIT_CUTOFF, target_dates=dates,
                    league="L", season="2026", fallback_weights=WEIGHTS)
                self.assertEqual(
                    removed_report["provenance"]["opportunityReport"][
                        "opportunitySetDigest"],
                    opportunity_report["opportunitySetDigest"])
                self.assertEqual(
                    removed_report["counts"]["candidateOpportunities"], 19)
                self.assertEqual(removed_report["counts"]["pending"], 1)
                self.assertNotIn(
                    "g19", [case.game for case in removed_report["cases"]])
                # A valid corrected box keeps the D33 points identity:
                # 2*2 + 1 (three-pointer) + 2 (free throws) = 7.
                corrected = _outcome_rows(rows, overrides={
                    19: {"fgm": 2, "fga": 8, "pts": 7}})
                corrected_report = calibration_origin.replay_cases_origin_report(
                    index=index, outcome_rows=corrected, through="2026-11-08",
                    max_cases=20, production=False,
                    fit_information_cutoff=FIT_CUTOFF, target_dates=dates,
                    league="L", season="2026", fallback_weights=WEIGHTS)
                corrected_g19 = next(
                    case for case in corrected_report["cases"]
                    if case.game == "g19")
                self.assertTrue(np.array_equal(
                    original_g19.base, corrected_g19.base))
                self.assertEqual(
                    original_g19.provenance["profileSourceDigest"],
                    corrected_g19.provenance["profileSourceDigest"])
                self.assertNotEqual(original_g19.actual, corrected_g19.actual)
                # Direct pregame forecast is identical with no outcome row and
                # matches the released simulator under the same pregame inputs.
                direct_a = calibration_origin.forecast_opportunity(
                    index, g19_opportunity, league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                direct_b = calibration_origin.forecast_opportunity(
                    index, g19_opportunity, league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                self.assertEqual(
                    direct_a["profileSourceDigest"],
                    direct_b["profileSourceDigest"])
                self.assertEqual(direct_a["base"], direct_b["base"])
                self.assertEqual(
                    direct_a["profileSourceDigest"],
                    original_g19.provenance["profileSourceDigest"])
                self.assertEqual(direct_a["team"], TEAM_LAL)
                self.assertEqual(direct_a["opponent"], TEAM_DEN)
                evidence = index.evidence(
                    g19_opportunity["predictionOrigin"],
                    target_date="2026-11-08", policy="strict",
                    calibration_mode="none", include_team=True,
                    include_role_events=True, include_injuries=True,
                    include_schedule=True, league="L", season="2026",
                    scoring_weights=WEIGHTS,
                    scoring_provenance="test_explicit")
                released = replay_origin.production_forecast(
                    evidence, player_id="1627750",
                    game={"id": "g19", "gameId": "g19",
                          "date": "2026-11-08", "week": 3,
                          "home": g19_opportunity["home"],
                          "away": g19_opportunity["away"],
                          "tipoff": g19_opportunity["tipoff"]},
                    team=TEAM_LAL, opponent=TEAM_DEN,
                    target_date="2026-11-08", n=96,
                    seed=original_g19.provenance["seed"],
                    include_calibration=False)
                self.assertEqual(released["forecastBasis"],
                                 "assumes_playing")
                base_values = list(original_g19.base)
                self.assertAlmostEqual(
                    float(released["projectedFpts"]["p50"]),
                    float(np.quantile(base_values, .50)), places=2)
                self.assertAlmostEqual(
                    float(released["projectedFpts"]["p25"]),
                    float(np.quantile(base_values, .25)), places=2)
                self.assertEqual(released["opponent"], TEAM_DEN)
                # Public calibration.replay_cases dispatch uses the same
                # corrected origin producer.
                replay_list = calibration.replay_cases(
                    None, None, WEIGHTS, "2026-11-08", max_cases=20,
                    production=False, evidence_index=index,
                    outcome_rows=mutated_outcomes,
                    fit_information_cutoff=FIT_CUTOFF,
                    target_dates=dates, league="L", season="2026",
                    fallback_weights=WEIGHTS)
                replay_g19 = next(
                    case for case in replay_list if case.game == "g19")
                self.assertEqual(
                    replay_g19.provenance["opportunitySource"],
                    calibration_origin.ORIGIN_OPPORTUNITY_SOURCE)
                self.assertTrue(
                    replay_g19.provenance["opportunityFixedPregame"])
                self.assertTrue(
                    replay_g19.provenance["opportunityAuthoritative"])
                self.assertTrue(np.array_equal(
                    replay_g19.base, mutated_g19.base))
                self.assertEqual(len(replay_list.report["cases"]), 6)
            finally:
                db.close()

    def test_in_memory_fixed_opportunity_ignores_outcome_team_mutation(self):
        rows = []
        for index in range(20):
            day = _day(index * 2)
            if index < 10:
                team, opponent, minutes, fgm, fga = (
                    "DEN", "LAL", 20.0, 3, 8)
            elif index < 19:
                team, opponent, minutes, fgm, fga = (
                    "LAL", "DEN", 40.0, 12, 25)
            else:
                team, opponent, minutes, fgm, fga = (
                    "DEN", "LAL", 40.0, 12, 25)
            rows.append(make_row(
                day, game=f"g{index}", player="1627750", team=team,
                opponent=opponent, minutes=minutes, fgm=fgm, fga=fga,
                fg3a=3, fg3m=1, fta=2, ftm=2))
        team_rows = []
        for row in rows:
            team_rows.extend(team_fixture_rows(row["game"], row["date"]))
        team_history = TeamHistory(team_rows)
        through = rows[-1]["date"]
        opportunity = {
            "caseId": replay_origin.case_id(
                "2026-11-08T12:00:00+00:00", through, "1627750", "g19"),
            "gameId": "g19", "playerId": "1627750", "targetDate": through,
            "predictionOrigin": "2026-11-08T12:00:00+00:00",
            "team": "LAL", "opponent": "DEN",
            "home": "DEN", "away": "LAL",
            "tipoff": "2026-11-08T23:00:00+00:00",
            "opportunitySource": calibration_origin.ORIGIN_OPPORTUNITY_SOURCE,
            "opportunityEvidence": {
                "revisionId": "fixture-fixed",
                "availableAt": "2026-11-08T10:00:00+00:00"},
            "fixedPregame": True, "authoritative": True,
            "diagnosticOnly": False, "approximationLabels": [],
        }
        variants = {}
        for label in ("original", "mutated"):
            history = [dict(row) for row in rows]
            if label == "mutated":
                history[-1]["team"] = "LAL"
                history[-1]["opponent"] = "DEN"
            cases = calibration.replay_cases(
                {"1627750": history}, team_history, STANDARD_WEIGHTS, through,
                max_cases=20, production=False,
                opportunities=[copy.deepcopy(opportunity)],
                fit_information_cutoff=FIT_CUTOFF,
                allow_legacy_diagnostic=False)
            self.assertEqual(len(cases), 1)
            variants[label] = cases[0]
        self.assertTrue(np.array_equal(
            variants["original"].base, variants["mutated"].base))
        self.assertEqual(
            variants["original"].provenance["profileSourceDigest"],
            variants["mutated"].provenance["profileSourceDigest"])
        self.assertEqual(
            variants["original"].provenance["originIdentity"]["team"], "LAL")
        self.assertEqual(
            variants["mutated"].provenance["originIdentity"]["team"], "LAL")
        self.assertEqual(
            variants["original"].provenance["outcomeAttachment"]["status"],
            "out_of_universe")
        self.assertEqual(
            variants["mutated"].provenance["outcomeAttachment"]["status"],
            "matched")


class C10bScheduleAndIdentityTest(C10bOriginOpportunityTestBase):
    def test_missing_schedule_yields_no_authoritative_opportunity(self):
        with TemporaryDirectory(prefix="c10b-nosched-") as tmp:
            db, rows = _twenty_game_fixture(
                Path(tmp) / "nosched.sqlite3")
            try:
                db.execute("DELETE FROM schedule_revisions")
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                dates = [_day(i * 2) for i in range(20)]
                report = self._opportunities(index, dates)
                self.assertEqual(report["opportunities"], [])
                self.assertEqual(
                    report["coverage"]["authoritativeOriginCount"], 0)
                self.assertTrue(all(
                    not origin["authoritative"]
                    for origin in report["origins"]))
                self.assertTrue(report["origins"][0]["reasons"])
                no_fallback = calibration_origin.replay_cases_origin_report(
                    index=index, histories={"1627750": rows},
                    through="2026-11-08", max_cases=20,
                    production=False, fit_information_cutoff=FIT_CUTOFF,
                    target_dates=dates, league="L", season="2026",
                    fallback_weights=WEIGHTS,
                    allow_legacy_diagnostic=False)
                self.assertEqual(no_fallback["cases"], [])
                self.assertEqual(
                    no_fallback["counts"]["candidateOpportunities"], 0)
                self.assertFalse(
                    no_fallback["fitMetadata"]["authoritativeFitEligible"])
                fallback = calibration_origin.replay_cases_origin_report(
                    index=index, histories={"1627750": rows},
                    through="2026-11-08", max_cases=20,
                    production=False, fit_information_cutoff=FIT_CUTOFF,
                    target_dates=dates, league="L", season="2026",
                    fallback_weights=WEIGHTS,
                    allow_legacy_diagnostic=True)
                self.assertTrue(
                    fallback["provenance"]["legacyDiagnosticFallback"])
                self.assertTrue(fallback["cases"])
                for case in fallback["cases"]:
                    self.assertEqual(
                        case.provenance["opportunitySource"],
                        "legacy_outcome_row_retrospective")
                    self.assertTrue(
                        case.provenance["opportunityDiagnosticOnly"])
                    self.assertFalse(
                        case.provenance["opportunityFixedPregame"])
                    self.assertEqual(case.provenance["labelStatus"],
                                     "legacy_diagnostic")
                self.assertFalse(
                    fallback["fitMetadata"]["authoritativeFitEligible"])
            finally:
                db.close()

    def test_trade_after_origin_call_up_and_one_game_week(self):
        with TemporaryDirectory(prefix="c10b-trade-") as tmp:
            # Early target date sees the pre-trade roster/schedule membership;
            # a first LAL row is only observed after the early origin.
            schedule_games = []
            appearance_entries = []
            team_entries = []
            for index in range(16):
                day = _day(index * 2)
                game = f"g{index}"
                if index < 10:
                    home_id, away_id = TEAM_DEN, TEAM_LAL
                    team, opponent = TEAM_DEN, TEAM_LAL
                else:
                    home_id, away_id = TEAM_LAL, TEAM_DEN
                    team, opponent = TEAM_LAL, TEAM_DEN
                schedule_games.append(_game_entry(
                    index, home_id=home_id, away_id=away_id))
                row = make_row(
                    day, game=game, player="1627750", team=team,
                    opponent=opponent, minutes=30, fgm=7, fga=16,
                    fg3a=5, fg3m=2, fta=4, ftm=3)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append(
                    (_team_rows(game, day, home_id=home_id,
                                away_id=away_id), known))
                if index >= 10:
                    callup = make_row(
                        day, game=game, player="p_call", team=team,
                        opponent=opponent, minutes=25, fgm=5, fga=12,
                        fg3a=3, fg3m=1, fta=2, ftm=1)
                    appearance_entries.append((callup, known))
            issued = "2026-09-30T12:00:00+00:00"
            db = _build_origin_db(
                Path(tmp) / "trade.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN}}),
                }],
                boundaries=[
                    {"week": 1, "startAt": "2026-09-24T00:00:00+00:00",
                     "endAt": "2026-10-01T00:00:00+00:00"},
                    {"week": 2, "startAt": "2026-10-01T00:00:00+00:00",
                     "endAt": "2026-10-08T00:00:00+00:00"},
                    {"week": 3, "startAt": "2026-10-08T00:00:00+00:00",
                     "endAt": "2026-10-15T00:00:00+00:00"},
                    {"week": 4, "startAt": "2026-10-15T00:00:00+00:00",
                     "endAt": "2026-10-22T00:00:00+00:00"},
                    {"week": 5, "startAt": "2026-10-22T00:00:00+00:00",
                     "endAt": "2026-10-29T00:00:00+00:00"},
                    {"week": 6, "startAt": "2026-10-29T00:00:00+00:00",
                     "endAt": "2026-11-05T00:00:00+00:00"},
                ])
            try:
                index = replay_origin.EvidenceIndex(db)
                # Early target g10 (2026-10-21) before row/derived trade known.
                early = self._opportunities(
                    index, ["2026-10-21", "2026-10-25"])
                early_opps = {
                    (item["targetDate"], item["playerId"]): item
                    for item in early["opportunities"]}
                self.assertIn(("2026-10-21", "1627750"), early_opps)
                self.assertEqual(
                    early_opps[("2026-10-21", "1627750")]["team"], TEAM_DEN)
                self.assertIn(("2026-10-25", "1627750"), early_opps)
                self.assertEqual(
                    early_opps[("2026-10-25", "1627750")]["team"], TEAM_LAL)
                # Call-up absent from early origin universe (no snapshot row
                # and no history known by origin), present later once observed
                # team rows are origin-known.
                self.assertNotIn(("2026-10-21", "p_call"), early_opps)
                self.assertIn(("2026-10-25", "p_call"), early_opps)
                late_opp = early_opps[("2026-10-25", "p_call")]
                self.assertEqual(late_opp["team"], TEAM_LAL)
                self.assertEqual(late_opp["week"], 5)
                self.assertEqual(
                    late_opp["contextRow"]["weekAssignmentSource"],
                    "sleeper_matchup_boundaries")
                # One-game week calendar: week 5 has only g12/g13 games? The
                # week boundary is preserved in evidence and opportunity.
                self.assertEqual(late_opp["contextRow"]["week"], 5)
                self.assertTrue(
                    early["origins"][1]["schedule"]["boundaryRevisionId"])
            finally:
                db.close()

    def test_same_day_tipoff_restriction_and_one_game_week(self):
        with TemporaryDirectory(prefix="c10b-sameday-") as tmp:
            schedule_games = []
            appearance_entries = []
            team_entries = []
            for index in range(16):
                day = _day(index * 2)
                game = f"g{index}"
                # g15 target date 2026-11-01? START Oct1 + 30 = Oct31.
                schedule_games.append(_game_entry(
                    index, home_id=TEAM_DEN, away_id=TEAM_LAL))
                row = make_row(
                    day, game=game, player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append(
                    (_team_rows(game, day), known))
            target_day = _day(15 * 2)  # 2026-10-31
            # Early UTC tipoff on target date: noon origin would be after it.
            schedule_games[-1]["tipoff"] = target_day + "T00:30:00Z"
            issued = "2026-09-30T12:00:00+00:00"
            db = _build_origin_db(
                Path(tmp) / "sameday.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN}}),
                }],
                boundaries=[
                    {"week": 1, "startAt": "2026-09-24T00:00:00+00:00",
                     "endAt": "2026-10-01T00:00:00+00:00"},
                    {"week": 2, "startAt": "2026-10-01T00:00:00+00:00",
                     "endAt": "2026-10-08T00:00:00+00:00"},
                    {"week": 3, "startAt": "2026-10-08T00:00:00+00:00",
                     "endAt": "2026-10-15T00:00:00+00:00"},
                    {"week": 4, "startAt": "2026-10-15T00:00:00+00:00",
                     "endAt": "2026-10-22T00:00:00+00:00"},
                    {"week": 5, "startAt": "2026-10-22T00:00:00+00:00",
                     "endAt": "2026-10-29T00:00:00+00:00"},
                    {"week": 6, "startAt": "2026-10-29T00:00:00+00:00",
                     "endAt": "2026-11-05T00:00:00+00:00"},
                ])
            try:
                index = replay_origin.EvidenceIndex(db)
                rejected = self._opportunities(index, [target_day])
                self.assertEqual(rejected["opportunities"], [])
                self.assertEqual(
                    rejected["opportunityErrors"].get(
                        calibration_origin.
                        OPPORTUNITY_ERROR_ORIGIN_NOT_BEFORE_TIPOFF), 1)
                valid_origin = (
                    date.fromisoformat(target_day) - timedelta(days=1)
                ).isoformat() + "T12:00:00+00:00"
                valid = self._opportunities(
                    index, [target_day],
                    origins={target_day: valid_origin})
                self.assertEqual(len(valid["opportunities"]), 1)
                item = valid["opportunities"][0]
                self.assertTrue(item["authoritative"])
                self.assertLess(
                    replay_origin.parse_timestamp(item["predictionOrigin"]),
                    replay_origin.parse_timestamp(item["tipoff"]))
                self.assertEqual(item["contextRow"]["week"], 6)
                self.assertEqual(
                    item["contextRow"]["weekAssignmentSource"],
                    "sleeper_matchup_boundaries")
                # Add a same-day final appearance row known before noon; it
                # remains excluded from origin priors/forecast inputs.
                same_day_row = make_row(
                    target_day, game="g-same-day", player="p_same",
                    team=TEAM_DEN, opponent=TEAM_LAL, minutes=35)
                service._save_appearances(
                    db, [same_day_row], target_day + "T06:00:00+00:00",
                    source="fixture")
                db.commit()
                index2 = replay_origin.EvidenceIndex(db)
                before = calibration_origin.forecast_opportunity(
                    index, valid["opportunities"][0], league="L",
                    season="2026", fallback_weights=WEIGHTS,
                    production=False)
                after = calibration_origin.forecast_opportunity(
                    index2, valid["opportunities"][0], league="L",
                    season="2026", fallback_weights=WEIGHTS,
                    production=False)
                self.assertEqual(before["profileSourceDigest"],
                                 after["profileSourceDigest"])
                self.assertEqual(before["base"], after["base"])
                context = after["context"]
                self.assertEqual(context["provenance"]["coverage"][
                    "sameDayTargetRowsExcluded"], 0)
                self.assertTrue(all(
                    str(row.get("date", ""))[:10] < target_day
                    for row in context["priorRows"]))
                self.assertNotIn(
                    "p_same", [row.get("player")
                               for row in context["priorRows"]])
            finally:
                db.close()


class C10bHistoricalRevisionTest(C10bOriginOpportunityTestBase):
    def test_later_appearance_and_team_pace_correction_preserves_earlier_revision(self):
        with TemporaryDirectory(prefix="c10b-revision-") as tmp:
            schedule_games = []
            appearance_entries = []
            team_entries = []
            for index in range(18):
                day = _day(index * 2)
                game = f"g{index}"
                schedule_games.append(_game_entry(
                    index, home_id=TEAM_DEN, away_id=TEAM_LAL))
                row = make_row(
                    day, game=game, player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL, minutes=30, fgm=7, fga=16,
                    fg3a=5, fg3m=2, fta=4, ftm=3)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append(
                    (_team_rows(game, day), known))
            issued = "2026-09-30T12:00:00+00:00"
            db = _build_origin_db(
                Path(tmp) / "revision.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN}}),
                }])
            try:
                index = replay_origin.EvidenceIndex(db)
                early_day = _day(15 * 2)  # Oct 31
                late_day = _day(16 * 2)   # Nov 2
                early_opps = self._opportunities(index, [early_day, late_day])
                by_day = {item["targetDate"]: item
                          for item in early_opps["opportunities"]}
                early_before = calibration_origin.forecast_opportunity(
                    index, by_day[early_day], league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                # Later correction to prior game g14 (Oct 29): box/period row
                # and team pace 100 -> 115, first observed Nov 1 12:00.
                corrected_row = make_row(
                    _day(14 * 2), game="g14", player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL, minutes=40, fgm=12, fga=25,
                    fg3a=3, fg3m=1, fta=2, ftm=2)
                service._save_appearances(
                    db, [corrected_row], "2026-11-01T12:00:00+00:00",
                    source="verified_correction")
                corrected_team_rows = _team_rows(
                    "g14", _day(14 * 2), pace=115.0)
                service._save_team_games(
                    db, corrected_team_rows, "2026-11-01T12:00:00+00:00",
                    source="verified_correction")
                db.commit()
                index2 = replay_origin.EvidenceIndex(db)
                early_after = calibration_origin.forecast_opportunity(
                    index2, by_day[early_day], league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                late_after = calibration_origin.forecast_opportunity(
                    index2, by_day[late_day], league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                self.assertEqual(early_before["base"], early_after["base"])
                self.assertEqual(
                    early_before["matchupValues"],
                    early_after["matchupValues"])
                self.assertNotEqual(early_after["base"], late_after["base"])
                early_ctx = early_after["context"]
                late_ctx = late_after["context"]
                early_g14 = next(
                    row for row in early_ctx["priorRows"]
                    if row.get("game") == "g14")
                late_g14 = next(
                    row for row in late_ctx["priorRows"]
                    if row.get("game") == "g14")
                self.assertEqual(early_g14["fgm"], 7)
                self.assertEqual(late_g14["fgm"], 12)
                self.assertEqual(early_g14["min"], 30.0)
                self.assertEqual(late_g14["min"], 40.0)
                early_team = early_ctx["teamHistory"].by_team[TEAM_DEN]
                late_team = late_ctx["teamHistory"].by_team[TEAM_DEN]
                early_pace = next(
                    row["pace"] for row in early_team
                    if row.get("game") == "g14")
                late_pace = next(
                    row["pace"] for row in late_team
                    if row.get("game") == "g14")
                self.assertEqual(early_pace, 100.0)
                self.assertEqual(late_pace, 115.0)
                self.assertGreater(
                    early_ctx["provenance"]["coverage"][
                        "revisionRowsSelected"], 0)
                self.assertGreater(
                    early_ctx["provenance"]["coverage"][
                        "appearanceRevisionRowsSelected"], 0)
                self.assertGreater(
                    early_ctx["provenance"]["coverage"][
                        "teamRevisionRowsSelected"], 0)
                self.assertEqual(early_ctx["paceByGame"][("g14", TEAM_DEN)],
                                 100.0)
                self.assertEqual(late_ctx["paceByGame"][("g14", TEAM_DEN)],
                                 115.0)
            finally:
                db.close()

    def test_role_event_revision_resolved_per_origin(self):
        with TemporaryDirectory(prefix="c10b-role-") as tmp:
            db, rows = _twenty_game_fixture(
                Path(tmp) / "role.sqlite3")
            try:
                initial_known = "2026-10-27T12:00:00+00:00"
                correction_known = "2026-11-01T12:00:00+00:00"
                initial = {
                    "player": "1627750", "event_type": "minutes_restriction",
                    "effective_date": "2026-10-28",
                    "known_from": initial_known,
                    "end_date": "2026-10-30", "note": "one day",
                    "observed_at": initial_known,
                }
                correction = {
                    "player": "1627750", "event_type": "minutes_restriction",
                    "effective_date": "2026-10-28",
                    "known_from": initial_known,
                    "end_date": "2026-11-10", "note": "extended",
                    "observed_at": correction_known,
                }
                try:
                    from . import role_events as role_store
                except Exception:
                    role_store = None
                if role_store is not None and hasattr(
                        role_store, "record_event"):
                    for event in (initial, correction):
                        role_store.record_event(
                            db, player=event["player"],
                            event_type=event["event_type"],
                            effective_date=event["effective_date"],
                            known_from=event["known_from"],
                            end_date=event["end_date"], note=event["note"],
                            observed_at=event["observed_at"],
                            recorded_at=event["observed_at"],
                            source="fixture_documented")
                else:
                    for event in (initial, correction):
                        body = {
                            "player": event["player"],
                            "type": event["event_type"],
                            "effectiveDate": event["effective_date"],
                            "knownFrom": event["known_from"],
                            "endDate": event["end_date"],
                            "note": event["note"],
                            "team": None,
                            "source": "documented_role_event",
                        }
                        db.execute(
                            "INSERT OR REPLACE INTO role_events "
                            "(player,effective_date,event_type,known_from,body) "
                            "VALUES (?,?,?,?,?)",
                            (event["player"], event["effective_date"],
                             event["event_type"], event["known_from"],
                             replay_origin.pack(body)))
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                early_day = "2026-10-29"
                late_day = "2026-11-02"
                report = self._opportunities(index, [early_day, late_day])
                by_day = {item["targetDate"]: item
                          for item in report["opportunities"]}
                early_origin = replay_origin.parse_timestamp(
                    by_day[early_day]["predictionOrigin"])
                late_origin = replay_origin.parse_timestamp(
                    by_day[late_day]["predictionOrigin"])
                early_events, early_prov = (
                    calibration_origin.resolve_role_events_at(
                        index, early_origin))
                late_events, late_prov = (
                    calibration_origin.resolve_role_events_at(
                        index, late_origin))
                early_event = early_events["1627750"][0]
                late_event = late_events["1627750"][0]
                self.assertEqual(early_event["note"], "one day")
                self.assertEqual(early_event["endDate"], "2026-10-30")
                self.assertEqual(late_event["note"], "extended")
                self.assertEqual(late_event["endDate"], "2026-11-10")
                self.assertNotEqual(
                    early_prov["selectedEventVersionDigest"],
                    late_prov["selectedEventVersionDigest"])
                self.assertNotEqual(
                    by_day[early_day]["opportunityEvidence"][
                        "roleEventVersionDigest"],
                    by_day[late_day]["opportunityEvidence"][
                        "roleEventVersionDigest"])
                self.assertEqual(
                    early_origin.isoformat(),
                    by_day[early_day]["predictionOrigin"])
            finally:
                db.close()

    def test_injury_report_and_clear_are_origin_known(self):
        with TemporaryDirectory(prefix="c10b-injury-") as tmp:
            schedule_games = []
            appearance_entries = []
            team_entries = []
            for index in range(16):
                day = _day(index * 2)
                game = f"g{index}"
                schedule_games.append(_game_entry(
                    index, home_id=TEAM_DEN, away_id=TEAM_LAL))
                row = make_row(
                    day, game=game, player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL, minutes=30)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append((_team_rows(game, day), known))
            target_day = _day(15 * 2)  # 2026-10-31
            target_game = "g15"
            # Set tipoff late enough for evening clear qualification.
            schedule_games[-1]["tipoff"] = target_day + "T23:00:00Z"
            issued = "2026-09-30T12:00:00+00:00"
            db = _build_origin_db(
                Path(tmp) / "injury.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN}}),
                }])
            try:
                from . import injury_report_history as history
                out_edition = make_edition(
                    "2026-10-30T18:00:00+00:00",
                    observed="2026-10-30T18:05:00+00:00",
                    game_id=target_game, date=target_day,
                    home="DEN", away="LAL", matchup="LAL@DEN",
                    home_name="Denver Nuggets",
                    away_name="Los Angeles Lakers",
                    tipoff=target_day + "T23:00:00Z",
                    statuses=[(target_game, "1627750", "Out", "DEN")],
                    slots={"DEN": "submitted", "LAL": "submitted"},
                    source="NBA_INJURY_REPORT")
                history.ingest_edition(
                    db, out_edition, source="NBA_INJURY_REPORT",
                    observed_at="2026-10-30T18:05:00+00:00",
                    recorded_at="2026-10-30T18:05:00+00:00")
                clear_edition = make_edition(
                    "2026-10-31T08:00:00+00:00",
                    observed="2026-10-31T08:01:00+00:00",
                    game_id=target_game, date=target_day,
                    home="DEN", away="LAL", matchup="LAL@DEN",
                    home_name="Denver Nuggets",
                    away_name="Los Angeles Lakers",
                    tipoff=target_day + "T23:00:00Z",
                    statuses=[], slots={"DEN": "submitted", "LAL": "submitted"},
                    source="NBA_INJURY_REPORT")
                history.ingest_edition(
                    db, clear_edition, source="NBA_INJURY_REPORT",
                    observed_at="2026-10-31T08:01:00+00:00",
                    recorded_at="2026-10-31T08:01:00+00:00")
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                cases = {}
                for label, origin in (
                        ("before_report", "2026-10-30T12:00:00+00:00"),
                        ("out", "2026-10-31T06:00:00+00:00"),
                        ("cleared", "2026-10-31T10:00:00+00:00")):
                    report = self._opportunities(
                        index, [target_day], origins={target_day: origin})
                    self.assertEqual(len(report["opportunities"]), 1)
                    self.assertEqual(
                        report["origins"][0]["injuryProvenance"]["mode"],
                        "durable_strict")
                    forecast = calibration_origin.forecast_opportunity(
                        index, report["opportunities"][0], league="L",
                        season="2026", fallback_weights=WEIGHTS,
                        production=False)
                    cases[label] = forecast
                self.assertEqual(
                    cases["before_report"]["injuryStatus"], "unknown")
                self.assertEqual(
                    cases["before_report"]["injuryForecastBasis"],
                    "assumes_playing")
                self.assertGreater(
                    float(np.mean(cases["before_report"]["base"])), 0.0)
                self.assertEqual(cases["out"]["injuryStatus"], "out")
                self.assertEqual(cases["out"]["injuryForecastBasis"],
                                 "official_status_zero")
                self.assertTrue(all(
                    value == 0.0 for value in cases["out"]["base"]))
                self.assertEqual(cases["cleared"]["injuryStatus"],
                                 "not_listed")
                self.assertEqual(cases["cleared"]["injuryForecastBasis"],
                                 "assumes_playing")
                self.assertEqual(cases["before_report"]["base"],
                                 cases["cleared"]["base"])
                self.assertGreater(
                    float(np.mean(cases["cleared"]["base"])), 0.0)
            finally:
                db.close()

    def test_long_history_and_missing_older_revision_coverage(self):
        with TemporaryDirectory(prefix="c10b-long-") as tmp:
            schedule_games = []
            appearance_entries = []
            team_entries = []
            total_games = 120
            for index in range(total_games):
                day = (START + timedelta(days=index * 2)).isoformat()
                game = f"g{index}"
                schedule_games.append(_game_entry(
                    index, home_id=TEAM_DEN, away_id=TEAM_LAL))
                row = make_row(
                    day, game=game, player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL, minutes=30)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append((_team_rows(game, day), known))
            issued = "2026-09-30T12:00:00+00:00"
            # Seed an expired historical frame: coverage says it existed
            # earlier, current row only known after the target origin.
            old_day = (START - timedelta(days=5)).isoformat()
            old_row = make_row(
                old_day, game="old-g", player="p_old", team=TEAM_DEN,
                opponent=TEAM_LAL)
            db = _build_origin_db(
                Path(tmp) / "long.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN},
                        "p_old": {"id": "p_old", "team": "DEN",
                                  "nbaTeamId": TEAM_DEN}}),
                }],
                raw_extra_rows=[
                    ("INSERT OR REPLACE INTO appearances "
                     "(game,player,date,body,known_from) VALUES (?,?,?,?,?)",
                     ("old-g", "p_old", old_day, replay_origin.pack(old_row),
                      "2028-01-01T00:00:00+00:00")),
                    ("INSERT OR REPLACE INTO appearance_coverage "
                     "(game,player,first_known_from) VALUES (?,?,?)",
                     ("old-g", "p_old", "2026-01-01T00:00:00+00:00")),
                ])
            try:
                index = replay_origin.EvidenceIndex(db)
                target_dates = [
                    (START + timedelta(days=index_ * 2)).isoformat()
                    for index_ in (total_games - 3, total_games - 2,
                                   total_games - 1)]
                through = target_dates[-1]
                report = calibration_origin.replay_cases_origin_report(
                    index=index, outcome_rows=_outcome_rows([
                        row for row, _ in appearance_entries[-3:]]),
                    through=through, max_cases=10, production=False,
                    fit_information_cutoff="2027-06-01T12:00:00+00:00",
                    target_dates=target_dates, league="L", season="2026",
                    fallback_weights=WEIGHTS)
                self.assertEqual(len(report["cases"]), 3)
                for case in report["cases"]:
                    self.assertGreater(
                        len(case.provenance["profileIdentity"].get(
                            "sourceDigest", "")), 10)
                    self.assertGreaterEqual(len(case.base), 96)
                report_long = calibration_origin.replay_cases_origin_report(
                    index=index, outcome_rows=_outcome_rows([
                        row for row, _ in appearance_entries[-3:]]),
                    through=through, max_cases=10, production=False,
                    fit_information_cutoff="2027-06-01T12:00:00+00:00",
                    target_dates=target_dates, league="L", season="2026",
                    fallback_weights=WEIGHTS)
                self.assertEqual(len(report_long["cases"]), 3)
                self.assertTrue(
                    report_long["provenance"]["missingOlderRevisions"])
                self.assertGreaterEqual(
                    report_long["sourceCounts"][
                        "missingOlderRevisionsCases"], 1)
                self.assertTrue(any(
                    case.provenance["coverage"]["missingOlderRevisions"]
                    for case in report_long["cases"]))
            finally:
                db.close()


class C10bCallSiteIntegrationTest(C10bOriginOpportunityTestBase):
    def _refresh_fixture_db(self, path):
        db, rows = _twenty_game_fixture(
            path, g19_team=TEAM_LAL, g19_opp=TEAM_DEN)
        # Add raw NBA schedule + boundaries inputs needed by service refresh.
        nba_schedule = {
            "leagueSchedule": {
                "seasonYear": "2026-27",
                "gameDates": [{
                    "gameDate": "2026-12-05",
                    "games": [{
                        "gameId": "0022600901",
                        "gameDateEst": "2026-12-05T00:00:00",
                        "gameDateTimeUTC": "2026-12-05T00:30:00Z",
                        "gameStatus": 1, "weekNumber": 8,
                        "homeTeam": {
                            "teamId": int(TEAM_DEN), "teamTricode": "DEN",
                            "teamCity": "Denver", "teamName": "Nuggets"},
                        "awayTeam": {
                            "teamId": int(TEAM_LAL), "teamTricode": "LAL",
                            "teamCity": "Los Angeles",
                            "teamName": "Lakers"},
                    }],
                }],
            },
        }
        service._put(
            db, "schedule",
            [nba_schedule, "2026-11-10T12:00:00+00:00"])
        import datetime as dt
        start = dt.datetime(2026, 9, 30, tzinfo=dt.timezone.utc)
        boundaries = []
        for week in range(1, 20):
            start_at = start + dt.timedelta(days=7 * (week - 1))
            end_at = start_at + dt.timedelta(days=7)
            boundaries.append({
                "week": week, "startAt": start_at.isoformat(),
                "endAt": end_at.isoformat()})
        schedule.import_boundaries(
            db, league="L", season="2026", boundaries=boundaries,
            known_from="2026-09-30T00:00:00+00:00",
            source="sleeper_matchup_calendar", verified=True)
        db.commit()
        return db, rows

    def test_refresh_and_prefix_fit_use_shared_corrected_producer(self):
        with TemporaryDirectory(prefix="c10b-callsite-") as tmp:
            db, rows = self._refresh_fixture_db(
                Path(tmp) / "callsite.sqlite3")
            try:
                issued = "2026-11-10T12:00:00+00:00"
                settings = {
                    "season": "2026", "name": "Frozen League",
                    "scoring_settings": dict(STANDARD_WEIGHTS),
                }
                rosters = [{
                    "roster_id": "7", "owner_id": "owner1",
                    "players": ["sleeper1"], "starters": ["sleeper1"],
                }]
                directory = {"sleeper1": {
                    "full_name": "Test Player", "team": "DEN",
                    "active": True}}
                people = {"1627750": {"id": "1627750", "name": "Test Player",
                                 "team": "DEN",
                                 "nbaTeamId": TEAM_DEN}}
                by_sleeper = {"sleeper1": "1627750"}
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(settings, rosters, directory,
                                      "owner1")), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={"1627750": "Test Player"}), \
                        mock.patch.object(
                            sources, "build_identity",
                            return_value=(people, by_sleeper)), \
                        mock.patch.object(
                            sources, "latest_injuries",
                            return_value=(
                                replay_origin.parse_timestamp(issued), {}, set())), \
                        mock.patch.object(
                            sources, "http_json",
                            side_effect=AssertionError("network")), \
                        mock.patch.object(
                            calibration_origin,
                            "replay_cases_origin_report",
                            wraps=calibration_origin.
                            replay_cases_origin_report) as refresh_spy:
                    service.refresh(
                        db, "L", "tester", offline=True, archive_dir=None,
                        roster="7",
                        now=replay_origin.parse_timestamp(issued))
                    self.assertEqual(refresh_spy.call_count, 1)
                snapshot_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' "
                    "AND roster='7' AND issued=?", (issued,)).fetchone()
                snapshot = replay_origin.unpack(snapshot_row[0])
                validation = snapshot["validation"]
                self.assertEqual(validation["source"],
                                 "uncalibrated_fallback")
                self.assertTrue(validation["refitPending"])
                attempt = validation["fitAttempt"]
                self.assertEqual(attempt["fitStatus"],
                                 "UNAVAILABLE_INSUFFICIENT_LABEL_DATE_BLOCKS")
                self.assertEqual(
                    attempt["counts"]["candidateOpportunities"], 19)
                self.assertEqual(
                    attempt["counts"]["authoritativeCases"], 6)
                self.assertTrue(attempt["originEvidenceAuthoritative"])
                self.assertEqual(
                    attempt["opportunitySourceCounts"],
                    {calibration_origin.ORIGIN_OPPORTUNITY_SOURCE: 6})
                self.assertEqual(
                    attempt["outcomeAttachmentCounts"],
                    {"matched": 6})
                # No calibration artifact is fabricated when the authoritative
                # fit is unavailable.
                self.assertEqual([
                    record for record in
                    replay_origin.list_artifact_records(db)
                    if record["kind"] == "calibration"
                    and not record["legacy"]], [])
                # EvidenceIndex prefix fit calls the same corrected producer.
                index = replay_origin.EvidenceIndex(db)
                with mock.patch.object(
                        calibration_origin,
                        "replay_cases_origin_report",
                        wraps=calibration_origin.
                        replay_cases_origin_report) as prefix_spy:
                    evidence = index.evidence(
                        issued, target_date="2026-11-09", policy="strict",
                        calibration_mode="prefix", include_team=True,
                        include_role_events=True, include_injuries=True,
                        include_schedule=True, league="L", season="2026",
                        scoring_weights=WEIGHTS,
                        scoring_provenance="test_explicit",
                        fallback_weights=WEIGHTS)
                    self.assertEqual(prefix_spy.call_count, 1)
                selection = evidence["calibrationSelection"]
                self.assertEqual(selection["reason"],
                                 "PREFIX_FIT_UNAVAILABLE")
                prefix_attempt = selection["fitAttempt"]
                self.assertEqual(
                    prefix_attempt["fitStatus"],
                    "UNAVAILABLE_INSUFFICIENT_LABEL_DATE_BLOCKS")
                self.assertEqual(
                    prefix_attempt["fitInformationCutoffSource"],
                    "replay_origin")
                self.assertEqual(
                    prefix_attempt["counts"]["candidateOpportunities"], 19)
                self.assertEqual(
                    prefix_attempt["counts"]["authoritativeCases"], 6)
                self.assertTrue(
                    prefix_attempt["originEvidenceAuthoritative"])
                self.assertEqual(
                    evidence["calibration"]["source"],
                    "uncalibrated_fallback")
                unavailable_entry = next(
                    item for item in evidence["unavailable"]
                    if item["evidence"] == "calibration_artifact")
                self.assertIn("fitAttempt", unavailable_entry)
                self.assertEqual(
                    unavailable_entry["fitAttempt"]["counts"][
                        "authoritativeCases"], 6)
            finally:
                db.close()

    def test_successful_fit_metadata_assembly_uses_origin_context(self):
        with TemporaryDirectory(prefix="c10b-fitmeta-") as tmp:
            db, rows = _twenty_game_fixture(
                Path(tmp) / "fitmeta.sqlite3",
                g19_team=TEAM_LAL, g19_opp=TEAM_DEN)
            try:
                index = replay_origin.EvidenceIndex(db)
                dates = [_day(i * 2) for i in range(20)]
                diagnostics = {}
                real_prepare = calibration._prepare_release_selection

                def small_split_prepare(cases, **kwargs):
                    # The C10a timing fixture has six authoritative cases,
                    # below the C12 release sample minima.  Keep the real
                    # origin cases/context but give a bounded diagnostic split
                    # so metadata assembly through the C12 path can be
                    # inspected (the gate itself fails closed on sample size).
                    prepared = real_prepare(cases, **kwargs)
                    allowed = list(prepared["allowed"])
                    pre = calibration.predeclare_selection(
                        allowed, through=kwargs.get("through"),
                        scoring=kwargs.get("scoring"),
                        development_start=allowed[2].day,
                        release_check_start=allowed[4].day,
                        source="derived_within_call",
                        frozen_before_outcomes=False)
                    train, development, release = \
                        calibration._partition_cases(allowed, pre)
                    prepared.update({
                        "reason": None,
                        "predeclaration": pre,
                        "train": train,
                        "development": development,
                        "release": release,
                    })
                    return prepared

                with mock.patch.object(
                        calibration, "_prepare_release_selection",
                        side_effect=small_split_prepare):
                    result = calibration.fit_release(
                        None, None, WEIGHTS, "2026-11-08",
                        evidence_index=index, target_dates=dates,
                        fit_information_cutoff=FIT_CUTOFF,
                        fit_cutoff_source="refresh_issued",
                        league="L", season="2026", roster="7",
                        fallback_weights=WEIGHTS,
                        diagnostics=diagnostics)
                self.assertIsNotNone(result)
                metadata = result["fitMetadata"]
                self.assertEqual(metadata["fitStatus"],
                                 "fit_authoritative_labels")
                self.assertTrue(metadata["authoritativeFitEligible"])
                self.assertFalse(metadata["diagnosticOnly"])
                self.assertTrue(metadata["originEvidenceAuthoritative"])
                self.assertEqual(metadata["fitCasesUsed"], 6)
                self.assertEqual(metadata["authoritativeFitLabelsUsed"], 6)
                self.assertEqual(
                    result["replayProvenance"]["mode"],
                    "chronological_origin_known_opportunities")
                self.assertEqual(
                    result["replayProvenance"]["originContextVersion"],
                    "c10b-origin-context-1")
                self.assertTrue(diagnostics["fitResultAvailable"])
                self.assertTrue(diagnostics["originEvidenceAuthoritative"])
                self.assertEqual(
                    diagnostics["opportunitySourceCounts"],
                    {calibration_origin.ORIGIN_OPPORTUNITY_SOURCE: 6})
                self.assertFalse(result["releaseCheck"]["gatePassed"])
                self.assertTrue(result["releaseCheck"]["retainedDefault"])
                self.assertTrue(diagnostics["releasedFallbackRetained"])
            finally:
                db.close()


# Prefix fit cache

class EvidencePrefixCalibrationCacheTest(unittest.TestCase):
    T_OLD = "2026-12-12T01:00:00+00:00"
    T_NEW = "2026-12-12T14:00:00+00:00"
    ORIGIN_LATE = "2026-12-12T16:00:00+00:00"
    ORIGIN_EARLY = "2026-12-12T13:00:00+00:00"
    TARGET = "2026-12-12"

    def _seed_revision_db(self, tmp):
        db = service.connect(Path(tmp) / "c11-repro.db")
        service._save_appearances(
            db, [app_row(19, day="2026-12-11")], self.T_OLD)
        corrected = dict(app_row(17, day="2026-12-11"), fgm=6)
        service._save_appearances(db, [corrected], self.T_NEW)
        db.commit()
        return db

    @staticmethod
    def _evidence(index, origin, **overrides):
        kwargs = {
            "target_date": EvidencePrefixCalibrationCacheTest.TARGET,
            "policy": "strict",
            "scoring_weights": {"pts": 1},
            "scoring_provenance": "probe",
            "scoring_version_value": "probe-score-v1",
            "calibration_mode": "prefix",
            "include_team": False,
            "include_role_events": False,
            "include_injuries": False,
            "include_schedule": False,
        }
        kwargs.update(overrides)
        return index.evidence(origin, **kwargs)

    def _fake_fit(self, calls):
        def fit_release(histories, team_history, scoring, through, **kwargs):
            probe = histories["p1"][0]["pts"]
            calls.append({
                "probe": probe, "through": through,
                "origin": kwargs.get("fit_information_cutoff"),
                "kwargs": sorted(kwargs),
            })
            return {
                "modelVersion": "probe", "through": through, "cdf": None,
                "probe": probe, "call": len(calls),
            }
        return fit_release

    def test_audit_repro_separate_revision_vintages_hit_miss_and_order(self):
        with TemporaryDirectory() as tmp:
            db = self._seed_revision_db(tmp)
            try:
                calls = []
                fit_mock = self._fake_fit(calls)
                captured = {}
                with mock.patch.object(calibration, "fit_release", side_effect=fit_mock):
                    # Forward order: later vintage first, then earlier origin.
                    index = replay_origin.EvidenceIndex(db)
                    late = self._evidence(index, self.ORIGIN_LATE)
                    self.assertEqual(late["histories"]["p1"][0]["pts"], 17)
                    self.assertEqual(late["calibration"]["probe"], 17)
                    self.assertEqual(late["calibration"]["_artifact"]["cacheStatus"], "miss")
                    late_id = late["calibration"]["fitIdentity"]
                    self.assertEqual(late_id["identityVersion"],
                                     replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION)
                    self.assertEqual(late_id["fitCutoff"], self.ORIGIN_LATE)
                    self.assertEqual(late_id["config"]["fitCutoff"], self.ORIGIN_LATE)
                    self.assertEqual(len(calls), 1)
                    if "fit_information_cutoff" in calls[0]["kwargs"]:
                        self.assertEqual(calls[0]["origin"], self.ORIGIN_LATE)
                    # Repeated identical origin reuses one fit.
                    late_again = self._evidence(index, self.ORIGIN_LATE)
                    self.assertEqual(late_again["calibration"]["probe"], 17)
                    self.assertEqual(
                        late_again["calibration"]["_artifact"]["cacheStatus"], "hit")
                    self.assertTrue(late_again["calibration"]["_artifact"]["cacheHit"])
                    self.assertEqual(
                        late_again["calibration"]["fitIdentity"]["cacheKey"],
                        late_id["cacheKey"])
                    self.assertEqual(len(calls), 1)
                    # Earlier origin has older actual history (19) and must fit
                    # separately, not reuse the later-vintage probe.
                    early = self._evidence(index, self.ORIGIN_EARLY)
                    self.assertEqual(early["histories"]["p1"][0]["pts"], 19)
                    self.assertEqual(early["calibration"]["probe"], 19)
                    self.assertEqual(early["calibration"]["_artifact"]["cacheStatus"], "miss")
                    early_id = early["calibration"]["fitIdentity"]
                    self.assertNotEqual(early_id["cacheKey"], late_id["cacheKey"])
                    self.assertNotEqual(
                        early_id["content"]["histories"]["digest"],
                        late_id["content"]["histories"]["digest"])
                    self.assertEqual(len(calls), 2)
                    if "fit_information_cutoff" in calls[1]["kwargs"]:
                        self.assertEqual(calls[1]["origin"], self.ORIGIN_EARLY)
                    # Repeat earlier origin is a hit; still two total fits.
                    early_again = self._evidence(index, self.ORIGIN_EARLY)
                    self.assertEqual(early_again["calibration"]["probe"], 19)
                    self.assertEqual(
                        early_again["calibration"]["_artifact"]["cacheStatus"], "hit")
                    self.assertEqual(len(calls), 2)
                    captured["late_id"] = late_id
                    captured["early_id"] = early_id
                    self.assertNotIn("2026-12-11", repr(index.cache)[:200])

                    # Fresh index, forward order: deterministic identities.
                    calls_forward = []
                    with mock.patch.object(
                            calibration, "fit_release",
                            side_effect=self._fake_fit(calls_forward)):
                        index_f = replay_origin.EvidenceIndex(db)
                        f_late = self._evidence(index_f, self.ORIGIN_LATE)
                        f_early = self._evidence(index_f, self.ORIGIN_EARLY)
                        self.assertEqual(f_late["calibration"]["probe"], 17)
                        self.assertEqual(f_early["calibration"]["probe"], 19)
                        self.assertEqual(len(calls_forward), 2)
                        self.assertEqual(
                            f_late["calibration"]["fitIdentity"]["cacheKey"],
                            late_id["cacheKey"])
                        self.assertEqual(
                            f_early["calibration"]["fitIdentity"]["cacheKey"],
                            early_id["cacheKey"])

                    # Fresh index, reverse/shuffled order: same per-origin output
                    # and same identities for the same consumed content.
                    calls_reverse = []
                    with mock.patch.object(
                            calibration, "fit_release",
                            side_effect=self._fake_fit(calls_reverse)):
                        index_r = replay_origin.EvidenceIndex(db)
                        r_early = self._evidence(index_r, self.ORIGIN_EARLY)
                        r_late = self._evidence(index_r, self.ORIGIN_LATE)
                        self.assertEqual(r_early["histories"]["p1"][0]["pts"], 19)
                        self.assertEqual(r_early["calibration"]["probe"], 19)
                        self.assertEqual(r_late["histories"]["p1"][0]["pts"], 17)
                        self.assertEqual(r_late["calibration"]["probe"], 17)
                        self.assertEqual(len(calls_reverse), 2)
                        self.assertEqual(
                            r_late["calibration"]["fitIdentity"]["cacheKey"],
                            late_id["cacheKey"])
                        self.assertEqual(
                            r_early["calibration"]["fitIdentity"]["cacheKey"],
                            early_id["cacheKey"])
            finally:
                db.close()

    def _variant_index(self, *, pace=100.0, role_note="base",
                       injury_status="Questionable", pts=19):
        row = dict(app_row(pts, day="2026-12-11"),
                   known_from="2026-12-12T01:00:00+00:00")
        team_rows = []
        for item in team_fixture_rows("g1", "2026-12-11", pace=pace):
            team_rows.append(dict(
                item, known_from="2026-12-11T23:00:00+00:00"))
        role_events = {"p1": [{
            "player": "p1", "type": "starter",
            "effectiveDate": "2026-12-12",
            "knownFrom": "2026-12-11T23:00:00+00:00",
            "note": role_note,
        }]}
        injuries = [("target-game", "p1", {
            "status": injury_status, "team": "DEN",
            "statusPublishedAt": "2026-12-11T22:00:00+00:00",
        })]
        return replay_origin.EvidenceIndex.from_data(
            {"p1": [row]}, team_rows, role_events=role_events,
            injuries=injuries)

    def _variant_evidence(self, index, *, scoring_weights=None, ablations=()):
        return index.evidence(
            "2026-12-12T12:00:00+00:00", target_date=self.TARGET,
            policy="strict",
            scoring_weights=scoring_weights or {"pts": 1},
            scoring_provenance="probe", scoring_version_value="probe-score-v1",
            calibration_mode="prefix", include_team=True,
            include_role_events=True, include_injuries=True,
            include_schedule=False, ablations=ablations)

    def test_identity_changes_with_team_pace_role_injury_scoring_and_ablation(self):
        calls = []
        identities = {}
        with mock.patch.object(
                calibration, "fit_release", side_effect=self._fake_fit(calls)):
            base_index = self._variant_index()
            base = self._variant_evidence(base_index)
            base_identity = base["calibration"]["fitIdentity"]
            self.assertEqual(base_identity["fitKind"], "prefix_calibration")
            self.assertEqual(len(calls), 1)
            # Same index + same inputs hits without refitting.
            base_again = self._variant_evidence(base_index)
            self.assertEqual(
                base_again["calibration"]["fitIdentity"]["cacheKey"],
                base_identity["cacheKey"])
            self.assertEqual(
                base_again["calibration"]["_artifact"]["cacheStatus"], "hit")
            self.assertEqual(len(calls), 1)
            identities["base"] = base_identity

            # Team/pace content change while latest history date stays 12-11.
            team_index = self._variant_index(pace=105.0)
            team_ev = self._variant_evidence(team_index)
            identities["team"] = team_ev["calibration"]["fitIdentity"]
            self.assertNotEqual(identities["team"]["cacheKey"],
                                base_identity["cacheKey"])
            self.assertNotEqual(
                identities["team"]["content"]["teamRows"]["digest"],
                base_identity["content"]["teamRows"]["digest"])
            self.assertNotEqual(
                identities["team"]["content"]["pace"]["digest"],
                base_identity["content"]["pace"]["digest"])
            self.assertEqual(team_ev["calibration"]["_artifact"]["cacheStatus"], "miss")

            # Role event content change (same latest date/through).
            role_index = self._variant_index(role_note="changed")
            role_ev = self._variant_evidence(role_index)
            identities["role"] = role_ev["calibration"]["fitIdentity"]
            self.assertNotEqual(identities["role"]["cacheKey"],
                                base_identity["cacheKey"])
            self.assertNotEqual(
                identities["role"]["content"]["roleEvents"]["digest"],
                base_identity["content"]["roleEvents"]["digest"])

            # Injury status change (same latest date/through).
            injury_index = self._variant_index(injury_status="Out")
            injury_ev = self._variant_evidence(injury_index)
            identities["injury"] = injury_ev["calibration"]["fitIdentity"]
            self.assertNotEqual(identities["injury"]["cacheKey"],
                                base_identity["cacheKey"])
            self.assertNotEqual(
                identities["injury"]["content"]["injuries"]["digest"],
                base_identity["content"]["injuries"]["digest"])

            # Scoring values change while explicit scoringVersion stays fixed.
            scoring_index = self._variant_index()
            scoring_ev = self._variant_evidence(
                scoring_index, scoring_weights={"pts": 2})
            identities["scoring"] = scoring_ev["calibration"]["fitIdentity"]
            self.assertEqual(
                identities["scoring"]["config"]["scoringVersion"],
                "probe-score-v1")
            self.assertNotEqual(
                identities["scoring"]["config"]["scoringWeightsDigest"],
                base_identity["config"]["scoringWeightsDigest"])
            self.assertNotEqual(identities["scoring"]["cacheKey"],
                                base_identity["cacheKey"])

            # Ablation/policy configuration change.
            ablation_index = self._variant_index()
            ablation_ev = self._variant_evidence(
                ablation_index, ablations=("role_events",))
            identities["ablation"] = ablation_ev["calibration"]["fitIdentity"]
            self.assertIn("role_events",
                          identities["ablation"]["config"]["ablations"])
            self.assertNotEqual(identities["ablation"]["cacheKey"],
                                base_identity["cacheKey"])

            # Different canonical fit cutoff (origin) also differs even if
            # consumed content is otherwise identical.
            cutoff_index = self._variant_index()
            cutoff_ev = cutoff_index.evidence(
                "2026-12-12T13:00:00+00:00", target_date=self.TARGET,
                policy="strict", scoring_weights={"pts": 1},
                scoring_provenance="probe",
                scoring_version_value="probe-score-v1",
                calibration_mode="prefix", include_team=True,
                include_role_events=True, include_injuries=True,
                include_schedule=False)
            identities["cutoff"] = cutoff_ev["calibration"]["fitIdentity"]
            self.assertNotEqual(identities["cutoff"]["cacheKey"],
                                base_identity["cacheKey"])
            self.assertNotEqual(identities["cutoff"]["fitCutoff"],
                                base_identity["fitCutoff"])
            # Each distinct identity caused exactly one additional fit.
            self.assertEqual(len(calls), 7)
            for key, identity in identities.items():
                self.assertEqual(identity["identityVersion"],
                                 replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION)
                self.assertIsInstance(identity["cacheKey"], str)
                self.assertEqual(len(identity["cacheKey"]), 64)
                self.assertNotIn("cache_scope", repr(identity))
                self.assertIsNotNone(identity["content"]["histories"]["digest"])

    def test_prefix_calibration_cache_caches_error_and_none_by_identity(self):
        histories = {"p1": [app_row(15, day="2026-12-11")]}
        index = replay_origin.EvidenceIndex.from_data(histories)
        calls = []

        def fit_release(histories, team_history, scoring, through, **kwargs):
            pts = histories["p1"][0]["pts"]
            calls.append(pts)
            if pts < 18:
                raise ValueError("thin synthetic fit")
            return {"modelVersion": "probe", "through": through,
                    "cdf": None, "probe": pts}

        with mock.patch.object(calibration, "fit_release", side_effect=fit_release):
            first = self._variant_evidence(index)
            self.assertEqual(first["calibration"]["source"],
                             "uncalibrated_fallback")
            attempt = first["calibrationSelection"]["fitAttempt"]
            self.assertEqual(attempt["fitStatus"],
                             "UNAVAILABLE_PREFIX_FIT_ERROR")
            self.assertEqual(attempt["cacheStatus"], "miss")
            self.assertEqual(attempt["fitIdentity"]["fitKind"],
                             "prefix_calibration")
            failed_id = attempt["fitIdentity"]["cacheKey"]
            self.assertTrue(any(
                item.get("evidence") == "calibration_prefix_fit"
                for item in first["unavailable"]))
            self.assertEqual(len(calls), 1)
            # Repeating the identical failed content reuses the cached outcome.
            repeated = self._variant_evidence(index)
            self.assertEqual(
                repeated["calibrationSelection"]["fitAttempt"]["cacheStatus"],
                "hit")
            self.assertEqual(len(calls), 1)

            # Changed consistent content gets a new identity and a valid fit.
            index_changed = self._variant_index(pts=19)
            recovered = self._variant_evidence(index_changed)
            self.assertEqual(recovered["calibration"]["probe"], 19)
            self.assertEqual(recovered["calibration"]["_artifact"]["cacheStatus"],
                             "miss")
            self.assertNotEqual(
                recovered["calibration"]["fitIdentity"]["cacheKey"], failed_id)
            self.assertEqual(len(calls), 2)

            # A negative (None) fit is cached under its identity too and a
            # changed valid vintage later still refits.
            negative_history = {"p1": [app_row(16, day="2026-12-11")]}
            negative_index = replay_origin.EvidenceIndex.from_data(
                negative_history)
            negative_calls = []

            def negative_fit(histories, team_history, scoring, through,
                             **kwargs):
                pts = histories["p1"][0]["pts"]
                negative_calls.append(pts)
                return None if pts < 18 else {
                    "modelVersion": "probe", "through": through,
                    "cdf": None, "probe": pts}

            with mock.patch.object(calibration, "fit_release",
                                   side_effect=negative_fit):
                neg1 = self._variant_evidence(negative_index)
                self.assertEqual(neg1["calibrationSelection"]["fitAttempt"]
                                 ["fitStatus"], "UNAVAILABLE_PREFIX_FIT")
                self.assertEqual(neg1["calibrationSelection"]["fitAttempt"]
                                 ["cacheStatus"], "miss")
                neg_id = neg1["calibrationSelection"]["fitAttempt"]
                neg_id = neg_id["fitIdentity"]["cacheKey"]
                neg2 = self._variant_evidence(negative_index)
                self.assertEqual(neg2["calibrationSelection"]["fitAttempt"]
                                 ["cacheStatus"], "hit")
                self.assertEqual(len(negative_calls), 1)
                recovered_negative = self._variant_evidence(
                    self._variant_index(pts=19))
                self.assertEqual(recovered_negative["calibration"]["probe"], 19)
                self.assertNotEqual(
                    recovered_negative["calibration"]["fitIdentity"]["cacheKey"],
                    neg_id)
                self.assertEqual(len(negative_calls), 2)

    def test_identity_includes_coordination_provenance_digests_and_scope(self):
        histories = {"p1": [app_row(19, day="2026-12-11")]}
        team_history = TeamHistory([team_row(100.0, day="2026-12-11")])
        base = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-a"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-a"},
            scope={"league": "L", "season": "2026"},
            calibration_contract_version="c10a-case-label-1",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1",
            label_source="db")
        self.assertEqual(base["fitKind"], "prefix_calibration")
        self.assertEqual(base["config"]["calibrationContractVersion"],
                         "c10a-case-label-1")
        self.assertEqual(base["config"]["targetLabelContractVersion"],
                         "c10a-target-label-1")
        self.assertEqual(base["config"]["fitMetadataVersion"],
                         "c10a-fit-metadata-1")
        self.assertEqual(base["config"]["scope"],
                         {"league": "L", "season": "2026"})
        self.assertEqual(
            base["content"]["roleEvents"]["selectedEventVersionDigest"],
            "c17-role-digest-a")
        self.assertEqual(
            base["content"]["injuries"]["revisionDigest"],
            "c08-injury-digest-a")

        # C17 role provenance digest change alone changes identity.
        role_changed = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-b"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-a"},
            scope={"league": "L", "season": "2026"},
            calibration_contract_version="c10a-case-label-1",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1", label_source="db")
        self.assertNotEqual(base["cacheKey"], role_changed["cacheKey"])
        self.assertNotEqual(
            base["content"]["roleEvents"]["provenanceDigest"],
            role_changed["content"]["roleEvents"]["provenanceDigest"])

        # C08 injury provenance digest change alone changes identity.
        injury_changed = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-a"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-b"},
            scope={"league": "L", "season": "2026"},
            calibration_contract_version="c10a-case-label-1",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1", label_source="db")
        self.assertNotEqual(base["cacheKey"], injury_changed["cacheKey"])
        self.assertNotEqual(
            base["content"]["injuries"]["provenanceDigest"],
            injury_changed["content"]["injuries"]["provenanceDigest"])

        # C24 league/season scope and C10a contract version are keyed.
        scoped = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-a"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-a"},
            scope={"league": "OTHER", "season": "2026"},
            calibration_contract_version="c10a-case-label-1",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1", label_source="db")
        self.assertNotEqual(base["cacheKey"], scoped["cacheKey"])
        versioned = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-a"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-a"},
            scope={"league": "L", "season": "2026"},
            calibration_contract_version="c10a-case-label-2",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1", label_source="db")
        self.assertNotEqual(base["cacheKey"], versioned["cacheKey"])


class PrefixModelCacheIdentityTest(unittest.TestCase):
    @staticmethod
    def _first_pts(histories):
        for pid in sorted(histories or {}):
            rows = histories.get(pid) or []
            if rows:
                return rows[0].get("pts", 0)
        return 0

    def _fake_fitters(self, calls, *, hmm_probe=None, priors_probe=None,
                      closing_probe=None):
        def fake_hmm(histories, day, pace=None):
            pts = self._first_pts(histories)
            calls["hmm"].append(pts)
            if hmm_probe is not None:
                return hmm_probe(histories, day, pace)
            pace_entries = []
            for key, value in (pace or {}).items():
                if isinstance(key, (tuple, list)):
                    key_value = [str(item) for item in key]
                else:
                    key_value = [str(key)]
                pace_entries.append([key_value, float(value)])
            pace_entries.sort(key=lambda item: (item[0], item[1]))
            return {"version": "probe-hmm", "pts": pts,
                    "pace": pace_entries}

        def fake_priors(histories, day, pace=None):
            pts = self._first_pts(histories)
            calls["priors"].append(pts)
            if priors_probe is not None:
                return priors_probe(histories, day, pace)
            return {"version": "probe-priors", "pts": pts}

        def fake_closing(histories, team_history, day):
            rows = [row for items in team_history.by_team.values()
                    for row in items]
            pace = rows[0]["pace"] if rows else None
            pts = self._first_pts(histories)
            calls["closing"].append((pts, pace))
            if closing_probe is not None:
                return closing_probe(histories, team_history, day)
            return {"version": "probe-closing", "pts": pts, "pace": pace}
        return fake_hmm, fake_priors, fake_closing

    def _empty_index(self, tmp):
        db = service.connect(Path(tmp) / "c11-prefix-fit.db")
        return db, replay_origin.EvidenceIndex(db)

    def test_fit_prefix_models_content_identity_mutation_and_reuse(self):
        with TemporaryDirectory() as tmp:
            db, index = self._empty_index(tmp)
            try:
                calls = {"hmm": [], "priors": [], "closing": []}
                fake_hmm, fake_priors, fake_closing = self._fake_fitters(calls)
                histories = {"p1": [dict(app_row(19, day="2026-12-11"),
                                         cacheSentinel="C11_RAW_ROWS_NOT_CACHED")]}
                team_history = TeamHistory(
                    [team_row(109.0, day="2026-12-11")])
                pace = {("g1", "DEN"): 109.0}
                with mock.patch.object(form, "fit_hmm", side_effect=fake_hmm), \
                        mock.patch.object(form, "fit_role_priors",
                                          side_effect=fake_priors), \
                        mock.patch.object(closing_model, "fit_close_model",
                                          side_effect=fake_closing):
                    first = index.fit_prefix_models(
                        histories, team_history, pace, "2026-12-12")
                    self.assertEqual(first["hmm"]["pts"], 19)
                    self.assertEqual(first["rolePriors"]["pts"], 19)
                    self.assertEqual(first["closing"]["pace"], 109.0)
                    self.assertEqual(first["cacheStatus"],
                                     {"form_hmm": "miss", "role_priors": "miss",
                                      "closing_model": "miss"})
                    first_ids = {
                        kind: item["fitIdentity"]["cacheKey"]
                        for kind, item in first["provenance"].items()}
                    self.assertEqual(
                        first["fitIdentity"]["form_hmm"]["identityVersion"],
                        replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION)
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 1, "priors": 1, "closing": 1})
                    # Identity/cache keys never copy raw training rows.
                    self.assertNotIn("C11_RAW_ROWS_NOT_CACHED", repr(index.cache))

                    # A new container with identical content reuses all fits.
                    clone_histories = copy.deepcopy(histories)
                    clone_team = TeamHistory(
                        [dict(row) for row in team_history.by_team["DEN"]])
                    second = index.fit_prefix_models(
                        clone_histories, clone_team, dict(pace), "2026-12-12")
                    self.assertEqual(second["hmm"]["pts"], 19)
                    self.assertEqual(
                        second["cacheStatus"],
                        {"form_hmm": "hit", "role_priors": "hit",
                         "closing_model": "hit"})
                    self.assertEqual(
                        {kind: item["fitIdentity"]["cacheKey"]
                         for kind, item in second["provenance"].items()},
                        first_ids)
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 1, "priors": 1, "closing": 1})

                    # Mutating the same container in place must miss (old id
                    # based key would alias the stale fit).
                    histories["p1"][0]["pts"] = 17
                    third = index.fit_prefix_models(
                        histories, team_history, pace, "2026-12-12")
                    self.assertEqual(third["hmm"]["pts"], 17)
                    self.assertEqual(third["rolePriors"]["pts"], 17)
                    self.assertEqual(third["closing"]["pts"], 17)
                    self.assertEqual(
                        third["cacheStatus"],
                        {"form_hmm": "miss", "role_priors": "miss",
                         "closing_model": "miss"})
                    third_ids = {
                        kind: item["fitIdentity"]["cacheKey"]
                        for kind, item in third["provenance"].items()}
                    for kind in third_ids:
                        self.assertNotEqual(third_ids[kind], first_ids[kind])
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 2, "priors": 2, "closing": 2})

                    # Team-row mutation only changes the closing-model fit
                    # dependency set.
                    team_history.by_team["DEN"][0]["pace"] = 112.0
                    fourth = index.fit_prefix_models(
                        histories, team_history, pace, "2026-12-12")
                    self.assertEqual(fourth["closing"]["pace"], 112.0)
                    self.assertEqual(
                        fourth["cacheStatus"],
                        {"form_hmm": "hit", "role_priors": "hit",
                         "closing_model": "miss"})
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 2, "priors": 2, "closing": 3})

                    # Pace-map mutation only changes role-model fit inputs
                    # (closing consumes team rows, not the separate pace map).
                    pace[("g1", "DEN")] = 115.0
                    fifth = index.fit_prefix_models(
                        histories, team_history, pace, "2026-12-12")
                    self.assertEqual(
                        fifth["cacheStatus"],
                        {"form_hmm": "miss", "role_priors": "miss",
                         "closing_model": "hit"})
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 3, "priors": 3, "closing": 3})
                    self.assertIn([["g1", "DEN"], 115.0],
                                  fifth["hmm"]["pace"])
            finally:
                db.close()

    def test_fit_prefix_models_failed_and_negative_fits_use_identity(self):
        with TemporaryDirectory() as tmp:
            db, index = self._empty_index(tmp)
            try:
                calls = {"hmm": [], "priors": [], "closing": []}

                def flaky_hmm(histories, day, pace=None):
                    pts = histories["p1"][0]["pts"]
                    calls["hmm"].append(pts)
                    if pts < 10:
                        raise ValueError("thin")
                    return {"version": "good", "pts": pts}

                def negative_priors(histories, day, pace=None):
                    pts = histories["p1"][0]["pts"]
                    calls["priors"].append(pts)
                    return None if pts < 10 else {"version": "good", "pts": pts}

                def good_closing(histories, team_history, day):
                    pts = histories["p1"][0]["pts"]
                    calls["closing"].append(pts)
                    return {"version": "good", "pts": pts}

                histories = {"p1": [app_row(5, day="2026-12-11")]}
                team_history = TeamHistory(
                    [team_row(100.0, day="2026-12-11")])
                with mock.patch.object(form, "fit_hmm", side_effect=flaky_hmm), \
                        mock.patch.object(form, "fit_role_priors",
                                          side_effect=negative_priors), \
                        mock.patch.object(closing_model, "fit_close_model",
                                          side_effect=good_closing):
                    failed = index.fit_prefix_models(
                        histories, team_history, {}, "2026-12-12")
                    self.assertIsNone(failed["hmm"])
                    self.assertIsNone(failed["rolePriors"])
                    self.assertIsNotNone(failed["closing"])
                    self.assertEqual(
                        failed["cacheStatus"],
                        {"form_hmm": "miss", "role_priors": "miss",
                         "closing_model": "miss"})
                    hmm_unavail = [item for item in failed["unavailable"]
                                   if item["evidence"] == "form_hmm"][0]
                    priors_unavail = [item for item in failed["unavailable"]
                                      if item["evidence"] == "role_priors"][0]
                    self.assertEqual(hmm_unavail["fitStatus"], "error")
                    self.assertEqual(priors_unavail["fitStatus"], "empty")
                    failed_hmm_id = failed["fitIdentity"]["form_hmm"]["cacheKey"]
                    failed_priors_id = failed["fitIdentity"]["role_priors"]["cacheKey"]
                    self.assertEqual(
                        hmm_unavail["fitIdentity"]["cacheKey"], failed_hmm_id)
                    self.assertEqual(
                        priors_unavail["fitIdentity"]["cacheKey"],
                        failed_priors_id)
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 1, "priors": 1, "closing": 1})

                    # Same failed/negative content is a cache hit (no refit).
                    failed_again = index.fit_prefix_models(
                        {"p1": [app_row(5, day="2026-12-11")]},
                        TeamHistory([team_row(100.0, day="2026-12-11")]),
                        {}, "2026-12-12")
                    self.assertEqual(
                        failed_again["cacheStatus"],
                        {"form_hmm": "hit", "role_priors": "hit",
                         "closing_model": "hit"})
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 1, "priors": 1, "closing": 1})

                    # Mutated later valid data gets a new identity and fits.
                    histories["p1"][0]["pts"] = 15
                    recovered = index.fit_prefix_models(
                        histories, team_history, {}, "2026-12-12")
                    self.assertEqual(recovered["hmm"]["pts"], 15)
                    self.assertEqual(recovered["rolePriors"]["pts"], 15)
                    self.assertEqual(
                        recovered["cacheStatus"],
                        {"form_hmm": "miss", "role_priors": "miss",
                         "closing_model": "miss"})
                    self.assertNotEqual(
                        recovered["fitIdentity"]["form_hmm"]["cacheKey"],
                        failed_hmm_id)
                    self.assertNotEqual(
                        recovered["fitIdentity"]["role_priors"]["cacheKey"],
                        failed_priors_id)
                    self.assertFalse(any(
                        item["evidence"] in {"form_hmm", "role_priors"}
                        for item in recovered["unavailable"]))
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 2, "priors": 2, "closing": 2})
            finally:
                db.close()

    def test_object_id_reuse_and_mutated_copied_container_do_not_alias(self):
        with TemporaryDirectory() as tmp:
            db, index = self._empty_index(tmp)
            try:
                calls = {"hmm": [], "priors": [], "closing": []}
                fake_hmm, fake_priors, fake_closing = self._fake_fitters(calls)
                team_history = TeamHistory(
                    [team_row(100.0, day="2026-12-11")])
                with mock.patch.object(form, "fit_hmm", side_effect=fake_hmm), \
                        mock.patch.object(form, "fit_role_priors",
                                          side_effect=fake_priors), \
                        mock.patch.object(closing_model, "fit_close_model",
                                          side_effect=fake_closing):
                    first_container = {"p1": [app_row(19, day="2026-12-11")]}
                    first_id = id(first_container)
                    first = index.fit_prefix_models(
                        first_container, team_history, {}, "2026-12-12")
                    self.assertEqual(first["hmm"]["pts"], 19)
                    old_identity = first["fitIdentity"]["form_hmm"]["cacheKey"]

                    # Try to force CPython id reuse with different content.
                    del first_container
                    gc.collect()
                    reused = None
                    for _ in range(2000):
                        candidate = {"p1": [app_row(17, day="2026-12-11")]}
                        if id(candidate) == first_id:
                            reused = candidate
                            break
                        del candidate
                    if reused is not None:
                        self.assertEqual(id(reused), first_id)
                        after_reuse = index.fit_prefix_models(
                            reused, team_history, {}, "2026-12-12")
                        self.assertEqual(after_reuse["hmm"]["pts"], 17)
                        self.assertEqual(after_reuse["cacheStatus"]["form_hmm"],
                                         "miss")
                        self.assertNotEqual(
                            after_reuse["fitIdentity"]["form_hmm"]["cacheKey"],
                            old_identity)

                    # Mutate a copied input container before calling: the key
                    # follows content, not a stale copied container identity.
                    mutated = copy.deepcopy(
                        {"p1": [app_row(19, day="2026-12-11")]})
                    mutated["p1"][0]["pts"] = 21
                    after_mutation = index.fit_prefix_models(
                        mutated, team_history, {}, "2026-12-12")
                    self.assertEqual(after_mutation["hmm"]["pts"], 21)
                    self.assertEqual(
                        after_mutation["cacheStatus"]["form_hmm"], "miss")
                    self.assertNotEqual(
                        after_mutation["fitIdentity"]["form_hmm"]["cacheKey"],
                        old_identity)
            finally:
                db.close()

    def test_calibration_block_cache_content_identity_and_replay_cases(self):
        # Direct block cache: same container id mutation misses, identical
        # content in new containers hits, unconsumed later rows do not churn.
        block_cache = {}
        histories = {
            "p1": [
                dict(app_row(19, day="2026-12-10"), game="g1",
                     cacheSentinel="C11_BLOCK_RAW_ROWS_NOT_CACHED"),
                dict(app_row(20, day="2026-12-11"), game="g2"),
                dict(app_row(23, day="2026-12-13"), game="g3"),
            ]
        }
        team_rows = [
            team_row(100.0, day="2026-12-10", game="g1"),
            team_row(101.0, day="2026-12-11", game="g2"),
        ]
        team_history = TeamHistory(team_rows)
        pace = {("g1", "DEN"): 100.0, ("g2", "DEN"): 101.0,
                ("g3", "DEN"): 99.0}
        role_events = {"p1": [{"player": "p1", "type": "starter",
                               "knownFrom": "2026-12-10T00:00:00+00:00",
                               "note": "base"}]}
        block_origin = "2026-12-12T12:00:00+00:00"
        block_day = date(2026, 12, 12)
        calls = {"hmm": [], "priors": [], "closing": []}
        fake_hmm, fake_priors, fake_closing = self._fake_fitters(calls)
        with mock.patch.object(form, "fit_hmm", side_effect=fake_hmm), \
                mock.patch.object(form, "fit_role_priors",
                                  side_effect=fake_priors), \
                mock.patch.object(closing_model, "fit_close_model",
                                  side_effect=fake_closing):
            first = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, (id(histories), id(team_history)))
            self.assertEqual(first["hmm"]["pts"], 19)
            self.assertEqual(first["cacheStatus"], "miss")
            self.assertIn("fitIdentity", first)
            fully_qualified = first["fitIdentity"]
            self.assertNotIn("C11_BLOCK_RAW_ROWS_NOT_CACHED",
                             repr(block_cache))
            self.assertEqual(
                {kind: len(items) for kind, items in calls.items()},
                {"hmm": 1, "priors": 1, "closing": 1})

            # Identical content in fresh containers and a fresh TeamHistory
            # with the same cache hits deterministically.
            clone_histories = copy.deepcopy(histories)
            clone_team = TeamHistory([dict(row) for row in team_rows])
            second = calibration._calibration_prefix_models(
                clone_histories, clone_team, block_origin, block_day,
                dict(pace), copy.deepcopy(role_events), block_cache, None)
            self.assertEqual(second["cacheStatus"], "hit")
            self.assertEqual(second["fitIdentity"]["cacheKey"],
                             fully_qualified["cacheKey"])
            self.assertEqual(
                {kind: len(items) for kind, items in calls.items()},
                {"hmm": 1, "priors": 1, "closing": 1})

            # Mutating consumed row content in the same container id misses.
            histories["p1"][0]["pts"] = 17
            third = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(third["hmm"]["pts"], 17)
            self.assertEqual(third["cacheStatus"], "miss")
            self.assertNotEqual(third["fitIdentity"]["cacheKey"],
                                fully_qualified["cacheKey"])
            self.assertNotEqual(
                third["fitIdentity"]["content"]["histories"]["digest"],
                fully_qualified["content"]["histories"]["digest"])

            # Role-event content change misses.
            role_events["p1"][0]["note"] = "changed"
            fourth = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(fourth["cacheStatus"], "miss")
            self.assertNotEqual(
                fourth["fitIdentity"]["content"]["roleEvents"]["digest"],
                third["fitIdentity"]["content"]["roleEvents"]["digest"])

            # Team row / pace change misses (closing consumes team rows and
            # pace map is part of prefix role fit inputs).
            team_history.by_team["DEN"][0]["pace"] = 111.0
            fifth = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(fifth["cacheStatus"], "miss")
            self.assertNotEqual(
                fifth["fitIdentity"]["content"]["teamRows"]["digest"],
                fourth["fitIdentity"]["content"]["teamRows"]["digest"])
            pace[("g1", "DEN")] = 117.0
            sixth = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(sixth["cacheStatus"], "miss")
            self.assertNotEqual(
                sixth["fitIdentity"]["content"]["pace"]["digest"],
                fifth["fitIdentity"]["content"]["pace"]["digest"])

            # Mutating only a row at/after the block cutoff is not consumed
            # by the prefix block fit, so the cache identity is unchanged.
            histories["p1"][2]["pts"] = 99
            seventh = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(seventh["cacheStatus"], "hit")
            self.assertEqual(seventh["fitIdentity"]["cacheKey"],
                             sixth["fitIdentity"]["cacheKey"])

        # Normal replay_cases entry point with a shared model_cache: identical
        # replay content reuses block models; mutating consumed content misses
        # and diagnostics expose fit identity/availability per case.
        start = date(2026, 10, 1)
        base_rows = [make_row((start + timedelta(days=index * 2)).isoformat(),
                              game=f"g{index}", player="p0",
                              team="DEN", opponent="LAL")
                     for index in range(16)]
        for index, row in enumerate(base_rows):
            row["_known_from"] = (
                (start + timedelta(days=index * 2 + 1)).isoformat()
                + "T05:00:00+00:00")
        team_rows = []
        for row in base_rows:
            team_rows.extend(team_fixture_rows(row["game"], row["date"]))
        team_history = TeamHistory(team_rows)
        pace_by_game = {(row["game"], row["team"]): float(row["pace"])
                        for row in team_rows}
        replay_calls = {"hmm": [], "priors": [], "closing": []}
        replay_hmm, replay_priors, replay_closing = self._fake_fitters(
            replay_calls)
        shared_cache = {}
        origin = "2026-11-10T12:00:00+00:00"
        through = "2026-10-31"
        with mock.patch.object(form, "fit_hmm", side_effect=replay_hmm), \
                mock.patch.object(form, "fit_role_priors",
                                  side_effect=replay_priors), \
                mock.patch.object(closing_model, "fit_close_model",
                                  side_effect=replay_closing):
            replay_first = calibration.replay_cases(
                {"p0": list(base_rows)}, team_history, STANDARD_WEIGHTS,
                through, max_cases=8, origin=origin, production=True,
                block_days=30, pace_by_game=pace_by_game,
                role_events={}, model_cache=shared_cache)
            self.assertTrue(replay_first)
            for case in replay_first:
                block = case.provenance["blockModels"]
                self.assertIn("fitIdentity", block)
                self.assertEqual(block["cacheStatus"], "miss")
                self.assertIn("fitAvailability", block)
                self.assertEqual(block["fitIdentity"]["fitKind"],
                                 "calibration_block_prefix_models")
                self.assertIsInstance(block["fitCutoff"], str)
            first_arrays = [list(case.base) for case in replay_first]
            first_counts = {kind: len(items) for kind, items in
                            replay_calls.items()}
            first_identities = [case.provenance["blockModels"]["fitIdentity"]
                                ["cacheKey"] for case in replay_first]
            self.assertTrue(all(first_counts.values()))

            # Identical content passed in fresh containers hits shared cache;
            # deterministic per-case distributions and identities.
            clone_rows = [dict(row) for row in base_rows]
            clone_team = TeamHistory([dict(row) for row in team_rows])
            replay_second = calibration.replay_cases(
                {"p0": clone_rows}, clone_team, STANDARD_WEIGHTS, through,
                max_cases=8, origin=origin, production=True, block_days=30,
                pace_by_game=dict(pace_by_game), role_events={},
                model_cache=shared_cache)
            self.assertEqual([list(case.base) for case in replay_second],
                             first_arrays)
            self.assertEqual(
                {kind: len(items) for kind, items in replay_calls.items()},
                first_counts)
            self.assertTrue(all(
                case.provenance["blockModels"]["cacheStatus"] == "hit"
                for case in replay_second))
            self.assertEqual(
                [case.provenance["blockModels"]["fitIdentity"]["cacheKey"]
                 for case in replay_second],
                first_identities)

            # Mutating consumed input content in place misses the shared cache.
            mutated_rows = [dict(row) for row in base_rows]
            mutated_rows[0]["pts"] = 44
            mutated_rows[0]["fgm"] = 12
            replay_third = calibration.replay_cases(
                {"p0": mutated_rows}, team_history, STANDARD_WEIGHTS, through,
                max_cases=8, origin=origin, production=True, block_days=30,
                pace_by_game=pace_by_game, role_events={},
                model_cache=shared_cache)
            third_counts = {kind: len(items) for kind, items in
                            replay_calls.items()}
            self.assertTrue(any(third_counts[kind] > first_counts[kind]
                                for kind in third_counts))
            self.assertTrue(any(
                case.provenance["blockModels"]["cacheStatus"] == "miss"
                for case in replay_third))


class ReleasedCalibrationFitIdentityTest(unittest.TestCase):
    def test_released_fit_identity_helper_and_fit_release_diagnostics(self):
        histories = {"p1": [app_row(19, day="2026-12-11")]}
        team_history = TeamHistory([team_row(100.0, day="2026-12-11")])
        base = calibration.released_fit_identity(
            histories, team_history, {"pts": 1}, "2026-12-11",
            role_events={"p1": [{"type": "starter", "knownFrom":
                                 "2026-12-11T12:00:00+00:00"}]},
            pace_by_game={("g1", "DEN"): 100.0},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"})
        self.assertEqual(base["fitKind"], "released_calibration_fit")
        self.assertEqual(base["fitCutoff"], "2026-12-12T12:00:00+00:00")
        self.assertEqual(base["config"]["labelSource"], "db")
        self.assertEqual(base["config"]["scoringWeights"], {"pts": 1.0})
        same = calibration.released_fit_identity(
            copy.deepcopy(histories),
            TeamHistory([team_row(100.0, day="2026-12-11")]),
            {"pts": 1}, "2026-12-11",
            role_events={"p1": [{"type": "starter", "knownFrom":
                                 "2026-12-11T12:00:00+00:00"}]},
            pace_by_game={("g1", "DEN"): 100.0},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"})
        self.assertEqual(base["cacheKey"], same["cacheKey"])
        changed_scoring = calibration.released_fit_identity(
            histories, team_history, {"pts": 2}, "2026-12-11",
            role_events={"p1": [{"type": "starter", "knownFrom":
                                 "2026-12-11T12:00:00+00:00"}]},
            pace_by_game={("g1", "DEN"): 100.0},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"})
        self.assertNotEqual(base["cacheKey"], changed_scoring["cacheKey"])
        changed_origin = calibration.released_fit_identity(
            histories, team_history, {"pts": 1}, "2026-12-11",
            role_events={"p1": [{"type": "starter", "knownFrom":
                                 "2026-12-11T12:00:00+00:00"}]},
            pace_by_game={("g1", "DEN"): 100.0},
            fit_information_cutoff="2026-12-12T13:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"})
        self.assertNotEqual(base["cacheKey"], changed_origin["cacheKey"])
        self.assertNotIn("C11_RAW", repr(base))

        # C12 manifest/predeclaration/selected-configuration identity is bound
        # by digest without copying large fitManifest/frozen payloads.
        manifest_a = {
            "manifestVersion": "c12-fit-manifest-1",
            "manifestSha256": "c12-manifest-a",
            "predeclarationSha256": "c12-predeclaration-a",
            "selectionGateVersion": "c12-release-gate-1",
            "fitManifest": {
                "manifestSha256": "c12-manifest-a",
                "frozenPredictions": [{"sentinel": "C12_LARGE_PAYLOAD_NOT_COPIED"}],
            },
            "caseIds": ["case-a"],
        }
        manifest_b = dict(manifest_a)
        manifest_b["manifestSha256"] = "c12-manifest-b"
        manifest_b["predeclarationSha256"] = "c12-predeclaration-b"
        with_manifest_a = calibration.released_fit_identity(
            histories, team_history, {"pts": 1}, "2026-12-11",
            role_events={}, pace_by_game={},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"},
            manifest_identity=manifest_a)
        with_manifest_b = calibration.released_fit_identity(
            histories, team_history, {"pts": 1}, "2026-12-11",
            role_events={}, pace_by_game={},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"},
            manifest_identity=manifest_b)
        self.assertNotEqual(with_manifest_a["cacheKey"],
                            with_manifest_b["cacheKey"])
        self.assertNotEqual(with_manifest_a["cacheKey"], base["cacheKey"])
        compact = with_manifest_a["config"]["manifestIdentity"]
        self.assertEqual(compact["manifestSha256"], "c12-manifest-a")
        self.assertEqual(compact["predeclarationSha256"],
                         "c12-predeclaration-a")
        self.assertIn("fitManifestDigest", compact)
        self.assertIn("caseIdentityDigest", compact)
        self.assertNotIn("C12_LARGE_PAYLOAD_NOT_COPIED", repr(with_manifest_a))

        # fit_release normal entry persists fitIdentity through the
        # integrated C12 selection/gate pipeline (patched replay_cases here
        # supplies a bounded synthetic 31-day/310-case cohort).
        import numpy as _np

        def _fit_cases():
            cases = []
            start_day = date(2026, 10, 1)
            for day_index in range(31):
                day = (start_day + timedelta(days=day_index)).isoformat()
                for player_index in range(10):
                    pid = f"p{player_index}"
                    game = f"g{day_index}-{player_index}"
                    center = 20.0 + (player_index % 3)
                    offsets = _np.asarray(
                        [-1.5, -0.9, -0.4, -0.1, 0.1, 0.4, 0.9, 1.5],
                        dtype=float)
                    cases.append(calibration.Case(
                        day, pid, game, float(center),
                        _np.sort(center + offsets),
                        _np.sort(center + offsets),
                        _np.sort(center + offsets), 0.5, {},
                        provenance={
                            "caseId": f"test|{day}|{pid}|{game}",
                            "predictionOrigin": f"{day}T12:00:00+00:00",
                            "labelStatus": "authoritative",
                            "labelRevisionId": f"rev-{day}-{pid}",
                            "labelRevisionHash": f"hash-{day}-{pid}",
                            "scoringVersion": "test",
                        }))
            return cases

        def run_patched_fit(scoring):
            with mock.patch.object(
                    calibration, "replay_cases",
                    side_effect=lambda *args, **kwargs: list(_fit_cases())):
                return calibration.fit_release(
                    histories, team_history, scoring, "2026-10-31",
                    role_events={}, pace_by_game={}, production=False)
        result = run_patched_fit({"pts": 1})
        self.assertIn("fitIdentity", result)
        self.assertEqual(result["fitIdentity"]["fitKind"],
                         "released_calibration_fit")
        self.assertEqual(result["replayProvenance"]["fitIdentity"]["cacheKey"],
                         result["fitIdentity"]["cacheKey"])
        changed = run_patched_fit({"pts": 2})
        self.assertNotEqual(result["fitIdentity"]["cacheKey"],
                            changed["fitIdentity"]["cacheKey"])


if __name__ == "__main__":
    unittest.main()
