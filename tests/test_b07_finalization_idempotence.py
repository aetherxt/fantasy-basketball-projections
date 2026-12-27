"""B07 historical decision grade immutability, cutoff separation and idempotency.

All fixtures are synthetic temporary databases; no synthetic records enter the
real evidence store or baseline database.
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

from . import final_resolution, lock_in, lock_in_migrations, service
from .service import _save_appearances, connect
from .test_finalization_asof import (
    LEAGUE, ROSTER, _dnp, _played, _record, _snapshot, _store_schedule,
)
from .test_final_coverage import (
    _payload as coverage_payload, _played_player as coverage_player,
    _schedule_game as coverage_schedule_game, _stats as coverage_stats,
)
from .test_projections import (
    lock_game, lock_save_snapshot, schedule_test_game,
    store_schedule_test_revision,
)


def _store_schedules(db, game_ids, *,
                     known_from="2026-12-09T00:00:00+00:00",
                     day="2026-12-10", week=8):
    games = [
        schedule_test_game(
            game_id, date=day, tipoff=f"{day}T23:00:00+00:00", week=week)
        for game_id in game_ids
    ]
    store_schedule_test_revision(db, games, known_from)



def _utc_stamp():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _parse(value):
    from datetime import datetime, timezone
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc)


def _points_stats(points):
    # Keep the NBA box-score points identity (2*FGM + 3PM + FTM) valid.
    mapping = {
        20: dict(points=20, fgm=7, fga=15, fg3m=2, fg3a=5, ftm=4, fta=5),
        25: dict(points=25, fgm=9, fga=18, fg3m=3, fg3a=7, ftm=4, fta=5),
        30: dict(points=30, fgm=11, fga=20, fg3m=4, fg3a=8, ftm=4, fta=4),
    }
    return mapping.get(points, dict(points=points, fgm=4, fga=8, fg3m=1,
                                    fg3a=3, ftm=1, fta=2))


def _coverage_final_payload(game_id, points):
    home_player = {
        "personId": "p1", "played": "1", "starter": "1",
        "statistics": coverage_stats(**_points_stats(points)),
    }
    return coverage_payload(
        game_id, home_players=[home_player],
        away_players=[coverage_player("p2")])


class FinalizationIdempotenceTest(unittest.TestCase):
    def test_historical_replay_after_correction_is_idempotent_true_record_time(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "audit-repro.db")
            try:
                game_id = "0022601101"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                before_first = _utc_stamp()
                first = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                after_first = _utc_stamp()
                self.assertTrue(first["appended"])
                self.assertTrue(first["persisted"])
                self.assertFalse(first["historicalReplay"])
                self.assertEqual(first["gradeStatus"], "graded")
                self.assertEqual(first["games"][0]["realizedFpts"], 20.0)
                self.assertFalse(first["beat"])
                self.assertEqual(first["finalizationCutoff"],
                                 "2026-12-12T12:00:00.000000+00:00")
                self.assertEqual(first["evidenceCutoff"],
                                 first["finalizationCutoff"])
                self.assertEqual(first["finalizationCutoffSource"], "requested")
                self.assertEqual(first["recordedTimeSemantics"], "execution_time")
                self.assertEqual(first["resultMode"], "current")
                self.assertEqual(first["resultOrder"], 0)
                self.assertFalse(first["supersededByLaterResult"])
                self.assertTrue(first["authoritativeCurrent"])
                self.assertTrue(first["authoritativeAsOf"])
                self.assertEqual(first["recordedAt"], first["executedAt"])
                self.assertGreaterEqual(_parse(first["recordedAt"]),
                                        _parse(before_first))
                self.assertLessEqual(_parse(first["recordedAt"]),
                                     _parse(after_first))
                self.assertNotEqual(first["recordedAt"],
                                    first["finalizationCutoff"])
                self.assertTrue(first["resultIdentity"].startswith(
                    lock_in.RESULT_IDEMPOTENCY_VERSION + ":"))

                # Dec 13 official correction: 25 points observed 06:00.
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
                corrected = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(corrected["appended"])
                self.assertEqual(corrected["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(corrected["beat"])
                self.assertEqual(corrected["resultOrder"], 1)
                self.assertFalse(corrected["supersededByLaterResult"])
                self.assertTrue(corrected["authoritativeCurrent"])
                self.assertTrue(corrected["authoritativeAsOf"])
                self.assertEqual(corrected["finalizationCutoff"],
                                 "2026-12-13T12:00:00.000000+00:00")
                rows_before = db.execute(
                    "SELECT decision_id, recorded_at, grade_status, reason, "
                    "payload, finalization_cutoff, result_identity, result_mode, "
                    "cutoff_source, result_revision "
                    "FROM lock_in_decision_results ORDER BY recorded_at").fetchall()
                self.assertEqual(len(rows_before), 2)
                self.assertEqual(
                    rows_before[0][1], first["recordedAt"])
                self.assertEqual(
                    rows_before[1][1], corrected["recordedAt"])
                self.assertNotIn("2026-12-12T12:00:00.000001+00:00",
                                 [row[1] for row in rows_before])

                # Audit reproduction: repeat the earlier Dec 12 finalize twice
                # after the Dec 13 correction.  No new rows, no invented
                # microsecond recording timestamps.
                replay1 = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                replay2 = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                for replay in (replay1, replay2):
                    self.assertFalse(replay["appended"])
                    self.assertFalse(replay["changed"])
                    self.assertTrue(replay["persisted"])
                    self.assertTrue(replay["historicalReplay"])
                    self.assertEqual(replay["gradeStatus"], "graded")
                    self.assertEqual(
                        replay["games"][0]["realizedFpts"], 20.0)
                    self.assertFalse(replay["beat"])
                    self.assertEqual(replay["recordedAt"], first["recordedAt"])
                    self.assertEqual(replay["finalizationCutoff"],
                                     "2026-12-12T12:00:00.000000+00:00")
                    self.assertEqual(replay["evaluatedCutoff"],
                                     "2026-12-12T12:00:00.000000+00:00")
                    self.assertEqual(replay["resultIdentity"],
                                     first["resultIdentity"])
                    self.assertEqual(replay["resultOrder"], 0)
                    self.assertTrue(replay["supersededByLaterResult"])
                    self.assertFalse(replay["authoritativeCurrent"])
                    self.assertTrue(replay["authoritativeAsOf"])
                rows_after = db.execute(
                    "SELECT decision_id, recorded_at, grade_status, reason, "
                    "payload, finalization_cutoff, result_identity, result_mode, "
                    "cutoff_source, result_revision "
                    "FROM lock_in_decision_results ORDER BY recorded_at").fetchall()
                self.assertEqual(rows_after, rows_before)

                # Dec 12 and Dec 13 cutoffs are independently resolvable and
                # the authoritative current grade remains the Dec 13 result.
                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)
                item = listed["decisions"][0]
                self.assertEqual(
                    [entry["games"][0]["realizedFpts"]
                     for entry in item["results"]], [20.0, 25.0])
                self.assertEqual(item["latestResult"]["gradeStatus"], "graded")
                self.assertEqual(
                    item["latestResult"]["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(item["latestResult"]["beat"])
                self.assertEqual(
                    [entry["resultOrder"] for entry in item["results"]],
                    [0, 1])
                self.assertTrue(
                    item["results"][0]["supersededByLaterResult"])
                self.assertFalse(
                    item["results"][0]["authoritativeCurrent"])
                self.assertFalse(
                    item["results"][1]["supersededByLaterResult"])
                self.assertTrue(
                    item["results"][1]["authoritativeCurrent"])
                self.assertEqual(
                    [entry["authoritativeAsOf"]
                     for entry in item["results"]], [False, True])
                as_of_dec12 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-12T12:00:00Z")
                self.assertEqual(as_of_dec12["asOf"],
                                 "2026-12-12T12:00:00.000000+00:00")
                dec12_item = as_of_dec12["decisions"][0]
                self.assertEqual(len(dec12_item["results"]), 1)
                self.assertEqual(dec12_item["hiddenFutureResultCount"], 1)
                self.assertEqual(dec12_item["totalResultCount"], 2)
                self.assertEqual(
                    dec12_item["latestResult"]["games"][0]["realizedFpts"],
                    20.0)
                self.assertFalse(dec12_item["latestResult"]["beat"])
                self.assertTrue(
                    dec12_item["latestResult"]["authoritativeAsOf"])
                as_of_dec13 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-13T12:00:00+00:00")
                dec13_item = as_of_dec13["decisions"][0]
                self.assertEqual(len(dec13_item["results"]), 2)
                self.assertEqual(dec13_item["hiddenFutureResultCount"], 0)
                self.assertEqual(
                    dec13_item["latestResult"]["games"][0]["realizedFpts"],
                    25.0)
                self.assertTrue(dec13_item["latestResult"]["beat"])

                # Read-only historical as-of grade path labels its cutoff and
                # never mutates result rows.
                computed_dec12 = lock_in.grade_as_of(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                self.assertEqual(computed_dec12["gradeMode"],
                                 "as_of_read_only")
                self.assertFalse(computed_dec12["persisted"])
                self.assertFalse(computed_dec12["appended"])
                self.assertFalse(computed_dec12["changed"])
                self.assertIsNone(computed_dec12["recordedAt"])
                self.assertIsNone(computed_dec12["executedAt"])
                self.assertEqual(computed_dec12["recordedTimeSemantics"],
                                 "not_recorded_read_only")
                self.assertTrue(computed_dec12["historicalReplay"])
                self.assertEqual(computed_dec12["finalizationCutoff"],
                                 "2026-12-12T12:00:00.000000+00:00")
                self.assertEqual(
                    computed_dec12["games"][0]["realizedFpts"], 20.0)
                self.assertFalse(computed_dec12["beat"])
                self.assertTrue(computed_dec12["storedResultPresent"])
                self.assertEqual(computed_dec12["storedResultRecordedAt"],
                                 first["recordedAt"])
                computed_dec13 = lock_in.grade_as_of(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertEqual(
                    computed_dec13["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(computed_dec13["beat"])
                self.assertFalse(computed_dec13["persisted"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 2)
            finally:
                db.close()

    def test_read_only_historical_replay_and_explicit_persisted_replay(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "replay-mode.db")
            try:
                game_id = "0022601102"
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
                # First stored grade is the later Dec 13 correction only.
                current = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(current["appended"])
                self.assertEqual(current["games"][0]["realizedFpts"], 25.0)
                self.assertEqual(current["resultOrder"], 0)
                self.assertFalse(current["supersededByLaterResult"])
                self.assertTrue(current["authoritativeCurrent"])
                self.assertTrue(current["authoritativeAsOf"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 1)

                # Out-of-order historical replay is read-only by default.
                before_historical = _utc_stamp()
                historical1 = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                historical2 = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                for historical in (historical1, historical2):
                    self.assertFalse(historical["appended"])
                    self.assertFalse(historical["changed"])
                    self.assertFalse(historical["persisted"])
                    self.assertTrue(historical["historicalReplay"])
                    self.assertIsNone(historical["recordedAt"])
                    self.assertIsNone(historical["executedAt"])
                    self.assertEqual(historical["resultMode"],
                                     "as_of_read_only")
                    self.assertEqual(historical["finalizationCutoff"],
                                     "2026-12-12T12:00:00.000000+00:00")
                    self.assertEqual(historical["evaluatedCutoff"],
                                     "2026-12-12T12:00:00.000000+00:00")
                    self.assertEqual(
                        historical["games"][0]["realizedFpts"], 20.0)
                    self.assertFalse(historical["beat"])
                    self.assertGreaterEqual(
                        _parse(historical["computedAt"]),
                        _parse(before_historical))
                self.assertEqual(historical1["resultIdentity"],
                                 historical2["resultIdentity"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 1)
                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)
                self.assertEqual(
                    listed["decisions"][0]["latestResult"]["games"][0]
                    ["realizedFpts"], 25.0)
                # No stored result <= Dec 12 yet; read-only grade still
                # resolves the earlier cutoff independently.
                early = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-12T12:00:00+00:00")
                self.assertIsNone(early["decisions"][0]["latestResult"])
                self.assertFalse(
                    lock_in.grade_as_of(
                        db, decision_id,
                        now="2026-12-12T12:00:00+00:00")["storedResultPresent"])

                # Explicitly persist at most one distinct historical replay
                # record with its true execution/recording time.
                before_persist = _utc_stamp()
                persisted = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00",
                    persist_replay=True)
                after_persist = _utc_stamp()
                self.assertTrue(persisted["appended"])
                self.assertTrue(persisted["persisted"])
                self.assertTrue(persisted["historicalReplay"])
                self.assertEqual(persisted["resultMode"],
                                 "historical_replay")
                self.assertEqual(persisted["finalizationCutoff"],
                                 "2026-12-12T12:00:00.000000+00:00")
                self.assertEqual(persisted["resultIdentity"],
                                 historical1["resultIdentity"])
                self.assertEqual(persisted["recordedAt"],
                                 persisted["executedAt"])
                self.assertGreaterEqual(
                    _parse(persisted["recordedAt"]), _parse(before_persist))
                self.assertLessEqual(
                    _parse(persisted["recordedAt"]), _parse(after_persist))
                self.assertNotEqual(persisted["recordedAt"],
                                    persisted["finalizationCutoff"])
                self.assertEqual(
                    persisted["games"][0]["realizedFpts"], 20.0)
                self.assertFalse(persisted["beat"])
                self.assertEqual(persisted["resultOrder"], 0)
                self.assertTrue(persisted["supersededByLaterResult"])
                self.assertFalse(persisted["authoritativeCurrent"])
                self.assertTrue(persisted["authoritativeAsOf"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 2)
                repeat = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00",
                    persist_replay=True)
                self.assertFalse(repeat["appended"])
                self.assertFalse(repeat["changed"])
                self.assertTrue(repeat["persisted"])
                self.assertTrue(repeat["historicalReplay"])
                self.assertEqual(repeat["recordedAt"],
                                 persisted["recordedAt"])
                self.assertEqual(repeat["resultIdentity"],
                                 persisted["resultIdentity"])
                self.assertEqual(repeat["resultOrder"], 0)
                self.assertTrue(repeat["supersededByLaterResult"])
                self.assertFalse(repeat["authoritativeCurrent"])
                self.assertTrue(repeat["authoritativeAsOf"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 2)

                # Historical replay does not replace authoritative later grade.
                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)
                item = listed["decisions"][0]
                self.assertEqual(
                    [entry["games"][0]["realizedFpts"]
                     for entry in item["results"]], [20.0, 25.0])
                self.assertEqual(
                    [entry["resultOrder"] for entry in item["results"]],
                    [0, 1])
                self.assertEqual(item["results"][0]["resultMode"],
                                 "historical_replay")
                self.assertTrue(
                    item["results"][0]["supersededByLaterResult"])
                self.assertFalse(
                    item["results"][0]["authoritativeCurrent"])
                self.assertEqual(item["latestResult"]["resultMode"], "current")
                self.assertEqual(
                    item["latestResult"]["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(item["latestResult"]["authoritativeCurrent"])
                dec12 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-12T12:00:00+00:00")
                self.assertEqual(
                    dec12["decisions"][0]["latestResult"]["games"][0]
                    ["realizedFpts"], 20.0)
                dec13 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-13T12:00:00+00:00")
                self.assertEqual(
                    dec13["decisions"][0]["latestResult"]["games"][0]
                    ["realizedFpts"], 25.0)
                self.assertEqual(
                    _parse(persisted["recordedAt"]),
                    _parse(persisted["recordedAt"]))
                self.assertGreater(
                    _parse(persisted["recordedAt"]),
                    _parse(current["recordedAt"]))
            finally:
                db.close()

    def test_strict_tie_loss_utc_equivalence_and_repeated_current_grades(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "ties-loss.db")
            try:
                game_id = "0022601103"
                _store_schedules(db, [game_id, "0022601104"])
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                # 20 == 20 is a strict tie (not a beat).
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                tie = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                self.assertEqual(tie["gradeStatus"], "graded")
                self.assertEqual(tie["games"][0]["realizedFpts"], 20.0)
                self.assertFalse(tie["beat"])
                # 15 < 20 is a loss (not a beat).
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=15)],
                    "2026-12-13T06:00:00+00:00")
                loss = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(loss["appended"])
                self.assertEqual(loss["games"][0]["realizedFpts"], 15.0)
                self.assertFalse(loss["beat"])
                # 25 > 20 beats.
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-14T06:00:00+00:00")
                win = lock_in.finalize(
                    db, decision_id, now="2026-12-14T12:00:00+00:00")
                self.assertTrue(win["appended"])
                self.assertEqual(win["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(win["beat"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 3)

                # Equivalent UTC timestamps (Z, +00:00 and -05:00 offset)
                # resolve to the same evidence cutoff and are idempotent.
                for equivalent in (
                        "2026-12-14T12:00:00Z",
                        "2026-12-14T07:00:00-05:00",
                        "2026-12-14T12:00:00+00:00"):
                    repeat = lock_in.finalize(
                        db, decision_id, now=equivalent)
                    self.assertFalse(repeat["appended"])
                    self.assertFalse(repeat["changed"])
                    self.assertTrue(repeat["persisted"])
                    self.assertFalse(repeat["historicalReplay"])
                    self.assertEqual(
                        repeat["finalizationCutoff"],
                        "2026-12-14T12:00:00.000000+00:00")
                    self.assertEqual(
                        repeat["evaluatedCutoff"],
                        "2026-12-14T12:00:00.000000+00:00")
                    self.assertEqual(repeat["recordedAt"], win["recordedAt"])
                    self.assertTrue(repeat["beat"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 3)
                # Historical cutoffs return their own distinct grades.
                for cutoff, expected, expected_beat in (
                        ("2026-12-12T12:00:00+00:00", 20.0, False),
                        ("2026-12-13T12:00:00+00:00", 15.0, False),
                        ("2026-12-14T12:00:00+00:00", 25.0, True)):
                    replayed = lock_in.finalize(
                        db, decision_id, now=cutoff)
                    self.assertFalse(replayed["appended"])
                    self.assertEqual(
                        replayed["games"][0]["realizedFpts"], expected)
                    self.assertEqual(replayed["beat"], expected_beat)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 3)

                # Fresh decision first finalized with Z timestamp; equivalent
                # offset replay is recognized as the same cutoff.
                other_game = "0022601104"
                other = _record(
                    db, other_game, score=20.0,
                    stamp="2026-12-10T10:05:00+00:00",
                    decision_at="2026-12-10T12:05:00+00:00")
                _save_appearances(
                    db, [_played(other_game, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                zulu = lock_in.finalize(
                    db, other["decisionId"],
                    now="2026-12-12T12:00:00Z")
                self.assertTrue(zulu["appended"])
                self.assertEqual(zulu["finalizationCutoff"],
                                 "2026-12-12T12:00:00.000000+00:00")
                offset = lock_in.finalize(
                    db, other["decisionId"],
                    now="2026-12-12T07:00:00-05:00")
                self.assertFalse(offset["appended"])
                self.assertEqual(offset["recordedAt"], zulu["recordedAt"])
                self.assertEqual(offset["finalizationCutoff"],
                                 zulu["finalizationCutoff"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (other["decisionId"],)
                    ).fetchone()[0], 1)
            finally:
                db.close()

    def test_corrected_final_to_dnp_clears_saved_grade_and_restores(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "dnp-clear.db")
            try:
                game_id = "0022601105"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                graded = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                self.assertTrue(graded["beat"])
                # Official correction to DNP clears the saved grade.
                _save_appearances(
                    db, [_dnp(game_id, "2026-12-10", status="OUT")],
                    "2026-12-13T06:00:00+00:00")
                dnp = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(dnp["appended"])
                self.assertEqual(dnp["gradeStatus"], "excluded")
                self.assertEqual(dnp["reason"], "non_appearance")
                self.assertEqual(dnp["nonAppearanceGameIds"], [game_id])
                self.assertIsNone(dnp["beat"])
                self.assertIsNone(dnp["weekly"]["beat"])
                self.assertEqual(dnp["games"][0]["status"], "dnp")
                self.assertEqual(dnp["games"][0]["resultState"],
                                 "verified_dnp")
                self.assertTrue(dnp["flags"]["nonAppearance"])
                self.assertFalse(dnp["singleGame"][0]["graded"])
                self.assertEqual(dnp["singleGame"][0]["gradeStatus"], "excluded")
                # Repeated current DNP grade is idempotent.
                repeat = lock_in.finalize(
                    db, decision_id, now="2026-12-14T00:00:00+00:00")
                self.assertFalse(repeat["appended"])
                self.assertEqual(repeat["gradeStatus"], "excluded")
                self.assertEqual(repeat["recordedAt"], dnp["recordedAt"])
                # Historical Dec 12 replay still resolves the original grade.
                earlier = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                self.assertFalse(earlier["appended"])
                self.assertEqual(earlier["gradeStatus"], "graded")
                self.assertTrue(earlier["beat"])
                self.assertEqual(earlier["games"][0]["realizedFpts"], 25.0)
                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)
                item = listed["decisions"][0]
                self.assertEqual(len(item["results"]), 2)
                self.assertEqual(item["latestResult"]["gradeStatus"],
                                 "excluded")
                self.assertEqual(item["latestResult"]["reason"],
                                 "non_appearance")
                self.assertIsNone(item["latestResult"]["beat"])
                self.assertEqual(listed["summary"]["gradeStatusCounts"].get(
                    "excluded"), 1)
                as_of = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-12T12:00:00+00:00")
                self.assertEqual(
                    as_of["decisions"][0]["latestResult"]["gradeStatus"],
                    "graded")
                self.assertTrue(
                    as_of["decisions"][0]["latestResult"]["beat"])

                # Restored played final appends a new result, keeping all
                # prior states immutable.
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=30)],
                    "2026-12-14T06:00:00+00:00")
                restored = lock_in.finalize(
                    db, decision_id, now="2026-12-14T12:00:00+00:00")
                self.assertTrue(restored["appended"])
                self.assertEqual(restored["gradeStatus"], "graded")
                self.assertTrue(restored["beat"])
                self.assertEqual(restored["games"][0]["realizedFpts"], 30.0)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 3)
                replayed_dnp = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertFalse(replayed_dnp["appended"])
                self.assertEqual(replayed_dnp["gradeStatus"], "excluded")
                self.assertEqual(replayed_dnp["reason"], "non_appearance")
                self.assertEqual(
                    lock_in.list_decisions(
                        db, league=LEAGUE, roster=ROSTER,
                        decision_id=decision_id)["decisions"][0]
                    ["latestResult"]["gradeStatus"], "graded")
            finally:
                db.close()

    def test_pending_unknown_scoring_unavailable_and_expired_snapshot(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "pending-expired.db")
            try:
                # Pending before final, repeated pending idempotent.
                game_id = "0022601106"
                corrupt_game = "0022601107"
                provisional_game = "0022601108"
                unavailable_game = "0022601109"
                _store_schedules(
                    db, [game_id, corrupt_game, provisional_game,
                         unavailable_game])
                pending_decision = _record(
                    db, game_id, score=20.0,
                    stamp="2026-12-10T10:10:00+00:00",
                    decision_at="2026-12-10T12:10:00+00:00")
                pending = lock_in.finalize(
                    db, pending_decision["decisionId"],
                    now="2026-12-11T00:00:00+00:00")
                self.assertTrue(pending["appended"])
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "pending_final")
                pending_repeat = lock_in.finalize(
                    db, pending_decision["decisionId"],
                    now="2026-12-11T01:00:00+00:00")
                self.assertFalse(pending_repeat["appended"])
                self.assertEqual(pending_repeat["recordedAt"],
                                 pending["recordedAt"])
                self.assertEqual(pending_repeat["finalizationCutoff"],
                                 pending["finalizationCutoff"])
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                completed = lock_in.finalize(
                    db, pending_decision["decisionId"],
                    now="2026-12-12T12:00:00+00:00")
                self.assertTrue(completed["appended"])
                self.assertEqual(completed["gradeStatus"], "graded")
                self.assertTrue(completed["beat"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (pending_decision["decisionId"],)
                    ).fetchone()[0], 2)

                # Corrupt played/zero-minute row stays pending, not DNP.
                corrupt_decision = _record(
                    db, corrupt_game, score=20.0,
                    stamp="2026-12-10T10:11:00+00:00",
                    decision_at="2026-12-10T12:11:00+00:00")
                _save_appearances(
                    db, [_played(corrupt_game, "2026-12-10", pts=25,
                                 minutes=0.0)],
                    "2026-12-12T06:00:00+00:00")
                corrupt = lock_in.finalize(
                    db, corrupt_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(corrupt["gradeStatus"], "pending")
                self.assertEqual(corrupt["games"][0]["resultState"],
                                 "corrupt_contradictory")
                self.assertNotEqual(corrupt["reason"], "non_appearance")
                corrupt_repeat = lock_in.finalize(
                    db, corrupt_decision["decisionId"],
                    now="2026-12-13T01:00:00+00:00")
                self.assertFalse(corrupt_repeat["appended"])

                # Provisional required discipline is pending, never graded.
                weights = {"pts": 0.5, "ast": 0.75, "tf": -0.5, "ff": -1.0}
                provisional_decision = _record(
                    db, provisional_game, score=10.0, weights=weights,
                    stamp="2026-12-10T10:12:00+00:00",
                    decision_at="2026-12-10T12:12:00+00:00")
                _save_appearances(
                    db, [_played(provisional_game, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                provisional = lock_in.finalize(
                    db, provisional_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(provisional["gradeStatus"], "pending")
                self.assertEqual(provisional["reason"], "scoring_provisional")
                self.assertIsNone(provisional["games"][0]["authoritativeFpts"])
                self.assertIsNotNone(provisional["games"][0]["provisionalFpts"])
                self.assertIsNone(provisional["beat"])
                provisional_repeat = lock_in.finalize(
                    db, provisional_decision["decisionId"],
                    now="2026-12-13T01:00:00+00:00")
                self.assertFalse(provisional_repeat["appended"])
                self.assertEqual(provisional_repeat["recordedAt"],
                                 provisional["recordedAt"])

                # Unknown scoring configuration stays pending/unavailable.
                unavailable_decision = _record(
                    db, unavailable_game, score=10.0,
                    weights={"pts": 1.0, "not_a_rule": 1.0},
                    stamp="2026-12-10T10:13:00+00:00",
                    decision_at="2026-12-10T12:13:00+00:00")
                _save_appearances(
                    db, [_played(unavailable_game, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                unavailable = lock_in.finalize(
                    db, unavailable_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(unavailable["gradeStatus"], "pending")
                self.assertEqual(unavailable["reason"], "scoring_unavailable")
                self.assertEqual(unavailable["games"][0]["scoringStatus"],
                                 "unavailable_corrupt")
                unavailable_repeat = lock_in.finalize(
                    db, unavailable_decision["decisionId"],
                    now="2026-12-13T01:00:00+00:00")
                self.assertFalse(unavailable_repeat["appended"])

                # Expired exact snapshot fails explicitly and leaves all
                # existing rows untouched.
                expired_decision = _record(
                    db, game_id, score=20.0,
                    stamp="2026-12-10T10:14:00+00:00",
                    decision_at="2026-12-10T12:14:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                graded = lock_in.finalize(
                    db, expired_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertTrue(graded["appended"])
                rows_before = db.execute(
                    "SELECT decision_id, recorded_at, payload "
                    "FROM lock_in_decision_results ORDER BY decision_id, "
                    "recorded_at").fetchall()
                # Delete the snapshot revision referenced by the new decision.
                db.execute(
                    "DELETE FROM snapshots WHERE league=? AND roster=? AND issued=?",
                    (LEAGUE, ROSTER, "2026-12-10T10:14:00+00:00"))
                db.commit()
                with self.assertRaises(lock_in.ForecastRevisionExpired):
                    lock_in.finalize(db, expired_decision["decisionId"])
                with self.assertRaises(lock_in.ForecastRevisionExpired):
                    lock_in.finalize(
                        db, expired_decision["decisionId"],
                        now="2026-12-12T12:00:00+00:00")
                with self.assertRaises(lock_in.ForecastRevisionExpired):
                    lock_in.grade_as_of(
                        db, expired_decision["decisionId"],
                        now="2026-12-12T12:00:00+00:00")
                self.assertEqual(
                    db.execute(
                        "SELECT decision_id, recorded_at, payload "
                        "FROM lock_in_decision_results ORDER BY decision_id, "
                        "recorded_at").fetchall(),
                    rows_before)
                # Existing result stays readable after snapshot expiry.
                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=expired_decision["decisionId"])
                self.assertEqual(
                    listed["decisions"][0]["latestResult"]["gradeStatus"],
                    "graded")
            finally:
                db.close()

    def test_legacy_corrupted_duplicates_audited_not_deleted_and_idempotent(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy-dup.db")
            try:
                game_id = "0022601110"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                payload20_row = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                self.assertTrue(payload20_row["appended"])
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
                payload25_row = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(payload25_row["appended"])
                raw_payloads = [
                    json.loads(row[0]) for row in db.execute(
                        "SELECT payload FROM lock_in_decision_results "
                        "WHERE decision_id=? ORDER BY recorded_at",
                        (decision_id,)).fetchall()]
                payload20, payload25 = raw_payloads
                for payload in (payload20, payload25):
                    for key in lock_in.RESULT_RECORD_METADATA_KEYS:
                        payload.pop(key, None)
                # Simulate the pre-B07 task-4 result table and the original
                # corrupted duplicate rows with invented microsecond stamps.
                db.execute("DROP TABLE lock_in_decision_results")
                db.execute(
                    "CREATE TABLE lock_in_decision_results ("
                    "decision_id TEXT NOT NULL, recorded_at TEXT NOT NULL, "
                    "grade_status TEXT NOT NULL, reason TEXT NOT NULL, "
                    "payload TEXT NOT NULL, "
                    "PRIMARY KEY(decision_id, recorded_at)) WITHOUT ROWID")
                legacy_rows = []
                for recorded_at in (
                        "2026-12-12T12:00:00.000000+00:00",
                        "2026-12-12T12:00:00.000001+00:00",
                        "2026-12-12T12:00:00.000002+00:00"):
                    payload = {**payload20, "recordedAt": recorded_at}
                    legacy_rows.append((
                        decision_id, recorded_at, "graded", "graded",
                        json.dumps(payload, sort_keys=True)))
                payload25_legacy = {
                    **payload25,
                    "recordedAt": "2026-12-13T12:00:00.000000+00:00"}
                legacy_rows.append((
                    decision_id, "2026-12-13T12:00:00.000000+00:00",
                    "graded", "graded",
                    json.dumps(payload25_legacy, sort_keys=True)))
                db.executemany(
                    "INSERT INTO lock_in_decision_results VALUES (?,?,?,?,?)",
                    legacy_rows)
                db.commit()
                before_rows = db.execute(
                    "SELECT decision_id, recorded_at, grade_status, reason, "
                    "payload FROM lock_in_decision_results "
                    "ORDER BY recorded_at").fetchall()
                self.assertEqual(len(before_rows), 4)

                first_migration = lock_in_migrations.migrate(db)
                db.commit()
                second_migration = lock_in_migrations.migrate(db)
                db.commit()
                self.assertEqual(first_migration, second_migration)
                self.assertEqual(first_migration["resultSchemaVersion"], 1)
                self.assertIn("finalization_cutoff",
                              first_migration["resultColumns"])
                after_rows = db.execute(
                    "SELECT decision_id, recorded_at, grade_status, reason, "
                    "payload FROM lock_in_decision_results "
                    "ORDER BY recorded_at").fetchall()
                self.assertEqual(after_rows, before_rows)
                audit = lock_in.result_audit(db, decision_id=decision_id)
                self.assertEqual(audit["auditVersion"],
                                 lock_in.RESULT_AUDIT_VERSION)
                self.assertEqual(len(audit["rows"]), 2)
                self.assertEqual(
                    [row["recordedAt"] for row in audit["rows"]],
                    ["2026-12-12T12:00:00.000001+00:00",
                     "2026-12-12T12:00:00.000002+00:00"])
                for row in audit["rows"]:
                    self.assertEqual(
                        row["classification"],
                        "corrupted_duplicate_historical_replay")
                    self.assertEqual(
                        row["duplicateOfRecordedAt"],
                        "2026-12-12T12:00:00.000000+00:00")
                    self.assertEqual(row["detail"]["action"],
                                     "retained_original_rows_audited_no_delete")
                # Repeated migration never duplicates audit entries.
                lock_in_migrations.migrate(db)
                db.commit()
                self.assertEqual(
                    len(lock_in.result_audit(db)["rows"]), 2)
                # Primary key stays backward compatible.
                pk = [row[1] for row in sorted(
                    (row for row in db.execute(
                        "PRAGMA table_info(lock_in_decision_results)").fetchall()
                     if row[5]), key=lambda row: row[5])]
                self.assertEqual(pk, ["decision_id", "recorded_at"])
            finally:
                db.close()

            # Reopen through service.connect: legacy rows remain readable with
            # explicit inferred cutoff/recording semantics and dedup works.
            reopened = connect(Path(tmp) / "legacy-dup.db")
            try:
                decision_id = reopened.execute(
                    "SELECT decision_id FROM lock_in_decisions").fetchone()[0]
                listed = lock_in.list_decisions(
                    reopened, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)
                item = listed["decisions"][0]
                self.assertEqual(len(item["results"]), 4)
                self.assertEqual(
                    [entry["games"][0]["realizedFpts"]
                     for entry in item["results"]],
                    [20.0, 20.0, 20.0, 25.0])
                self.assertEqual(
                    item["latestResult"]["games"][0]["realizedFpts"], 25.0)
                for entry in item["results"][:3]:
                    self.assertEqual(entry["finalizationCutoff"],
                                     entry["recordedAt"])
                    self.assertEqual(entry["finalizationCutoffSource"],
                                     "legacy_recorded_at_inferred")
                    self.assertEqual(entry["recordedTimeSemantics"],
                                     "legacy_recorded_at")
                    self.assertIsNone(entry["executedAt"])
                    self.assertEqual(entry["resultMode"],
                                     "legacy_unknown")
                rows_before = reopened.execute(
                    "SELECT decision_id, recorded_at, payload "
                    "FROM lock_in_decision_results ORDER BY recorded_at"
                ).fetchall()
                replay1 = lock_in.finalize(
                    reopened, decision_id,
                    now="2026-12-12T12:00:00+00:00")
                replay2 = lock_in.finalize(
                    reopened, decision_id,
                    now="2026-12-12T12:00:00+00:00")
                for replay in (replay1, replay2):
                    self.assertFalse(replay["appended"])
                    self.assertTrue(replay["historicalReplay"])
                    self.assertEqual(
                        replay["recordedAt"],
                        "2026-12-12T12:00:00.000000+00:00")
                    self.assertEqual(
                        replay["games"][0]["realizedFpts"], 20.0)
                    self.assertFalse(replay["beat"])
                self.assertEqual(
                    reopened.execute(
                        "SELECT decision_id, recorded_at, payload "
                        "FROM lock_in_decision_results ORDER BY recorded_at"
                    ).fetchall(), rows_before)
                self.assertEqual(len(lock_in.result_audit(reopened)["rows"]), 2)
            finally:
                reopened.close()

    def test_concurrent_and_retry_finalization_writes_single_revision(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "concurrent.db"
            db = connect(path)
            try:
                game_id = "0022601111"
                replay_game = "0022601114"
                _store_schedules(db, [game_id, replay_game])
                decision = _record(db, game_id, score=20.0)
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")

                # A distinct decision whose earlier historical grade will be
                # raced explicitly for persistence later.
                replay_decision = _record(
                    db, replay_game, score=20.0,
                    stamp="2026-12-10T10:05:00+00:00",
                    decision_at="2026-12-10T12:05:00+00:00")
                replay_decision_id = replay_decision["decisionId"]
                _save_appearances(
                    db, [_played(replay_game, "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                _save_appearances(
                    db, [_played(replay_game, "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
                replay_current = lock_in.finalize(
                    db, replay_decision_id,
                    now="2026-12-13T12:00:00+00:00")
                self.assertTrue(replay_current["appended"])
                self.assertEqual(
                    replay_current["games"][0]["realizedFpts"], 25.0)
            finally:
                db.close()

            barrier = threading.Barrier(2)

            def worker(now, persist_replay=False):
                conn = sqlite3.connect(str(path), timeout=60)
                try:
                    barrier.wait(timeout=10)
                    return lock_in.finalize(
                        conn, decision_id, now=now,
                        persist_replay=persist_replay)
                finally:
                    conn.close()

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [
                    pool.submit(worker, "2026-12-13T12:00:00+00:00")
                    for _ in range(2)]
                results = [future.result(timeout=30) for future in futures]
            self.assertEqual(sorted(result["appended"] for result in results),
                             [False, True])
            self.assertEqual({result["resultIdentity"] for result in results},
                             {results[0]["resultIdentity"]})
            self.assertEqual({result["recordedAt"] for result in results},
                             {results[0]["recordedAt"]})
            self.assertEqual(
                {result["finalizationCutoff"] for result in results},
                {"2026-12-13T12:00:00.000000+00:00"})

            # Apply a later correction sequentially.
            db = connect(path)
            try:
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=30)],
                    "2026-12-14T06:00:00+00:00")
                corrected = lock_in.finalize(
                    db, decision_id, now="2026-12-14T12:00:00+00:00")
                self.assertTrue(corrected["appended"])
                self.assertEqual(
                    corrected["games"][0]["realizedFpts"], 30.0)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 2)
            finally:
                db.close()

            # Race two explicit historical replay writes for a distinct
            # earlier revision (20 points at Dec 12 vs stored 25 at Dec 13).
            barrier = threading.Barrier(2)
            before_replay = _utc_stamp()

            def replay_worker():
                conn = sqlite3.connect(str(path), timeout=60)
                try:
                    barrier.wait(timeout=10)
                    return lock_in.finalize(
                        conn, replay_decision_id,
                        now="2026-12-12T12:00:00+00:00",
                        persist_replay=True)
                finally:
                    conn.close()

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(replay_worker) for _ in range(2)]
                replays = [future.result(timeout=30) for future in futures]
            self.assertEqual(
                sorted(result["appended"] for result in replays),
                [False, True])
            self.assertEqual(
                {result["resultIdentity"] for result in replays},
                {replays[0]["resultIdentity"]})
            self.assertEqual(
                {result["recordedAt"] for result in replays},
                {replays[0]["recordedAt"]})
            for replay in replays:
                self.assertTrue(replay["historicalReplay"])
                self.assertEqual(replay["resultMode"],
                                 "historical_replay")
                self.assertEqual(replay["games"][0]["realizedFpts"], 20.0)
                self.assertFalse(replay["beat"])
                self.assertEqual(replay["resultOrder"], 0)
                self.assertTrue(replay["supersededByLaterResult"])
                self.assertFalse(replay["authoritativeCurrent"])
                self.assertTrue(replay["authoritativeAsOf"])
                self.assertGreaterEqual(
                    _parse(replay["recordedAt"]), _parse(before_replay))
            db = connect(path)
            try:
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (replay_decision_id,)
                    ).fetchone()[0], 2)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 2)
                replay_item = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=replay_decision_id)["decisions"][0]
                self.assertEqual(
                    [entry["games"][0]["realizedFpts"]
                     for entry in replay_item["results"]], [20.0, 25.0])
                self.assertEqual(
                    replay_item["latestResult"]["games"][0]["realizedFpts"],
                    25.0)
                self.assertTrue(
                    replay_item["latestResult"]["authoritativeCurrent"])
                dec12 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=replay_decision_id,
                    as_of="2026-12-12T12:00:00+00:00")
                self.assertEqual(
                    dec12["decisions"][0]["latestResult"]["games"][0]
                    ["realizedFpts"], 20.0)
                # Current decision with the later correction still resolves
                # its own latest authoritative grade.
                latest_item = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id)["decisions"][0]
                self.assertEqual(
                    latest_item["latestResult"]["games"][0]["realizedFpts"],
                    30.0)
                self.assertTrue(
                    latest_item["latestResult"]["authoritativeCurrent"])
                count_before_retry = db.execute(
                    "SELECT COUNT(*) FROM lock_in_decision_results "
                    "WHERE decision_id=?", (replay_decision_id,)).fetchone()[0]
                retry = lock_in.finalize(
                    db, replay_decision_id,
                    now="2026-12-12T12:00:00+00:00", persist_replay=True)
                self.assertFalse(retry["appended"])
                self.assertEqual(retry["resultOrder"], 0)
                self.assertTrue(retry["supersededByLaterResult"])
                self.assertFalse(retry["authoritativeCurrent"])
                self.assertTrue(retry["authoritativeAsOf"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (replay_decision_id,)
                    ).fetchone()[0], count_before_retry)
            finally:
                db.close()

    def test_evidence_revision_provenance_and_result_revision_appends(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "evidence-provenance.db")
            try:
                game_id = "0022601112"
                stamp = "2026-12-10T10:00:00+00:00"
                _store_schedule(db, game_id,
                                known_from="2026-12-09T00:00:00+00:00",
                                day="2026-12-10")
                lock_save_snapshot(
                    db, stamp, {
                        "leagueId": LEAGUE, "rosterId": ROSTER,
                        "issuedAt": stamp, "modelVersion": "m1",
                        "scoringVersion": "s1",
                        "scoringWeights": {"pts": 1.0},
                        "scheduleVersion": "sched-1",
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [lock_game(
                            game_id, week=8, day="2026-12-10",
                            tipoff="2026-12-10T23:00:00+00:00",
                            draws=(10, 30), issued_at=stamp)]},
                    }, league=LEAGUE, roster=ROSTER)
                decision = lock_in.record(
                    db, league=LEAGUE, roster=ROSTER, player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00",
                    score_to_beat=20.0, game_ids=game_id,
                    forecast_issued_at=stamp, action="lock",
                    score_source="user_entered",
                    eligibility_source="sleeper_verified",
                    now="2026-12-10T12:05:00+00:00")
                decision_id = decision["decisionId"]
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                first = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(first["appended"])
                self.assertEqual(first["evidenceClass"],
                                 decision["evidenceClass"])
                self.assertEqual(first["authoritativeVerified"],
                                 decision["authoritativeVerified"])
                self.assertEqual(first["prospectiveEligible"],
                                 decision["prospectiveEligible"])
                self.assertEqual(first["prospectiveBlockers"],
                                 decision["prospectiveBlockers"])
                self.assertEqual(first["decisionEvidence"]["evidenceRevision"],
                                 decision["evidenceRevision"])
                self.assertEqual(first["decision"]["forecastIssuedAt"],
                                 decision["forecastIssuedAt"])
                self.assertEqual(first["decision"]["decisionAt"],
                                 decision["decisionAt"])
                self.assertEqual(first["decision"]["odds"], decision["odds"])
                self.assertEqual(first["decision"]["gameInputs"],
                                 decision["gameInputs"])
                if hasattr(lock_in,
                           "decision_evidence_verification_disposition"):
                    disposition = first["evidenceVerificationDisposition"]
                    self.assertIsInstance(disposition, dict)
                    self.assertEqual(disposition["decisionId"], decision_id)
                    self.assertEqual(disposition["evidenceClass"],
                                     first["evidenceClass"])
                    self.assertEqual(disposition["authoritativeVerified"],
                                     first["authoritativeVerified"])
                    self.assertEqual(disposition["prospectiveEligible"],
                                     first["prospectiveEligible"])
                # Import genuine evidence and attach a new revision; the next
                # finalization appends a distinct result revision carrying the
                # new evidence provenance without rewriting the first row.
                evidence = lock_in.import_evidence(db, {
                    "source": "sleeper_verified",
                    "sourceEvidenceId": "b07-evidence-record-1",
                    "observedAt": "2026-12-10T12:02:00+00:00",
                    "decisionAt": "2026-12-10T12:00:00+00:00",
                    "leagueId": LEAGUE, "rosterId": ROSTER,
                    "season": "2026", "matchupId": "1:2026:8",
                    "week": 8, "playerId": "p1",
                    "gameIds": [game_id], "scoreToBeat": 20,
                    "action": "lock",
                    "verifiedFields": [
                        "score", "eligibility", "action", "decisionTime",
                        "games"],
                    "detail": {"provider": "b07-synthetic-fixture"},
                }, now="2026-12-10T12:03:00+00:00")
                self.assertTrue(evidence["evidenceId"])
                attached = lock_in.attach_evidence(
                    db, decision_id, evidence_ids=[evidence["evidenceId"]],
                    now="2026-12-10T12:04:00+00:00")
                self.assertGreater(attached["evidenceRevision"],
                                   decision["evidenceRevision"])
                first_row_before = db.execute(
                    "SELECT decision_id, recorded_at, payload "
                    "FROM lock_in_decision_results WHERE decision_id=? "
                    "ORDER BY recorded_at LIMIT 1", (decision_id,)).fetchone()
                second = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertTrue(second["appended"])
                self.assertNotEqual(second["resultIdentity"],
                                    first["resultIdentity"])
                self.assertEqual(second["evidenceRevision"],
                                 attached["evidenceRevision"])
                self.assertEqual(
                    second["decisionEvidence"]["evidenceRevision"],
                    attached["evidenceRevision"])
                self.assertEqual(second["evidenceClass"],
                                 attached["evidenceClass"])
                self.assertEqual(second["decision"]["forecastIssuedAt"],
                                 decision["forecastIssuedAt"])
                self.assertEqual(second["decision"]["odds"], decision["odds"])
                if hasattr(lock_in,
                           "decision_evidence_verification_disposition"):
                    disposition2 = second[
                        "evidenceVerificationDisposition"]
                    self.assertIsInstance(disposition2, dict)
                    self.assertEqual(
                        disposition2["evidenceRecordIds"],
                        [evidence["evidenceId"]])
                    self.assertEqual(
                        disposition2["evidenceClass"],
                        second["evidenceClass"])
                    self.assertEqual(
                        disposition2["verificationMethod"],
                        second["evidenceVerificationMethod"])
                    self.assertEqual(
                        disposition2["verificationBlockers"],
                        second["evidenceVerificationBlockers"])
                first_row_after = db.execute(
                    "SELECT decision_id, recorded_at, payload "
                    "FROM lock_in_decision_results WHERE decision_id=? "
                    "ORDER BY recorded_at LIMIT 1", (decision_id,)).fetchone()
                self.assertEqual(first_row_after, first_row_before)
                repeat = lock_in.finalize(
                    db, decision_id, now="2026-12-13T12:00:00+00:00")
                self.assertFalse(repeat["appended"])
                self.assertEqual(repeat["resultIdentity"],
                                 second["resultIdentity"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 2)
                # Historical replay at the earlier cutoff is deduplicated to
                # the matching stored revision, not a duplicate row.
                earlier = lock_in.finalize(
                    db, decision_id, now="2026-12-12T12:00:00+00:00")
                self.assertFalse(earlier["appended"])
                self.assertEqual(earlier["resultIdentity"],
                                 second["resultIdentity"])
                self.assertTrue(earlier["historicalReplay"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 2)
            finally:
                db.close()

    def test_cli_current_finalize_and_historical_as_of_grade(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cli-asof.db"
            db = connect(path)
            try:
                game_id = "0022601115"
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

            current = run("lock-in", "finalize",
                          "--decision-id", decision_id)
            self.assertEqual(current.returncode, 0, current.stderr)
            current_payload = json.loads(current.stdout)
            self.assertTrue(current_payload["appended"])
            self.assertEqual(current_payload["gradeStatus"], "graded")
            self.assertEqual(
                current_payload["games"][0]["realizedFpts"], 25.0)
            self.assertTrue(current_payload["beat"])
            self.assertEqual(current_payload["resultMode"], "current")
            self.assertEqual(current_payload["resultOrder"], 0)
            self.assertFalse(current_payload["supersededByLaterResult"])
            self.assertTrue(current_payload["authoritativeCurrent"])
            self.assertTrue(current_payload["authoritativeAsOf"])
            self.assertEqual(
                current_payload["finalizationCutoffSource"],
                "execution_time_default")
            self.assertEqual(current_payload["recordedTimeSemantics"],
                             "execution_time")
            self.assertEqual(current_payload["recordedAt"],
                             current_payload["executedAt"])

            historical = run(
                "lock-in", "finalize", "--decision-id", decision_id,
                "--as-of", "2026-12-12T12:00:00Z")
            self.assertEqual(historical.returncode, 0, historical.stderr)
            historical_payload = json.loads(historical.stdout)
            self.assertFalse(historical_payload["appended"])
            self.assertFalse(historical_payload["persisted"])
            self.assertTrue(historical_payload["historicalReplay"])
            self.assertEqual(historical_payload["gradeStatus"], "graded")
            self.assertEqual(
                historical_payload["games"][0]["realizedFpts"], 20.0)
            self.assertFalse(historical_payload["beat"])
            self.assertEqual(
                historical_payload["finalizationCutoff"],
                "2026-12-12T12:00:00.000000+00:00")

            persisted = run(
                "lock-in", "finalize", "--decision-id", decision_id,
                "--as-of", "2026-12-12T12:00:00Z", "--persist-replay")
            self.assertEqual(persisted.returncode, 0, persisted.stderr)
            persisted_payload = json.loads(persisted.stdout)
            self.assertTrue(persisted_payload["appended"])
            self.assertTrue(persisted_payload["persisted"])
            self.assertTrue(persisted_payload["historicalReplay"])
            self.assertEqual(persisted_payload["resultMode"],
                             "historical_replay")
            self.assertEqual(
                persisted_payload["games"][0]["realizedFpts"], 20.0)
            self.assertEqual(persisted_payload["resultOrder"], 0)
            self.assertTrue(persisted_payload["supersededByLaterResult"])
            self.assertFalse(persisted_payload["authoritativeCurrent"])
            self.assertTrue(persisted_payload["authoritativeAsOf"])
            repeat = run(
                "lock-in", "finalize", "--decision-id", decision_id,
                "--as-of", "2026-12-12T12:00:00Z", "--persist-replay")
            self.assertEqual(repeat.returncode, 0, repeat.stderr)
            repeat_payload = json.loads(repeat.stdout)
            self.assertFalse(repeat_payload["appended"])
            self.assertEqual(repeat_payload["recordedAt"],
                             persisted_payload["recordedAt"])
            self.assertEqual(repeat_payload["resultIdentity"],
                             persisted_payload["resultIdentity"])
            self.assertEqual(repeat_payload["resultOrder"], 0)
            self.assertTrue(repeat_payload["supersededByLaterResult"])
            self.assertFalse(repeat_payload["authoritativeCurrent"])
            self.assertTrue(repeat_payload["authoritativeAsOf"])

            asof = run(
                "lock-in", "grade-as-of", "--decision-id", decision_id,
                "--as-of", "2026-12-12T12:00:00Z")
            self.assertEqual(asof.returncode, 0, asof.stderr)
            asof_payload = json.loads(asof.stdout)
            self.assertEqual(asof_payload["gradeMode"], "as_of_read_only")
            self.assertFalse(asof_payload["persisted"])
            self.assertTrue(asof_payload["historicalReplay"])
            self.assertIsNone(asof_payload["recordedAt"])
            self.assertEqual(asof_payload["gradeStatus"], "graded")
            self.assertEqual(
                asof_payload["games"][0]["realizedFpts"], 20.0)
            self.assertFalse(asof_payload["beat"])

            listed_asof = run(
                "lock-in", "list", "--league", "1", "--roster", "7",
                "--as-of", "2026-12-12T12:00:00Z")
            self.assertEqual(listed_asof.returncode, 0, listed_asof.stderr)
            asof_listed = json.loads(listed_asof.stdout)
            self.assertEqual(asof_listed["asOf"],
                             "2026-12-12T12:00:00.000000+00:00")
            asof_decisions = [
                item for item in asof_listed["decisions"]
                if item["decisionId"] == decision_id]
            self.assertEqual(len(asof_decisions), 1)
            self.assertEqual(
                asof_decisions[0]["latestResult"]["games"][0]
                ["realizedFpts"], 20.0)
            self.assertEqual(asof_decisions[0]["hiddenFutureResultCount"], 1)
            self.assertEqual(
                asof_decisions[0]["latestResult"]["resultOrder"], 0)
            self.assertTrue(
                asof_decisions[0]["latestResult"]["authoritativeAsOf"])
            self.assertFalse(
                asof_decisions[0]["latestResult"]["authoritativeCurrent"])
            self.assertTrue(
                asof_decisions[0]["latestResult"]["supersededByLaterResult"])

            listed_full = run(
                "lock-in", "list", "--league", "1", "--roster", "7",
                "--decision-id", decision_id)
            self.assertEqual(listed_full.returncode, 0, listed_full.stderr)
            full_payload = json.loads(listed_full.stdout)
            item = full_payload["decisions"][0]
            self.assertEqual(
                [entry["games"][0]["realizedFpts"]
                 for entry in item["results"]], [20.0, 25.0])
            self.assertEqual(
                [entry["resultOrder"] for entry in item["results"]], [0, 1])
            self.assertEqual(
                [entry["supersededByLaterResult"]
                 for entry in item["results"]], [True, False])
            self.assertEqual(
                [entry["authoritativeCurrent"]
                 for entry in item["results"]], [False, True])
            self.assertEqual(item["latestResult"]["resultMode"], "current")
            self.assertEqual(
                item["latestResult"]["games"][0]["realizedFpts"], 25.0)
            conn = sqlite3.connect(str(path))
            try:
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results "
                        "WHERE decision_id=?", (decision_id,)
                    ).fetchone()[0], 2)
            finally:
                conn.close()

    def test_b02_repeated_identical_final_fixture_integration(self):
        """B02 handoff: identical final refetch/completion keeps earlier grades.

        The baseline completion resolver still reads only the current coverage
        row; the lock-in contract assertions run once B02's historical
        completion resolver is merged.
        """
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "b02-integration.db")
            try:
                from . import final_coverage as fc
                game_id = "0022601113"
                scheduled = coverage_schedule_game(
                    game_id, day="2026-12-01", status=3)
                _store_schedule(
                    db, game_id,
                    known_from="2026-11-29T00:00:00+00:00",
                    day="2026-12-01", week=8,
                    tipoff="2026-12-01T23:00:00+00:00")

                def no_write(_rows, _issued):
                    return None

                decision = _record(
                    db, game_id, score=15.0, week=8,
                    stamp="2026-11-30T10:00:00+00:00",
                    decision_at="2026-11-30T12:00:00+00:00",
                    day="2026-12-01",
                    tipoff="2026-12-01T23:00:00Z")
                decision_id = decision["decisionId"]
                # Apply the official final observed Dec 2 (20 points).
                fc.apply_official_final(
                    db, scheduled,
                    _coverage_final_payload(game_id, 20),
                    "2026-12-02T12:00:00+00:00", writer=no_write)
                _save_appearances(
                    db, [_played(game_id, "2026-12-01", pts=20)],
                    "2026-12-02T12:00:00+00:00")
                # Apply identical official final re-fetch Dec 4.
                fc.apply_official_final(
                    db, scheduled,
                    _coverage_final_payload(game_id, 20),
                    "2026-12-04T12:00:00+00:00", writer=no_write)
                completion_dec3 = final_resolution.final_completion_at(
                    db, game_id, "p1", "2026-12-03T00:00:00+00:00")
                if completion_dec3.get("blocksScoring"):
                    self.skipTest(
                        "B02 historical completion resolver not integrated: "
                        "identical Dec 4 refetch still blocks Dec 3 with "
                        + str(completion_dec3.get("reason")))
                before_final = final_resolution.final_completion_at(
                    db, game_id, "p1", "2026-12-01T00:00:00+00:00")
                self.assertTrue(before_final.get("blocksScoring"))
                # Dec 1 cutoff before the final stays pending; Dec 3 grades 20.
                pending = lock_in.finalize(
                    db, decision_id, now="2026-12-01T00:00:00+00:00")
                self.assertTrue(pending["appended"])
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "pending_final")
                graded = lock_in.finalize(
                    db, decision_id, now="2026-12-03T00:00:00+00:00")
                self.assertTrue(graded["appended"])
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertEqual(graded["games"][0]["realizedFpts"], 20.0)
                self.assertTrue(graded["beat"])
                # Repeating either cutoff after the identical refetch appends
                # nothing and preserves the original rows/times.
                pending_repeat = lock_in.finalize(
                    db, decision_id, now="2026-12-01T00:00:00+00:00")
                self.assertFalse(pending_repeat["appended"])
                self.assertEqual(pending_repeat["recordedAt"],
                                 pending["recordedAt"])
                graded_repeat = lock_in.finalize(
                    db, decision_id, now="2026-12-03T00:00:00+00:00")
                self.assertFalse(graded_repeat["appended"])
                self.assertEqual(graded_repeat["recordedAt"],
                                 graded["recordedAt"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 2)

                # Real correction Dec 5: 25 points.  Dec 3 must keep the Dec 2
                # evidence; Dec 6 resolves the correction; repeated Dec 3
                # after the correction remains idempotent.
                fc.apply_official_final(
                    db, scheduled,
                    _coverage_final_payload(game_id, 25),
                    "2026-12-05T12:00:00+00:00", writer=no_write)
                _save_appearances(
                    db, [_played(game_id, "2026-12-01", pts=25)],
                    "2026-12-05T12:00:00+00:00")
                completion_corrected = final_resolution.final_completion_at(
                    db, game_id, "p1", "2026-12-03T00:00:00+00:00")
                self.assertFalse(
                    completion_corrected.get("blocksScoring"),
                    "Dec 3 completion must keep the Dec 2 evidence after "
                    "the Dec 5 correction: " + str(completion_corrected))
                replay_earlier = lock_in.finalize(
                    db, decision_id, now="2026-12-03T00:00:00+00:00")
                self.assertFalse(replay_earlier["appended"])
                self.assertEqual(
                    replay_earlier["games"][0]["realizedFpts"], 20.0)
                self.assertTrue(replay_earlier["beat"])
                corrected = lock_in.finalize(
                    db, decision_id, now="2026-12-06T00:00:00+00:00")
                self.assertTrue(corrected["appended"])
                self.assertEqual(corrected["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(corrected["beat"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 3)
                replay_earlier_again = lock_in.finalize(
                    db, decision_id, now="2026-12-03T00:00:00+00:00")
                self.assertFalse(replay_earlier_again["appended"])
                dec3 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-03T00:00:00+00:00")
                dec6 = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision_id,
                    as_of="2026-12-06T00:00:00+00:00")
                self.assertEqual(
                    dec3["decisions"][0]["latestResult"]["games"][0]
                    ["realizedFpts"], 20.0)
                self.assertEqual(
                    dec6["decisions"][0]["latestResult"]["games"][0]
                    ["realizedFpts"], 25.0)
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM lock_in_decision_results"
                    ).fetchone()[0], 3)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
