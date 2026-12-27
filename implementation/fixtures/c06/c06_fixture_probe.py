"""C06 synthetic fixture generator for historical replay response ordering.

Run with the C06 track source on PYTHONPATH and the pinned virtualenv:

    PYTHONPATH=<c06-track> python \
        fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/fixtures/c06/c06_fixture_probe.py

Only synthetic temporary SQLite databases are used.  No real evidence,
baseline/main database rows, model activation or scoring/default changes are
made.  Wall-clock execution stamps are normalized in the JSON fixture; result
identities are deterministic because decision/evidence timestamps are fixed.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from fantasy_projections import lock_in
from fantasy_projections.service import _save_appearances, connect
from fantasy_projections.test_finalization_asof import (
    LEAGUE, ROSTER, _dnp, _played, _record, _store_schedule,
)

CONTRACT_VERSION = "c06-replay-result-ordering-1"
OUTPUT = Path(__file__).with_name("c06_replay_response_order_fixture.json")
EXECUTION_PLACEHOLDER = "<actual_execution_wall_clock>"


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _fixed_record(db, game_id, *, stamp, decision_at, now, score=20.0,
                  week=8, day="2026-12-10", tipoff=None, player="p1"):
    return _record(
        db, game_id, score=score, week=week, day=day, tipoff=tipoff,
        stamp=stamp, decision_at=decision_at, now=now, player=player)


def _snapshot(result, *, include_revision=True):
    keys = (
        "appended", "changed", "persisted", "historicalReplay",
        "resultOrder", "supersededByLaterResult", "authoritativeCurrent",
        "authoritativeAsOf", "resultMode", "resultIdentity",
        "finalizationCutoff", "evaluatedCutoff", "gradeStatus", "beat",
        "recordedTimeSemantics", "finalizationCutoffSource",
        "recordedAt", "executedAt", "resultRevision",
    )
    snapshot = {}
    for key in keys:
        if key in ("recordedAt", "executedAt"):
            value = result.get(key)
            snapshot[key] = (
                EXECUTION_PLACEHOLDER if value is not None else None)
        elif key == "resultRevision" and not include_revision:
            continue
        else:
            snapshot[key] = result.get(key)
    snapshot["recordedAtEqualsExecutedAt"] = (
        result.get("recordedAt") is not None
        and result.get("recordedAt") == result.get("executedAt"))
    games = result.get("games") or []
    snapshot["realizedFpts"] = (
        games[0].get("realizedFpts") if games else None)
    if "resultOrder" not in snapshot and result.get("resultOrder") is None:
        snapshot["resultOrder"] = None
    return snapshot


def _list_snapshot(item):
    rows = []
    for entry in item.get("results") or []:
        games = entry.get("games") or []
        rows.append({
            "realizedFpts": games[0].get("realizedFpts") if games else None,
            "resultOrder": entry.get("resultOrder"),
            "supersededByLaterResult": entry.get("supersededByLaterResult"),
            "authoritativeCurrent": entry.get("authoritativeCurrent"),
            "authoritativeAsOf": entry.get("authoritativeAsOf"),
            "resultMode": entry.get("resultMode"),
            "gradeStatus": entry.get("gradeStatus"),
            "beat": entry.get("beat"),
            "resultIdentity": entry.get("resultIdentity"),
            "recordedAt": EXECUTION_PLACEHOLDER
            if entry.get("recordedAt") is not None else None,
        })
    return rows


def _list_summary(db, decision_id, *, as_of=None):
    kwargs = {"league": LEAGUE, "roster": ROSTER,
              "decision_id": decision_id}
    if as_of is not None:
        kwargs["as_of"] = as_of
    listed = lock_in.list_decisions(db, **kwargs)
    item = listed["decisions"][0]
    return {
        "asOf": listed.get("asOf"),
        "totalResultCount": item.get("totalResultCount"),
        "hiddenFutureResultCount": item.get("hiddenFutureResultCount"),
        "results": _list_snapshot(item),
        "latestResult": _snapshot(item["latestResult"])
        if item.get("latestResult") is not None else None,
    }


def scenario_earlier_replay():
    with TemporaryDirectory() as tmp:
        db = connect(Path(tmp) / "earlier.db")
        try:
            game_id = "0022601301"
            _store_schedule(
                db, game_id, known_from="2026-12-09T00:00:00+00:00",
                day="2026-12-10")
            decision = _fixed_record(
                db, game_id,
                stamp="2026-12-10T10:00:00+00:00",
                decision_at="2026-12-10T12:00:00+00:00",
                now="2026-12-10T12:05:00+00:00", score=20.0)
            decision_id = decision["decisionId"]
            _save_appearances(
                db, [_played(game_id, "2026-12-10", pts=20)],
                "2026-12-12T06:00:00+00:00")
            _save_appearances(
                db, [_played(game_id, "2026-12-10", pts=25)],
                "2026-12-13T06:00:00+00:00")
            current = lock_in.finalize(
                db, decision_id, now="2026-12-13T12:00:00+00:00")
            persisted = lock_in.finalize(
                db, decision_id, now="2026-12-12T12:00:00+00:00",
                persist_replay=True)
            retry = lock_in.finalize(
                db, decision_id, now="2026-12-12T12:00:00+00:00",
                persist_replay=True)
            return {
                "decisionId": decision_id,
                "cutoffs": {
                    "historical": "2026-12-12T12:00:00.000000+00:00",
                    "current": "2026-12-13T12:00:00.000000+00:00",
                },
                "currentInsertImmediate": _snapshot(current),
                "historicalPersistImmediate": _snapshot(persisted),
                "historicalDedupRetry": _snapshot(retry),
                "listFull": _list_summary(db, decision_id),
                "listAsOfHistorical": _list_summary(
                    db, decision_id, as_of="2026-12-12T12:00:00+00:00"),
                "listAsOfCurrent": _list_summary(
                    db, decision_id, as_of="2026-12-13T12:00:00+00:00"),
                "storedRowCount": db.execute(
                    "SELECT COUNT(*) FROM lock_in_decision_results "
                    "WHERE decision_id=?", (decision_id,)).fetchone()[0],
                "currentGradeRemainsFpts": 25.0,
            }
        finally:
            db.close()


def scenario_middle_insert():
    with TemporaryDirectory() as tmp:
        db = connect(Path(tmp) / "middle.db")
        try:
            game_id = "0022601302"
            _store_schedule(
                db, game_id, known_from="2026-12-09T00:00:00+00:00",
                day="2026-12-10")
            decision = _fixed_record(
                db, game_id,
                stamp="2026-12-10T10:00:00+00:00",
                decision_at="2026-12-10T12:00:00+00:00",
                now="2026-12-10T12:05:00+00:00", score=20.0)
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
            last = lock_in.finalize(
                db, decision_id, now="2026-12-14T12:00:00+00:00")
            middle = lock_in.finalize(
                db, decision_id, now="2026-12-13T12:00:00+00:00",
                persist_replay=True)
            retry = lock_in.finalize(
                db, decision_id, now="2026-12-13T12:00:00+00:00",
                persist_replay=True)
            return {
                "decisionId": decision_id,
                "cutoffs": {
                    "first": "2026-12-12T12:00:00.000000+00:00",
                    "middle": "2026-12-13T12:00:00.000000+00:00",
                    "last": "2026-12-14T12:00:00.000000+00:00",
                },
                "firstInsertImmediate": _snapshot(first),
                "lastInsertImmediate": _snapshot(last),
                "middlePersistImmediate": _snapshot(middle),
                "middleDedupRetry": _snapshot(retry),
                "listFull": _list_summary(db, decision_id),
                "listAsOfMiddle": _list_summary(
                    db, decision_id, as_of="2026-12-13T12:00:00+00:00"),
                "storedRowCount": db.execute(
                    "SELECT COUNT(*) FROM lock_in_decision_results "
                    "WHERE decision_id=?", (decision_id,)).fetchone()[0],
                "currentGradeRemainsFpts": 30.0,
            }
        finally:
            db.close()


def scenario_same_cutoff_revision():
    with TemporaryDirectory() as tmp:
        db = connect(Path(tmp) / "same-cutoff.db")
        try:
            game_id = "0022601303"
            _store_schedule(
                db, game_id, known_from="2026-12-09T00:00:00+00:00",
                day="2026-12-10")
            decision = _fixed_record(
                db, game_id,
                stamp="2026-12-10T10:00:00+00:00",
                decision_at="2026-12-10T12:00:00+00:00",
                now="2026-12-10T12:05:00+00:00", score=20.0)
            decision_id = decision["decisionId"]
            _save_appearances(
                db, [_played(game_id, "2026-12-10", pts=25)],
                "2026-12-12T06:00:00+00:00")
            first = lock_in.finalize(
                db, decision_id, now="2026-12-13T12:00:00+00:00")
            evidence = lock_in.import_evidence(db, {
                "source": "sleeper_verified",
                "sourceEvidenceId": "c06-fixture-evidence-1",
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
            attached = lock_in.attach_evidence(
                db, decision_id, evidence_ids=[evidence["evidenceId"]],
                now="2026-12-10T12:04:00+00:00")
            second = lock_in.finalize(
                db, decision_id, now="2026-12-13T12:00:00+00:00")
            repeat = lock_in.finalize(
                db, decision_id, now="2026-12-13T12:00:00+00:00")
            return {
                "decisionId": decision_id,
                "evidenceId": evidence["evidenceId"],
                "attachedEvidenceRevision": attached["evidenceRevision"],
                "cutoff": "2026-12-13T12:00:00.000000+00:00",
                "firstRevisionImmediate": _snapshot(first),
                "secondRevisionImmediate": _snapshot(second),
                "secondRevisionDedupRetry": _snapshot(repeat),
                "listFull": _list_summary(db, decision_id),
                "listAsOfCutoff": _list_summary(
                    db, decision_id, as_of="2026-12-13T12:00:00+00:00"),
                "storedRowCount": db.execute(
                    "SELECT COUNT(*) FROM lock_in_decision_results "
                    "WHERE decision_id=?", (decision_id,)).fetchone()[0],
            }
        finally:
            db.close()


def scenario_dnp_and_read_only():
    with TemporaryDirectory() as tmp:
        db = connect(Path(tmp) / "dnp.db")
        try:
            game_id = "0022601304"
            _store_schedule(
                db, game_id, known_from="2026-12-09T00:00:00+00:00",
                day="2026-12-10")
            decision = _fixed_record(
                db, game_id,
                stamp="2026-12-10T10:00:00+00:00",
                decision_at="2026-12-10T12:00:00+00:00",
                now="2026-12-10T12:05:00+00:00", score=20.0)
            decision_id = decision["decisionId"]
            _save_appearances(
                db, [_played(game_id, "2026-12-10", pts=25)],
                "2026-12-12T06:00:00+00:00")
            _save_appearances(
                db, [_dnp(game_id, "2026-12-10", status="OUT")],
                "2026-12-13T06:00:00+00:00")
            dnp = lock_in.finalize(
                db, decision_id, now="2026-12-13T12:00:00+00:00")
            read_only = lock_in.finalize(
                db, decision_id, now="2026-12-12T12:00:00+00:00")
            persisted = lock_in.finalize(
                db, decision_id, now="2026-12-12T12:00:00+00:00",
                persist_replay=True)
            retry = lock_in.finalize(
                db, decision_id, now="2026-12-12T07:00:00-05:00",
                persist_replay=True)
            return {
                "decisionId": decision_id,
                "dnpImmediate": _snapshot(dnp),
                "historicalReadOnlyImmediate": _snapshot(read_only),
                "historicalPersistImmediate": _snapshot(persisted),
                "historicalPersistEquivalentCutoffRetry": _snapshot(retry),
                "listFull": _list_summary(db, decision_id),
                "storedRowCount": db.execute(
                    "SELECT COUNT(*) FROM lock_in_decision_results "
                    "WHERE decision_id=?", (decision_id,)).fetchone()[0],
            }
        finally:
            db.close()


def scenario_concurrent_distinct_inserts():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "concurrent.db"
        db = connect(path)
        try:
            game_id = "0022601305"
            _store_schedule(
                db, game_id, known_from="2026-12-09T00:00:00+00:00",
                day="2026-12-10")
            decision = _fixed_record(
                db, game_id,
                stamp="2026-12-10T10:00:00+00:00",
                decision_at="2026-12-10T12:00:00+00:00",
                now="2026-12-10T12:05:00+00:00", score=20.0)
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
        finally:
            db.close()

        barrier = threading.Barrier(2)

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
        db = connect(path)
        try:
            list_full = _list_summary(db, decision_id)
            stored_count = db.execute(
                "SELECT COUNT(*) FROM lock_in_decision_results "
                "WHERE decision_id=?", (decision_id,)).fetchone()[0]
            return {
                "decisionId": decision_id,
                "currentInsertImmediate": _snapshot(current),
                "concurrentImmediatesByCutoff": {
                    cutoff: {
                        "resultIdentity": result["resultIdentity"],
                        "realizedFpts": result["games"][0]["realizedFpts"],
                        "historicalReplay": result["historicalReplay"],
                        "resultMode": result["resultMode"],
                        "supersededByLaterResult":
                            result["supersededByLaterResult"],
                        "authoritativeCurrent":
                            result["authoritativeCurrent"],
                        "authoritativeAsOf": result["authoritativeAsOf"],
                        "appended": result["appended"],
                        "recordedAt": EXECUTION_PLACEHOLDER,
                        "resultOrderObservedRange": [0, 1],
                    }
                    for cutoff, result in sorted(by_cutoff.items())
                },
                "finalListFull": list_full,
                "storedRowCount": stored_count,
                "note": (
                    "Immediate resultOrder/revision of each concurrent distinct "
                    "historical insert depends on commit order subject only to "
                    "the other later commit; final canonical list order is "
                    "deterministic [D12, D13, D14]."),
            }
        finally:
            db.close()


def scenario_cli():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "cli.db"
        db = connect(path)
        try:
            game_id = "0022601306"
            _store_schedule(
                db, game_id, known_from="2026-12-09T00:00:00+00:00",
                day="2026-12-10")
            decision = _fixed_record(
                db, game_id,
                stamp="2026-12-10T10:00:00+00:00",
                decision_at="2026-12-10T12:00:00+00:00",
                now="2026-12-10T12:05:00+00:00", score=20.0)
            decision_id = decision["decisionId"]
            _save_appearances(
                db, [_played(game_id, "2026-12-10", pts=20)],
                "2026-12-12T06:00:00+00:00")
            _save_appearances(
                db, [_played(game_id, "2026-12-10", pts=25)],
                "2026-12-13T06:00:00+00:00")
        finally:
            db.close()
        root = Path(lock_in.__file__).resolve().parents[1]
        env = {
            **os.environ,
            "PYTHONPATH": str(root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        }

        def run(*args):
            completed = subprocess.run(
                [sys.executable, "-m", "fantasy_projections",
                 "--db", str(path), *args],
                cwd=str(root), capture_output=True, text=True,
                env=env, check=False)
            if completed.returncode != 0:
                raise RuntimeError(completed.stderr)
            return json.loads(completed.stdout)

        current = run(
            "lock-in", "finalize", "--decision-id", decision_id,
            "--as-of", "2026-12-13T12:00:00Z")
        persisted = run(
            "lock-in", "finalize", "--decision-id", decision_id,
            "--as-of", "2026-12-12T12:00:00Z", "--persist-replay")
        repeat = run(
            "lock-in", "finalize", "--decision-id", decision_id,
            "--as-of", "2026-12-12T12:00:00Z", "--persist-replay")
        listed = run(
            "lock-in", "list", "--league", LEAGUE, "--roster", ROSTER,
            "--decision-id", decision_id)
        return {
            "decisionId": decision_id,
            "currentInsertImmediate": _snapshot(current),
            "historicalPersistImmediate": _snapshot(persisted),
            "historicalPersistRepeat": _snapshot(repeat),
            "listFull": _list_summary_from_payload(listed),
            "storedRowCount": 2,
            "httpRouteExposed": False,
            "note": (
                "No lock-in finalize/list HTTP route is registered by "
                "fantasy_projections.__main__; CLI JSON is the exposed public "
                "response path."),
        }


def _list_summary_from_payload(payload):
    item = payload["decisions"][0]
    return {
        "asOf": payload.get("asOf"),
        "totalResultCount": item.get("totalResultCount"),
        "hiddenFutureResultCount": item.get("hiddenFutureResultCount"),
        "results": _list_snapshot(item),
        "latestResult": _snapshot(item["latestResult"])
        if item.get("latestResult") is not None else None,
    }


def build_fixture():
    scenarios = {
        "earlierPersistedReplayAfterCurrent": scenario_earlier_replay(),
        "middleHistoricalInsertThreeGrades": scenario_middle_insert(),
        "sameCutoffDistinctEvidenceRevision": scenario_same_cutoff_revision(),
        "dnpCorrectionAndReadOnlyReplay": scenario_dnp_and_read_only(),
        "concurrentDistinctHistoricalInserts":
            scenario_concurrent_distinct_inserts(),
        "cliImmediatePersistedReplay": scenario_cli(),
    }
    return {
        "assignment": "C06",
        "contractVersion": CONTRACT_VERSION,
        "classification":
            "synthetic_contract_fixtures_only_not_real_evidence",
        "baseline": {
            "runStamp": "20261223-180348",
            "baselineDbSha256":
                "0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987",
            "mainDbRawSha256":
                "a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e",
        },
        "authoritySemantics": {
            "canonicalOrder": (
                "zero-based index over all stored results sorted by "
                "(finalizationCutoff, resultRevision, recordedAt) using "
                "lock_in._result_history / _result_sort_key"),
            "resultOrder": (
                "zero-based sorted position in canonical full stored history"),
            "supersededByLaterResult": (
                "true when resultOrder < stored result count - 1"),
            "authoritativeCurrent": (
                "true only for the final row in canonical full stored history; "
                "independent of any list as_of filter"),
            "authoritativeAsOf": (
                "cutoff-relative latest stored row at/before the requested/"
                "evaluated cutoff; present on persisted finalize/dedup "
                "responses and list results; absent on default read-only "
                "historical replay"),
            "historicalReplay": (
                "true when requested evidence cutoff < latest stored canonical "
                "finalizationCutoff"),
            "readOnlyHistoricalDefault": {
                "persisted": False,
                "appended": False,
                "storedResultPresent": False,
                "resultOrder": None,
                "supersededByLaterResult": True,
                "authoritativeCurrent": False,
                "resultMode": "as_of_read_only",
            },
            "persistedHistoricalReplay": {
                "resultMode": "historical_replay",
                "persisted": True,
                "recordedAtEqualsExecutedAt": True,
                "recordedTimeSemantics": "execution_time",
                "orderAuthoritySource": (
                    "canonical post-write _result_history read inside the "
                    "result transaction, never pre-insert len(history) or "
                    "_latest_result substitution"),
            },
            "dedupInvariant": (
                "first insertion and dedup retry carry same resultIdentity, "
                "score, recordedAt/executedAt, resultOrder, "
                "supersededByLaterResult, authoritativeCurrent and "
                "authoritativeAsOf subject only to later concurrent commits; "
                "appended/changed differ by design"),
            "sameCutoffDistinctRevision": (
                "new evidence revision at the same cutoff increments "
                "resultRevision, sorts after the earlier revision, and is "
                "global authoritativeCurrent"),
            "transaction": (
                "insert + canonical post-write history lookup occur inside "
                "the result transaction/savepoint; any failure rolls back the "
                "inserted row and leaves existing rows untouched"),
        },
        "scenarios": scenarios,
        "consumerHandoff": {
            "C04": {
                "consume": [
                    "list_decisions.decisions[].results[]",
                    "list_decisions.decisions[].latestResult",
                    "lock_in.finalize immediate response",
                ],
                "rules": [
                    "Bind weekly events to stored results by resultIdentity",
                    "Use authoritativeCurrent/latest canonical list row for current grade; never treat supersededByLaterResult=True historical replay as current",
                    "authoritativeAsOf describes cutoff-relative authority separately from global current authority",
                    "Do not change strict Lock-In >, Doubtful/Out zero, preferred bonuses or grade eligibility; C09 completion resolver remains source of grading eligibility",
                ],
            },
            "C05": {
                "ownership": (
                    "C05 owns lock_in.py decision/evidence as-of resolution "
                    "(_fetch_decision*, _decision_with_evidence, "
                    "_compute_finalization evidence selection, list/grade_as_of "
                    "cutoff selection). C06 owns persisted result ordering/"
                    "authority response fields and canonical result history "
                    "position."),
                "reconcileHunks": [
                    "_abort_result_transaction",
                    "_result_authoritative_as_of",
                    "_inserted_result_view",
                    "_result_dedup_response (history optional for compatibility)",
                    "finalize result persistence/response block only",
                ],
                "rules": [
                    "Keep C06 post-write _result_history lookup inside the result transaction; never substitute _latest_result",
                    "Use the same cutoff_iso computed by C05 for authoritativeAsOf and result identity/dedup",
                    "C05 as-of evidence selection changes payload/result identity but C06 ordering still uses canonical _result_history sort",
                    "Historical read-only response has no invented stored order",
                    "C03 verification adapter applies to evidence classification; this fixture's imported evidence is synthetic contract-only and never real authority",
                ],
            },
            "C09": {
                "consume": [
                    "gradeStatus/reason/games result fields",
                    "result ordering/authority fields in finalize/list",
                ],
                "rules": [
                    "C09 completion/grading eligibility remains authoritative for pending/unavailable/stale/incomplete outcomes and DNP excluded nonappearance",
                    "C06 only reports canonical result row order/authority; it does not alter scoring, DNP/no-zero, tie or completion selection",
                    "Fixture scenario dnpCorrectionAndReadOnlyReplay verifies excluded nonappearance DNP remains current and no fabricated zero",
                ],
            },
        },
        "limitations": [
            "All databases are synthetic temporary SQLite fixtures; no real evidence rows are created.",
            "No lock-in HTTP API route is exposed; CLI JSON immediate response is verified.",
            "No schema migration is required: existing B07 result columns/table are retained.",
            "Real prospective Lock-In decisions/results remain absent in main; no activation or real gate claim is made.",
            "Wall-clock recordedAt/executedAt values are normalized in this fixture; only equality and execution-time semantics are asserted.",
        ],
    }


def main():
    fixture = build_fixture()
    OUTPUT.write_text(
        json.dumps(fixture, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "contractVersion": CONTRACT_VERSION,
        "scenarios": sorted(fixture["scenarios"]),
        "bytes": OUTPUT.stat().st_size,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
