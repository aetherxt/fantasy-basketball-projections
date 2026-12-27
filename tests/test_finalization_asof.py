"""A18b as-of finalization, corrected outcomes and append-only results.

All databases are temporary synthetic fixtures; no synthetic records are
imported into real evidence gates or the baseline/production database.
"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import final_resolution, form_replay as fr, lock_in, schedule, service
from .service import _save_appearances, connect, pack
from .test_form import make_row
from .test_projections import (
    lock_game, lock_snapshot, lock_save_snapshot, schedule_test_game,
    store_schedule_test_revision, store_test_boundaries,
)
from .result_evidence import scoring_config_evidence


LEAGUE = "1"
ROSTER = "7"


def _played(game, day, player="p1", pts=25, *, status="played", minutes=30.0,
            discipline_verified=None, team="DEN", extra=None):
    from .test_projections import consistent_shooting_counts
    played = status == "played"
    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
        pts, fgm=8, fg3m=2, ftm=5, fga=16, fg3a=5, fta=6)
    row = {
        "game": game, "player": player, "date": day, "team": team,
        "status": status, "min": minutes,
        "pts": pts if played else 0,
        "fgm": fgm if played else 0, "fga": fga if played else 0,
        "fg3m": fg3m if played else 0, "fg3a": fg3a if played else 0,
        "ftm": ftm if played else 0, "fta": fta if played else 0,
        "oreb": 1 if played else 0, "dreb": 4 if played else 0,
        "ast": 6 if played else 0, "stl": 1 if played else 0, "blk": 0,
        "tov": 2 if played else 0, "pf": 1 if played else 0,
        "tf": 0, "ff": 0,
    }
    if discipline_verified is not None:
        row["disciplineVerified"] = discipline_verified
    if extra:
        row.update(extra)
    return row


def _dnp(game, day, player="p1", status="dnp"):
    return {
        "game": game, "player": player, "date": day, "team": "DEN",
        "status": status, "min": 0,
    }


def _snapshot(stamp, games, *, player="p1", league=LEAGUE, roster=ROSTER,
              weights=None, scoring="s1", model="m1"):
    return lock_snapshot(
        stamp, {player: games}, league=league, roster=roster,
        weights=weights or {"pts": 1.0}, scoring=scoring, model=model)


def _record(db, game_id, *, stamp="2026-12-10T10:00:00+00:00",
            decision_at="2026-12-10T12:00:00+00:00", score=20.0, week=8,
            day="2026-12-10", tipoff=None,
            basis="assumes_playing", draws=(10, 30), player="p1",
            league=LEAGUE, roster=ROSTER, weights=None, season=None,
            eligibility="sleeper_verified", scoring="s1", now=None,
            evidence_ids=None):
    weights = weights or {"pts": 1.0}
    if tipoff is None:
        tipoff = f"{day}T23:00:00+00:00"
    game = lock_game(
        game_id, week=week, day=day, tipoff=tipoff, draws=draws,
        basis=basis, issued_at=stamp)
    snapshot = _snapshot(
        stamp, [game], player=player, league=league, roster=roster,
        weights=weights, scoring=scoring)
    existing = db.execute(
        "SELECT 1 FROM snapshots WHERE league=? AND roster=? AND issued=?",
        (league, roster, stamp)).fetchone()
    if existing is None:
        lock_save_snapshot(db, stamp, snapshot, league=league, roster=roster)
    # Historical as-of tests need local record availability no later than the
    # requested grading cutoffs; default to the claimed decision time.
    kwargs = {"now": decision_at if now is None else now}
    if season is not None:
        kwargs["season"] = season
    if evidence_ids:
        kwargs["evidence_ids"] = evidence_ids
    return lock_in.record(
        db, league=league, roster=roster, player=player, week=week,
        decision_at=decision_at, score_to_beat=score,
        game_ids=game_id, forecast_issued_at=stamp,
        eligibility_source=eligibility, **kwargs)


def _store_schedule(db, game_id, *, known_from, day="2026-12-10", week=8,
                    tipoff=None, verified=None,
                    rescheduled=False, source="sleeper_matchup_calendar",
                    extra=None):
    if tipoff is None:
        tipoff = f"{day}T23:00:00+00:00"
    game = schedule_test_game(
        game_id, date=day, tipoff=tipoff, week=week, verified=verified,
        rescheduled=rescheduled)
    if extra:
        game.update(extra)
    store_schedule_test_revision(
        db, [game], known_from, source=source)
    return game


class AsOfFinalizationTest(unittest.TestCase):
    def test_resolve_and_finalize_as_of_before_tipoff_and_final_known_from(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "asof-tipoff.db")
            try:
                _store_schedule(
                    db, "0022600901", known_from="2026-12-09T00:00:00+00:00")
                decision = _record(db, "0022600901")
                _save_appearances(
                    db, [_played("0022600901", "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                game_input = decision["gameInputs"][0]
                # Explicit resolve as of before tipoff: final observed Dec 12
                # must not leak into a Dec 10 13:00 grade.
                resolved = lock_in.resolve_game_final(
                    db, decision, game_input, "2026-12-10T13:00:00+00:00")
                self.assertEqual(resolved["status"], "unknown")
                self.assertIsNone(resolved["played"])
                self.assertIsNone(resolved["realizedFpts"])
                self.assertIsNone(resolved["beat"])
                self.assertFalse(resolved["appearancePresent"])
                self.assertEqual(resolved["resultState"], "missing_final")
                self.assertEqual(resolved["gradeAvailability"],
                                 "pending_missing_final")
                self.assertTrue(resolved["observationPending"])
                self.assertIn(resolved["appearanceResolutionStatus"],
                              {"future_unknown", "missing"})
                # Parallel replay resolver shares the same cutoff.
                replay = fr.replay_resolve_game_final(
                    db, decision, game_input, "2026-12-10T13:00:00+00:00")
                self.assertEqual(replay["status"], "unknown")
                self.assertIsNone(replay["realizedFpts"])
                self.assertFalse(replay["appearancePresent"])
                # Finalization as of before tipoff is pending (appended).
                pending = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-10T13:00:00+00:00")
                self.assertTrue(pending["appended"])
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "pending_final")
                self.assertIsNone(pending["beat"])
                self.assertEqual(pending["games"][0]["resultState"],
                                 "missing_final")
                self.assertEqual(pending["resolverVersion"],
                                 final_resolution.RESOLVER_VERSION)
                replay_payload = fr.grade_decision(
                    db, decision, now="2026-12-10T13:00:00+00:00")
                self.assertEqual(replay_payload["gradeStatus"], "pending")
                self.assertEqual(replay_payload["reason"], "pending_final")
                # Before the final's known-from (Dec 12 06:00): pending.
                before_known = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T05:59:59+00:00")
                self.assertFalse(before_known["appended"])
                self.assertEqual(before_known["gradeStatus"], "pending")
                # At/after the final's known-from: played, 25 points, winning.
                graded = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T06:00:00+00:00")
                self.assertTrue(graded["appended"])
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertEqual(graded["reason"], "graded")
                self.assertEqual(graded["games"][0]["status"], "played")
                self.assertEqual(graded["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(graded["games"][0]["beat"])
                self.assertTrue(graded["beat"])
                self.assertEqual(graded["games"][0]["scoringStatus"],
                                 "verified_complete")
                self.assertEqual(graded["games"][0]["gradeAvailability"],
                                 "authoritative")
                self.assertTrue(graded["games"][0]["outcomeAuthoritative"])
                self.assertEqual(
                    graded["games"][0]["appearanceKnownFrom"],
                    "2026-12-12T06:00:00+00:00")
                replay_graded = fr.grade_decision(
                    db, decision, now="2026-12-12T12:00:00+00:00")
                self.assertEqual(replay_graded["gradeStatus"], "graded")
                self.assertEqual(replay_graded["weekly"]["realizedBestFpts"],
                                 25.0)
                self.assertTrue(replay_graded["beat"])
            finally:
                db.close()

    def test_correction_earlier_revision_then_later_append_only_grade(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "corrected.db")
            try:
                _store_schedule(
                    db, "0022600902", known_from="2026-12-09T00:00:00+00:00")
                decision = _record(db, "0022600902")
                # Initial final observed Dec 12: 20 points (strict tie, not a beat).
                _save_appearances(
                    db, [_played("0022600902", "2026-12-10", pts=20)],
                    "2026-12-12T06:00:00+00:00")
                before = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-11T00:00:00+00:00")
                self.assertEqual(before["gradeStatus"], "pending")
                self.assertEqual(before["reason"], "pending_final")
                early = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T12:00:00+00:00")
                self.assertEqual(early["gradeStatus"], "graded")
                self.assertEqual(early["games"][0]["realizedFpts"], 20.0)
                self.assertFalse(early["beat"])
                self.assertEqual(early["games"][0]["appearanceKnownFrom"],
                                 "2026-12-12T06:00:00+00:00")
                # Later box-score correction observed Dec 13: 25 points.
                _save_appearances(
                    db, [_played("0022600902", "2026-12-10", pts=25)],
                    "2026-12-13T06:00:00+00:00")
                # Simulating the earlier Dec 12 grade still selects the prior
                # revision, never the Dec 13 correction bytes.
                earlier_read = fr.grade_decision(
                    db, decision, now="2026-12-12T12:00:00+00:00")
                self.assertEqual(earlier_read["gradeStatus"], "graded")
                self.assertEqual(earlier_read["games"][0]["realizedFpts"], 20.0)
                self.assertFalse(earlier_read["beat"])
                self.assertEqual(
                    earlier_read["games"][0]["appearanceKnownFrom"],
                    "2026-12-12T06:00:00+00:00")
                earlier_df = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T12:00:00+00:00")
                self.assertFalse(earlier_df["appended"])
                self.assertEqual(earlier_df["games"][0]["realizedFpts"], 20.0)
                # At/after correction availability, the corrected grade is
                # appended as a new result; originals stay immutable.
                corrected = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T12:00:00+00:00")
                self.assertTrue(corrected["appended"])
                self.assertEqual(corrected["gradeStatus"], "graded")
                self.assertEqual(corrected["games"][0]["realizedFpts"], 25.0)
                self.assertTrue(corrected["beat"])
                self.assertEqual(corrected["games"][0]["appearanceKnownFrom"],
                                 "2026-12-13T06:00:00+00:00")
                # Repeat finalization is idempotent and appends nothing.
                repeat = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-14T00:00:00+00:00")
                self.assertFalse(repeat["appended"])
                self.assertEqual(repeat["games"][0]["realizedFpts"], 25.0)
                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision["decisionId"])
                item = listed["decisions"][0]
                self.assertEqual(
                    [(history["gradeStatus"], history["reason"],
                      history["games"][0]["realizedFpts"])
                     for history in item["results"]],
                    [("pending", "pending_final", None),
                     ("graded", "graded", 20.0),
                     ("graded", "graded", 25.0)])
                # Original decision row and both appearance revisions survive.
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM appearance_revisions "
                        "WHERE game=? AND player=?", ("0022600902", "p1")
                    ).fetchone()[0], 1)
                self.assertEqual(item["decisionId"], decision["decisionId"])
                self.assertEqual(item["odds"], decision["odds"])
                self.assertEqual(item["recordedAt"], decision["recordedAt"])
            finally:
                db.close()

    def test_future_decisions_and_evidence_are_rejected(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "future.db")
            try:
                game = lock_game(
                    "0022600903", week=8, day="2026-12-10",
                    tipoff="2026-12-10T23:00:00+00:00", issued_at="2026-12-10T10:00:00+00:00")
                lock_save_snapshot(db, "2026-12-10T10:00:00+00:00", _snapshot(
                    "2026-12-10T10:00:00+00:00", [game]))
                # Claimed decision after actual record time is rejected.
                with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
                    lock_in.record(
                        db, league=LEAGUE, roster=ROSTER, player="p1", week=8,
                        decision_at="2026-12-10T13:00:00+00:00",
                        score_to_beat=20, game_ids="0022600903",
                        forecast_issued_at="2026-12-10T10:00:00+00:00",
                        now="2026-12-10T12:00:00+00:00")
                self.assertEqual(caught.exception.code, "CLAIMED_DECISION_AFTER_RECORD")
                # Future-observed evidence import is rejected.
                with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
                    lock_in.import_evidence(db, {
                        "source": "sleeper_verified",
                        "sourceEvidenceId": "future-fixture-1",
                        "observedAt": "2026-12-10T14:00:00+00:00",
                        "decisionAt": "2026-12-10T12:00:00+00:00",
                        "leagueId": LEAGUE, "rosterId": ROSTER, "season": "2026",
                        "week": 8, "playerId": "p1", "gameIds": ["0022600903"],
                        "scoreToBeat": 20, "action": "lock",
                    }, now="2026-12-10T12:00:00+00:00")
                self.assertEqual(caught.exception.code, "EVIDENCE_OBSERVED_IN_FUTURE")
                decision = _record(
                    db, "0022600903", now="2026-12-11T00:00:00+00:00")
                # Finalization before the claimed decision is rejected for both
                # live and replay paths.
                with self.assertRaises(ValueError) as caught:
                    lock_in.finalize(
                        db, decision["decisionId"],
                        now="2026-12-10T11:00:00+00:00")
                self.assertEqual(caught.exception.code, "FINALIZATION_BEFORE_DECISION")
                with self.assertRaises(ValueError) as caught:
                    fr.grade_decision(
                        db, decision, now="2026-12-10T11:00:00+00:00")
                self.assertEqual(caught.exception.code, "FINALIZATION_BEFORE_DECISION")
                # Evidence observed after the finalization cutoff is rejected.
                export = {
                    "channel": "sleeper_official_export",
                    "exportVersion": lock_in.EVIDENCE_EXPORT_VERSION,
                    "provider": "sleeper",
                    "exportKind": "sleeper_official_export",
                    "source": "sleeper_verified",
                    "recordId": "observation-1",
                    "publishedAt": "2026-12-10T23:30:00+00:00",
                    "timestampMethod": "provider_export_server_timestamp",
                    "decisionAt": "2026-12-10T12:00:00+00:00",
                    "leagueId": LEAGUE, "rosterId": ROSTER, "season": "2026",
                    "week": 8, "playerId": "p1", "gameIds": ["0022600903"],
                    "action": "unknown", "availableScore": 20,
                    "deadline": None, "eligible": True,
                    "eligibleGameIds": ["0022600903"],
                }
                evidence = lock_in.import_evidence(db, {
                    "evidenceVersion": lock_in.EVIDENCE_RECORD_VERSION,
                    "source": "sleeper_verified",
                    "sourceEvidenceId": "observation-1",
                    "observedAt": "2026-12-10T23:30:00+00:00",
                    "decisionAt": "2026-12-10T12:00:00+00:00",
                    "leagueId": LEAGUE, "rosterId": ROSTER, "season": "2026",
                    "week": 8, "playerId": "p1", "gameIds": ["0022600903"],
                    "scoreToBeat": 20, "action": "unknown",
                    "channel": "sleeper_official_export",
                    "artifact": export,
                    "detail": {"provider": "sleeper", "note": "synthetic test export"},
                }, now="2026-12-11T00:30:00+00:00")
                attached = lock_in.attach_evidence(
                    db, decision["decisionId"],
                    evidence_ids=[evidence["evidenceId"]],
                    now="2026-12-11T01:00:00+00:00")
                self.assertEqual(attached["evidenceRevision"], 2)
                # C05: a cutoff before local decision recording is explicitly
                # unavailable; later-attached evidence must not leak backward.
                with self.assertRaises(ValueError) as caught:
                    lock_in.finalize(
                        db, decision["decisionId"],
                        now="2026-12-10T13:00:00+00:00")
                self.assertEqual(
                    caught.exception.code,
                    "DECISION_NOT_RECORDED_AT_CUTOFF")
                with self.assertRaises(ValueError) as caught:
                    fr.grade_decision(
                        db, attached, now="2026-12-10T13:00:00+00:00")
                self.assertEqual(
                    caught.exception.code,
                    "DECISION_NOT_RECORDED_AT_CUTOFF")
                # Between local record (00:00) and evidence attachment/observed
                # time (01:00/23:30) historical grading uses revision 1 and
                # does not raise for the later evidence dropped from that view.
                between = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-11T00:30:00+00:00")
                self.assertEqual(between["gradeStatus"], "pending")
                self.assertEqual(between["evidenceRevision"], 1)
                # At/after the evidence observation time finalization works as
                # retrospective evidence (no final observed yet -> pending).
                later = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-11T02:00:00+00:00")
                self.assertEqual(later["gradeStatus"], "pending")
                self.assertEqual(later["decisionEvidence"]["evidenceClass"],
                                 "retrospective_local")
                self.assertFalse(later["decisionEvidence"]["authoritativeVerified"])
                self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                              later["decisionEvidence"]
                              ["evidenceVerificationBlockers"])
            finally:
                db.close()

    def test_schedule_as_of_cross_week_reschedule_and_verified_completion(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "schedule-asof.db")
            try:
                game_id = "0022600904"
                store_test_boundaries(db)
                # Revision 1 known Dec 9: week 8, Dec 10.
                _store_schedule(
                    db, game_id, known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-10", week=8,
                    tipoff="2026-12-10T23:00:00+00:00")
                # Revision 2 known Dec 13: verified cross-week reschedule to
                # week 9, Dec 12.
                _store_schedule(
                    db, game_id, known_from="2026-12-13T00:00:00+00:00",
                    day="2026-12-12", week=9,
                    tipoff="2026-12-12T22:00:00+00:00",
                    verified="2026-12-12T22:05:00+00:00",
                    rescheduled=True, source="nba_official_record")
                store_test_boundaries(
                    db, known_from="2026-12-13T00:00:00+00:00", rows=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-12T00:00:00Z", "verified": True},
                        {"week": 9, "startAt": "2026-12-12T00:00:00Z",
                         "endAt": "2026-12-21T00:00:00Z", "verified": True},
                    ])
                decision = _record(
                    db, game_id, day="2026-12-10",
                    tipoff="2026-12-10T23:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-11T01:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-12", pts=25)],
                    "2026-12-13T01:00:00+00:00")
                saved = {"date": "2026-12-10", "week": 8,
                         "tipoff": "2026-12-10T23:00:00+00:00"}
                before = schedule.resolve_game(
                    db, LEAGUE, game_id, saved=saved, actual=True,
                    as_of="2026-12-11T12:00:00+00:00")
                self.assertEqual(before["resolvedDate"], "2026-12-10")
                self.assertEqual(before["resolvedWeek"], 8)
                self.assertEqual(before["revisionSource"],
                                 "sleeper_matchup_calendar")
                after = schedule.resolve_game(
                    db, LEAGUE, game_id, saved=saved, actual=True,
                    as_of="2026-12-14T12:00:00+00:00")
                self.assertEqual(after["resolvedDate"], "2026-12-12")
                self.assertEqual(after["resolvedWeek"], 9)
                self.assertEqual(after["revisionSource"], "nba_official_record")
                # As of Dec 11 12:00 (before revision 2 was known) the Dec 10
                # final is visible and grades in the original week.
                early = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-11T12:00:00+00:00")
                self.assertEqual(early["gradeStatus"], "graded")
                self.assertEqual(early["games"][0]["resolvedDate"], "2026-12-10")
                self.assertEqual(early["games"][0]["resolvedWeek"], 8)
                self.assertEqual(early["games"][0]["realizedFpts"], 25.0)
                # As of Dec 14 the verified cross-week move is observable:
                # weekly result excluded, single game graded from the moved final.
                moved = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-14T12:00:00+00:00")
                self.assertTrue(moved["appended"])
                self.assertEqual(moved["gradeStatus"], "excluded")
                self.assertEqual(moved["reason"], "moved_outside_decision_week")
                self.assertEqual(moved["games"][0]["resolvedWeek"], 9)
                self.assertEqual(moved["singleGame"][0]["gradeStatus"], "graded")
                replay_moved = fr.grade_decision(
                    db, decision, now="2026-12-14T12:00:00+00:00")
                self.assertEqual(replay_moved["gradeStatus"], "excluded")
                self.assertEqual(replay_moved["reason"],
                                 "cross_week_move_excluded")
                self.assertEqual(moved["decision"]["week"], 8)
                self.assertEqual(moved["decision"]["gameIds"], [game_id])
            finally:
                db.close()

    def test_same_week_reschedule_pending_until_verified_revision_known(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "same-week.db")
            try:
                game_id = "0022600906"
                store_test_boundaries(db)
                _store_schedule(
                    db, game_id, known_from="2026-12-08T00:00:00+00:00",
                    day="2026-12-10", week=8,
                    tipoff="2026-12-11T22:00:00+00:00", rescheduled=True)
                _store_schedule(
                    db, game_id, known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-12", week=8,
                    tipoff="2026-12-12T22:00:00+00:00", rescheduled=True)
                decision = _record(
                    db, game_id, day="2026-12-10",
                    tipoff="2026-12-11T22:00:00+00:00")
                _save_appearances(
                    db, [_played(game_id, "2026-12-12", pts=25)],
                    "2026-12-13T00:00:00+00:00")
                # Official verified actual start not yet known at 00:30.
                pending = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T00:30:00+00:00")
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"],
                                 "reschedule_pending_verification")
                replay_pending = fr.grade_decision(
                    db, decision, now="2026-12-13T00:30:00+00:00")
                self.assertEqual(replay_pending["gradeStatus"], "pending")
                self.assertEqual(replay_pending["reason"],
                                 "reschedule_pending_verification")
                _store_schedule(
                    db, game_id, known_from="2026-12-13T02:00:00+00:00",
                    day="2026-12-12", week=8,
                    tipoff="2026-12-12T22:00:00+00:00",
                    verified="2026-12-12T22:05:00+00:00",
                    rescheduled=True, source="nba_official_record")
                graded = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T03:00:00+00:00")
                self.assertTrue(graded["appended"])
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertEqual(graded["games"][0]["realizedFpts"], 25.0)
                replay_graded = fr.grade_decision(
                    db, decision, now="2026-12-13T03:00:00+00:00")
                self.assertEqual(replay_graded["gradeStatus"], "graded")
                self.assertTrue(replay_graded["games"][0]["sameWeekVerifiedMove"])
            finally:
                db.close()

    def test_verified_completion_from_a14a_coverage_marks_pending(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "completion.db")
            try:
                game_id = "0022600905"
                _store_schedule(
                    db, game_id, known_from="2026-12-09T00:00:00+00:00")
                decision = _record(db, game_id)
                _save_appearances(
                    db, [_played(game_id, "2026-12-10", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                # Minimal A14a coverage rows: final bytes existed at Dec 12 06,
                # but verified completion is only observed at Dec 12 12.
                # service.connect() also installs the full A14a schema; replace
                # it in this isolated temp DB with the minimal fixture shape.
                db.execute("DROP TABLE IF EXISTS final_player_coverage")
                db.execute("DROP TABLE IF EXISTS final_game_coverage")
                db.execute(
                    "CREATE TABLE final_game_coverage ("
                    "game TEXT PRIMARY KEY, verified_final INTEGER, stale INTEGER, "
                    "final_known_from TEXT, final_observed_at TEXT, final_source TEXT, "
                    "final_revision TEXT, coverage_status TEXT)")
                db.execute(
                    "CREATE TABLE final_player_coverage ("
                    "game TEXT, player TEXT, available INTEGER, "
                    "status_canonical TEXT, result_state TEXT, box_complete INTEGER, "
                    "PRIMARY KEY(game, player))")
                db.execute(
                    "INSERT INTO final_game_coverage VALUES (?,?,?,?,?,?,?,?)",
                    (game_id, 1, 0, "2026-12-12T12:00:00+00:00",
                     "2026-12-12T12:00:00+00:00", "nba_final_box",
                     "nba_final_box:fixture", "complete"))
                db.execute(
                    "INSERT INTO final_player_coverage VALUES (?,?,?,?,?,?)",
                    (game_id, "p1", 1, "played", "verified_played", 1))
                db.commit()
                pending = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T10:00:00+00:00")
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "pending_final")
                self.assertTrue(pending["games"][0]["completionPending"])
                self.assertTrue(
                    pending["games"][0]["verifiedCompletion"]["blocksScoring"])
                resolved = lock_in.resolve_game_final(
                    db, decision, decision["gameInputs"][0],
                    "2026-12-12T10:00:00+00:00")
                self.assertEqual(resolved["status"], "unknown")
                self.assertFalse(resolved["appearancePresent"])
                graded = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-12T13:00:00+00:00")
                self.assertEqual(graded["gradeStatus"], "graded")
                self.assertTrue(graded["games"][0]["verifiedCompletion"]
                                ["verifiedFinal"])
                self.assertEqual(graded["games"][0]["realizedFpts"], 25.0)
            finally:
                db.close()

class CorrectedEligibilityAndScoringTest(unittest.TestCase):
    def test_official_zero_and_verified_dnp_never_scored_as_played(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "dnp-zero.db")
            try:
                _store_schedule(
                    db, "0022600910", known_from="2026-12-09T00:00:00+00:00")
                # Official status-zero forecast only: excluded no selected games
                # even before any final row exists (never fabricated opportunity).
                zero = _record(
                    db, "0022600910", score=-5, basis="official_status_zero",
                    draws=None)
                self.assertEqual(zero["odds"]["selectedGameIds"], [])
                zero_result = lock_in.finalize(
                    db, zero["decisionId"], now="2026-12-13T00:00:00+00:00")
                self.assertEqual(zero_result["gradeStatus"], "excluded")
                self.assertEqual(zero_result["reason"], "no_selected_games")
                self.assertIsNone(zero_result["beat"])
                # Verified DNP (Out) is excluded nonappearance, never zero points.
                dnp_decision = _record(
                    db, "0022600911",
                    stamp="2026-12-10T10:01:00+00:00",
                    decision_at="2026-12-10T12:01:00+00:00",
                    day="2026-12-11")
                _store_schedule(
                    db, "0022600911", known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                _save_appearances(
                    db, [_dnp("0022600911", "2026-12-11", status="OUT")],
                    "2026-12-12T06:00:00+00:00")
                dnp = lock_in.finalize(
                    db, dnp_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(dnp["gradeStatus"], "excluded")
                self.assertEqual(dnp["reason"], "non_appearance")
                self.assertEqual(dnp["games"][0]["status"], "dnp")
                self.assertEqual(dnp["games"][0]["resultState"], "verified_dnp")
                self.assertEqual(dnp["games"][0]["gradeAvailability"],
                                 "excluded_verified_nonappearance")
                self.assertIsNone(dnp["games"][0]["realizedFpts"])
                self.assertIsNone(dnp["beat"])
                # Played status with zero minutes is corrupt pending, not DNP.
                bad = _record(
                    db, "0022600912",
                    stamp="2026-12-10T10:02:00+00:00",
                    decision_at="2026-12-10T12:02:00+00:00",
                    day="2026-12-11")
                _store_schedule(
                    db, "0022600912", known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                _save_appearances(
                    db, [_played("0022600912", "2026-12-11", pts=25,
                                 minutes=0.0)],
                    "2026-12-12T06:00:00+00:00")
                corrupt = lock_in.finalize(
                    db, bad["decisionId"], now="2026-12-13T00:00:00+00:00")
                self.assertEqual(corrupt["gradeStatus"], "pending")
                self.assertEqual(corrupt["games"][0]["resultState"],
                                 "corrupt_contradictory")
                self.assertNotEqual(corrupt["reason"], "non_appearance")
            finally:
                db.close()

    def test_unverified_discipline_is_provisional_not_authoritative(self):
        weights = {"pts": 0.5, "ast": 0.75, "tf": -0.5, "ff": -1.0}
        expected = scoring_config_evidence(weights)
        self.assertTrue(expected["disciplineRequired"])
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "discipline.db")
            try:
                _store_schedule(
                    db, "0022600920", known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                # Unverified discipline: box-line value is provisional only.
                decision = _record(
                    db, "0022600920", weights=weights, day="2026-12-11",
                    tipoff="2026-12-11T23:00:00+00:00",
                    decision_at="2026-12-10T12:00:00+00:00")
                _save_appearances(
                    db, [_played("0022600920", "2026-12-11", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                provisional = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(provisional["gradeStatus"], "pending")
                self.assertEqual(provisional["reason"], "scoring_provisional")
                self.assertFalse(provisional["weekly"]["graded"])
                self.assertIsNone(provisional["beat"])
                game = provisional["games"][0]
                self.assertEqual(game["resultState"], "verified_played")
                self.assertEqual(game["scoringStatus"],
                                 "provisional_unverified_discipline")
                self.assertEqual(game["gradeAvailability"],
                                 "provisional_summary_only")
                self.assertFalse(game["outcomeAuthoritative"])
                self.assertIsNone(game["authoritativeFpts"])
                self.assertIsNone(game["realizedFpts"])
                self.assertIsNotNone(game["provisionalFpts"])
                self.assertAlmostEqual(game["provisionalFpts"],
                                       0.5 * 25 + 0.75 * 6)
                self.assertEqual(provisional["singleGame"][0]["gradeStatus"],
                                 "pending")
                self.assertFalse(provisional["singleGame"][0]["graded"])
                replay = fr.grade_decision(
                    db, decision, now="2026-12-13T00:00:00+00:00")
                self.assertEqual(replay["gradeStatus"], "pending")
                self.assertEqual(replay["reason"], "scoring_provisional")
                self.assertIsNone(replay["beat"])
                self.assertEqual(replay["games"][0]["scoringStatus"],
                                 "provisional_unverified_discipline")
                # Verified discipline becomes authoritative; appends new result.
                correction = _record(
                    db, "0022600921", weights=weights, day="2026-12-11",
                    tipoff="2026-12-11T23:00:00+00:00",
                    stamp="2026-12-10T10:05:00+00:00",
                    decision_at="2026-12-10T12:05:00+00:00", score=10)
                _store_schedule(
                    db, "0022600921", known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                _save_appearances(
                    db, [_played("0022600921", "2026-12-11", pts=25,
                                 discipline_verified=True)],
                    "2026-12-12T06:00:00+00:00")
                verified = lock_in.finalize(
                    db, correction["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(verified["gradeStatus"], "graded")
                self.assertEqual(verified["games"][0]["scoringStatus"],
                                 "verified_complete")
                self.assertTrue(verified["games"][0]["outcomeAuthoritative"])
                self.assertAlmostEqual(verified["games"][0]["realizedFpts"],
                                       0.5 * 25 + 0.75 * 6)
                self.assertTrue(verified["beat"])
                # Zero discipline weights require no disciplineVerified flag.
                zero_weights = {"pts": 0.5, "ast": 0.75, "tf": 0.0, "ff": 0.0}
                zero_decision = _record(
                    db, "0022600922", weights=zero_weights, day="2026-12-11",
                    tipoff="2026-12-11T23:00:00+00:00",
                    stamp="2026-12-10T10:06:00+00:00",
                    decision_at="2026-12-10T12:06:00+00:00", score=10)
                _store_schedule(
                    db, "0022600922", known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                _save_appearances(
                    db, [_played("0022600922", "2026-12-11", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                zero_result = lock_in.finalize(
                    db, zero_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(zero_result["gradeStatus"], "graded")
                self.assertEqual(zero_result["games"][0]["scoringStatus"],
                                 "verified_complete")
                # Unsupported/invalid scoring config is unavailable, not graded.
                bad_weights = {"pts": 1.0, "not_a_rule": 1.0}
                bad_decision = _record(
                    db, "0022600923", weights=bad_weights, day="2026-12-11",
                    tipoff="2026-12-11T23:00:00+00:00",
                    stamp="2026-12-10T10:07:00+00:00",
                    decision_at="2026-12-10T12:07:00+00:00", score=10)
                _store_schedule(
                    db, "0022600923", known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                _save_appearances(
                    db, [_played("0022600923", "2026-12-11", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                unavailable = lock_in.finalize(
                    db, bad_decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(unavailable["gradeStatus"], "pending")
                self.assertEqual(unavailable["reason"], "scoring_unavailable")
                self.assertEqual(unavailable["games"][0]["scoringStatus"],
                                 "unavailable_corrupt")
                self.assertIsNone(unavailable["games"][0]["authoritativeFpts"])
            finally:
                db.close()


class IdentityAndLegacyTest(unittest.TestCase):
    def test_cross_league_roster_season_scoring_identity_isolated(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "identity.db")
            try:
                game_id = "0022600930"
                _store_schedule(
                    db, game_id, known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                # Same game/player/week in two leagues/rosters and two scoring
                # configurations; snapshots and decisions stay isolated.
                stamp = "2026-12-10T10:00:00+00:00"
                for league, roster, weights in (
                        ("1", "7", {"pts": 1.0}),
                        ("2", "7", {"pts": 2.0}),
                        ("1", "8", {"pts": 0.5})):
                    lock_save_snapshot(
                        db, stamp, _snapshot(
                            stamp, [lock_game(
                                game_id, week=8, day="2026-12-11",
                                tipoff="2026-12-11T23:00:00+00:00",
                                issued_at=stamp)],
                            league=league, roster=roster, weights=weights),
                        league=league, roster=roster)
                first = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, forecast_issued_at=stamp,
                    season="2026", eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                other_league = lock_in.record(
                    db, league="2", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, forecast_issued_at=stamp,
                    season="2026", eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                other_roster = lock_in.record(
                    db, league="1", roster="8", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, forecast_issued_at=stamp,
                    season="2026", eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                other_season = lock_in.record(
                    db, league="1", roster="7", player="p1", week=8,
                    decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
                    game_ids=game_id, forecast_issued_at=stamp,
                    season="2025", eligibility_source="sleeper_verified",
                    now="2026-12-10T12:00:00+00:00")
                self.assertNotEqual(first["groupKey"], other_league["groupKey"])
                self.assertNotEqual(first["groupKey"], other_roster["groupKey"])
                self.assertNotEqual(first["groupKey"], other_season["groupKey"])
                self.assertNotEqual(first["decisionId"],
                                    other_season["decisionId"])
                _save_appearances(
                    db, [_played(game_id, "2026-12-11", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                r1 = lock_in.finalize(
                    db, first["decisionId"], now="2026-12-13T00:00:00+00:00")
                r2 = lock_in.finalize(
                    db, other_league["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                r3 = lock_in.finalize(
                    db, other_roster["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(r1["games"][0]["realizedFpts"], 25.0)
                self.assertEqual(r2["games"][0]["realizedFpts"], 50.0)
                self.assertEqual(r3["games"][0]["realizedFpts"], 12.5)
                self.assertEqual(r1["leagueId"], "1")
                self.assertEqual(r2["leagueId"], "2")
                self.assertEqual(r3["rosterId"], "8")
                listed = lock_in.list_decisions(db, league="2", roster="7")
                self.assertEqual([item["decisionId"] for item in listed[
                    "decisions"]], [other_league["decisionId"]])
                listed_l1_r7 = lock_in.list_decisions(
                    db, league="1", roster="7")
                self.assertEqual(
                    {item["decisionId"] for item in listed_l1_r7["decisions"]},
                    {first["decisionId"], other_season["decisionId"]})
            finally:
                db.close()

    def test_legacy_and_retrospective_decisions_readable_with_status_and_idempotent(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy.db")
            try:
                _store_schedule(
                    db, "0022600940", known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                # Recorded retrospectively (local clock after relevant cutoff).
                decision = _record(
                    db, "0022600940", day="2026-12-11",
                    tipoff="2026-12-11T23:00:00+00:00",
                    now="2026-12-12T12:00:00+00:00")
                _save_appearances(
                    db, [_played("0022600940", "2026-12-11", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                first = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(first["gradeStatus"], "graded")
                self.assertEqual(first["decisionEvidence"]["evidenceClass"],
                                 "retrospective_local")
                self.assertTrue(first["decisionEvidence"]["retrospective"])
                self.assertTrue(first["decisionEvidence"]["selfReported"])
                self.assertEqual(first["decisionEvidence"]["verificationStatus"],
                                 "self_reported_unverified")
                self.assertFalse(first["decisionEvidence"]["authoritativeVerified"])
                # Simulate a pre-A18b stored result (no additive resolver keys)
                # and confirm re-finalize remains idempotent and does not mutate
                # the stored payload.
                payload = json.loads(db.execute(
                    "SELECT payload FROM lock_in_decision_results "
                    "WHERE decision_id=?", (decision["decisionId"],)).fetchone()[0])
                for key in final_resolution.ADDITIVE_RESULT_KEYS:
                    payload.pop(key, None)
                payload.pop("decisionEvidence", None)
                for field in ("games", "singleGame"):
                    for entry in payload.get(field) or []:
                        for key in final_resolution.ADDITIVE_GAME_KEYS:
                            entry.pop(key, None)
                payload.get("flags", {}).pop("scoringProvisional", None)
                payload.get("flags", {}).pop("scoringUnavailable", None)
                payload.get("flags", {}).pop("scoringPending", None)
                payload.get("flags", {}).pop("outcomeObservationPending", None)
                payload.get("scheduleVerification", {}).pop(
                    "resolverVersion", None)
                payload.get("scheduleVerification", {}).pop(
                    "asOfSemantics", None)
                legacy_text = json.dumps(payload, sort_keys=True)
                db.execute(
                    "UPDATE lock_in_decision_results SET payload=? "
                    "WHERE decision_id=?",
                    (legacy_text, decision["decisionId"]))
                db.commit()
                repeat = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-14T00:00:00+00:00")
                self.assertFalse(repeat["appended"])
                stored_after = db.execute(
                    "SELECT payload FROM lock_in_decision_results "
                    "WHERE decision_id=?", (decision["decisionId"],)).fetchone()[0]
                self.assertEqual(stored_after, legacy_text)
                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision["decisionId"])
                item = listed["decisions"][0]
                self.assertEqual(item["evidenceClass"], "retrospective_local")
                self.assertTrue(item["latestResult"]["decisionEvidence"]
                                ["retrospective"])
                # A genuinely legacy row without evidence tables stays readable
                # and gradeable as legacy_unverified.
                legacy_id = "li_legacy_row_1"
                row = db.execute(
                    "SELECT " + ",".join(lock_in.DECISION_COLUMNS) +
                    " FROM lock_in_decisions WHERE decision_id=?",
                    (decision["decisionId"],)).fetchone()
                values = list(row)
                values[0] = legacy_id
                db.execute(
                    "INSERT INTO lock_in_decisions (" +
                    ",".join(lock_in.DECISION_COLUMNS) + ") VALUES (" +
                    ",".join("?" for _ in lock_in.DECISION_COLUMNS) + ")",
                    tuple(values))
                db.execute(
                    "DELETE FROM lock_in_decision_evidence WHERE decision_id=?",
                    (decision["decisionId"],))
                db.commit()
                legacy_listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER, decision_id=legacy_id)
                legacy_item = legacy_listed["decisions"][0]
                self.assertEqual(legacy_item["evidenceClass"],
                                 "legacy_unverified")
                self.assertEqual(legacy_item["timingClass"], "unknown_legacy")
                legacy_result = lock_in.finalize(
                    db, legacy_id, now="2026-12-14T00:00:00+00:00")
                self.assertEqual(legacy_result["gradeStatus"], "graded")
                self.assertTrue(legacy_result["decisionEvidence"]["legacy"])
                self.assertEqual(
                    legacy_result["decisionEvidence"]["evidenceClass"],
                    "legacy_unverified")
            finally:
                db.close()

    def test_final_completion_history_refetch_correction_lock_in_and_replay(self):
        from . import final_coverage as fc
        from .test_final_coverage import (
            _dnp_player, _payload, _played_player, _schedule_game,
        )
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "completion-history.db")
            try:
                game_id = "0022600901"
                store_test_boundaries(db)
                _store_schedule(
                    db, game_id,
                    known_from="2026-11-30T00:00:00+00:00",
                    day="2026-12-01", week=8,
                    tipoff="2026-12-01T23:00:00+00:00")
                decision = _record(
                    db, game_id, day="2026-12-01",
                    tipoff="2026-12-01T23:00:00+00:00",
                    stamp="2026-12-01T10:00:00+00:00",
                    decision_at="2026-12-01T12:00:00+00:00", score=9.0)
                scheduled = {
                    **_schedule_game(
                        game_id, "2026-12-01",
                        home="teamA", away="teamB"),
                    "date": "2026-12-01",
                    "tipoff": "2026-12-01T23:00:00+00:00",
                }
                t2 = service.ts("2026-12-02T12:00:00+00:00")
                applied = fc.catch_up_finals(
                    db, [scheduled], t2,
                    fetch=lambda game: _payload(game_id))
                self.assertEqual(applied["status"], "ok")

                # Before first verified availability Dec 2 the earlier cutoff
                # remains pending and never reads the future final.
                pre = final_resolution.final_completion_at(
                    db, game_id, "p1", "2026-12-01T13:00:00+00:00")
                self.assertTrue(pre["blocksScoring"])
                self.assertEqual(pre["finalKnownFrom"],
                                 "2026-12-02T12:00:00+00:00")
                pending = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-01T13:00:00+00:00")
                self.assertEqual(pending["gradeStatus"], "pending")
                self.assertEqual(pending["reason"], "pending_final")
                self.assertIsNone(pending["beat"])
                self.assertTrue(pending["games"][0]["completionPending"])
                self.assertTrue(
                    pending["games"][0]["verifiedCompletion"]["blocksScoring"])
                replay_pending = fr.grade_decision(
                    db, decision, now="2026-12-01T13:00:00+00:00")
                self.assertEqual(replay_pending["gradeStatus"], "pending")

                dec3_cutoff = "2026-12-03T12:00:00+00:00"
                resolved_before = lock_in.resolve_game_final(
                    db, decision, decision["gameInputs"][0], dec3_cutoff)
                self.assertEqual(resolved_before["status"], "played")
                self.assertEqual(resolved_before["realizedFpts"], 10.0)
                self.assertTrue(resolved_before["beat"])
                self.assertFalse(
                    resolved_before["verifiedCompletion"]["blocksScoring"])
                dec3_state = resolved_before["verifiedCompletion"][
                    "stateRevision"]
                replay_before = fr.replay_resolve_game_final(
                    db, decision, decision["gameInputs"][0], dec3_cutoff)
                graded_before = fr.grade_decision(
                    db, decision, now=dec3_cutoff)
                self.assertEqual(graded_before["gradeStatus"], "graded")
                self.assertTrue(graded_before["weekly"]["beat"])
                self.assertEqual(graded_before["games"][0]["realizedFpts"],
                                 10.0)
                self.assertEqual(graded_before["games"][0]["resultState"],
                                 "verified_played")
                lock_before = lock_in.finalize(
                    db, decision["decisionId"], now=dec3_cutoff)
                self.assertEqual(lock_before["gradeStatus"], "graded")
                self.assertEqual(lock_before["games"][0]["realizedFpts"],
                                 10.0)
                self.assertEqual(
                    final_resolution.final_completion_at(
                        db, game_id, "p1", dec3_cutoff)["finalKnownFrom"],
                    "2026-12-02T12:00:00+00:00")

                # Identical Dec 4 re-fetch keeps the Dec 2 completion state,
                # revision and Dec 3 historical grade unchanged.
                t4 = service.ts("2026-12-04T12:00:00+00:00")
                again = fc.catch_up_finals(
                    db, [scheduled], t4,
                    fetch=lambda game: _payload(game_id))
                self.assertEqual(again["status"], "ok")
                self.assertEqual(again["corrections"], 0)
                self.assertEqual(
                    fc.load_coverage(db, game_id)["final_known_from"],
                    "2026-12-02T12:00:00+00:00")
                completion_after = final_resolution.final_completion_at(
                    db, game_id, "p1", dec3_cutoff)
                self.assertFalse(completion_after["blocksScoring"])
                self.assertEqual(completion_after["finalKnownFrom"],
                                 "2026-12-02T12:00:00+00:00")
                self.assertEqual(completion_after["stateRevision"], dec3_state)
                resolved_after = lock_in.resolve_game_final(
                    db, decision, decision["gameInputs"][0], dec3_cutoff)
                self.assertEqual(resolved_after, resolved_before)
                replay_after = fr.replay_resolve_game_final(
                    db, decision, decision["gameInputs"][0], dec3_cutoff)
                self.assertEqual(replay_after, replay_before)
                graded_after = fr.grade_decision(
                    db, decision, now=dec3_cutoff)
                self.assertEqual(graded_after, graded_before)
                lock_after = lock_in.finalize(
                    db, decision["decisionId"], now=dec3_cutoff)
                self.assertEqual(lock_after["gradeStatus"], "graded")
                self.assertEqual(lock_after["games"][0]["realizedFpts"], 10.0)
                self.assertEqual(
                    lock_after["games"][0]["verifiedCompletion"]
                    ["finalKnownFrom"], "2026-12-02T12:00:00+00:00")

                # Real Dec 5 correction (played -> documented DNP): Dec 3 and
                # Dec 6 resolve different applicable evidence; DNP never
                # fabricates a zero grade.
                t5 = service.ts("2026-12-05T12:00:00+00:00")
                corrected = _payload(
                    game_id,
                    home_players=[_dnp_player("p1", "Coach's Decision")],
                    away_players=[_played_player(
                        "p2", points=5, fgm=2, fga=4, fg3m=1, fg3a=2,
                        ftm=0, fta=0, minutes="PT20M")])
                changed = fc.catch_up_finals(
                    db, [scheduled], t5,
                    fetch=lambda game: corrected)
                self.assertEqual(changed["status"], "ok")
                self.assertEqual(changed["corrections"], 1)
                dec3_after_correction = final_resolution.final_completion_at(
                    db, game_id, "p1", dec3_cutoff)
                self.assertFalse(dec3_after_correction["blocksScoring"])
                self.assertEqual(
                    dec3_after_correction["finalKnownFrom"],
                    "2026-12-02T12:00:00+00:00")
                self.assertEqual(dec3_after_correction["stateRevision"],
                                 dec3_state)
                dec3_resolved = lock_in.resolve_game_final(
                    db, decision, decision["gameInputs"][0], dec3_cutoff)
                self.assertEqual(dec3_resolved["status"], "played")
                self.assertEqual(dec3_resolved["realizedFpts"], 10.0)
                self.assertEqual(dec3_resolved, resolved_before)
                dec3_replay = fr.grade_decision(
                    db, decision, now=dec3_cutoff)
                self.assertEqual(dec3_replay, graded_before)

                dec6_cutoff = "2026-12-06T12:00:00+00:00"
                dec6_completion = final_resolution.final_completion_at(
                    db, game_id, "p1", dec6_cutoff)
                self.assertFalse(dec6_completion["blocksScoring"])
                self.assertEqual(dec6_completion["finalKnownFrom"],
                                 "2026-12-05T12:00:00+00:00")
                self.assertNotEqual(dec6_completion["stateRevision"],
                                    dec3_state)
                self.assertEqual(
                    dec6_completion["playerCoverage"]["status"], "dnp")
                dec6_resolved = lock_in.resolve_game_final(
                    db, decision, decision["gameInputs"][0], dec6_cutoff)
                self.assertEqual(dec6_resolved["status"], "dnp")
                self.assertFalse(dec6_resolved["played"])
                self.assertEqual(dec6_resolved["resultState"], "verified_dnp")
                self.assertIsNone(dec6_resolved["realizedFpts"])
                self.assertIsNone(dec6_resolved["beat"])
                self.assertEqual(
                    dec6_resolved["verifiedCompletion"]["finalKnownFrom"],
                    "2026-12-05T12:00:00+00:00")
                dec6_graded = lock_in.finalize(
                    db, decision["decisionId"], now=dec6_cutoff)
                self.assertEqual(dec6_graded["gradeStatus"], "excluded")
                self.assertEqual(dec6_graded["reason"], "non_appearance")
                self.assertEqual(dec6_graded["games"][0]["status"], "dnp")
                self.assertIsNone(dec6_graded["games"][0]["realizedFpts"])
                self.assertIsNone(dec6_graded["beat"])
                dec6_replay = fr.grade_decision(
                    db, decision, now=dec6_cutoff)
                self.assertEqual(dec6_replay["gradeStatus"], "excluded")
                self.assertEqual(dec6_replay["games"][0]["status"], "dnp")
                self.assertIsNone(dec6_replay["games"][0]["realizedFpts"])
                listed = lock_in.list_decisions(
                    db, league=LEAGUE, roster=ROSTER,
                    decision_id=decision["decisionId"])
                self.assertEqual(
                    listed["decisions"][0]["latestResult"]["gradeStatus"],
                    "excluded")
                self.assertEqual(
                    listed["decisions"][0]["latestResult"]["games"][0]
                    ["resultState"], "verified_dnp")
            finally:
                db.close()

    def test_normal_record_list_finalize_replay_and_no_real_gate_contamination(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "normal.db")
            try:
                _store_schedule(
                    db, "0022600950", known_from="2026-12-09T00:00:00+00:00",
                    day="2026-12-11")
                decision = _record(
                    db, "0022600950", day="2026-12-11",
                    tipoff="2026-12-11T23:00:00+00:00",
                    now="2026-12-10T12:00:00+00:00")
                # A current final is visible to a real-clock finalize after the
                # game; list and form_replay report the real saved row.
                _save_appearances(
                    db, [_played("0022600950", "2026-12-11", pts=25)],
                    "2026-12-12T06:00:00+00:00")
                result = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-13T00:00:00+00:00")
                self.assertEqual(result["gradeStatus"], "graded")
                listed = lock_in.list_decisions(db, league=LEAGUE, roster=ROSTER)
                self.assertEqual(listed["summary"]["gradeStatusCounts"]["graded"], 1)
                self.assertEqual(listed["decisions"][0]["decisionId"],
                                 decision["decisionId"])
                report = fr.prospective_report(
                    db, now="2026-12-13T00:00:00+00:00")
                self.assertTrue(report["available"])
                self.assertEqual(report["decisionCount"], 1)
                self.assertEqual(report["gradedWeeklyCount"], 1)
                self.assertFalse(report["sample"]["sufficient"])
                self.assertEqual(report["sample"]["blocker"],
                                 fr.INSUFFICIENT_PROSPECTIVE)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_evidence_records"
                               ).fetchone()[0], 0)
                # No shared synthetic fixture records were imported.
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM lock_in_decision_evidence"
                               ).fetchone()[0], 1)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
