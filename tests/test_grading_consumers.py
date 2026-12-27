"""A17b acceptance tests: scorecard, evaluation, Lock-In, history and ML consumers.

Synthetic fixtures only.  Every appearance/forecast row is constructed in an
isolated temporary SQLite database; no production or baseline database is
touched.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from . import evaluation as ev
from . import grading_evidence
from . import lock_in
from . import ml_components_real as mcr
from . import ml_ensemble as me
from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import result_evidence
from . import retention
from . import scorecard as sc
from . import service
from . import test_ml_replay as ml_replay_tests
from . import test_projections as projections_tests
from . import thresholds
from .service import _save_appearances, connect, pack, utc

SELECTED_WEIGHTS = {
    "ast": 0.75, "blk": 1.5, "bonus_ast_15p": 3.0,
    "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0, "bonus_reb_20p": 3.0,
    "dd": 1.25, "dreb": 0.5, "ff": -1.0, "fga": 0.15, "fgmi": -0.2,
    "oreb": 0.7, "pts": 0.5, "reb": 0.0, "stl": 1.5, "td": 2.5,
    "tf": -0.5, "to": -0.5, "tpm": 0.4,
}
ZERO_DISCIPLINE_WEIGHTS = {**SELECTED_WEIGHTS, "tf": 0.0, "ff": 0.0}


def row_for(day, game, player="p1", *, status="played", discipline=True,
            tf=1, ff=1, minutes=32.5, pts=24):
    fgm, fga, fg3m, fg3a, ftm, fta = projections_tests.consistent_shooting_counts(
        pts, fgm=8, fg3m=3, ftm=5, fga=17, fg3a=8, fta=6)
    row = dict(projections_tests.game_row(day, pts=pts))
    played = status == "played"
    row.update({
        "game": game, "player": player, "min": minutes,
        "pts": pts if played else 0,
        "fgm": fgm if played else 0, "fga": fga if played else 0,
        "fg3m": fg3m if played else 0, "fg3a": fg3a if played else 0,
        "ftm": ftm if played else 0, "fta": fta if played else 0,
        "oreb": 2 if played else 0, "dreb": 6 if played else 0,
        "ast": 7 if played else 0, "stl": 2 if played else 0,
        "blk": 1 if played else 0, "tov": 3 if played else 0,
        "pf": 2 if played else 0,
        "tf": tf if played else 0, "ff": ff if played else 0,
        "status": status,
        "disciplineVerified": bool(discipline) if played else False,
    })
    return row


def snapshot_for(game, day, *, weights, issued, tipoff, draws=(25.1, 26.0, 20.0),
                 player="p1", model_version="m1", scoring_version="s1"):
    return projections_tests.lock_snapshot(
        issued, {player: [projections_tests.lock_game(
            game, week=8, day=day, tipoff=tipoff, draws=draws,
            issued_at=issued)]},
        weights=dict(weights), model=model_version, scoring=scoring_version)


def add_row(db, row, known):
    _save_appearances(db, [row], known)


def setup_scorecard_forecast(db, *, weights=SELECTED_WEIGHTS, game="g1",
                             day="2026-12-01", issued="2026-11-30T12:00:00+00:00",
                             tipoff="2026-12-01T12:00:00+00:00",
                             draws=(25.1, 26.0, 20.0), player="p1",
                             model_version="m1", scoring_version="s1"):
    snap = snapshot_for(game, day, weights=weights, issued=issued, tipoff=tipoff,
                        draws=draws, player=player, model_version=model_version,
                        scoring_version=scoring_version)
    projections_tests.lock_save_snapshot(db, issued, snap)


class EvidenceSemanticsTest(unittest.TestCase):
    def test_shared_classifier_states_for_status_minutes_and_discipline(self):
        weights = SELECTED_WEIGHTS
        verified = row_for("2026-12-01", "g1")
        classification = result_evidence.classify_result(verified, scoring_weights=weights)
        self.assertEqual(classification["resultState"], "verified_played")
        self.assertEqual(classification["scoring"]["status"], "verified_complete")
        self.assertEqual(classification["grade"]["availability"], "authoritative")
        self.assertEqual(classification["scoring"]["authoritativeFpts"], 25.1)
        self.assertEqual(classification["scoring"]["requiredInputs"],
                         ["pts", "fgm", "fga", "fg3m", "ftm", "fta", "oreb", "dreb",
                          "ast", "stl", "blk", "tov", "tf", "ff"])

        for tf, ff in ((0, 0), (1, 1)):
            unverified = row_for("2026-12-01", "g1", discipline=False, tf=tf, ff=ff)
            classification = result_evidence.classify_result(
                unverified, scoring_weights=weights)
            self.assertEqual(classification["resultState"], "verified_played")
            self.assertEqual(classification["scoring"]["status"],
                             "provisional_unverified_discipline")
            self.assertEqual(classification["grade"]["availability"],
                             "provisional_summary_only")
            self.assertIsNone(classification["scoring"]["authoritativeFpts"])
            self.assertIsNotNone(classification["scoring"]["provisionalFpts"])
            zero = result_evidence.classify_result(
                unverified, scoring_weights=ZERO_DISCIPLINE_WEIGHTS)
            self.assertEqual(zero["scoring"]["status"], "verified_complete")
            self.assertEqual(zero["grade"]["availability"], "authoritative")
            self.assertNotIn("tf", zero["scoring"]["requiredInputs"])
            self.assertNotIn("ff", zero["scoring"]["requiredInputs"])

        dnp = {"game": "g2", "player": "p1", "date": "2026-12-02",
               "status": "dnp", "min": 0}
        classified = result_evidence.classify_result(dnp, scoring_weights=weights)
        self.assertEqual(classified["resultState"], "verified_dnp")
        self.assertEqual(classified["grade"]["availability"],
                         "excluded_verified_nonappearance")
        self.assertFalse(classified["grade"]["authoritativeEligible"])

        cases = [
            ({"status": "unrecognized", "min": 0}, "unknown_incomplete",
             "UNRECOGNIZED_OR_UNKNOWN_STATUS", "pending_unknown_incomplete"),
            ({"status": "", "min": 0}, "unknown_incomplete", "MISSING_STATUS",
             "pending_unknown_incomplete"),
            ({"status": "played"}, "unknown_incomplete",
             "MISSING_MINUTES_FOR_PLAYED_STATUS", "pending_unknown_incomplete"),
            ({"status": "played", "min": "bad"}, "corrupt_contradictory",
             "INVALID_MINUTES", "unavailable_corrupt_contradictory"),
            ({"status": "played", "min": 0}, "corrupt_contradictory",
             "PLAYED_STATUS_ZERO_MINUTES", "unavailable_corrupt_contradictory"),
            ({"status": "dnp", "min": 30}, "corrupt_contradictory",
             "NONAPPEARANCE_STATUS_POSITIVE_MINUTES",
             "unavailable_corrupt_contradictory"),
        ]
        for extra, state, reason, availability in cases:
            record = {"game": "gx", "player": "p1", "date": "2026-12-03", **extra}
            result = result_evidence.classify_result(record, scoring_weights=weights)
            self.assertEqual(result["resultState"], state, extra)
            self.assertIn(reason, result["reasons"], extra)
            self.assertEqual(result["grade"]["availability"], availability, extra)
            self.assertNotEqual(result["resultState"], "verified_dnp", extra)
        self.assertEqual(lock_in._classify_appearance(
            {"min": 0, "status": "unrecognized"}), "unknown")
        self.assertEqual(lock_in._classify_appearance(
            {"min": 0, "status": "dnp"}), "dnp")
        self.assertEqual(lock_in._classify_appearance(
            {"min": 30, "status": "played"}), "played")

    def test_strict_threshold_tie_and_potential_unknown_penalty(self):
        # Verified discipline with an exact threshold tie: strict > is false.
        verified = row_for("2026-12-01", "g1")
        classification = result_evidence.classify_result(
            verified, scoring_weights=SELECTED_WEIGHTS)
        beat = grading_evidence.evaluate_beat_threshold(classification, 25.1)
        self.assertTrue(beat["authoritativeAvailable"])
        self.assertEqual(beat["authoritativeFpts"], 25.1)
        self.assertFalse(beat["authoritativeBeat"])
        self.assertFalse(beat["provisionalBeat"])
        # Unverified discipline: provisional tie is diagnostic only and
        # authoritativeBeat is explicitly unavailable.
        unverified = row_for("2026-12-01", "g1", discipline=False, tf=1, ff=1)
        classification = result_evidence.classify_result(
            unverified, scoring_weights=SELECTED_WEIGHTS)
        beat = grading_evidence.evaluate_beat_threshold(classification, 25.1)
        self.assertTrue(beat["provisionalAvailable"])
        self.assertFalse(beat["provisionalBeat"])
        self.assertFalse(beat["authoritativeAvailable"])
        self.assertIsNone(beat["authoritativeBeat"])
        self.assertEqual(beat["reason"], "DISCIPLINE_UNVERIFIED_REQUIRED")


class ScorecardEvaluationHistoryTest(unittest.TestCase):
    def _db(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = connect(Path(tmp.name) / "grade.db")
        self.addCleanup(db.close)
        return db

    def test_verified_played_with_discipline_agrees_across_consumers(self):
        db = self._db()
        row = row_for("2026-12-01", "g1")
        add_row(db, row, "2026-12-02T00:00:00+00:00")
        setup_scorecard_forecast(db)
        updated = sc.update_scorecard(db, "1", now=utc())
        self.assertEqual(updated["written"], 1)
        self.assertEqual(updated["provisionalSummaryOnly"], 0)
        scored = sc.scorecard(db, "1")
        self.assertEqual(scored["recordCount"], 1)
        self.assertEqual(scored["models"][0]["playedGames"], 1)
        record = scored["models"][0]
        self.assertEqual(record["scoringVersion"], "s1")
        evaluated = ev.evaluate(db, "1", threshold=25.1)
        self.assertEqual(evaluated["models"][0]["playedGames"], 1)
        self.assertEqual(evaluated["models"][0]["thresholdBrierStatus"], "available")
        # Strict exact tie at 25.1: 1 of 3 draws beats 25.1.
        self.assertAlmostEqual(
            next(item for item in evaluated["models"][0]["beatOdds"]
                 if item["scoreToBeat"] == 25.1)["brier"],
            round((1 / 3) ** 2, 5))
        self.assertEqual(scored["gradeAvailabilityCounts"]["authoritative"], 1)
        self.assertEqual(evaluated["gradeAvailabilityCounts"]["authoritative"], 1)
        # Threshold history: verified played authoritative attainment.
        history = thresholds.history_statistics(
            [row], SELECTED_WEIGHTS, 10, "appearances",
            cutoff_date=date(2026, 12, 2), score_fn=model.score,
            scoring_version=model.scoring_version(SELECTED_WEIGHTS),
            team_game_rows=[{"game": "g1", "date": "2026-12-01", "team": "DEN"}],
            team="DEN")
        self.assertEqual(history["appearanceWindow"]["sampleSize"], 1)
        self.assertEqual(history["appearanceWindow"]["authoritativeSampleSize"], 1)
        self.assertEqual(history["appearanceWindow"]["provisionalSampleSize"], 0)
        self.assertEqual(history["provisionalWindow"]["appearanceSampleSize"], 0)
        self.assertEqual(history["evidenceCounts"]["byGradeAvailability"],
                         {"authoritative": 1})
        # ML outcome classification/scoring.
        outcome = mf.build_outcome_record(row)
        self.assertEqual(outcome["resultState"], "verified_played")
        self.assertEqual(mf.score_outcome(outcome, SELECTED_WEIGHTS), 25.1)
        evidence, _classification = mf.outcome_evidence_summary(
            outcome, SELECTED_WEIGHTS)
        self.assertEqual(evidence["gradeAvailability"], "authoritative")
        # Player history display carries the same evidence state and score.
        hist = model.history([row], SELECTED_WEIGHTS, 1, "appearances",
                             date(2026, 12, 3), {}, current_week=8)
        game_row = hist["games"][0]
        self.assertEqual(game_row["resultState"], "verified_played")
        self.assertEqual(game_row["gradeAvailability"], "authoritative")
        self.assertEqual(game_row["fptsSource"], "authoritative")
        self.assertFalse(game_row["provisionalScore"])
        self.assertEqual(game_row["fpts"], 25.1)
        self.assertEqual(hist["evidenceCounts"]["authoritativePlayed"], 1)
        # Lock-In finalization uses the same evidence and strict > rule.
        stamp = "2026-12-10T10:00:00+00:00"
        game_id = "0022600001"
        decision_game = "2026-12-11"
        snap = projections_tests.lock_snapshot(stamp, {
            "p1": [projections_tests.lock_game(
                game_id, week=8, day=decision_game,
                tipoff="2026-12-12T00:00:00Z", draws=(10, 30), issued_at=stamp)]},
            weights=SELECTED_WEIGHTS)
        projections_tests.lock_save_snapshot(db, stamp, snap)
        decision = lock_in.record(
            db, league="1", roster="7", player="p1", week=8,
            decision_at="2026-12-10T12:00:00+00:00", score_to_beat=25.1,
            game_ids=game_id, eligibility_source="sleeper_verified",
            now="2026-12-10T12:00:00+00:00")
        lock_row = row_for(decision_game, game_id)
        add_row(db, lock_row, "2026-12-12T06:00:00+00:00")
        final = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-13T00:00:00+00:00")
        self.assertEqual(final["gradeStatus"], "graded")
        entry = final["games"][0]
        self.assertEqual(entry["resultState"], "verified_played")
        self.assertEqual(entry["gradeAvailability"], "authoritative")
        self.assertEqual(entry["scoringStatus"], "verified_complete")
        self.assertEqual(entry["authoritativeFpts"], 25.1)
        self.assertFalse(entry["beat"])
        # DNP/unknown/invalid never agree as nonappearance when undocumented.
        for status, minutes, expected_state in (
                ("unrecognized", 0, "unknown_incomplete"),
                ("", 0, "unknown_incomplete"),
                ("played", 0, "corrupt_contradictory")):
            check = row_for(decision_game, game_id, status=status,
                            minutes=minutes)
            classified = result_evidence.classify_result(
                check, scoring_weights=SELECTED_WEIGHTS)
            self.assertEqual(classified["resultState"], expected_state)

    def test_unverified_discipline_provisional_and_zero_weights_authoritative(self):
        for discipline, tf, ff, expected_provisional in (
                (False, 0, 0, True), (False, 1, 1, True),
                (True, 1, 1, False)):
            with self.subTest(discipline=discipline, tf=tf, ff=ff):
                db = self._db()
                row = row_for("2026-12-01", "g1", discipline=discipline,
                              tf=tf, ff=ff)
                add_row(db, row, "2026-12-02T00:00:00+00:00")
                setup_scorecard_forecast(db, weights=SELECTED_WEIGHTS)
                updated = sc.update_scorecard(db, "1", now=utc())
                scored = sc.scorecard(db, "1")
                evaluated = ev.evaluate(db, "1", threshold=25.1)
                outcome = mf.build_outcome_record(row)
                hist = thresholds.history_statistics(
                    [row], SELECTED_WEIGHTS, 10, "appearances",
                    cutoff_date=date(2026, 12, 2), score_fn=model.score,
                    scoring_version=model.scoring_version(SELECTED_WEIGHTS),
                    team_game_rows=[{"game": "g1", "date": "2026-12-01",
                                     "team": "DEN"}], team="DEN")
                if expected_provisional:
                    self.assertIsNone(mf.score_outcome(outcome, SELECTED_WEIGHTS))
                    self.assertEqual(updated["written"], 0)
                    self.assertEqual(updated["provisionalSummaryOnly"], 1)
                    self.assertEqual(scored["recordCount"], 0)
                    self.assertEqual(scored["provisionalSummary"]["revisionCount"], 1)
                    self.assertFalse(
                        scored["provisionalSummary"]["authoritative"])
                    self.assertTrue(
                        scored["provisionalSummary"]["diagnosticOnly"])
                    rev = scored["provisionalSummary"]["revisions"][0]
                    self.assertEqual(rev["gradeAvailability"],
                                     "provisional_summary_only")
                    self.assertEqual(rev["provisionalFpts"],
                                     model.score(row, SELECTED_WEIGHTS))
                    self.assertIsNone(rev["authoritativeFpts"])
                    self.assertEqual(scored["provisionalByReason"],
                                     {"DISCIPLINE_UNVERIFIED_REQUIRED": 1})
                    self.assertEqual(evaluated["models"], [])
                    self.assertEqual(evaluated["provisionalSummary"]["revisionCount"], 1)
                    self.assertEqual(
                        scored["gradeAvailabilityCounts"]["provisional_summary_only"], 1)
                    self.assertEqual(db.execute(
                        "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
                    audit = db.execute(
                        "SELECT grade_status, reason FROM scorecard_grade_audit "
                        "ORDER BY audit_id").fetchall()
                    self.assertEqual(audit, [("provisional_summary_only",
                                              "DISCIPLINE_UNVERIFIED_REQUIRED")])
                    self.assertEqual(hist["appearanceWindow"]["sampleSize"], 1)
                    self.assertEqual(
                        hist["appearanceWindow"]["provisionalSampleSize"], 1)
                    self.assertEqual(
                        hist["provisionalWindow"]["appearanceSampleSize"], 1)
                    self.assertEqual(
                        hist["evidenceCounts"]["provisionalUnverifiedAppearances"], 1)
                else:
                    self.assertEqual(mf.score_outcome(outcome, SELECTED_WEIGHTS), 25.1)
                    self.assertEqual(updated["written"], 1)
                    self.assertEqual(updated["provisionalSummaryOnly"], 0)
                    self.assertEqual(scored["recordCount"], 1)
                    self.assertEqual(evaluated["models"][0]["playedGames"], 1)
                    self.assertEqual(hist["appearanceWindow"]["sampleSize"], 1)
                    self.assertEqual(
                        hist["provisionalWindow"]["appearanceSampleSize"], 0)
                    self.assertEqual(
                        hist["appearanceWindow"]["authoritativeSampleSize"], 1)
                # Zero-discipline weights: the same unverified row becomes
                # authoritative because tf/ff are not required at all.
                if not discipline:
                    self.assertEqual(
                        mf.score_outcome(outcome, ZERO_DISCIPLINE_WEIGHTS), 26.6)
                    zero_db = self._db()
                    zero_row = copy.deepcopy(row)
                    add_row(zero_db, zero_row, "2026-12-02T00:00:00+00:00")
                    setup_scorecard_forecast(
                        zero_db, weights=ZERO_DISCIPLINE_WEIGHTS,
                        scoring_version=model.scoring_version(ZERO_DISCIPLINE_WEIGHTS))
                    zero_updated = sc.update_scorecard(zero_db, "1", now=utc())
                    self.assertEqual(zero_updated["written"], 1)
                    self.assertEqual(zero_updated["provisionalSummaryOnly"], 0)
                    self.assertEqual(sc.scorecard(zero_db, "1")["recordCount"], 1)
                    zero_eval = ev.evaluate(zero_db, "1", threshold=25.1)
                    self.assertEqual(zero_eval["models"][0]["playedGames"], 1)
                    self.assertEqual(
                        zero_eval["gradeAvailabilityCounts"]["authoritative"], 1)

    def test_documented_dnp_and_unknown_corrupt_evidence_are_distinct(self):
        weights = SELECTED_WEIGHTS
        dnp = {"game": "g_dnp", "player": "p1", "date": "2026-12-01",
               "team": "DEN", "status": "dnp", "min": 0}
        unknown = {"game": "g_unknown", "player": "p1", "date": "2026-12-02",
                   "team": "DEN", "status": "unrecognized", "min": 0}
        missing = {"game": "g_missing", "player": "p1", "date": "2026-12-03",
                   "team": "DEN", "status": "played"}
        invalid = {"game": "g_invalid", "player": "p1", "date": "2026-12-04",
                   "team": "DEN", "status": "played", "min": "bad"}
        contradictory = row_for("2026-12-05", "g_contra", status="dnp", minutes=32.5)
        for record, state, grade in (
                (dnp, "verified_dnp", "excluded_verified_nonappearance"),
                (unknown, "unknown_incomplete", "pending_unknown_incomplete"),
                (missing, "unknown_incomplete", "pending_unknown_incomplete"),
                (invalid, "corrupt_contradictory", "unavailable_corrupt_contradictory"),
                (contradictory, "corrupt_contradictory",
                 "unavailable_corrupt_contradictory")):
            classified = result_evidence.classify_result(
                record, scoring_weights=weights)
            self.assertEqual(classified["resultState"], state)
            self.assertEqual(classified["grade"]["availability"], grade)
        # DNP is excluded nonappearance, never scored zero; unknown/corrupt are
        # pending/unavailable and never DNP.
        self.assertIsNone(mf.score_outcome(mf.build_outcome_record(dnp), weights))
        self.assertEqual(mf.build_outcome_record(dnp)["resultState"], "verified_dnp")
        self.assertEqual(mf.build_outcome_record(unknown)["resultState"],
                         "unknown_incomplete")
        for record, expected_reason in (
                (dnp, "non_appearance"),
                (unknown, "pending_unknown_incomplete"),
                (invalid, "INVALID_MINUTES")):
            db = self._db()
            if record is dnp:
                add_row(db, record, "2026-12-02T00:00:00+00:00")
                setup_scorecard_forecast(db, game="g_dnp", day="2026-12-01")
            elif record is unknown:
                add_row(db, record, "2026-12-03T00:00:00+00:00")
                setup_scorecard_forecast(db, game="g_unknown", day="2026-12-02")
            else:
                add_row(db, record, "2026-12-05T00:00:00+00:00")
                setup_scorecard_forecast(db, game="g_invalid", day="2026-12-04")
            updated = sc.update_scorecard(db, "1", now=utc())
            scored = sc.scorecard(db, "1")
            evaluated = ev.evaluate(db, "1", threshold=22.0)
            self.assertEqual(scored["recordCount"], 0)
            self.assertEqual(scored["pendingFinalsExcluded"], 0)
            if record is dnp:
                self.assertEqual(scored["nonAppearancesExcluded"], 1)
                self.assertEqual(evaluated["nonAppearancesExcluded"], 1)
                self.assertEqual(updated["written"], 0)
            elif record is unknown:
                self.assertEqual(scored["pendingEvidenceExcluded"], 1)
                self.assertEqual(scored["pendingEvidenceByReason"],
                                 {"UNRECOGNIZED_OR_UNKNOWN_STATUS": 1})
                self.assertEqual(evaluated["pendingEvidenceExcluded"], 1)
                self.assertEqual(updated["pendingEvidence"], 1)
            else:
                self.assertEqual(scored["unavailableByReason"],
                                 {"INVALID_MINUTES": 1})
                self.assertEqual(scored["unavailableByResultState"],
                                 {"corrupt_contradictory": 1})
                self.assertEqual(
                    scored["gradeAvailabilityCounts"][
                        "unavailable_corrupt_contradictory"], 1)
                self.assertEqual(updated["recordsInvalidated"], 1)
            history = model.history(
                [record], weights, 3, "teamGames", date(2026, 12, 6), {},
                current_week=8)
            first = history["games"][-1]
            self.assertIn(first["resultState"],
                          {"verified_dnp", "unknown_incomplete",
                           "corrupt_contradictory"})
            self.assertIsNone(first["fpts"])

    def test_unknown_status_with_positive_minutes_is_pending_not_played(self):
        row = row_for("2026-12-01", "g1", status="unrecognized", minutes=30)
        db = self._db()
        add_row(db, row, "2026-12-02T00:00:00+00:00")
        setup_scorecard_forecast(db)
        sc.update_scorecard(db, "1", now=utc())
        scored = sc.scorecard(db, "1")
        evaluated = ev.evaluate(db, "1", threshold=22.0)
        self.assertEqual(scored["recordCount"], 0)
        self.assertEqual(scored["pendingEvidenceExcluded"], 1)
        self.assertEqual(evaluated["models"], [])
        self.assertEqual(evaluated["pendingEvidenceExcluded"], 1)
        hist = model.history([row], SELECTED_WEIGHTS, 1, "teamGames",
                             date(2026, 12, 3), {}, current_week=8)
        self.assertEqual(hist["games"][0]["resultState"], "unknown_incomplete")
        self.assertEqual(hist["games"][0]["outcome"], "missing_outcome")
        self.assertEqual(hist["games"][0]["gradeAvailability"],
                         "pending_unknown_incomplete")
        self.assertEqual(hist["summary"]["appearances"], 0)
        outcome = mf.build_outcome_record(row)
        self.assertEqual(outcome["resultState"], "unknown_incomplete")
        self.assertIsNone(mf.score_outcome(outcome, SELECTED_WEIGHTS))

    def test_late_corrections_retained_and_expired_paths_append_only(self):
        db = self._db()
        old_issued = "2026-11-30T12:00:00+00:00"
        tipoff = "2026-12-02T12:00:00+00:00"
        setup_scorecard_forecast(
            db, game="g-old", day="2026-12-02", issued=old_issued,
            tipoff=tipoff, draws=(10, 30))
        unverified = row_for("2026-12-02", "g-old", discipline=False, tf=1, ff=1)
        add_row(db, unverified, "2026-12-03T00:00:00+00:00")
        first = sc.update_scorecard(db, "1", now=utc())
        self.assertEqual(first["written"], 0)
        self.assertEqual(first["provisionalSummaryOnly"], 1)
        self.assertEqual(sc.scorecard(db, "1")["recordCount"], 0)
        audit1 = db.execute(
            "SELECT grade_status, reason FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit1, [("provisional_summary_only",
                                  "DISCIPLINE_UNVERIFIED_REQUIRED")])

        # Retained path: verified discipline correction becomes authoritative.
        verified = row_for("2026-12-02", "g-old", discipline=True, tf=1, ff=1)
        add_row(db, verified, "2026-12-04T00:00:00+00:00")
        second = sc.update_scorecard(db, "1", now=utc())
        self.assertEqual(second["written"], 1)
        self.assertEqual(second["recordsUpdated"], 1)
        self.assertEqual(second["recordsRemovedProvisional"], 0)
        scored = sc.scorecard(db, "1")
        self.assertEqual(scored["recordCount"], 1)
        row = db.execute(
            "SELECT actual_fpts, result_known_from FROM scorecard_records "
            "WHERE player='p1'").fetchone()
        self.assertEqual(row[0], 25.1)
        self.assertEqual(row[1], "2026-12-04T00:00:00+00:00")
        self.assertEqual(db.execute(
            "SELECT grade_status FROM scorecard_grade_audit ORDER BY audit_id DESC "
            "LIMIT 1").fetchone()[0], "current")

        # Expire retained full draws (compact histogram preserved).
        maintenance = retention.run_maintenance(
            db, retention_days=7, now="2026-12-20T00:00:00+00:00",
            league="1", roster="7")
        self.assertEqual(maintenance["expiredInputs"], 1)
        self.assertEqual(maintenance["gradesUnchanged"], 1)

        # Expired path: reverse correction to unverified discipline removes the
        # current grade, retains prior audit history and exposes a provisional
        # histogram summary rather than authoritative metrics.
        unverified2 = row_for("2026-12-02", "g-old", discipline=False, tf=2, ff=1)
        add_row(db, unverified2, "2026-12-21T00:00:00+00:00")
        third = sc.update_scorecard(db, "1", now=utc())
        self.assertEqual(third["written"], 0)
        self.assertEqual(third["recordsRemovedProvisional"], 1)
        self.assertEqual(third["recordsInvalidated"], 0)
        self.assertEqual(sc.scorecard(db, "1")["recordCount"], 0)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)
        audit = db.execute(
            "SELECT grade_status, reason, actual_fpts FROM scorecard_grade_audit "
            "ORDER BY audit_id").fetchall()
        self.assertEqual(audit[0], ("provisional_summary_only",
                                    "DISCIPLINE_UNVERIFIED_REQUIRED", None))
        self.assertEqual(audit[1], ("current", None, 25.1))
        self.assertEqual(audit[2][0], "removed_scoring_provisional")
        self.assertEqual(audit[2][1], "DISCIPLINE_UNVERIFIED_REQUIRED")
        prov = sc.scorecard(db, "1")["provisionalSummary"]
        self.assertEqual(prov["revisionCount"], 1)
        self.assertEqual(prov["revisions"][0]["provisionalFpts"], 24.6)
        self.assertEqual(prov["revisions"][0]["distributionSource"],
                         "histogram")
        self.assertTrue(prov["revisions"][0]["diagnosticMetricsEvaluated"])
        # Correction back to verified restores grade exactly from histogram.
        verified2 = row_for("2026-12-02", "g-old", discipline=True, tf=2, ff=1)
        add_row(db, verified2, "2026-12-22T00:00:00+00:00")
        fourth = sc.update_scorecard(db, "1", now=utc())
        self.assertEqual(fourth["written"], 1)
        self.assertEqual(fourth["recordsUpdated"], 1)
        self.assertEqual(fourth["histogramEvaluated"], 1)
        restored = sc.scorecard(db, "1")
        self.assertEqual(restored["recordCount"], 1)
        evaluated = ev.evaluate(db, "1", threshold=20.0)
        self.assertEqual(evaluated["models"][0]["playedGames"], 1)
        self.assertEqual(evaluated["models"][0]["crps"],
                         restored["models"][0]["crps"])
        # Prior audit rows remain readable (append-only).
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0], 4)

    def test_played_dnp_played_cycle_unknown_and_corrupt_corrections(self):
        db = self._db()
        setup_scorecard_forecast(db, game="g-cycle", day="2026-12-02",
                                 issued="2026-11-30T12:00:00+00:00",
                                 tipoff="2026-12-02T12:00:00+00:00")
        played = row_for("2026-12-02", "g-cycle")
        add_row(db, played, "2026-12-03T00:00:00+00:00")
        self.assertEqual(sc.update_scorecard(db, "1", now=utc())["written"], 1)
        # Played -> verified DNP: excluded nonappearance (never zero-scored),
        # prior grade retained as an append-only audit record.
        dnp = {"game": "g-cycle", "player": "p1", "date": "2026-12-02",
               "status": "dnp", "min": 0}
        add_row(db, dnp, "2026-12-04T00:00:00+00:00")
        state = sc.update_scorecard(db, "1", now=utc())
        self.assertEqual(state["recordsRemoved"], 1)
        self.assertEqual(sc.scorecard(db, "1")["nonAppearancesExcluded"], 1)
        self.assertEqual(db.execute(
            "SELECT grade_status, reason FROM scorecard_grade_audit "
            "ORDER BY audit_id DESC LIMIT 1").fetchone(),
            ("removed_nonappearance", "VERIFIED_NONAPPEARANCE"))
        # DNP -> blank/unrecognized status: pending, never DNP/played.
        unknown = row_for("2026-12-02", "g-cycle", status="unrecognized", minutes=0)
        add_row(db, unknown, "2026-12-05T00:00:00+00:00")
        state = sc.update_scorecard(db, "1", now=utc())
        self.assertEqual(state["pendingEvidence"], 1)
        self.assertEqual(sc.scorecard(db, "1")["recordCount"], 0)
        self.assertEqual(sc.scorecard(db, "1")["pendingEvidenceByReason"],
                         {"UNRECOGNIZED_OR_UNKNOWN_STATUS": 1})
        # Unknown -> corrupt contradictory (positive minutes): unavailable, not DNP.
        bad = row_for("2026-12-02", "g-cycle", status="dnp", minutes=32.5,
                      discipline=False)
        add_row(db, bad, "2026-12-06T00:00:00+00:00")
        sc.update_scorecard(db, "1", now=utc())
        scored = sc.scorecard(db, "1")
        self.assertEqual(scored["nonAppearancesExcluded"], 0)
        self.assertEqual(scored["unavailableByReason"].get(
            "NONAPPEARANCE_STATUS_POSITIVE_MINUTES"), 1)
        self.assertEqual(scored["recordCount"], 0)
        # Corrupt -> verified played restores grade.
        add_row(db, played, "2026-12-07T00:00:00+00:00")
        restored = sc.update_scorecard(db, "1", now=utc())
        self.assertEqual(restored["written"], 1)
        self.assertEqual(sc.scorecard(db, "1")["recordCount"], 1)
        statuses = [item[0] for item in db.execute(
            "SELECT grade_status FROM scorecard_grade_audit ORDER BY audit_id"
        ).fetchall()]
        self.assertEqual(statuses[0], "current")
        self.assertIn("removed_nonappearance", statuses)
        self.assertIn("invalidated_evidence_corrupt", statuses)
        self.assertEqual(statuses[-1], "current")


    def test_lock_in_decision_finalization_agrees_on_evidence_states(self):
        db = self._db()
        stamp = "2026-12-10T10:00:00+00:00"
        game_id = "0022600001"
        day = "2026-12-11"
        snap = projections_tests.lock_snapshot(stamp, {
            "p1": [projections_tests.lock_game(
                game_id, week=8, day=day,
                tipoff="2026-12-12T00:00:00Z", draws=(10, 30),
                issued_at=stamp)]}, weights=SELECTED_WEIGHTS)
        projections_tests.lock_save_snapshot(db, stamp, snap)
        decision = lock_in.record(
            db, league="1", roster="7", player="p1", week=8,
            decision_at="2026-12-10T12:00:00+00:00", score_to_beat=25.1,
            game_ids=game_id, eligibility_source="sleeper_verified",
            now="2026-12-10T12:00:00+00:00")
        # Unverified required discipline is pending provisional, never graded.
        add_row(db, row_for(day, game_id, discipline=False, tf=1, ff=1),
                "2026-12-12T06:00:00+00:00")
        provisional = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-13T00:00:00+00:00")
        self.assertEqual(provisional["gradeStatus"], "pending")
        self.assertEqual(provisional["reason"], "scoring_provisional")
        pgame = provisional["games"][0]
        self.assertEqual(pgame["resultState"], "verified_played")
        self.assertEqual(pgame["gradeAvailability"], "provisional_summary_only")
        self.assertEqual(pgame["scoringStatus"], "provisional_unverified_discipline")
        self.assertIsNone(pgame["authoritativeFpts"])
        self.assertEqual(pgame["provisionalFpts"], 25.1)
        self.assertIsNone(pgame["realizedFpts"])
        self.assertIsNone(pgame["beat"])
        # Unknown status stays pending, not excluded nonappearance.
        add_row(db, row_for(day, game_id, status="unrecognized", minutes=0),
                "2026-12-14T06:00:00+00:00")
        unknown = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-15T00:00:00+00:00")
        self.assertEqual(unknown["gradeStatus"], "pending")
        self.assertEqual(unknown["reason"], "pending_final")
        self.assertEqual(unknown["games"][0]["resultState"],
                         "unknown_incomplete")
        self.assertEqual(unknown["games"][0]["gradeAvailability"],
                         "pending_unknown_incomplete")
        # Documented DNP is excluded nonappearance, never zero.
        add_row(db, {"game": game_id, "player": "p1", "date": day,
                     "status": "dnp", "min": 0},
                "2026-12-16T06:00:00+00:00")
        excluded = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-17T00:00:00+00:00")
        self.assertEqual(excluded["gradeStatus"], "excluded")
        self.assertEqual(excluded["reason"], "non_appearance")
        self.assertEqual(excluded["games"][0]["resultState"], "verified_dnp")
        self.assertEqual(excluded["games"][0]["gradeAvailability"],
                         "excluded_verified_nonappearance")
        # Verified played + verified discipline grades authoritatively.
        add_row(db, row_for(day, game_id, discipline=True, tf=1, ff=1),
                "2026-12-18T06:00:00+00:00")
        graded = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-19T00:00:00+00:00")
        self.assertEqual(graded["gradeStatus"], "graded")
        self.assertEqual(graded["reason"], "graded")
        self.assertEqual(graded["games"][0]["gradeAvailability"], "authoritative")
        self.assertEqual(graded["games"][0]["authoritativeFpts"], 25.1)
        self.assertFalse(graded["games"][0]["beat"])
        # Append-only decision result history preserves prior states.
        history = lock_in.list_decisions(
            db, league="1", roster="7")["decisions"][0]["results"]
        self.assertGreaterEqual(len(history), 4)
        self.assertEqual(history[-1]["gradeStatus"], "graded")


class MLConsumerEvidenceTest(unittest.TestCase):
    def _make_outcome(self, day, *, discipline=True, tf=1, ff=1, status="played",
                 minutes=32.5, pts=24, game=None, player="p1"):
        row = row_for(day, game or f"g-{day}-{player}", player=player,
                      status=status, discipline=discipline, tf=tf, ff=ff,
                      minutes=minutes, pts=pts)
        if "disciplineVerified" not in row:
            row["disciplineVerified"] = bool(discipline)
        return mf.build_outcome_record(row)

    def test_score_outcome_requires_authoritative_shared_evidence(self):
        weights = SELECTED_WEIGHTS
        verified = self._make_outcome("2026-12-01")
        self.assertEqual(mf.score_outcome(verified, weights), 25.1)
        self.assertTrue(mf.outcome_authoritative(verified, weights))
        for tf, ff in ((0, 0), (1, 1)):
            provisional = self._make_outcome("2026-12-02", discipline=False, tf=tf, ff=ff)
            self.assertIsNone(mf.score_outcome(provisional, weights))
            self.assertTrue(mf.outcome_provisional(provisional, weights))
            self.assertFalse(mf.outcome_authoritative(provisional, weights))
            self.assertEqual(
                mf.score_outcome(provisional, ZERO_DISCIPLINE_WEIGHTS), 26.6)
            summary, _classification = mf.outcome_evidence_summary(
                provisional, weights)
            self.assertEqual(summary["gradeAvailability"],
                             "provisional_summary_only")
            self.assertEqual(
                summary["provisionalFpts"],
                model.score(row_for("2026-12-02", "g2", discipline=False,
                                    tf=tf, ff=ff), weights))
            self.assertIsNone(summary["authoritativeFpts"])
        dnp = self._make_outcome("2026-12-03", status="dnp", minutes=0)
        self.assertEqual(dnp["resultState"], "verified_dnp")
        self.assertIsNone(mf.score_outcome(dnp, weights))
        unknown = self._make_outcome("2026-12-04", status="unrecognized", minutes=0)
        self.assertEqual(unknown["resultState"], "unknown_incomplete")
        self.assertIsNone(mf.score_outcome(unknown, weights))
        corrupt = self._make_outcome("2026-12-05", status="dnp", minutes=30)
        self.assertEqual(corrupt["resultState"], "corrupt_contradictory")
        self.assertIsNone(mf.score_outcome(corrupt, weights))
        # Zero-discipline authoritative classification never requires the
        # discipline flag, and verified discipline flag makes the selected
        # weights authoritative even with nonzero tf/ff.
        self.assertEqual(
            mf.outcome_evidence_summary(verified, ZERO_DISCIPLINE_WEIGHTS)[0][
                "gradeAvailability"], "authoritative")

    def test_training_snapshot_and_thresholds_exclude_unverified_diagnostic(self):
        outcomes = {}
        rows = []
        for index, (day, kwargs) in enumerate((
                ("2026-10-02", {}),
                ("2026-10-03", {"discipline": False, "tf": 0, "ff": 0}),
                ("2026-10-04", {"discipline": False, "tf": 1, "ff": 1}),
                ("2026-10-05", {"status": "dnp", "minutes": 0}),
                ("2026-10-06", {"status": "unrecognized", "minutes": 0}),
                ("2026-10-07", {"status": "dnp", "minutes": 30}))):
            row = row_for(day, f"g{index}", discipline=kwargs.get("discipline", True),
                          tf=kwargs.get("tf", 1), ff=kwargs.get("ff", 1),
                          status=kwargs.get("status", "played"),
                          minutes=kwargs.get("minutes", 32.5))
            row["known_from"] = (date.fromisoformat(day) + timedelta(days=1)).isoformat() + "T12:00:00+00:00"
            rows.append(row)
            outcomes[mf.outcome_id(day, row["game"], row["player"])] = (
                mf.build_outcome_record(row))
        snapshot = mf.build_training_label_snapshot(
            mf._c25_engineering_sqlite_fixture_store(rows),
            fit_cutoff="2026-10-20T00:00:00+00:00",
            scoring_weights=SELECTED_WEIGHTS)
        included = set(snapshot["trainingOutcomeIds"])
        self.assertEqual(len(included), 1)
        excluded = outcomes[mf.outcome_id("2026-10-02", "g0", "p1")]
        self.assertIn(excluded["outcomeId"], included)
        prov = snapshot["provisionalScoringCohort"]
        self.assertFalse(prov["authoritative"])
        self.assertTrue(prov["diagnosticOnly"])
        self.assertEqual(prov["outcomeCount"], 2)
        self.assertEqual(set(prov["outcomeIds"]), {
            mf.outcome_id("2026-10-03", "g1", "p1"),
            mf.outcome_id("2026-10-04", "g2", "p1")})
        self.assertGreaterEqual(snapshot["counts"].get(
            "provisionalUnverifiedDisciplineExcluded", 0), 2)
        # Zero-discipline scoring weights admit the unverified discipline rows
        # to authoritative training labels while DNP/unknown/corrupt remain out.
        zero_snapshot = mf.build_training_label_snapshot(
            mf._c25_engineering_sqlite_fixture_store(rows),
            fit_cutoff="2026-10-20T00:00:00+00:00",
            scoring_weights=ZERO_DISCIPLINE_WEIGHTS)
        self.assertEqual(len(zero_snapshot["trainingOutcomeIds"]), 3)
        self.assertEqual(zero_snapshot["provisionalScoringCohort"]["outcomeCount"], 0)
        # Threshold freeze excludes provisional/unverified rows.
        frozen = mr.freeze_thresholds(
            outcomes, scoring_weights=SELECTED_WEIGHTS)
        self.assertEqual(frozen["sourceOutcomeCount"], 1)
        self.assertEqual(frozen["provisionalOutcomeCount"], 2)
        self.assertGreater(frozen["excludedOutcomeCount"], 0)
        self.assertIsNotNone(frozen["provisionalDiagnosticThresholds"])
        zero_frozen = mr.freeze_thresholds(
            outcomes, scoring_weights=ZERO_DISCIPLINE_WEIGHTS)
        self.assertEqual(zero_frozen["sourceOutcomeCount"], 3)
        self.assertEqual(zero_frozen["provisionalOutcomeCount"], 0)
        # Direct training-array collection excludes unverified discipline.
        from . import ml_direct as md
        cases = [ml_replay_tests.make_case(
            day, "p1", f"g{index}", split="training",
            scoring_version=model.scoring_version(SELECTED_WEIGHTS))
            for index, day in enumerate(("2026-10-02", "2026-10-03"))]
        x, y, weights_arr, summary = md._collect_training_arrays(
            cases, outcomes, scoring_weights=SELECTED_WEIGHTS)
        self.assertEqual(len(y), 1)
        self.assertEqual(
            summary["excludedCounts"].get("provisional_unverified_discipline"), 1)
        zero_cases = [dict(case, scoringVersion=None, scoringWeights=None)
                      for case in cases]
        x0, y0, _w0, _s0 = md._collect_training_arrays(
            zero_cases, outcomes, scoring_weights=ZERO_DISCIPLINE_WEIGHTS)
        self.assertEqual(len(y0), 2)

    def test_run_replay_excludes_unverified_and_exposes_diagnostic_cohorts(self):
        cases = []
        outcomes = {}
        for index, (day, kwargs) in enumerate((
                ("2027-01-10", {}),
                ("2027-01-11", {"discipline": False, "tf": 0, "ff": 0}),
                ("2027-01-12", {"discipline": False, "tf": 1, "ff": 1}))):
            pid = f"p{index}"
            game = f"g{index}"
            cases.append(ml_replay_tests.make_case(
                day, pid, game, split="reserved_diagnostic"))
            row = row_for(day, game, player=pid, tf=kwargs.get("tf", 1),
                          ff=kwargs.get("ff", 1),
                          discipline=kwargs.get("discipline", True))
            outcomes[mf.outcome_id(day, game, pid)] = mf.build_outcome_record(row)
        candidate = ml_replay_tests.make_candidate("direct", draw_value=10.0)
        result = mr.run_replay(
            candidate, cases=cases, outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=8, scoring_weights=SELECTED_WEIGHTS,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league=mr.PRIMARY_LEAGUE["leagueId"], fit=False,
            thresholds=[20.0], bootstrap_replicates=5, include_case_lists=True)
        counts = result["caseCounts"]
        self.assertEqual(counts["scoredPlayedCases"], 1)
        self.assertEqual(counts["outcomeExcludedProvisional"], 2)
        self.assertEqual(counts["outcomeExcludedUnverifiedRequiredDiscipline"], 2)
        self.assertEqual(counts["provisionalDiagnosticCases"], 2)
        self.assertEqual(result["provisionalSummary"]["outcomeCount"], 2)
        self.assertFalse(result["provisionalSummary"]["authoritative"])
        self.assertTrue(result["provisionalSummary"]["diagnosticOnly"])
        self.assertEqual(result["provisionalSummary"]["caseCount"], 2)
        diag = result["diagnosticCohorts"]["provisionalScoring"]
        self.assertEqual(diag["outcomeCount"], 2)
        self.assertFalse(diag["authoritative"])
        self.assertTrue(diag["diagnosticOnly"])
        self.assertEqual(result["outcomeEvidence"]["counts"],
                         {"verified_played": 3})
        self.assertEqual(result["outcomeEvidence"]["authoritativeOutcomeIds"],
                         [mf.outcome_id("2027-01-10", "g0", "p0")])
        self.assertEqual(len(result["outcomeEvidence"]["provisionalOutcomeIds"]), 2)
        # Zero-discipline weights score all three outcomes authoritatively.
        zero_result = mr.run_replay(
            candidate, cases=cases, outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=8, scoring_weights=ZERO_DISCIPLINE_WEIGHTS,
            scoring_version=model.scoring_version(ZERO_DISCIPLINE_WEIGHTS),
            league=mr.PRIMARY_LEAGUE["leagueId"], fit=False,
            thresholds=[20.0], bootstrap_replicates=5, include_case_lists=True)
        self.assertEqual(zero_result["caseCounts"]["scoredPlayedCases"], 3)
        self.assertEqual(zero_result["caseCounts"]["outcomeExcludedProvisional"], 0)
        self.assertEqual(zero_result["provisionalSummary"]["outcomeCount"], 0)

    def test_component_package_and_cohort_validation_flags_unverified_outcome(self):
        weights = SELECTED_WEIGHTS
        line = {
            "pts": 24, "fgm": 8, "fga": 17, "fg3m": 3, "fg3a": 8,
            "ftm": 5, "fta": 6, "oreb": 2, "dreb": 6, "ast": 7,
            "stl": 2, "blk": 1, "tov": 3, "pf": 2, "tf": 1, "ff": 1,
        }
        base_row = {
            "origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
            "gameId": "9001", "playerId": "8001", "outcomeLine": dict(line),
            "outcomeMinutes": 32.5, "trainingCutoff": "2027-01-01",
            "scoreDraws": [10.0, 20.0],
        }
        verified_bundle = me.make_synthetic_bundle(
            "A", [dict(base_row, disciplineVerified=True)],
            scoring_weights=weights)
        unverified_bundle = me.make_synthetic_bundle(
            "B", [dict(base_row, disciplineVerified=False)],
            scoring_weights=weights)
        cohort = me.build_cohort(
            [verified_bundle], scoring_weights=weights,
            scoring_version=model.scoring_version(weights),
            ensemble_kind="score_only")
        self.assertEqual(cohort["counts"]["eligiblePlayedCases"], 1)
        unverified_cohort = me.build_cohort(
            [unverified_bundle], scoring_weights=weights,
            scoring_version=model.scoring_version(weights),
            ensemble_kind="score_only")
        self.assertEqual(unverified_cohort["counts"]["eligiblePlayedCases"], 0)
        self.assertEqual(unverified_cohort["counts"]["provisionalUnverifiedCases"], 1)
        case = unverified_cohort["cases"][0]
        self.assertEqual(case["ineligibleReason"],
                         "provisional_unverified_discipline")
        self.assertIsNone(case["actual"])
        self.assertEqual(case["provisionalActual"], 25.1)
        self.assertEqual(case["gradeAvailability"], "provisional_summary_only")
        self.assertFalse(case["outcomeAuthoritative"])
        self.assertEqual(unverified_cohort["provisionalSummary"]["caseCount"], 1)
        # Zero-discipline weights accept the same unverified outcome.
        zero_bundle = me.make_synthetic_bundle(
            "B", [dict(base_row, disciplineVerified=False)],
            scoring_weights=ZERO_DISCIPLINE_WEIGHTS)
        zero_cohort = me.build_cohort(
            [zero_bundle], scoring_weights=ZERO_DISCIPLINE_WEIGHTS,
            scoring_version=model.scoring_version(ZERO_DISCIPLINE_WEIGHTS),
            ensemble_kind="score_only")
        self.assertEqual(zero_cohort["counts"]["eligiblePlayedCases"], 1)
        # Chronological development cohort applies the same evidence check.
        cases = []
        outcomes = {}
        for index, discipline in enumerate((True, False)):
            day = f"2026-11-0{index + 1}"
            origin = f"2026-10-3{index}T12:00:00+00:00"
            game = f"gc{index}"
            player = f"pc{index}"
            oid = mf.outcome_id(day, game, player)
            cases.append({
                "caseId": f"case-{index}", "outcomeId": oid,
                "gameId": game, "playerId": player, "origin": origin,
                "targetDate": day, "originLeadOffsetDays": 1,
                "caseWeight": 1.0, "split": "development",
                "coverage": {"usableForPlayedModeling": True,
                             "statusOverride": False},
            })
            outcomes[oid] = mf.build_outcome_record(
                row_for(day, game, player=player, discipline=discipline))
        cohort = mcr.select_chronological_cohort(
            cases, outcomes, scoring_weights=SELECTED_WEIGHTS,
            date_count=2, cap_per_date=2)
        self.assertEqual(len(cohort["cases"]), 1)
        self.assertEqual(cohort["meta"]["exclusionCounts"].get(
            "unverified_required_discipline"), 1)
        self.assertEqual(cohort["meta"]["provisionalScoringCohort"]["outcomeCount"], 1)
        self.assertFalse(cohort["meta"]["provisionalScoringCohort"]["authoritative"])
        self.assertEqual(len(mcr.select_chronological_cohort(
            cases, outcomes, scoring_weights=ZERO_DISCIPLINE_WEIGHTS,
            date_count=2, cap_per_date=2)["cases"]), 2)


if __name__ == "__main__":
    unittest.main()
