"""C16a acceptance tests: verified form/weekly replay labels and frozen sets.

All databases, schedules, rows and expected values in this module are
synthetic contract fixtures only; they are explicitly diagnostic and never
count as real evidence, release gates, OOF folds, coverage or activation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np

from . import (final_coverage as fc, form_replay as fr, game_sets, grading_evidence,
               readiness, replay_origin, replay_targets as rt, service,
               test_grading_consumers as tgc, weekly, weekly_validation as wv)
from .context import TeamHistory
from .service import _save_appearances, connect, pack
from .test_form_replay import (_artifacts, _origin, _played_row, _rows_for,
                               _save_final, _schedule, _scheduled_game,
                               AUDIT_WEIGHTS, LEAGUE, OPP_NUMERIC, ROSTER,
                               TEAM_NUMERIC, WEIGHTS)
from .test_projections import lock_save_snapshot, lock_snapshot

FIXTURE_PATH = (Path(__file__).with_name("fixtures") / "c16a"
                / "c16a_form_weekly_replay_fixture.json")
TF_WEIGHTS = {"pts": 1.0, "tf": -0.5, "ff": -1.0}
ZERO_DISCIPLINE_WEIGHTS = {"pts": 1.0, "tf": 0.0, "ff": 0.0}


def _fixture():
    return json.loads(FIXTURE_PATH.read_text())


def _full_row(day, game, *, player="p1", team=TEAM_NUMERIC,
              opponent=OPP_NUMERIC, pts=24, minutes=30.0, status="played",
              discipline=True, tf=1, ff=1, known=None, complete=True):
    row = {
        "game": game, "player": player, "date": day, "team": str(team),
        "opponent": str(opponent), "status": status,
        "min": minutes if status == "played" else 0,
    }
    if status == "played" and complete:
        # C18 profile donors require a coherent box-score points identity
        # (2*FGM + 3PM + FTM == PTS).  Construct coherent counts for the
        # requested synthetic point total while preserving the test's
        # requested FPTS arithmetic.
        int_pts = max(0, int(pts))
        ftm = min(6, int_pts)
        if (int_pts - ftm) % 2 != 0:
            ftm -= 1
        int_pts = max(int_pts, ftm)
        fgm = max(0, (int_pts - ftm) // 2)
        row.update({
            "pts": int_pts, "fgm": fgm, "fga": fgm,
            "fg3m": 0, "fg3a": 0, "ftm": ftm, "fta": 6,
            "oreb": 2, "dreb": 6, "ast": 7,
            "stl": 2, "blk": 1, "tov": 3, "pf": 2, "tf": tf, "ff": ff,
            "disciplineVerified": bool(discipline),
        })
    elif status == "played":
        row.update({"pts": pts, "tf": tf, "ff": ff,
                    "disciplineVerified": bool(discipline)})
    else:
        row.update({"pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
                    "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
                    "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": 0, "ff": 0})
    if known is not None:
        row["_known_from"] = known
    return row


def _snapshot(db, *, weights=TF_WEIGHTS, issued="2026-12-10T12:00:00+00:00"):
    snapshot = lock_snapshot(
        issued, {"p1": []}, league=LEAGUE, roster=ROSTER,
        model="c16a-test-model", scoring="c16a-test-scoring",
        weights=dict(weights))
    lock_save_snapshot(db, issued, snapshot, league=LEAGUE, roster=ROSTER)


def _week_evidence(week_start="2026-12-07", prior=None):
    origin = replay_origin.origin_for_day(week_start)
    rows = prior if prior is not None else _rows_for(
        "p1", count=8, start=date(2026, 9, 1))
    return {
        "origin": origin,
        "knownDateBound": origin,
        "histories": {"p1": rows},
        "teamAbbrById": {TEAM_NUMERIC: "DEN"},
        "teamDomain": [TEAM_NUMERIC],
    }


def _fake_identity(_evidence, *, player_id, game_id, target_date):
    return {
        "version": replay_origin.ORIGIN_IDENTITY_VERSION,
        "playerId": player_id, "gameId": game_id,
        "targetDate": target_date,
        "origin": "2026-12-07T12:00:00+00:00",
        "team": TEAM_NUMERIC, "opponent": OPP_NUMERIC, "homeAway": 1,
        "confirmed": True, "scheduleAuthoritative": True,
        "scheduledTipoff": f"{target_date}T23:00:00+00:00",
        "reasons": [],
    }


def _patched_evaluation(forecasts):
    return (
        mock.patch.object(wv.replay_origin, "resolve_origin_identity",
                          side_effect=_fake_identity),
        mock.patch.object(wv.replay_origin, "resolve_grading_target",
                          return_value={"usable": True}),
        mock.patch.object(wv.replay_origin, "production_forecast",
                          side_effect=lambda _e, *, player_id, game, **kwargs:
                          forecasts[game["id"]]),
    )


class ReplayTargetAdapterTest(unittest.TestCase):
    def test_provisional_score_rejected_and_fixture_marker_keeps_diagnostics(self):
        fixture = _fixture()
        weights = fixture["scoring"]["weights"]
        provisional = fixture["rows"]["provisionalPlayed"]
        verified = fixture["rows"]["verifiedPlayed"]
        self.assertIsNone(fr._score_row(provisional, weights))
        self.assertEqual(fr._score_row(verified, weights), 22.5)
        self.assertEqual(fr._score_row(tgc.row_for("2026-12-08", "g1",
                                                   discipline=False), weights),
                         None)
        label = rt.resolve_target_label(
            source_row=provisional, scoring_weights=weights,
            grade_cutoff=fixture["cutoffs"]["exact"],
            prediction_origin="2026-12-08T00:00:00+00:00")
        self.assertEqual(label["labelStatus"], rt.LABEL_PROVISIONAL)
        self.assertEqual(label["labelEligibility"], rt.ELIGIBILITY_PROVISIONAL)
        self.assertFalse(label["authoritative"])
        self.assertTrue(label["diagnosticOnly"])
        self.assertTrue(label["provisional"])
        self.assertEqual(label["provisionalFpts"], 22.5)
        self.assertEqual(label["diagnosticValue"], 22.5)
        self.assertIsNone(label["labelValue"])
        self.assertEqual(label["evidenceKind"], "contract_fixture")
        self.assertIn("FIXTURE_DIAGNOSTIC_ONLY", label["approximationLabels"])
        summary = rt.summarize_labels([label])
        self.assertEqual(summary["counts"], {"provisional": 1})
        self.assertEqual(summary["provisionalValues"]["sampleValues"], [22.5])
        self.assertEqual(summary["authoritativeCount"], 0)
        self.assertTrue(label["outcomeId"].startswith("out:"))

        verified_label = rt.resolve_target_label(
            source_row=verified, scoring_weights=weights,
            grade_cutoff=fixture["cutoffs"]["exact"],
            prediction_origin="2026-12-08T00:00:00+00:00")
        self.assertEqual(verified_label["labelStatus"],
                         rt.LABEL_LEGACY_DIAGNOSTIC)
        self.assertEqual(verified_label["labelEligibility"],
                         rt.ELIGIBILITY_FIXTURE)
        self.assertFalse(verified_label["authoritative"])
        self.assertTrue(verified_label["diagnosticOnly"])
        self.assertEqual(verified_label["diagnosticValue"], 22.5)
        self.assertEqual(verified_label["fixtureMarker"],
                         "contractFixtureOnly")

        dnp = rt.resolve_target_label(
            source_row=fixture["rows"]["dnp"], scoring_weights=weights,
            grade_cutoff=fixture["cutoffs"]["afterKnown"],
            prediction_origin="2026-12-07T00:00:00+00:00")
        self.assertEqual(dnp["labelStatus"], rt.LABEL_EXCLUDED_NONAPPEARANCE)
        self.assertFalse(dnp["authoritative"])
        self.assertIsNone(dnp["labelValue"])

        incomplete = rt.resolve_target_label(
            source_row=fixture["rows"]["incompletePlayed"],
            scoring_weights=weights,
            grade_cutoff=fixture["cutoffs"]["afterKnown"],
            prediction_origin="2026-12-08T00:00:00+00:00")
        self.assertEqual(incomplete["labelStatus"], rt.LABEL_PENDING)
        self.assertFalse(incomplete["authoritative"])
        self.assertIsNone(incomplete["diagnosticValue"])

    def test_exact_cutoff_equality_future_date_only_zero_discipline_and_completion(self):
        row = _full_row("2026-12-08", "g1", pts=24, tf=1, ff=1,
                        discipline=True,
                        known="2026-12-09T00:00:00+00:00")
        equal = rt.resolve_target_label(
            source_row=row, scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-09T00:00:00+00:00",
            prediction_origin="2026-12-08T00:00:00+00:00")
        self.assertEqual(equal["labelStatus"], rt.LABEL_AUTHORITATIVE)
        self.assertTrue(equal["authoritative"])
        self.assertEqual(equal["labelValue"], 22.5)
        self.assertEqual(equal["labelAvailableAt"],
                         "2026-12-09T00:00:00+00:00")
        self.assertEqual(equal["outcomeKnownAt"],
                         "2026-12-09T00:00:00+00:00")
        self.assertIsNone(equal["reason"])

        before = rt.resolve_target_label(
            source_row=row, scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-08T23:59:59.999999+00:00",
            prediction_origin="2026-12-08T00:00:00+00:00")
        self.assertEqual(before["labelStatus"], rt.LABEL_UNAVAILABLE)
        self.assertEqual(before["labelEligibility"], rt.ELIGIBILITY_FUTURE)
        self.assertIsNone(before["labelValue"])
        self.assertIsNone(before["diagnosticValue"])
        self.assertEqual(before["reason"], "LABEL_KNOWN_AFTER_GRADE_CUTOFF")

        date_only = rt.resolve_target_label(
            source_row=row, scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-09",
            prediction_origin="2026-12-08T00:00:00+00:00")
        self.assertEqual(date_only["labelStatus"], rt.LABEL_LEGACY_DIAGNOSTIC)
        self.assertFalse(date_only["authoritative"])
        self.assertEqual(date_only["diagnosticValue"], 22.5)
        self.assertIn("LEGACY_DATE_ONLY_GRADE_CUTOFF",
                      date_only["approximationLabels"])

        # Nonzero tf/ff with unverified discipline is provisional diagnostic;
        # zero discipline weights do not require discipline evidence.
        provisional = _full_row(
            "2026-12-08", "g1", pts=24, tf=1, ff=1, discipline=False,
            known="2026-12-09T00:00:00+00:00")
        self.assertEqual(rt.resolve_target_label(
            source_row=provisional, scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-09T00:00:00+00:00")["labelStatus"],
            rt.LABEL_PROVISIONAL)
        zero = rt.resolve_target_label(
            source_row=provisional, scoring_weights=ZERO_DISCIPLINE_WEIGHTS,
            grade_cutoff="2026-12-09T00:00:00+00:00")
        self.assertEqual(zero["labelStatus"], rt.LABEL_AUTHORITATIVE)
        self.assertTrue(zero["authoritative"])
        self.assertFalse(zero["disciplineRequired"])
        self.assertEqual(zero["labelValue"], 24.0)

        # Completion hook: pending before the verified final known instant,
        # eligible at exact equality.
        def completion_hook(game_id, player_id, as_of):
            cutoff = rt._parse_ts(as_of)
            final_known = rt._parse_ts("2026-12-09T06:00:00+00:00")
            if cutoff < final_known:
                return {"eligibleForGrading": False, "blockKind": "pending",
                        "completionState": "pending_completion",
                        "reason": "verified_completion_not_yet_observed",
                        "blocksScoring": True, "finalKnownFrom":
                        "2026-12-09T06:00:00+00:00"}
            return {"eligibleForGrading": True, "blockKind": "none",
                    "completionState": "complete", "reason": None,
                    "blocksScoring": False,
                    "finalKnownFrom": "2026-12-09T06:00:00+00:00"}

        blocked = rt.resolve_target_label(
            source_row=row, scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-09T05:59:59+00:00",
            completion_check=completion_hook)
        self.assertEqual(blocked["labelStatus"], rt.LABEL_PENDING)
        self.assertEqual(blocked["labelEligibility"],
                         rt.ELIGIBILITY_PENDING_COMPLETION)
        self.assertIsNone(blocked["labelValue"])
        allowed = rt.resolve_target_label(
            source_row=row, scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-09T06:00:00+00:00",
            completion_check=completion_hook)
        self.assertEqual(allowed["labelStatus"], rt.LABEL_AUTHORITATIVE)
        self.assertEqual(allowed["labelValue"], 22.5)

    def test_stable_outcome_identity_and_per_stat_outcome(self):
        row = _full_row("2026-12-08", "g1", pts=24, tf=1, ff=1,
                        discipline=True,
                        known="2026-12-09T00:00:00+00:00")
        first = rt.resolve_target_label(
            source_row=row, scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-09T00:00:00+00:00",
            prediction_origin="2026-12-08T00:00:00+00:00",
            case_id="case:g1")
        second = rt.resolve_target_label(
            source_row=copy.deepcopy(row), scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-09T00:00:00+00:00",
            prediction_origin="2026-12-08T00:00:00+00:00",
            case_id="case:g1")
        unrelated = rt.resolve_target_label(
            source_row=_full_row("2026-12-08", "g2", pts=30,
                                 known="2026-12-09T00:00:00+00:00"),
            scoring_weights=TF_WEIGHTS,
            grade_cutoff="2026-12-09T00:00:00+00:00",
            prediction_origin="2026-12-08T00:00:00+00:00",
            case_id="case:g2")
        self.assertEqual(first["outcomeId"], second["outcomeId"])
        self.assertEqual(first["outcomeIdentity"], second["outcomeIdentity"])
        self.assertNotEqual(first["outcomeId"], unrelated["outcomeId"])
        self.assertEqual(first["outcomeIdentity"]["gameId"], "g1")
        self.assertEqual(first["outcomeIdentity"]["revisionHash"],
                         first["labelRevisionHash"])
        per_stat = first["perStat"]
        self.assertIn("pts", per_stat["stats"])
        self.assertEqual(per_stat["stats"]["pts"]["value"], 24)
        self.assertEqual(per_stat["stats"]["min"]["value"], 30.0)
        self.assertTrue(per_stat["countsValid"])
        self.assertEqual(first["labelContractVersion"],
                         "c16-replay-target-label-1")

    def test_c09_final_completion_cutoff_blocks_and_allows_at_equality(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "c09_cutoff.db")
            try:
                appearance = _full_row(
                    "2026-12-01", "g1", player="p2", team="teamB",
                    opponent="teamA", pts=12, tf=0, ff=0, discipline=True,
                    known="2026-12-02T10:00:00+00:00")
                _save_appearances(db, [appearance],
                                  "2026-12-02T10:00:00+00:00")

                def archive(player, team, opponent, pts):
                    return {
                        "game": "g1", "player": player, "date": "2026-12-01",
                        "team": team, "opponent": opponent, "min": 30.0,
                        "status": "played", "statusSource": "player_game_logs",
                        "statusRaw": "played", "pts": pts, "fgm": 4,
                        "fga": 8, "fg3m": 1, "fg3a": 3, "ftm": 1, "fta": 2,
                        "oreb": 1, "dreb": 2, "ast": 2, "stl": 1, "blk": 0,
                        "tov": 1, "pf": 2, "tf": 0, "ff": 0}

                fc.record_archive_success(
                    db, season=2027,
                    rows=[archive("p1", "teamA", "teamB", 10),
                          archive("p2", "teamB", "teamA", 12)],
                    team_rows=[], closing_evidence=[],
                    now=datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc),
                    available_partitions=["player_game_logs", "team_game_logs"],
                    required_partitions=["player_game_logs", "team_game_logs"],
                    missing_partitions=[])
                blocked = rt.resolve_target_label(
                    db=db, game_id="g1", player_id="p2", target_date="2026-12-01",
                    scoring_weights=TF_WEIGHTS,
                    grade_cutoff="2026-12-03T09:59:59+00:00",
                    prediction_origin="2026-12-01T00:00:00+00:00")
                self.assertEqual(blocked["labelStatus"], rt.LABEL_PENDING)
                self.assertEqual(blocked["labelEligibility"],
                                 rt.ELIGIBILITY_PENDING_COMPLETION)
                self.assertEqual(
                    blocked["completionCheck"]["completionState"],
                    "pending_completion")
                self.assertEqual(
                    blocked["completionCheck"]["reason"],
                    "verified_completion_not_yet_observed")
                self.assertIsNone(blocked["labelValue"])
                allowed = rt.resolve_target_label(
                    db=db, game_id="g1", player_id="p2", target_date="2026-12-01",
                    scoring_weights=TF_WEIGHTS,
                    grade_cutoff="2026-12-03T10:00:00+00:00",
                    prediction_origin="2026-12-01T00:00:00+00:00")
                self.assertEqual(allowed["labelStatus"], rt.LABEL_AUTHORITATIVE)
                self.assertEqual(allowed["completionCheck"]["completionState"],
                                 "complete")
                self.assertIsNotNone(allowed["labelValue"])
            finally:
                db.close()

    def test_c09_resolve_grading_evidence_at_bridge(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "c09_bridge.db")
            try:
                row = _full_row(
                    "2026-12-08", "g1", pts=24, tf=1, ff=1, discipline=True,
                    known="2026-12-09T00:00:00+00:00")
                classification = grading_evidence.classify(
                    row, scoring_weights=TF_WEIGHTS, source="appearance")
                appearance = {
                    "status": "available", "gameId": "g1", "present": True,
                    "corrupt": False, "knownFrom": "2026-12-09T00:00:00+00:00",
                    "knownUntil": None, "revisionId": "rev-c09-bridge",
                    "bodySha256": "hash-c09-bridge", "rawBodySha256": None,
                    "date": "2026-12-08", "source": "appearance_revisions",
                    "verified": True, "legacyBlank": False, "backdated": False,
                    "current": True, "resolutionStatus": "available",
                    "resolutionReason": None, "futureUnknown": False,
                    "expired": False, "missing": False, "firstKnownFrom": None,
                    "record": row,
                }
                completion = {
                    "checked": True, "present": True, "verifiedFinal": True,
                    "blocksScoring": False, "reason": None,
                    "completionState": "complete", "blockKind": "none",
                    "eligibleForGrading": True,
                    "finalKnownFrom": "2026-12-09T00:00:00+00:00",
                    "finalRevision": "final-rev-1",
                    "stateRevision": "state-rev-1",
                }
                selection = {
                    "matchedGameId": "g1", "appearance": appearance,
                    "gradingAllowed": True, "blockKind": "none",
                    "reason": None, "completionState": "complete",
                    "completion": completion,
                    "verifiedCompletion": completion,
                    "classification": classification,
                    "evidence": grading_evidence.evidence_summary(
                        classification),
                    "mismatch": None,
                }
                with mock.patch.object(
                        rt.final_resolution, "resolve_grading_evidence_at",
                        return_value=selection, create=True):
                    label = rt.resolve_target_label(
                        db=db, game_id="g1", player_id="p1",
                        target_date="2026-12-08",
                        scoring_weights=TF_WEIGHTS,
                        grade_cutoff="2026-12-09T00:00:00+00:00",
                        prediction_origin="2026-12-08T00:00:00+00:00")
                self.assertEqual(label["labelStatus"], rt.LABEL_AUTHORITATIVE)
                self.assertTrue(label["authoritative"])
                self.assertEqual(label["labelRevisionId"], "rev-c09-bridge")
                self.assertEqual(label["labelRevisionHash"], "hash-c09-bridge")
                self.assertEqual(label["labelValue"], 22.5)
                self.assertEqual(
                    label["completionCheck"]["completionState"], "complete")

                blocked_selection = {
                    **selection, "gradingAllowed": False,
                    "blockKind": "pending",
                    "reason": "verified_final_missing_player_status",
                    "completionState": "pending_player_coverage",
                    "verifiedCompletion": {
                        **completion, "completionState":
                        "pending_player_coverage", "blocksScoring": True,
                        "reason": "verified_final_missing_player_status",
                    },
                }
                blocked_selection.pop("classification", None)
                with mock.patch.object(
                        rt.final_resolution, "resolve_grading_evidence_at",
                        return_value=blocked_selection, create=True):
                    blocked = rt.resolve_target_label(
                        db=db, game_id="g1", player_id="p1",
                        target_date="2026-12-08",
                        scoring_weights=TF_WEIGHTS,
                        grade_cutoff="2026-12-09T00:00:00+00:00")
                self.assertEqual(blocked["labelStatus"], rt.LABEL_PENDING)
                self.assertEqual(blocked["labelEligibility"],
                                 rt.ELIGIBILITY_PENDING_COMPLETION)
                self.assertEqual(blocked["completionCheck"]["blockKind"],
                                 "pending")
                self.assertIsNone(blocked["labelValue"])
            finally:
                db.close()

    def test_make_opportunity_fixed_pregame_identity_and_fixture_marker(self):
        base = dict(
            case_id="pg:p1:g1:2026-12-08:2026-12-08T00:00:00+00:00:sv",
            scope="player_game", player_id="p1", target_date="2026-12-08",
            prediction_origin="2026-12-08T00:00:00+00:00", league=LEAGUE,
            team="DEN", opponent="LAL", home="DEN", away="LAL", game_id="g1",
            game_ids=["g1"], week=8,
            tipoff="2026-12-08T23:00:00+00:00",
            opportunity_source="pregame_origin_schedule_roster_revision",
            opportunity_evidence={"scheduleRevisionId": "sched-1"},
            authoritative=True, diagnostic_only=False,
            requested_game_ids=["g1"], eligible_game_ids=["g1"],
            schedule_verified=True)
        first = rt.make_opportunity(**base)
        second = rt.make_opportunity(**copy.deepcopy(base))
        self.assertEqual(first["opportunityId"], second["opportunityId"])
        self.assertTrue(first["fixedPregame"])
        self.assertTrue(first["authoritative"])
        self.assertFalse(first["diagnosticOnly"])
        self.assertEqual(first["requestedGameIds"], ["g1"])
        changed = rt.make_opportunity(**{**base, "game_ids": ["g1", "g2"],
                                         "game_id": None,
                                         "requested_game_ids": ["g1", "g2"]})
        self.assertNotEqual(first["opportunityId"], changed["opportunityId"])
        marked = rt.make_opportunity(
            **{**base, "fixture_marker": "syntheticOnly",
               "authoritative": True, "diagnostic_only": False})
        self.assertFalse(marked["authoritative"])
        self.assertTrue(marked["diagnosticOnly"])
        self.assertIn("FIXTURE_DIAGNOSTIC_ONLY",
                      marked["approximationLabels"])


class FormReplayEligibilityTest(unittest.TestCase):
    def test_frozen_thresholds_only_eligible_training_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "thresholds.db")
            try:
                _snapshot(db)
                rows = []
                for index in range(10):
                    row = _full_row(
                        f"2026-09-{index + 1:02d}", f"train-{index}",
                        pts=10 + index, tf=0, ff=0, discipline=True,
                        known=f"2026-09-{index + 2:02d}T05:00:00+00:00")
                    rows.append(row)
                provisional = _full_row(
                    "2026-09-20", "train-prov", pts=100, tf=0, ff=0,
                    discipline=False, known="2026-09-21T05:00:00+00:00")
                dnp = _full_row(
                    "2026-09-21", "train-dnp", status="dnp",
                    known="2026-09-22T05:00:00+00:00")
                _save_appearances(
                    db, rows + [provisional, dnp], "2026-09-25T00:00:00+00:00")
                # Saving separately keeps each known_from observation real.
                db.execute("DELETE FROM appearances")
                db.execute("DELETE FROM appearance_revisions")
                db.execute("DELETE FROM source_revision_meta")
                db.execute("DELETE FROM appearance_coverage")
                for row in rows:
                    _save_appearances(db, [row], row["_known_from"])
                _save_appearances(db, [provisional], provisional["_known_from"])
                _save_appearances(db, [dnp], dnp["_known_from"])
                thresholds, meta = fr.frozen_thresholds(
                    db, TF_WEIGHTS, through="2026-10-01",
                    grade_cutoff="2026-09-25T00:00:00+00:00")
                self.assertEqual(meta["trainingGames"], 10)
                self.assertLess(max(meta["grid"]), 22.0)
                self.assertNotIn(100.0, thresholds)
                self.assertEqual(
                    meta["diagnosticSummary"]["statusCounts"],
                    {"authoritative": 10, "excluded_nonappearance": 1,
                     "provisional": 1})
                self.assertEqual(
                    meta["diagnosticSummary"]["provisionalSampleValues"],
                    [100.0])
                self.assertIsNone(fr._score_row(provisional, TF_WEIGHTS))
                diag = fr._score_row_diagnostic(provisional, TF_WEIGHTS)
                self.assertEqual(diag["labelStatus"], rt.LABEL_PROVISIONAL)
                self.assertEqual(diag["diagnosticValue"], 100.0)
            finally:
                db.close()

    def test_holdout_readiness_zero_authoritative_with_provisional_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "holdout.db")
            try:
                _snapshot(db, issued="2026-12-22T00:00:00+00:00")
                provisional = _full_row(
                    "2026-12-20", "hold-1", pts=24, tf=1, ff=1,
                    discipline=False,
                    known="2026-12-21T05:00:00+00:00")
                _save_appearances(db, [provisional], provisional["_known_from"])
                cutoff = "2026-12-22T00:00:00+00:00"
                evidence = fr._holdout_outcome_evidence(
                    db, TF_WEIGHTS, grade_cutoff=cutoff)
                self.assertFalse(evidence["available"])
                self.assertEqual(evidence["playedOutcomeRows"], 0)
                self.assertEqual(evidence["authoritativeOutcomeRows"], 0)
                self.assertEqual(evidence["provisionalOutcomeRows"], 1)
                self.assertEqual(
                    evidence["diagnosticSampleValues"]["provisional"], [22.5])
                self.assertEqual(evidence["reason"],
                                 "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW")
                held = readiness.form_holdout_evidence(db, TF_WEIGHTS)
                self.assertFalse(held["available"])
                self.assertEqual(held["playedOutcomeRows"], 0)
                self.assertEqual(held["provisionalOutcomeRows"], 1)

                authoritative = _full_row(
                    "2026-12-21", "hold-2", pts=24, tf=1, ff=1,
                    discipline=True,
                    known="2026-12-22T05:00:00+00:00")
                _save_appearances(
                    db, [authoritative], authoritative["_known_from"])
                cutoff = "2026-12-23T00:00:00+00:00"
                evidence = fr._holdout_outcome_evidence(
                    db, TF_WEIGHTS, grade_cutoff=cutoff)
                self.assertTrue(evidence["available"])
                self.assertEqual(evidence["playedOutcomeRows"], 1)
                self.assertEqual(evidence["authoritativeOutcomeRows"], 1)
                self.assertEqual(evidence["provisionalOutcomeRows"], 1)
            finally:
                db.close()

    def _fixture_schedule_case(self, *, schedule_override=None, final_rows=()):
        g1, teams = _scheduled_game("g1", day="2026-12-08", week=8,
                                    tipoff="2026-12-08T23:00:00+00:00")
        g2, _ = _scheduled_game("g2", day="2026-12-09", week=8,
                                tipoff="2026-12-09T23:00:00+00:00")
        schedule = _schedule([g1, g2], teams=teams,
                             week_starts={8: date(2026, 12, 7)})
        if schedule_override:
            schedule = schedule_override(schedule)
        prior = _rows_for("p1", count=8, start=date(2026, 9, 1))

        def builder(target_date, issue_time):
            return _origin(histories={"p1": prior},
                           target_date=str(target_date))

        return schedule, builder, prior

    def test_build_game_cases_pregame_sets_fixed_when_final_removed_or_dnp(self):
        cutoff = "2026-12-10T12:00:00+00:00"
        known = "2026-12-10T00:00:00+00:00"
        g1_row = _full_row("2026-12-08", "g1", pts=24, tf=1, ff=1,
                           discipline=True, known=known)
        g2_row = _full_row("2026-12-09", "g2", pts=30, tf=1, ff=1,
                           discipline=True, known=known)

        def run(final_rows):
            with tempfile.TemporaryDirectory() as tmp:
                db = connect(Path(tmp) / "form_cases.db")
                try:
                    _snapshot(db, issued=cutoff)
                    for row in final_rows:
                        _save_appearances(db, [row], row["_known_from"])
                    schedule, builder, _prior = self._fixture_schedule_case(
                        final_rows=final_rows)
                    return fr.build_game_cases(
                        db, schedule=schedule, origin_builder=builder,
                        weights=TF_WEIGHTS, league=LEAGUE, scoring_version="sv",
                        start="2026-12-08", end="2026-12-09",
                        max_per_date=10, origin_cache={},
                        grade_cutoff=cutoff)
                finally:
                    db.close()

        both = run([g1_row, g2_row])
        self.assertEqual(len(both["opportunities"]), 2)
        self.assertEqual(len(both["authoritativeCases"]), 2)
        first_ids = sorted(opp["opportunityId"]
                           for opp in both["opportunities"])
        first_by_case = {
            opp["caseId"]: opp["requestedGameIds"]
            for opp in both["opportunities"]}
        first_digests = {
            case["caseId"]: case["forecastDigest"] for case in both["cases"]}
        first_authoritative = sorted(
            case["caseId"] for case in both["authoritativeCases"])
        self.assertEqual(len(first_authoritative), 2)

        missing_g2 = run([g1_row])
        self.assertEqual(
            sorted(opp["opportunityId"] for opp in missing_g2["opportunities"]),
            first_ids)
        self.assertEqual(
            {opp["caseId"]: opp["requestedGameIds"]
             for opp in missing_g2["opportunities"]},
            first_by_case)
        self.assertEqual(len(missing_g2["authoritativeCases"]), 1)
        g1_case = missing_g2["authoritativeCases"][0]
        self.assertEqual(g1_case["forecastDigest"],
                         first_digests[g1_case["caseId"]])
        g2_pending = [row for row in missing_g2["pending"]
                      if row["gameId"] == "g2"][0]
        self.assertEqual(g2_pending["reason"], "missing_final")
        self.assertEqual(g2_pending["labelStatus"], rt.LABEL_PENDING)
        self.assertEqual(g2_pending["diagnosticValue"], None)
        self.assertEqual(g2_pending["opportunity"]["requestedGameIds"], ["g2"])
        # The fixed forecast for g2 stays identical even without its final.
        expected_g2_case_id = fr.player_game_case_id(
            "p1", "g2", "2026-12-09", "2026-12-09T00:00:00+00:00", "sv")
        self.assertEqual(g2_pending["forecastDigest"][
            "g2"], first_digests[expected_g2_case_id])

        dnp_g2 = _full_row("2026-12-09", "g2", status="dnp", known=known)
        dnp = run([g1_row, dnp_g2])
        self.assertEqual(len(dnp["opportunities"]), 2)
        self.assertEqual(len(dnp["authoritativeCases"]), 1)
        g2_dnp = [row for row in dnp["pending"]
                  if row["gameId"] == "g2"][0]
        self.assertEqual(g2_dnp["reason"], "excluded_nonappearance")
        self.assertEqual(g2_dnp["labelStatus"],
                         rt.LABEL_EXCLUDED_NONAPPEARANCE)
        self.assertEqual(g2_dnp["forecastDigest"][
            "g2"], first_digests[expected_g2_case_id])

        def unverified(schedule):
            changed = copy.deepcopy(schedule)
            changed["resolution"] = {
                "grouping": "provisional_saved_schedule_week",
                "strictPointInTime": False,
                "approximations": ["SAVED_SCHEDULE_AFTER_ORIGIN"]}
            return changed

        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "form_unverified.db")
            try:
                _snapshot(db, issued=cutoff)
                _save_appearances(db, [g1_row], known)
                g1, teams = _scheduled_game(
                    "g1", day="2026-12-08", week=8,
                    tipoff="2026-12-08T23:00:00+00:00")
                schedule = _schedule(
                    [g1], teams=teams, week_starts={8: date(2026, 12, 7)})
                schedule = unverified(schedule)
                prior = _rows_for("p1", count=8, start=date(2026, 9, 1))

                def builder(target_date, issue_time):
                    return _origin(histories={"p1": prior},
                                   target_date=str(target_date))

                run_unverified = fr.build_game_cases(
                    db, schedule=schedule, origin_builder=builder,
                    weights=TF_WEIGHTS, league=LEAGUE, scoring_version="sv",
                    start="2026-12-08", end="2026-12-08", max_per_date=10,
                    origin_cache={}, grade_cutoff=cutoff)
                self.assertEqual(run_unverified["authoritativeCases"], [])
                self.assertEqual(len(run_unverified["cases"]), 1)
                self.assertFalse(run_unverified["cases"][0]["authoritative"])
                self.assertTrue(run_unverified["cases"][0]["diagnosticOnly"])
                self.assertFalse(
                    run_unverified["opportunities"][0]["authoritative"])
                self.assertTrue(
                    run_unverified["opportunities"][0]["diagnosticOnly"])
                self.assertIn("SAVED_SCHEDULE_AFTER_ORIGIN",
                              run_unverified["opportunities"][0][
                                  "approximationLabels"])
            finally:
                db.close()

    def test_fixture_marked_events_are_labelled_diagnostic_in_report(self):
        fixture = _fixture()
        schedule = fixture["schedule"]
        self.assertTrue(rt.is_fixture_marked(schedule))
        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "fixture_report.db")
            try:
                cutoff = "2026-12-10T12:00:00+00:00"
                _snapshot(db, issued=cutoff)
                final_row = _full_row(
                    "2026-12-08", "g1", pts=24, tf=1, ff=1,
                    discipline=True, known="2026-12-09T00:00:00+00:00")
                final_row.update({"syntheticOnly": True,
                                  "contractFixtureOnly": True,
                                  "diagnosticOnly": True,
                                  "notRealEvidence": True,
                                  "evidenceKind": "contract_fixture"})
                _save_appearances(db, [final_row], final_row["_known_from"])
                prior = _rows_for("p1", count=8, start=date(2026, 9, 1))
                fixture_marker = {
                    "syntheticOnly": True, "contractFixtureOnly": True,
                    "diagnosticOnly": True, "notRealEvidence": True,
                    "evidenceKind": "contract_fixture"}

                def builder(target_date, issue_time):
                    origin = _origin(histories={"p1": prior},
                                     target_date=str(target_date))
                    origin.update(fixture_marker)
                    origin["provenance"] = {
                        **origin.get("provenance", {}), **fixture_marker}
                    return origin

                report = fr.run_replay(
                    db, blocks=("retrospective_audit",), schedule=schedule,
                    origin_builder=builder, thresholds=[22.0],
                    grade_cutoff=cutoff)
                block = report["blocks"]["retrospective_not_untouched"]
                self.assertEqual(block["game"]["authoritativeN"], 0)
                self.assertGreaterEqual(
                    block["game"]["n"] + block["game"]["pendingOutcomeCount"],
                    1)
                self.assertEqual(block["weekly"]["authoritativeN"], 0)
                self.assertIn("FIXTURE_DIAGNOSTIC_ONLY",
                              block["game"]["opportunities"][
                                  "approximationLabelCounts"])
                self.assertEqual(
                    report["targetLabels"]["contractVersion"],
                    rt.REPLAY_TARGET_CONTRACT_VERSION)
                for entry in report["caseManifest"]:
                    self.assertFalse(entry["authoritative"])
                    self.assertTrue(entry["diagnosticOnly"])
                    self.assertIsNotNone(entry["fixtureMarker"])
                self.assertEqual(report["gate"]["outcome"],
                                 fr.OUTCOME_INSUFFICIENT)
            finally:
                db.close()

    def test_c08_injury_timing_at_origin_zero_rule_fixed_across_outcome(self):
        cutoff = "2026-12-10T12:00:00+00:00"
        known = "2026-12-10T00:00:00+00:00"
        injury = {
            "status": "Out",
            "rawStatus": "Out",
            "policyVersion": "pit-injury-replay-1",
            "editionId": "injury-edition-1",
            "publishedAt": "2026-12-07T12:00:00+00:00",
            "observedAt": "2026-12-07T12:00:00+00:00",
            "selectedAvailability": "2026-12-07T12:00:00+00:00",
            "source": "c08_synthetic_contract",
            "legacy": False,
        }
        g1, teams = _scheduled_game("g1", day="2026-12-08", week=8,
                                    tipoff="2026-12-08T23:00:00+00:00")
        schedule = _schedule([g1], teams=teams,
                             week_starts={8: date(2026, 12, 7)})
        prior = _rows_for("p1", count=8, start=date(2026, 9, 1))

        def run(final_row):
            with tempfile.TemporaryDirectory() as tmp:
                db = connect(Path(tmp) / "injury.db")
                try:
                    _snapshot(db, issued=cutoff)
                    _save_appearances(db, [final_row],
                                      final_row["_known_from"])
                    schedule_i = copy.deepcopy(schedule)
                    g1_i = copy.deepcopy(g1)
                    g1_i["verifiedTipoff"] = "2026-12-08T23:00:00+00:00"
                    schedule_i["games"] = [g1_i]
                    schedule_i["byId"] = {"g1": g1_i}

                    def builder(target_date, issue_time):
                        origin = _origin(
                            histories={"p1": prior},
                            target_date=str(target_date),
                            injuries={("g1", "p1"): copy.deepcopy(injury)})
                        origin["injuryEvidence"] = {
                            "policyVersion": "pit-injury-replay-1",
                            "strictPointInTime": True,
                            "authoritative": True,
                            "origin": issue_time,
                            "status": "available",
                        }
                        return origin

                    return fr.build_game_cases(
                        db, schedule=schedule_i, origin_builder=builder,
                        weights=TF_WEIGHTS, league=LEAGUE, scoring_version="sv",
                        start="2026-12-08", end="2026-12-08",
                        max_per_date=10, origin_cache={},
                        grade_cutoff=cutoff)
                finally:
                    db.close()

        played = _full_row("2026-12-08", "g1", pts=24, tf=1, ff=1,
                           discipline=True, known=known)
        result_played = run(played)
        self.assertEqual(len(result_played["authoritativeCases"]), 1)
        case = result_played["authoritativeCases"][0]
        self.assertEqual(case["arms"]["deployedProduction"]["forecastBasis"],
                         "official_status_zero")
        self.assertTrue(np.all(case["arms"]["deployedProduction"]["draws"] == 0))
        self.assertEqual(case["provenance"]["injuryAtOrigin"]["status"], "Out")
        self.assertEqual(
            case["provenance"]["injuryAtOrigin"]["editionId"],
            "injury-edition-1")
        self.assertTrue(case["provenance"]["statusConditioning"] == "injected")
        zero_digest = case["forecastDigest"]

        dnp = _full_row("2026-12-08", "g1", status="dnp", known=known)
        result_dnp = run(dnp)
        self.assertEqual(len(result_dnp["authoritativeCases"]), 0)
        pending = result_dnp["pending"][0]
        self.assertEqual(pending["reason"], "excluded_nonappearance")
        self.assertEqual(pending["forecastDigest"]["g1"], zero_digest)
        self.assertEqual(
            pending["opportunity"]["opportunityEvidence"].get(
                "teamSource"),
            "latest_prior_played_appearance_at_origin")


class WeeklyReplayEligibilityTest(unittest.TestCase):
    def _schedule_g1_g2(self, *, known_from="2026-09-01T00:00:00+00:00",
                        strict=True):
        g1, teams = _scheduled_game("g1", day="2026-12-08", week=8,
                                    tipoff="2026-12-08T23:00:00+00:00")
        g2, _ = _scheduled_game("g2", day="2026-12-09", week=8,
                                tipoff="2026-12-09T23:00:00+00:00")
        schedule = _schedule([g1, g2], teams=teams,
                             week_starts={8: date(2026, 12, 7)},
                             known_from=known_from)
        schedule["resolution"] = {
            "grouping": "test_origin_known_schedule",
            "strictPointInTime": bool(strict),
            "approximations": [] if strict else ["SAVED_SCHEDULE_AFTER_ORIGIN"],
        }
        return schedule

    def _case_and_evaluate(self, schedule, final_rows, *, cutoff, forecasts):
        evidence = _week_evidence()
        index = object()
        lookup = rt.label_lookup_from_rows(
            final_rows, scoring_weights=TF_WEIGHTS, grade_cutoff=cutoff)
        selected, stats = wv._candidate_cases(
            None, schedule, list(final_rows.values()), [8], index=index,
            week_evidence={8: evidence}, week_schedules={8: schedule},
            grade_cutoff=cutoff, label_resolver=lookup)
        case = selected[8][0]
        patches = _patched_evaluation(forecasts)
        with patches[0], patches[1], patches[2]:
            evaluated = wv._evaluate_case(
                case, schedule, TF_WEIGHTS, {}, TeamHistory([]), [22.0], {},
                evidence=evidence, index=index, grade_cutoff=cutoff,
                label_lookup=lookup.label)
        return case, stats[8], evaluated

    def test_weekly_pregame_opportunities_fixed_outcome_removal_dnp_incomplete(self):
        cutoff = "2026-12-10T12:00:00+00:00"
        known = "2026-12-09T23:00:00+00:00"
        g1 = _full_row("2026-12-08", "g1", pts=24, tf=1, ff=1,
                       discipline=True, known=known)
        g2 = _full_row("2026-12-09", "g2", pts=30, tf=1, ff=1,
                       discipline=True, known=known)
        forecasts = {
            "g1": {"forecastBasis": "assumes_playing",
                   "_draws": [10.0, 20.0, 20.0, 30.0]},
            "g2": {"forecastBasis": "assumes_playing",
                   "_draws": [20.0, 40.0]},
        }
        schedule = self._schedule_g1_g2()

        both_rows = {("g1", "p1"): g1, ("g2", "p1"): g2}
        case_auth, stats_auth, result_auth = self._case_and_evaluate(
            schedule, both_rows, cutoff=cutoff, forecasts=forecasts)
        self.assertEqual(case_auth["requestedGameIds"], ["g1", "g2"])
        self.assertEqual(
            case_auth["caseId"],
            replay_origin.case_id(
                replay_origin.origin_for_day("2026-12-07"), "2026-12-07",
                "p1", "g1"))
        self.assertTrue(result_auth["usable"])
        self.assertTrue(result_auth["authoritative"])
        self.assertFalse(result_auth["diagnosticOnly"])
        self.assertEqual(result_auth["requestedGameIds"], ["g1", "g2"])
        self.assertEqual(result_auth["selectedGameIds"], ["g1", "g2"])
        self.assertEqual(result_auth["selectedGames"], 2)
        self.assertEqual(result_auth["actualMaxFpts"], 28.5)
        self.assertEqual(
            result_auth["perGame"][0]["actualFpts"], 22.5)
        self.assertEqual(
            result_auth["perGame"][1]["actualFpts"], 28.5)
        self.assertTrue(all(
            label["labelStatus"] == rt.LABEL_AUTHORITATIVE
            for label in case_auth["targetLabels"].values()))
        digest_auth = result_auth["forecastDigest"]["perGameDrawSha256"]
        self.assertEqual(
            digest_auth["g1"],
            hashlib.sha256(np.asarray(forecasts["g1"]["_draws"],
                                      dtype=float).tobytes()).hexdigest())
        self.assertEqual(
            digest_auth["g2"],
            hashlib.sha256(np.asarray(forecasts["g2"]["_draws"],
                                      dtype=float).tobytes()).hexdigest())

        # Remove g2 final: opportunity membership and forecasts stay fixed;
        # only the outcome attachment changes to pending/missing.
        removed_case, removed_stats, removed = self._case_and_evaluate(
            schedule, {("g1", "p1"): g1}, cutoff=cutoff, forecasts=forecasts)
        self.assertEqual(removed_case["caseId"], case_auth["caseId"])
        self.assertEqual(removed_case["requestedGameIds"], ["g1", "g2"])
        self.assertEqual(removed_case["opportunity"]["opportunityId"],
                         case_auth["opportunity"]["opportunityId"])
        self.assertFalse(removed["usable"])
        self.assertEqual(removed["reason"], "pending_final")
        self.assertEqual(removed["requestedGameIds"], ["g1", "g2"])
        self.assertEqual(removed["forecastDigest"]["perGameDrawSha256"],
                         digest_auth)
        self.assertEqual(
            removed["targetLabels"]["g1"]["labelStatus"],
            rt.LABEL_AUTHORITATIVE)
        self.assertEqual(removed["targetLabels"]["g2"]["labelStatus"],
                         rt.LABEL_PENDING)
        self.assertEqual(
            removed["targetLabels"]["g2"]["labelEligibility"],
            "pending_missing_final")

        # Same scheduled set with g2 verified DNP.
        dnp_g2 = _full_row("2026-12-09", "g2", status="dnp", known=known)
        dnp_case, _, dnp_result = self._case_and_evaluate(
            schedule, {("g1", "p1"): g1, ("g2", "p1"): dnp_g2},
            cutoff=cutoff, forecasts=forecasts)
        self.assertEqual(dnp_case["requestedGameIds"], ["g1", "g2"])
        self.assertFalse(dnp_result["usable"])
        self.assertEqual(dnp_result["reason"], "selected_dnp_unverifiable")
        self.assertEqual(dnp_result["targetLabels"]["g2"]["labelStatus"],
                         rt.LABEL_EXCLUDED_NONAPPEARANCE)
        self.assertEqual(dnp_result["forecastDigest"]["perGameDrawSha256"],
                         digest_auth)

        # All DNP keeps the same fixed forecast set and strict exclusion.
        dnp_g1 = _full_row("2026-12-08", "g1", status="dnp", known=known)
        all_dnp_case, _, all_dnp = self._case_and_evaluate(
            schedule, {("g1", "p1"): dnp_g1, ("g2", "p1"): dnp_g2},
            cutoff=cutoff, forecasts=forecasts)
        self.assertEqual(all_dnp_case["requestedGameIds"], ["g1", "g2"])
        self.assertFalse(all_dnp["usable"])
        self.assertEqual(all_dnp["reason"], "selected_dnp_unverifiable")
        self.assertTrue(all(
            label["labelStatus"] == rt.LABEL_EXCLUDED_NONAPPEARANCE
            for label in all_dnp["targetLabels"].values()))
        self.assertEqual(all_dnp["forecastDigest"]["perGameDrawSha256"],
                         digest_auth)

        # Incomplete/provisional/scoring-unavailable final is pending/ambiguous.
        incomplete_g2 = _full_row(
            "2026-12-09", "g2", pts=30, tf=1, ff=1, discipline=True,
            known=known, complete=False)
        _, _, incomplete = self._case_and_evaluate(
            schedule, {("g1", "p1"): g1, ("g2", "p1"): incomplete_g2},
            cutoff=cutoff, forecasts=forecasts)
        self.assertFalse(incomplete["usable"])
        self.assertEqual(incomplete["reason"], "ambiguous_eligibility")
        self.assertEqual(incomplete["targetLabels"]["g2"]["labelStatus"],
                         rt.LABEL_PENDING)
        self.assertEqual(incomplete["forecastDigest"]["perGameDrawSha256"],
                         digest_auth)

        provisional_g2 = _full_row(
            "2026-12-09", "g2", pts=30, tf=1, ff=1, discipline=False,
            known=known)
        _, _, provisional_result = self._case_and_evaluate(
            schedule, {("g1", "p1"): g1, ("g2", "p1"): provisional_g2},
            cutoff=cutoff, forecasts=forecasts)
        self.assertFalse(provisional_result["usable"])
        self.assertEqual(provisional_result["reason"], "ambiguous_eligibility")
        self.assertEqual(provisional_result["provisionalGameIds"], ["g2"])
        self.assertEqual(provisional_result["diagnosticValues"]["g2"], 28.5)
        self.assertEqual(
            provisional_result["targetLabels"]["g2"]["labelStatus"],
            rt.LABEL_PROVISIONAL)
        self.assertEqual(
            provisional_result["targetLabels"]["g2"]["provisionalFpts"],
            28.5)
        self.assertEqual(
            provisional_result["forecastDigest"]["perGameDrawSha256"],
            digest_auth)
        missing, dnp, ambiguous, played = fr._weekly_grade_selected(
            ["g1", "g2"], {("g1", "p1"): g1, ("g2", "p1"): provisional_g2},
            "p1", TF_WEIGHTS, issue_time=case_auth["origin"],
            grade_cutoff=cutoff)
        self.assertEqual(ambiguous, ["g2"])
        self.assertEqual([gid for gid, _v, _r in played], ["g1"])

        # Actual later team: pregame forecast unchanged; outcome excluded.
        changed_team_g2 = _full_row(
            "2026-12-09", "g2", team="OTHER", pts=30, tf=1, ff=1,
            discipline=True, known=known)
        _, _, changed_team = self._case_and_evaluate(
            schedule, {("g1", "p1"): g1, ("g2", "p1"): changed_team_g2},
            cutoff=cutoff, forecasts=forecasts)
        self.assertFalse(changed_team["usable"])
        self.assertEqual(changed_team["reason"],
                         "team_changed_or_roster_unavailable")
        self.assertEqual(changed_team["forecastDigest"]["perGameDrawSha256"],
                         digest_auth)

    def test_weekly_changed_week_unverified_membership_and_diagnostic_cohort(self):
        cutoff = "2026-12-10T12:00:00+00:00"
        known = "2026-12-09T23:00:00+00:00"
        g1 = _full_row("2026-12-08", "g1", pts=24, tf=1, ff=1,
                       discipline=True, known=known)
        g2 = _full_row("2026-12-09", "g2", pts=30, tf=1, ff=1,
                       discipline=True, known=known)
        forecasts = {
            "g1": {"forecastBasis": "assumes_playing",
                   "_draws": [10.0, 20.0, 20.0, 30.0]},
            "g2": {"forecastBasis": "assumes_playing",
                   "_draws": [20.0, 40.0]},
        }
        both = {("g1", "p1"): g1, ("g2", "p1"): g2}
        schedule = self._schedule_g1_g2()
        base_case, _, base_result = self._case_and_evaluate(
            schedule, both, cutoff=cutoff, forecasts=forecasts)
        self.assertTrue(base_result["authoritative"])

        # Changed schedule week before origin: g2 is no longer in week 8's
        # requested/eligible set; the forecast for g1 stays identical.
        moved = copy.deepcopy(schedule)
        g2_sched = moved["byId"]["g2"]
        g2_sched["week"] = 9
        g2_sched["date"] = "2026-12-15"
        moved["games"] = [dict(g) for g in moved["games"]]
        for game in moved["games"]:
            if game["id"] == "g2":
                game["week"] = 9
                game["date"] = "2026-12-15"
                game["tipoff"] = "2026-12-15T23:00:00+00:00"
                game["scheduledTipoff"] = "2026-12-15T23:00:00+00:00"
        moved_case, _, moved_result = self._case_and_evaluate(
            moved, both, cutoff=cutoff, forecasts=forecasts)
        self.assertEqual(moved_case["requestedGameIds"], ["g1"])
        self.assertTrue(moved_result["usable"])
        self.assertTrue(moved_result["authoritative"])
        self.assertEqual(
            moved_result["forecastDigest"]["perGameDrawSha256"]["g1"],
            base_result["forecastDigest"]["perGameDrawSha256"]["g1"])
        self.assertNotIn("g2",
                         moved_result["forecastDigest"]["perGameDrawSha256"])

        # Scheduled game moved outside the requested week after case creation
        # fails strict completeness before forecast.
        bad_week = copy.deepcopy(schedule)
        bad_week["byId"]["g2"]["date"] = "2026-12-16"
        bad_week["byId"]["g2"]["week"] = 9
        evidence = _week_evidence()
        lookup = rt.label_lookup_from_rows(
            both, scoring_weights=TF_WEIGHTS, grade_cutoff=cutoff)
        patches = _patched_evaluation(forecasts)
        with patches[0], patches[1], patches[2]:
            moved_out = wv._evaluate_case(
                base_case, bad_week, TF_WEIGHTS, {}, TeamHistory([]), [22.0],
                {}, evidence=evidence, grade_cutoff=cutoff,
                label_lookup=lookup.label)
        self.assertFalse(moved_out["usable"])
        self.assertEqual(moved_out["reason"], "moved_outside_selected_week")

        # Unverified membership: usable diagnostic only, opportunity
        # diagnosticOnly=True, never authoritative.
        unverified_schedule = self._schedule_g1_g2(strict=False)
        u_case, u_stats, u_result = self._case_and_evaluate(
            unverified_schedule, both, cutoff=cutoff, forecasts=forecasts)
        self.assertFalse(u_result["authoritative"])
        self.assertTrue(u_result["diagnosticOnly"])
        self.assertEqual(u_result["forecastDigest"]["perGameDrawSha256"],
                         base_result["forecastDigest"]["perGameDrawSha256"])
        self.assertFalse(u_case["opportunity"]["authoritative"])
        self.assertTrue(u_case["opportunity"]["diagnosticOnly"])
        self.assertIn("SAVED_SCHEDULE_AFTER_ORIGIN",
                      u_case["opportunity"]["approximationLabels"])
        self.assertFalse(u_stats["scheduleMembershipVerified"])

        # Candidate selection is not outcome-selected: p1 remains selected even
        # with zero actual outcome rows.
        evidence = _week_evidence()
        lookup_empty = rt.label_lookup_from_rows(
            {}, scoring_weights=TF_WEIGHTS, grade_cutoff=cutoff)
        selected, stats = wv._candidate_cases(
            None, schedule, [], [8], index=object(),
            week_evidence={8: evidence}, week_schedules={8: schedule},
            grade_cutoff=cutoff, label_resolver=lookup_empty)
        self.assertEqual([row["playerId"] for row in selected[8]], ["p1"])
        self.assertEqual(selected[8][0]["requestedGameIds"], ["g1", "g2"])
        self.assertEqual(selected[8][0]["caseId"], base_case["caseId"])
        self.assertTrue(all(
            label["labelStatus"] == rt.LABEL_PENDING
            for label in selected[8][0]["targetLabels"].values()))

    def test_weekly_frozen_thresholds_only_authoritative_training_labels(self):
        rows = []
        for index in range(10):
            rows.append(_full_row(
                f"2026-10-{index + 1:02d}", f"train-{index}",
                pts=10 + index, tf=0, ff=0, discipline=True,
                known=f"2026-10-{index + 2:02d}T05:00:00+00:00"))
        provisional = _full_row(
            "2026-10-12", "train-prov", pts=100, tf=0, ff=0,
            discipline=False, known="2026-10-13T05:00:00+00:00")
        legacy = _full_row(
            "2026-10-13", "train-legacy", pts=80, tf=0, ff=0,
            discipline=True, known=None)
        dnp = _full_row("2026-10-14", "train-dnp", status="dnp",
                        known="2026-10-15T05:00:00+00:00")
        rows.extend([provisional, legacy, dnp])
        thresholds, meta = wv._frozen_thresholds(
            rows, TF_WEIGHTS, grade_cutoff="2026-10-20T00:00:00+00:00")
        self.assertEqual(meta["trainingGames"], 10)
        self.assertLess(max(meta["grid"]), 22.0)
        self.assertNotIn(100.0, thresholds)
        self.assertNotIn(80.0, thresholds)
        self.assertEqual(
            meta["statusCounts"],
            {"authoritative": 10, "provisional": 1,
             "legacy_diagnostic": 1, "excluded_nonappearance": 1})
        self.assertEqual(meta["provisionalSampleValues"], [100.0])
        self.assertEqual(meta["legacyDiagnosticSampleValues"], [80.0])
        self.assertEqual(meta["excludedFromGrid"], 3)

    def _weekly_replay_db(self, tmp, *, schedule_time, fixture_marked=False):
        db = connect(Path(tmp) / "weekly_replay.db")
        snapshot = lock_snapshot(
            "2026-12-01T00:00:00+00:00", {"p1": []}, league=LEAGUE,
            roster=ROSTER, model="c16a", scoring="sv", weights=TF_WEIGHTS)
        lock_save_snapshot(db, "2026-12-01T00:00:00+00:00", snapshot,
                           league=LEAGUE, roster=ROSTER)
        payload = {
            "meta": {"time": schedule_time, "version": 1},
            "games": [
                {"gameId": "0022600801", "id": "0022600801",
                 "date": "2026-12-08", "week": 8, "home": "DEN", "away": "LAL",
                 "tipoff": "2026-12-08T23:00:00+00:00",
                 "scheduledTipoff": "2026-12-08T23:00:00+00:00"},
                {"gameId": "0022600802", "id": "0022600802",
                 "date": "2026-12-09", "week": 8, "home": "DEN", "away": "LAL",
                 "tipoff": "2026-12-09T23:00:00+00:00",
                 "scheduledTipoff": "2026-12-09T23:00:00+00:00"},
            ],
            "teams": {TEAM_NUMERIC: "DEN", OPP_NUMERIC: "LAL"},
        }
        if fixture_marked:
            payload.update({
                "syntheticOnly": True, "contractFixtureOnly": True,
                "diagnosticOnly": True, "notRealEvidence": True,
                "evidenceKind": "contract_fixture"})
        db.execute("INSERT INTO inputs(name,body) VALUES (?,?)",
                   ("schedule", pack(payload)))
        for index in range(8):
            day = (date(2026, 11, 20) + timedelta(days=index)).isoformat()
            row = _full_row(day, f"prior-{index}", pts=20, tf=0, ff=0,
                            discipline=True,
                            known=day + "T23:00:00+00:00")
            _save_appearances(db, [row], row["_known_from"])
        for gid, day, pts in (
                ("0022600801", "2026-12-08", 24),
                ("0022600802", "2026-12-09", 30)):
            row = _full_row(day, gid, pts=pts, tf=1, ff=1,
                            discipline=True,
                            known="2026-12-10T00:00:00+00:00")
            _save_appearances(db, [row], row["_known_from"])
        db.commit()
        return db

    def test_weekly_replay_normal_entry_authoritative_vs_unverified_and_fixture(self):
        cutoff = "2026-12-10T12:00:00+00:00"
        with tempfile.TemporaryDirectory() as tmp:
            db = self._weekly_replay_db(
                tmp, schedule_time="2026-09-01T00:00:00+00:00")
            try:
                report = wv.replay(db, checked_weeks=[8],
                                   grade_cutoff=cutoff)
                self.assertEqual(
                    report["sample"]["authoritativeCases"]["holdout"], 1)
                self.assertEqual(report["sample"]["diagnosticCases"]["all"], 0)
                cohort = report["cohortAuthority"]["authoritativeMembershipCohort"]
                self.assertEqual(cohort["membershipVerifiedWeeks"], [8])
                self.assertEqual(cohort["unverifiedMembershipWeeks"], [])
                self.assertTrue(
                    report["gate"]["authoritativeEvidence"]["passed"])
                self.assertFalse(report["gate"]["coverage"]["passed"])
                self.assertFalse(report["decision"]["gatePassed"])
                self.assertIsNone(report["decision"]["promotedCandidate"])
                self.assertEqual(report["decision"]["defaultPathModel"],
                                 "independent")
                self.assertEqual(
                    report["cohortAuthority"]["prospectiveLockInGate"], False)
                self.assertTrue(report["caseManifest"][0]["authoritative"])
                self.assertEqual(
                    report["labelSummary"]["counts"], {"authoritative": 2})
                self.assertEqual(
                    set(report["caseManifest"][0]["forecastDigest"]
                        ["perGameDrawSha256"]),
                    {"0022600801", "0022600802"})
            finally:
                db.close()

        with tempfile.TemporaryDirectory() as tmp:
            db = self._weekly_replay_db(
                tmp, schedule_time="2026-12-16T12:00:00+00:00")
            try:
                report = wv.replay(db, checked_weeks=[8],
                                   grade_cutoff=cutoff)
                self.assertEqual(
                    report["sample"]["authoritativeCases"]["all"], 0)
                self.assertEqual(
                    report["sample"]["diagnosticCases"]["all"], 1)
                cohort = report["cohortAuthority"]["authoritativeMembershipCohort"]
                self.assertEqual(cohort["unverifiedMembershipWeeks"], [8])
                self.assertFalse(
                    report["gate"]["authoritativeEvidence"]["passed"])
                self.assertIn("authoritativeEvidence",
                              report["decision"]["failedChecks"])
                self.assertFalse(report["decision"]["gatePassed"])
                self.assertFalse(report["caseManifest"][0]["authoritative"])
                self.assertTrue(report["caseManifest"][0]["diagnosticOnly"])
                self.assertFalse(
                    report["caseManifest"][0]["opportunity"]["authoritative"])
                self.assertIn(
                    "SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE",
                    report["caseManifest"][0]["opportunity"][
                        "approximationLabels"])
            finally:
                db.close()

        with tempfile.TemporaryDirectory() as tmp:
            db = self._weekly_replay_db(
                tmp, schedule_time="2026-09-01T00:00:00+00:00",
                fixture_marked=True)
            try:
                report = wv.replay(db, checked_weeks=[8],
                                   grade_cutoff=cutoff)
                self.assertEqual(
                    report["sample"]["authoritativeCases"]["all"], 0)
                self.assertTrue(
                    report["gate"]["authoritativeEvidence"]["fixtureMarked"])
                self.assertFalse(
                    report["gate"]["authoritativeEvidence"]["passed"])
                self.assertFalse(report["decision"]["gatePassed"])
                for entry in report["caseManifest"]:
                    self.assertFalse(entry["authoritative"])
                    self.assertTrue(entry["diagnosticOnly"])
                    self.assertIsNotNone(entry["provenance"]["fixtureMarker"])
                self.assertIn("legacy_diagnostic",
                              report["labelSummary"]["counts"])
            finally:
                db.close()

    def test_run_replay_provisional_final_never_authoritative_and_manifest(self):
        cutoff = "2026-12-10T12:00:00+00:00"
        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "replay_prov.db")
            try:
                _snapshot(db, issued=cutoff)
                provisional = _full_row(
                    "2026-12-08", "g1", pts=24, tf=1, ff=1,
                    discipline=False,
                    known="2026-12-09T00:00:00+00:00")
                _save_appearances(db, [provisional],
                                  provisional["_known_from"])
                g1, teams = _scheduled_game(
                    "g1", day="2026-12-08", week=8,
                    tipoff="2026-12-08T23:00:00+00:00")
                schedule = _schedule(
                    [g1], teams=teams, week_starts={8: date(2026, 12, 7)})
                prior = _rows_for("p1", count=8, start=date(2026, 9, 1))

                def builder(target_date, issue_time):
                    return _origin(histories={"p1": prior},
                                   target_date=str(target_date))

                report = fr.run_replay(
                    db, blocks=("retrospective_audit",), schedule=schedule,
                    origin_builder=builder, thresholds=[22.0],
                    grade_cutoff=cutoff)
                block = report["blocks"]["retrospective_not_untouched"]
                self.assertEqual(block["game"]["authoritativeN"], 0)
                self.assertEqual(block["game"]["n"], 0)
                self.assertGreaterEqual(
                    block["game"]["pendingOutcomeCount"], 1)
                self.assertIn(22.5, list(
                    block["game"]["pendingOutcomes"][
                        "diagnosticValues"].values()))
                self.assertEqual(
                    block["game"]["labelSummary"]["counts"].get(
                        "provisional"), 1)
                self.assertEqual(block["weekly"]["authoritativeN"], 0)
                self.assertIn("provisional",
                              block["weekly"]["labelSummary"]["counts"])
                self.assertEqual(report["gate"]["outcome"],
                                 fr.OUTCOME_INSUFFICIENT)
                self.assertTrue(report["prospective"]["sample"]["sufficient"]
                                is False)
                self.assertFalse(report["rawDrawsIncluded"])
                self.assertEqual(
                    report["configuration"]["labelContractVersion"],
                    rt.REPLAY_TARGET_CONTRACT_VERSION)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
