"""Focused C16c replay scoring-evidence contract tests (synthetic only)."""
from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import unittest
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fantasy_projections import (absence_pilot, advanced_stats, advanced_validation as av,
                                 closing_validation, grading_evidence,
                                 injury_report_history as injury_history,
                                 opportunities, opportunity_validation,
                                 replay_labels, scorecard, service, sources)
from fantasy_projections.model import VERSION, score, scoring_version
from fantasy_projections.test_advanced_stats import (_box_row, _pbp_rows,
                                                      _possession_rows, _team_row)
from fantasy_projections.test_injury_report_history import make_edition

WEIGHTS = {
    "pts": 0.5, "reb": 0.0, "ast": 0.75, "blk": 1.5, "stl": 1.5,
    "to": -0.5, "fg3m": 0.4, "fga": 0.15, "fgmi": -0.2, "oreb": 0.7,
    "dreb": 0.5, "pf": -0.5, "tf": -0.5, "ff": -1.0, "dd": 1.25,
    "td": 2.5, "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0,
    "bonus_ast_15p": 3.0, "bonus_reb_20p": 3.0,
}


def _row(day, game, player, *, team="T1", opponent="T2", minute=30.0,
         status="played", discipline=None, known_from=None, known_until=None,
         **overrides):
    played = status == "played"
    row = {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": opponent, "min": minute, "starter": True, "status": status,
        "fga": 16 if played else 0, "fgm": 7 if played else 0,
        "fg3a": 5 if played else 0, "fg3m": 2 if played else 0,
        "fta": 4 if played else 0, "ftm": 3 if played else 0,
        "oreb": 1 if played else 0, "dreb": 5 if played else 0,
        "ast": 4 if played else 0, "stl": 1 if played else 0, "blk": 0,
        "tov": 2 if played else 0, "pf": 2 if played else 0,
        "tf": 0, "ff": 0,
        "pts": (2 * (7 - 2) + 3 * 2 + 3) if played else 0,
    }
    row.update(overrides)
    if discipline is not None:
        row["disciplineVerified"] = discipline
    if known_from is not None:
        row["known_from"] = known_from
    if known_until is not None:
        row["known_until"] = known_until
    return row


def _with_pts(row, pts, **overrides):
    from .test_projections import consistent_shooting_counts
    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
        pts, fgm=int(row.get("fgm") or 0), fg3m=int(row.get("fg3m") or 0),
        ftm=int(row.get("ftm") or 0), fga=int(row.get("fga") or 0),
        fg3a=int(row.get("fg3a") or 0), fta=int(row.get("fta") or 0))
    return dict(row, pts=pts, fgm=fgm, fga=fga, fg3m=fg3m, fg3a=fg3a,
                ftm=ftm, fta=fta, **overrides)


def _known(day, hours=12, plus_days=1):
    return (date.fromisoformat(day) + timedelta(days=plus_days)).isoformat() + \
        f"T{hours:02d}:00:00+00:00"


def _line():
    return {
        "min": 30.0, "fgm": 7, "fga": 16, "fg3m": 2, "fg3a": 5,
        "ftm": 3, "fta": 4, "oreb": 1, "dreb": 5, "reb": 6,
        "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
        "pts": 19,
    }


def _artifact(gid, pid, day, team="T1", *, origin=None, lines=None,
              context_key=None, absent_count=1):
    lines = lines or [_line() for _ in range(4)]
    return {
        "contextKey": context_key or (gid, team),
        "game": gid, "team": team, "date": day, "playerId": pid,
        "origin": origin or f"{day}T00:00:00+00:00",
        "target": {"game": gid, "date": day, "team": team},
        "features": {
            "baselineMinutes": 30.0, "baselineUsage": 0.35,
            "baselineAssist": 0.1, "lastStarter": 1.0,
            "lastStarterKnown": True, "otherReportedOutCount": 0.0,
            "highUsageAbsentCount": float(absent_count),
            "reportedOutCount": float(absent_count),
        },
        "featureVector": [30.0, 0.35, 1.0, 0.0, float(absent_count)],
        "lines": lines, "baselineSeed": 7, "priorRowsBefore": [],
        "priorPlayedCount": 5, "lastStarterKnown": True, "priorTeam": team,
    }


def _pregame_context(gid, team, day, *, count=1):
    return {
        (gid, team): {
            "game": gid, "team": team, "gameDate": day,
            "origin": f"{day}T00:00:00+00:00",
            "reportedOutCount": count, "highUsageAbsentCount": count,
            "otherReportedOutCount": 0,
        }
    }


def _verification_context(gid, team, *, any_=True, all_=False):
    return {
        (gid, team): {
            "verifiedDnpConfirmedAny": any_,
            "verifiedDnpConfirmedAll": all_,
            "reportedOutAppeared": False,
            "highUsageReportedOutAppeared": False,
        }
    }


def _abs_store(histories, outcomes, *, scoring=None, games=None,
               versions=None, completed="2026-12-15", known_map=None):
    games = [dict(game) for game in (games or [])]
    for game in games:
        if not game.get("tipoff"):
            game["tipoff"] = f"{game.get('date', '2026-12-10')}T23:00:00+00:00"
    if not games:
        games = [{"id": "g1", "date": "2026-12-10",
                  "tipoff": "2026-12-10T23:00:00+00:00"}]
    return {
        "histories": {k: list(v) for k, v in histories.items()},
        "appearanceIndex": dict(outcomes),
        "appearancesKnownFrom": dict(known_map or {}),
        "appearanceVersions": versions or {},
        "games": games,
        "teamRows": [{"game": games[0]["id"], "team": "T1"},
                     {"game": games[0]["id"], "team": "T2"}],
        "pace": {}, "scoring": dict(scoring or WEIGHTS),
        "snapshotIssued": None, "completedThrough": completed,
    }


class ReplayLabelAdapterTest(unittest.TestCase):
    def test_provisional_and_missing_full_score_stat_targets(self):
        cutoff = "2026-12-12T00:00:00+00:00"
        provisional_row = _row(
            "2026-12-10", "g1", "p1", discipline=False,
            known_from="2026-12-11T05:00:00+00:00")
        classification = grading_evidence.classify(provisional_row, WEIGHTS)
        self.assertEqual(
            (classification.get("scoring") or {}).get("status"),
            "provisional_unverified_discipline")
        self.assertEqual(
            (classification.get("grade") or {}).get("availability"),
            "provisional_summary_only")
        expected_raw = score(provisional_row, WEIGHTS)
        label = replay_labels.resolve_target_label(
            row=provisional_row, game_id="g1", player_id="p1",
            as_of=cutoff, scoring_weights=WEIGHTS, date="2026-12-10",
            known_from="2026-12-11T05:00:00+00:00")
        self.assertEqual(label["labelStatus"], "provisional")
        self.assertFalse(label["authoritative"])
        self.assertIsNone(label["authoritativeFpts"])
        self.assertAlmostEqual(label["provisionalFpts"], expected_raw)
        for stat, expected in (("min", 30.0), ("usage", (16 + 0.44 * 4) / 30.0),
                               ("assistRate", 4 / 30.0), ("stl", 1.0)):
            target = replay_labels.stat_target(label, provisional_row, stat,
                                               cutoff=cutoff)
            self.assertTrue(target["valid"], (stat, target))
            self.assertEqual(target["authority"],
                             replay_labels.STAT_TARGET_AUTHORITATIVE)
            self.assertTrue(target["eligible"])
            self.assertAlmostEqual(target["value"], expected, places=6)
            self.assertFalse(target["promotesFullFantasyScore"])

        # Verified minutes/usage/assist counts remain separately usable when
        # the full fantasy score is unavailable because a required field is
        # missing; the full fantasy label stays pending and never promoted.
        partial = _row(
            "2026-12-10", "g2", "p2", discipline=True,
            known_from="2026-12-11T05:00:00+00:00")
        del partial["tov"]
        partial_label = replay_labels.resolve_target_label(
            row=partial, game_id="g2", player_id="p2", as_of=cutoff,
            scoring_weights=WEIGHTS, date="2026-12-10",
            known_from="2026-12-11T05:00:00+00:00")
        self.assertEqual(partial_label["labelStatus"], "pending")
        self.assertFalse(partial_label["authoritative"])
        self.assertIsNone(partial_label["authoritativeFpts"])
        for stat in ("min", "usage", "assistRate"):
            target = replay_labels.stat_target(partial_label, partial, stat,
                                               cutoff=cutoff)
            self.assertTrue(target["valid"], (stat, target))
            self.assertEqual(target["authority"],
                             replay_labels.STAT_TARGET_AUTHORITATIVE)
        missing_stat = replay_labels.stat_target(partial_label, partial, "tov",
                                                 cutoff=cutoff)
        self.assertFalse(missing_stat["valid"])
        self.assertIn("MISSING_REQUIRED_STAT_FIELD", missing_stat["reason"])

        # DNP is excluded, blank/date-only availability is legacy diagnostic,
        # and future availability is excluded from both FPTS and stat targets.
        dnp = _row("2026-12-10", "g3", "p3", minute=0.0, status="dnp",
                   known_from="2026-12-11T05:00:00+00:00")
        dnp_label = replay_labels.resolve_target_label(
            row=dnp, game_id="g3", player_id="p3", as_of=cutoff,
            scoring_weights=WEIGHTS, date="2026-12-10",
            known_from="2026-12-11T05:00:00+00:00")
        self.assertEqual(dnp_label["labelStatus"], "excluded_nonappearance")
        self.assertFalse(replay_labels.stat_target(
            dnp_label, dnp, "stl", cutoff=cutoff)["valid"])
        blank = _row("2026-12-10", "g4", "p4", discipline=True)
        blank_label = replay_labels.resolve_target_label(
            row=blank, game_id="g4", player_id="p4", as_of=cutoff,
            scoring_weights=WEIGHTS, date="2026-12-10")
        self.assertEqual(blank_label["labelStatus"], "legacy_diagnostic")
        self.assertFalse(blank_label["authoritative"])
        blank_stat = replay_labels.stat_target(blank_label, blank, "min",
                                               cutoff=cutoff)
        self.assertTrue(blank_stat["valid"])
        self.assertEqual(blank_stat["authority"],
                         replay_labels.STAT_TARGET_LEGACY)
        self.assertFalse(blank_stat["eligible"])
        date_only = _row("2026-12-10", "g5", "p5", discipline=True)
        date_label = replay_labels.resolve_target_label(
            row=date_only, game_id="g5", player_id="p5", as_of=cutoff,
            scoring_weights=WEIGHTS, date="2026-12-10", known_from="2026-12-11")
        self.assertEqual(date_label["labelStatus"], "legacy_diagnostic")
        self.assertIn("DATE_ONLY", date_label["reason"])
        future = _row("2026-12-10", "g6", "p6", discipline=True,
                      known_from="2026-12-13T05:00:00+00:00")
        future_label = replay_labels.resolve_target_label(
            row=future, game_id="g6", player_id="p6", as_of=cutoff,
            scoring_weights=WEIGHTS, date="2026-12-10",
            known_from="2026-12-13T05:00:00+00:00")
        self.assertEqual(future_label["labelStatus"], "unavailable")
        self.assertEqual(future_label["labelEligibility"],
                         "future_after_fit_cutoff")
        self.assertFalse(replay_labels.stat_target(
            future_label, future, "min", cutoff=cutoff)["valid"])

    def test_after_cutoff_outcome_correction_and_expired_revision(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "c16c-revisions.sqlite3")
            try:
                initial = _row(
                    "2026-12-10", "g1", "p1", discipline=True,
                    stl=1, pts=19)
                service._save_appearances(
                    db, [initial], "2026-12-11T00:00:00+00:00")
                corrected = _with_pts(initial, 22, stl=5)
                service._save_appearances(
                    db, [corrected], "2026-12-13T00:00:00+00:00")
                db.commit()
                before = replay_labels.resolve_target_label(
                    db=db, game_id="g1", player_id="p1",
                    as_of="2026-12-12T00:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2026-12-10")
                after = replay_labels.resolve_target_label(
                    db=db, game_id="g1", player_id="p1",
                    as_of="2026-12-14T00:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2026-12-10")
                future = replay_labels.resolve_target_label(
                    db=db, game_id="g1", player_id="p1",
                    as_of="2026-12-10T12:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2026-12-10")
                initial_score = score(initial, WEIGHTS)
                corrected_score = score(corrected, WEIGHTS)
                self.assertEqual(before["labelStatus"], "authoritative")
                self.assertEqual(after["labelStatus"], "authoritative")
                self.assertAlmostEqual(before["authoritativeFpts"], initial_score)
                self.assertAlmostEqual(after["authoritativeFpts"], corrected_score)
                self.assertNotEqual(before["labelRevisionId"], after["labelRevisionId"])
                self.assertEqual(future["labelStatus"], "unavailable")
                self.assertIn(future["labelEligibility"],
                              {"future_after_fit_cutoff", "pending_missing_final"})

                # Expired historical revision: prune the closed earlier
                # revision while retaining the later current one.
                snapshot_stamp = "2026-12-14T00:00:00+00:00"
                db.execute(
                    "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                    ("L", "7", snapshot_stamp, service.pack({
                        "issuedAt": snapshot_stamp, "leagueId": "L",
                        "rosterId": "7", "scoringWeights": WEIGHTS})))
                db.commit()
                stale_initial = _row(
                    "2026-12-05", "g-old", "p-old", discipline=True, stl=2)
                service._save_appearances(
                    db, [stale_initial], "2026-12-06T00:00:00+00:00")
                service._save_appearances(
                    db, [dict(stale_initial, stl=4)],
                    "2026-12-14T00:00:00+00:00")
                db.commit()
                removed = scorecard.prune_appearance_revisions(db)
                self.assertGreaterEqual(removed, 1)
                expired = replay_labels.resolve_target_label(
                    db=db, game_id="g-old", player_id="p-old",
                    as_of="2026-12-10T00:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2026-12-05")
                self.assertEqual(expired["labelStatus"], "unavailable")
                self.assertEqual(expired["labelEligibility"],
                                 "unavailable_expired_revision")
                self.assertFalse(replay_labels.stat_target(
                    expired, stale_initial, "stl",
                    cutoff="2026-12-10T00:00:00+00:00")["valid"])
            finally:
                db.close()


class AbsenceReplayEvidenceTest(unittest.TestCase):
    def test_thresholds_exclude_non_authoritative_labels_and_explicit_diagnostics(self):
        start = "2026-12-01"
        histories = {"p_auth": [
            _row(f"2026-11-0{i}", f"a{i}", "p_auth", discipline=True,
                 known_from=_known(f"2026-11-0{i}"))
            for i in range(1, 5)
        ]}
        histories["p_prov"] = [_row(
            "2026-11-05", "prov", "p_prov", discipline=False,
            known_from="2026-11-06T12:00:00+00:00")]
        histories["p_blank"] = [_row(
            "2026-11-06", "blank", "p_blank", discipline=True)]
        histories["p_future"] = [_row(
            "2026-11-07", "future", "p_future", discipline=True,
            known_from="2026-12-05T12:00:00+00:00")]
        histories["p_expired"] = [_row(
            "2026-11-08", "expired", "p_expired", discipline=True,
            known_from="2026-11-09T12:00:00+00:00",
            known_until="2026-11-20T00:00:00+00:00")]
        thresholds, meta = absence_pilot.frozen_thresholds(
            histories, WEIGHTS, start, 22.0)
        self.assertEqual(meta["trainingGames"], 4)
        self.assertEqual(meta["excludedTrainingRows"], 4)
        self.assertEqual(meta["labelCounts"].get("authoritative"), 4)
        self.assertEqual(meta["labelCounts"].get("provisional"), 1)
        self.assertEqual(meta["labelCounts"].get("legacy_diagnostic"), 1)
        self.assertEqual(meta["labelCounts"].get("unavailable"), 2)
        self.assertIn("DISCIPLINE_UNVERIFIED_REQUIRED",
                      meta["exclusionReasons"])
        self.assertIn("LEGACY_BLANK_AVAILABILITY_DIAGNOSTIC",
                      meta["exclusionReasons"])
        self.assertIn("LABEL_KNOWN_AFTER_FIT_CUTOFF",
                      meta["exclusionReasons"])
        self.assertEqual(meta["authority"], "authoritative_label_cohort")
        self.assertIn(22.0, thresholds)
        self.assertEqual(len(meta["diagnosticSample"]), 4)
        self.assertAlmostEqual(
            meta["diagnosticSample"][0]["provisionalFpts"] if
            meta["diagnosticSample"][0]["provisionalFpts"] is not None else
            next(s for s in meta["diagnosticSample"]
                 if s["labelStatus"] == "provisional")["provisionalFpts"],
            score(histories["p_prov"][0], WEIGHTS))

        only_provisional = {"p_prov": histories["p_prov"]}
        thresholds2, meta2 = absence_pilot.frozen_thresholds(
            only_provisional, WEIGHTS, start, 22.0)
        self.assertEqual(thresholds2, [22.0])
        self.assertEqual(meta2["trainingGames"], 0)
        self.assertEqual(meta2["authority"],
                         "UNAVAILABLE_NO_AUTHORITATIVE_LABELS")
        self.assertIn("No authoritative FPTS training labels",
                      meta2["coverageBlocker"])

    def test_grade_absence_outcomes_provisional_missing_full_score_dnp_and_future(self):
        day = "2026-12-10"
        cutoff = "2026-12-12T00:00:00+00:00"
        provisional = _row(day, "g1", "r1", discipline=False,
                           known_from="2026-12-11T05:00:00+00:00")
        missing_full = _row(day, "g1", "r2", discipline=True,
                            known_from="2026-12-11T05:00:00+00:00")
        del missing_full["tov"]
        dnp = _row(day, "g1", "r3", minute=0.0, status="dnp",
                   known_from="2026-12-11T05:00:00+00:00")
        future = _row(day, "g1", "r4", discipline=True,
                      known_from="2026-12-13T05:00:00+00:00")
        outcomes = {("g1", "r1"): provisional, ("g1", "r2"): missing_full,
                    ("g1", "r3"): dnp, ("g1", "r4"): future}
        store = _abs_store({}, outcomes, games=[{"id": "g1", "date": day}])
        artifacts = {"artifacts": [
            _artifact("g1", pid, day, context_key=("g1", "T1"))
            for pid in ("r1", "r2", "r3", "r4")]}
        pregame = {"contexts": _pregame_context("g1", "T1", day)}
        verification = {"contexts": _verification_context("g1", "T1")}
        graded = absence_pilot.grade_absence_outcomes(
            store, pregame, artifacts, verification, label_cutoff=cutoff)
        self.assertEqual(graded["summary"]["gradeablePlayedTeammateRows"], 2)
        self.assertEqual(graded["summary"]["authoritativeFptsRows"], 0)
        self.assertEqual(graded["summary"]["diagnosticNonAuthoritativeRows"], 2)
        self.assertEqual(graded["summary"]["excludedTargetEvidenceRows"], 2)
        self.assertEqual(graded["summary"]["postgameOnlyDnpTeammateRows"], 1)
        self.assertEqual(graded["skipped"], {
            "teammateDidNotPlay": 1, "targetKnownAfterCutoff": 1})
        by_pid = {row["playerId"]: row for row in graded["rows"]}
        self.assertEqual(by_pid["r1"]["targetLabel"]["labelStatus"],
                         "provisional")
        self.assertEqual(by_pid["r2"]["targetLabel"]["labelStatus"],
                         "pending")
        for pid in ("r1", "r2"):
            row = by_pid[pid]
            self.assertFalse(row["authoritativeFptsEligible"])
            self.assertTrue(row["statTargets"]["min"]["valid"])
            self.assertTrue(row["statTargets"]["usage"]["valid"])
            self.assertTrue(row["statTargets"]["assistRate"]["valid"])
            metrics = absence_pilot._line_metrics(
                row["lines"], row["actualRow"], WEIGHTS,
                [22.0], 22.0, target_label=row["targetLabel"],
                stat_targets=row["statTargets"])
            self.assertIsNone(metrics["fptsCrps"])
            self.assertIsNone(metrics["meanStrictBeatBrier"])
            self.assertIsNotNone(metrics["minutesMedianMae"])
            self.assertIsNotNone(metrics["usageRateMae"])
            self.assertIsNotNone(metrics["assistRateMae"])
            self.assertFalse(metrics["fptsAuthoritative"])
            self.assertEqual(metrics["targetLabelStatus"],
                             row["targetLabel"]["labelStatus"])
        self.assertAlmostEqual(
            by_pid["r1"]["targetLabel"]["provisionalFpts"],
            score(provisional, WEIGHTS))
        excluded_by_pid = {row["playerId"]: row
                           for row in graded["excludedRows"]}
        self.assertEqual(
            excluded_by_pid["r4"]["resolutionStatus"],
            "future_after_fit_cutoff")
        self.assertIn("AFTER_FIT_CUTOFF", excluded_by_pid["r4"]["reason"])
        # Explicit diagnostic sample and reasons in replay-level report shape.
        self.assertEqual(
            graded["summary"]["labelStatusCounts"].get("provisional"), 1)
        self.assertEqual(
            graded["summary"]["labelStatusCounts"].get("pending"), 1)

    def test_absence_replay_after_cutoff_revision_and_expired_revision(self):
        day = "2026-12-10"
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "absence-rev.sqlite3")
            try:
                initial = _row(day, "g1", "r1", discipline=True,
                               stl=1, pts=19)
                service._save_appearances(
                    db, [initial], "2026-12-11T00:00:00+00:00")
                corrected = _with_pts(initial, 25, stl=5)
                service._save_appearances(
                    db, [corrected], "2026-12-13T00:00:00+00:00")
                db.commit()
                store = _abs_store(
                    {}, {("g1", "r1"): corrected},
                    games=[{"id": "g1", "date": day}])
                artifacts = {"artifacts": [
                    _artifact("g1", "r1", day, context_key=("g1", "T1"))]}
                pregame = {"contexts": _pregame_context("g1", "T1", day)}
                verification = {"contexts": _verification_context("g1", "T1")}
                before = absence_pilot.grade_absence_outcomes(
                    store, pregame, artifacts, verification,
                    label_cutoff="2026-12-12T00:00:00+00:00", db=db)
                after = absence_pilot.grade_absence_outcomes(
                    store, pregame, artifacts, verification,
                    label_cutoff="2026-12-14T00:00:00+00:00", db=db)
                early = absence_pilot.grade_absence_outcomes(
                    store, pregame, artifacts, verification,
                    label_cutoff="2026-12-10T12:00:00+00:00", db=db)
                self.assertEqual(len(before["rows"]), 1)
                self.assertEqual(len(after["rows"]), 1)
                self.assertEqual(early["rows"], [])
                self.assertEqual(early["skipped"].get("targetKnownAfterCutoff"), 1)
                self.assertEqual(
                    float(before["rows"][0]["actualRow"]["stl"]), 1.0)
                self.assertEqual(
                    float(after["rows"][0]["actualRow"]["stl"]), 5.0)
                self.assertAlmostEqual(
                    before["rows"][0]["targetLabel"]["authoritativeFpts"],
                    score(initial, WEIGHTS))
                self.assertAlmostEqual(
                    after["rows"][0]["targetLabel"]["authoritativeFpts"],
                    score(corrected, WEIGHTS))
                self.assertEqual(
                    before["rows"][0]["targetLabel"]["labelAvailableAt"],
                    "2026-12-11T00:00:00+00:00")

                # Expired revision in an in-memory store with no eligible
                # interval: excluded with explicit reason and no FPTS metric.
                expired_store = _abs_store(
                    {}, {("g2", "r2"): initial},
                    games=[{"id": "g2", "date": day}],
                    versions={"r2": [{
                        "game": "g2", "date": day, "row": initial,
                        "knownFrom": "2026-12-11T00:00:00+00:00",
                        "knownUntil": "2026-12-11T12:00:00+00:00",
                        "source": "current", "player": "r2"}]})
                artifacts2 = {"artifacts": [
                    _artifact("g2", "r2", day, context_key=("g2", "T1"))]}
                graded2 = absence_pilot.grade_absence_outcomes(
                    expired_store, pregame, artifacts2, verification,
                    label_cutoff="2026-12-12T00:00:00+00:00")
                self.assertEqual(graded2["rows"], [])
                self.assertEqual(graded2["skipped"].get("targetRevisionExpired"), 1)
                self.assertEqual(graded2["summary"]["authoritativeFptsRows"], 0)
                self.assertEqual(
                    graded2["excludedRows"][0]["resolutionStatus"],
                    "unavailable_expired_revision")
            finally:
                db.close()

    def test_report_observed_after_origin_durable_fallback_and_postgame_dnp(self):
        day = "2026-12-10"
        histories = {}
        for pid in ("high1", "high2", "high3", "r_play", "r_dnp", "r_late"):
            histories[pid] = [
                _row(f"2026-11-0{i}", f"{pid}-p{i}", pid, team="T1",
                     opponent="T2", discipline=True,
                     known_from=_known(f"2026-11-0{i}"))
                for i in range(1, 6)
            ]
        store = _abs_store(
            histories, {}, games=[{"id": "g1", "date": day}], scoring=WEIGHTS)
        # high1: report_time before origin but observed after origin -> excluded.
        # high2: complete durable edition timing before origin -> authoritative.
        # high3: legacy report_time-only row -> explanatory fallback diagnostic.
        reports = [
            {"game_id": "g1", "player_id": "high1", "team_id": "T1",
             "status": "Out", "report_time": "2026-12-09T12:00:00+00:00",
             "publishedAt": "2026-12-09T12:00:00+00:00",
             "observedAt": "2026-12-10T21:00:00+00:00",
             "editionId": "ed-observed-late"},
            {"game_id": "g1", "player_id": "high2", "team_id": "T1",
             "status": "Out", "report_time": "2026-12-09T12:00:00+00:00",
             "publishedAt": "2026-12-09T12:00:00+00:00",
             "observedAt": "2026-12-09T12:05:00+00:00",
             "editionId": "ed-durable"},
            {"game_id": "g1", "player_id": "high3", "team_id": "T1",
             "status": "Out", "report_time": "2026-12-09T12:00:00+00:00"},
        ]
        provider = lambda game, origin: [
            dict(row) for row in reports
            if str(row["game_id"]) == str(game.get("id"))]
        pregame = absence_pilot.collect_pregame_absence_cases(
            store, report_provider=provider)
        selection = pregame["pregameSelection"]
        self.assertEqual(selection["reportRowsObservedAfterOrigin"], 1)
        self.assertEqual(selection["reportRowsDurableOriginEligible"], 1)
        self.assertEqual(selection["reportRowsLegacyReportTimeOnly"], 1)
        self.assertFalse(pregame["reportProvenance"]["originEvidenceAuthoritative"])
        self.assertIn("legacy", pregame["reportCoverageBlocker"].lower())
        selected_players = sorted(c["player"] for c in pregame["highUsageCases"])
        self.assertEqual(selected_players, ["high2", "high3"])
        provenance_by_player = {c["player"]: c["originEvidenceAuthoritative"]
                               for c in pregame["highUsageCases"]}
        self.assertTrue(provenance_by_player["high2"])
        self.assertFalse(provenance_by_player["high3"])

        # All-durable provider rows produce authoritative report provenance.
        durable_only = lambda game, origin: [
            dict(reports[1]), dict(reports[1], player_id="high3")]
        pregame2 = absence_pilot.collect_pregame_absence_cases(
            store, report_provider=durable_only)
        self.assertTrue(pregame2["reportProvenance"]["originEvidenceAuthoritative"])
        self.assertEqual(pregame2["reportProvenance"]["mode"],
                         "c08_durable_origin_report_editions")

        # Postgame-only DNP teammate vs pregame-known absence: status table
        # verification is separate from pregame features/cohort.
        statuses = []
        for gid in ("g1",):
            statuses.extend([
                {"game_id": gid, "player_id": "high2", "team_id": "T1",
                 "played": False, "in_box_score": True, "starter": False,
                 "status": "Out"},
                {"game_id": gid, "player_id": "r_other_dnp", "team_id": "T1",
                 "played": False, "in_box_score": True, "starter": False,
                 "status": "Out"},
            ] + [
                {"game_id": gid, "player_id": f"starter{i}", "team_id": "T1",
                 "played": True, "in_box_score": True, "starter": True,
                 "status": "played"} for i in range(5)
            ])
        verification = absence_pilot.verify_absence_cases(
            store, pregame,
            verification_provider=lambda game: [
                dict(row) for row in statuses
                if str(row["game_id"]) == str(game.get("id"))])
        summary = verification["summary"]
        self.assertEqual(
            summary["verificationTiming"],
            "postgame_status_and_local_outcome_only_not_pregame_feature")
        self.assertEqual(
            summary["postgameOnlyDnpPlayersNotReportedOutBeforeOrigin"], 1)
        self.assertEqual(
            summary["postgameOnlyDnpPlayerSamples"][0]["player"], "r_other_dnp")
        self.assertEqual(
            summary["pregameReportedOutDesignationKeys"], 2)
        self.assertEqual(
            summary["pregameKnownReportedOutVerifiedDnpCases"], 0)
        # Mutating postgame status does not change pregame cohort/features.
        pregame_again = absence_pilot.collect_pregame_absence_cases(
            store, report_provider=provider)
        self.assertEqual(
            absence_pilot.pregame_fingerprint(pregame),
            absence_pilot.pregame_fingerprint(pregame_again))
        self.assertEqual(
            sorted(c["player"] for c in pregame["highUsageCases"]),
            selected_players)

    def test_durable_c08_report_edition_db_path_and_cli_replay(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db_path = tmp / "c16c-absence-cli.sqlite3"
            db = service.connect(db_path)
            archive = tmp / "archive"
            archive.mkdir()
            try:
                injury_history.migrate(db, now="2026-11-01T00:00:00+00:00")
                # Build a complete minimal fixture: prior appearances for
                # high-use teammate + recipients, target game schedule input,
                # one durable report edition and postgame status/outcome rows.
                day = "2026-12-10"
                game_id = "0022600101"
                raw_rows = []
                for pid in ("high1", "r1", "r2"):
                    for i in range(1, 6):
                        prior_day = f"2026-11-0{i}"
                        raw_rows.append(_row(
                            prior_day, f"pg-{pid}-{i}", pid, team="T1",
                            opponent="T2", discipline=True,
                            known_from=_known(prior_day)))
                    raw_rows.append(_row(
                        day, game_id, pid, team="T1", opponent="T2",
                        discipline=True,
                        minute=0.0 if pid == "high1" else 30.0,
                        status="dnp" if pid == "high1" else "played",
                        known_from=_known(day)))
                service._save_appearances(
                    db, raw_rows, "2026-11-01T00:00:00+00:00")
                service._save_team_games(db, [
                    {"game": game_id, "date": day, "team": "T1",
                     "opponent": "T2", "pace": 100.0},
                    {"game": game_id, "date": day, "team": "T2",
                     "opponent": "T1", "pace": 100.0},
                ], "2026-11-01T00:00:00+00:00")
                schedule = {
                    "leagueSchedule": {"gameDates": [{
                        "gameDate": day,
                        "games": [{
                            "gameId": game_id, "gameDateEst": day,
                            "gameDateTimeUTC": f"{day}T23:00:00Z",
                            "weekNumber": 6, "gameStatus": 3,
                            "homeTeam": {"teamId": "1", "teamTricode": "T1"},
                            "awayTeam": {"teamId": "2", "teamTricode": "T2"},
                        }],
                    }]},
                }
                db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                           ("schedule", service.pack([schedule, None])))
                injury_history.ingest_edition(
                    db, make_edition(
                        "2026-12-09T18:00:00+00:00",
                        observed="2026-12-09T18:05:00+00:00",
                        game_id=game_id, date=day,
                        home="T1", away="T2", tipoff=f"{day}T23:00:00Z",
                        statuses=[(game_id, "high1", "Out", "T1")]),
                    recorded_at="2026-12-09T18:05:00+00:00")
                db.commit()
                # Archive status table drives postgame verification; report
                # table is not needed because durable editions are preferred.
                status_rows = [
                    {"game_id": game_id, "player_id": "high1", "team_id": "T1",
                     "played": False, "in_box_score": True, "starter": False,
                     "status": "Out", "reason": None, "comment": None},
                ] + [
                    {"game_id": game_id, "player_id": f"starter{i}",
                     "team_id": "T1", "played": True, "in_box_score": True,
                     "starter": True, "status": "played",
                     "reason": None, "comment": None} for i in range(5)
                ]
                inj_schema = pa.schema([
                    ("game_id", pa.string()), ("player_id", pa.string()),
                    ("team_id", pa.string()), ("status", pa.string()),
                    ("report_time", pa.string())])
                status_schema = pa.schema([
                    ("game_id", pa.string()), ("player_id", pa.string()),
                    ("team_id", pa.string()), ("played", pa.bool_()),
                    ("in_box_score", pa.bool_()), ("starter", pa.bool_()),
                    ("status", pa.string()), ("reason", pa.string()),
                    ("comment", pa.string())])
                pq.write_table(pa.Table.from_pylist([], schema=inj_schema),
                               archive / "fantasy-injury_report-2027.parquet")
                pq.write_table(pa.Table.from_pylist(status_rows,
                                                    schema=status_schema),
                               archive / "fantasy-player_game_status-2027.parquet")
                # C08 durable edition path through absence collection.
                store = absence_pilot.load_store(db)
                pregame = absence_pilot.collect_pregame_absence_cases(
                    store, db=db)
                self.assertEqual(pregame["reportSource"],
                                 "c08_durable_injury_report_editions")
                self.assertTrue(
                    pregame["reportProvenance"]["originEvidenceAuthoritative"])
                self.assertIn("high1", [
                    case["player"] for case in pregame["highUsageCases"]])

                # Normal CLI entry point on the temporary read-only copy shape.
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    absence_pilot.main([
                        "--db", str(db_path),
                        "--archive-dir", str(archive),
                        "--draws", "4", "--max-overall-cases", "10",
                        "--label-cutoff", "2026-12-15T23:59:59+00:00",
                        "--fit-cutoff", "2026-12-01T00:00:00+00:00"])
                report = json.loads(output.getvalue())
                self.assertEqual(report["version"],
                                 absence_pilot.ABSENCE_PILOT["version"])
                self.assertEqual(
                    report["provenance"]["evidenceClassification"],
                    "historical_retrospective_replay_not_real_evidence")
                self.assertFalse(report["provenance"]["realEvidenceBound"])
                self.assertFalse(report["gateDecision"]["passed"])
                self.assertEqual(report["gateDecision"]["reason"],
                                 "INSUFFICIENT_HOLDOUT_SAMPLE")
                self.assertEqual(
                    report["labelEvidence"]["adapterVersion"],
                    replay_labels.ADAPTER_VERSION)
                self.assertIn("pregameKnownReportedOutDesignations",
                              report["labelEvidence"])
            finally:
                db.close()


class OpportunityValidationEvidenceTest(unittest.TestCase):
    def _fixture(self):
        features = []
        histories = defaultdict(list)
        base_day = date(2026, 11, 20)
        for index in range(9):
            day = (base_day + timedelta(days=index * 2)).isoformat()
            game = f"og{index}"
            for team, opponent in (("DEN", "LAL"), ("LAL", "DEN")):
                features.append({
                    "featureVersion": opportunities.FEATURE_VERSION,
                    "source": opportunities.SOURCE, "game": game, "team": team,
                    "opponent": opponent, "date": day, "observedDate": day,
                    "availableFrom": opportunities.availability_timestamp(day),
                    "computedAt": "2026-12-20T00:00:00+00:00",
                    "liveBallTurnoversCommittedPer100": 10.0 if team == "DEN" else 11.0,
                    "nearRimFgaPer100": 25.0,
                    "opponentLiveBallTurnoversPer100": 10.0,
                    "opponentNearRimFgaPer100": 25.0,
                    "liveBallTurnoversCommitted": 8, "nearRimFga": 20,
                    "season": 2027,
                })
            for p in range(2):
                histories[f"p{p}"].append({
                    "game": game, "date": day, "player": f"p{p}",
                    "team": "DEN" if p % 2 == 0 else "LAL",
                    "opponent": "LAL" if p % 2 == 0 else "DEN",
                    "min": 30.0 + p, "starter": p < 2, "status": "played",
                    "known_from": _known(day),
                    "stl": (index + p) % 3, "blk": (index + 2 * p) % 2,
                    "tov": 1,
                })
        return histories, features

    def test_opportunity_validation_target_cutoff_revisions_missing_source_and_stat_targets(self):
        histories, features = self._fixture()
        # Target date in evaluation block; one player's stl field missing must
        # not be zero-filled (blk remains valid), one player missing an
        # unrelated full-score field (tov) remains valid for stl/blk, one DNP
        # and one future-known target are excluded.
        # Evaluation fixture dates are Nov20+2*i; choose Nov28 (i=4).
        target_p0 = histories["p0"][4]
        target_p0.pop("stl")
        histories["p1"][4].pop("tov")
        # Add a DNP and a future-observed target in the block.
        histories["p2"] = [
            {**histories["p0"][2], "player": "p2", "date": "2026-11-24",
             "game": "og2", "status": "dnp", "min": 0.0,
             "known_from": _known("2026-11-24")},
        ]
        histories["p3"] = []
        for index, row in enumerate(histories["p1"]):
            item = dict(row, player="p3")
            if index == 4:
                item["known_from"] = "2026-12-20T12:00:00+00:00"
                item["stl"] = 2
                item["blk"] = 1
            histories["p3"].append(item)
        report = opportunity_validation.evaluate_rare_events(
            dict(histories), features, start="2026-11-24",
            end="2026-12-02", max_cases=20, draws=20, min_prior_games=4,
            min_opponent_games=2, lookback_days=180,
            label_cutoff="2026-12-03T23:59:59+00:00")
        self.assertEqual(
            report["labelEvidence"]["evidenceClassification"],
            "contract_fixture_in_memory_not_real_evidence")
        self.assertFalse(report["provenance"]["realEvidenceBound"])
        self.assertFalse(report["provenance"]["candidateActivationAllowed"])
        self.assertEqual(report["provenance"]["labelAdapterVersion"],
                         replay_labels.ADAPTER_VERSION)
        # Missing stl row excluded for stl (no zero fill) but valid for blk.
        reasons = report["labelEvidence"]["targetExclusionReasons"]
        self.assertIn("MISSING_REQUIRED_STAT_FIELD:stl", reasons)
        self.assertIn("LABEL_KNOWN_AFTER_FIT_CUTOFF", reasons)
        self.assertIn("DOCUMENTED_NONAPPEARANCE_STATUS", reasons)
        self.assertEqual(report["context"]["nonplayedTargetRowsInBlock"], 1)
        # The future label is in the excluded sample.
        excluded = report["labelEvidence"]["excludedTargetSample"]
        self.assertTrue(any(row.get("labelStatus") == "unavailable"
                            for row in excluded))
        # Missing tov does not block separately verified stl/blk stat targets.
        self.assertGreater(report["sample"]["authoritativeTargetStatCases"]["stl"], 0)
        self.assertGreater(report["sample"]["authoritativeTargetStatCases"]["blk"], 0)
        self.assertEqual(report["stats"]["stl"]["n"],
                         report["sample"]["casesByStat"]["stl"])
        self.assertEqual(
            report["stats"]["stl"]["baseline"]["calibrationAtLeastOne"]["n"],
            report["stats"]["stl"]["n"])
        self.assertFalse(
            report["labelEvidence"]["fullFantasyScorePromotedFromStatTargets"])

        # Missing/invalid opportunity feature source: labelled unavailable, no
        # fabricated zero-fill, explicit coverage blocker.
        bad_features = [dict(f) for f in features]
        for f in bad_features:
            if f["game"] == "og4":
                f.pop("source", None)
        bad_report = opportunity_validation.evaluate_rare_events(
            dict(histories), bad_features, start="2026-11-24",
            end="2026-12-02", max_cases=20, draws=20, min_prior_games=4,
            min_opponent_games=2, lookback_days=180,
            label_cutoff="2026-12-03T23:59:59+00:00")
        self.assertGreater(bad_report["context"]["featureRowsInvalidSource"], 0)
        self.assertIn("FEATURE_SOURCE_IDENTITY_MISSING_OR_MISMATCH",
                      bad_report["context"]["featureInvalidSourceReasons"])
        self.assertTrue(bad_report["provenance"]["coverageBlockers"])
        self.assertLessEqual(bad_report["sample"]["casesByStat"]["stl"],
                             report["sample"]["casesByStat"]["stl"])

    def test_opportunity_validation_db_revision_cutoff_and_cli_main(self):
        histories, features = self._fixture()
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db_path = tmp / "c16c-opportunity.sqlite3"
            db = service.connect(db_path)
            try:
                # Save complete prior history then a target game with an
                # after-cutoff correction.
                rows = []
                for pid, p_rows in histories.items():
                    for row in p_rows:
                        if pid in {"p0", "p1"}:
                            rows.append({k: v for k, v in row.items()
                                         if k != "known_from"})
                rows.sort(key=lambda r: (r["date"], r["game"], r["player"]))
                service._save_appearances(
                    db, rows, "2026-11-19T00:00:00+00:00")
                target_day = "2026-11-28"
                target = next(r for r in rows
                              if r["player"] == "p0" and r["date"] == target_day)
                initial = dict(target, stl=1, blk=1)
                service._save_appearances(
                    db, [initial], "2026-11-29T12:00:00+00:00")
                corrected = dict(target, stl=3, blk=1)
                service._save_appearances(
                    db, [corrected], "2026-12-05T12:00:00+00:00")
                db.commit()
                loaded = opportunity_validation._load_histories(db)
                before = opportunity_validation.evaluate_rare_events(
                    loaded, features, start="2026-11-28", end="2026-11-28",
                    max_cases=10, draws=10, min_prior_games=4,
                    min_opponent_games=2, lookback_days=180,
                    db=db, label_cutoff="2026-11-30T00:00:00+00:00")
                after = opportunity_validation.evaluate_rare_events(
                    loaded, features, start="2026-11-28", end="2026-11-28",
                    max_cases=10, draws=10, min_prior_games=4,
                    min_opponent_games=2, lookback_days=180,
                    db=db, label_cutoff="2026-12-06T00:00:00+00:00")
                # Direct per-stat target check via canonical adapter.
                label_before = replay_labels.resolve_target_label(
                    db=db, game_id=initial["game"], player_id="p0",
                    as_of="2026-11-30T00:00:00+00:00",
                    scoring_weights=None, date=target_day)
                resolved_before = replay_labels.resolve_record_at(
                    db=db, game_id=initial["game"], player_id="p0",
                    as_of="2026-11-30T00:00:00+00:00")
                target_before = replay_labels.stat_target(
                    label_before, resolved_before["record"], "stl",
                    cutoff="2026-11-30T00:00:00+00:00")
                label_after = replay_labels.resolve_target_label(
                    db=db, game_id=initial["game"], player_id="p0",
                    as_of="2026-12-06T00:00:00+00:00",
                    scoring_weights=None, date=target_day)
                resolved_after = replay_labels.resolve_record_at(
                    db=db, game_id=initial["game"], player_id="p0",
                    as_of="2026-12-06T00:00:00+00:00")
                target_after = replay_labels.stat_target(
                    label_after, resolved_after["record"], "stl",
                    cutoff="2026-12-06T00:00:00+00:00")
                self.assertEqual(target_before["value"], 1.0)
                self.assertEqual(target_after["value"], 3.0)
                self.assertEqual(before["labelEvidence"]["evidenceClassification"],
                                 "historical_retrospective_rare_event_replay_not_real_evidence")
                self.assertEqual(
                    opportunity_validation._load_histories(db)["p0"][4]["stl"], 3)
                # Store features in DB and exercise CLI main entry point.
                opportunities.store_features(
                    db, features, commit=True)
                db.commit()
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    opportunity_validation.main([
                        "--db", str(db_path), "--start", "2026-11-24",
                        "--end", "2026-12-02", "--max-cases", "20",
                        "--draws", "10",
                        "--label-cutoff", "2026-12-03T23:59:59+00:00"])
                cli_report = json.loads(output.getvalue())
                self.assertEqual(cli_report["featureVersion"],
                                 opportunities.FEATURE_VERSION)
                self.assertIn("labelEvidence", cli_report)
                self.assertEqual(
                    cli_report["labelEvidence"]["evidenceClassification"],
                    "historical_retrospective_rare_event_replay_not_real_evidence")
                self.assertFalse(cli_report["provenance"]["realEvidenceBound"])
            finally:
                db.close()


class AdvancedReplayEvidenceTest(unittest.TestCase):
    def _build_db(self, path, *, provisional_eval=True, provisional_train=True,
                  source_revision="c16c-unit"):
        db = service.connect(path)
        source = Path(path).parent / f"adv-{Path(path).stem}"
        source.mkdir(parents=True, exist_ok=True)
        player_rows, team_rows, pbp_rows, poss_rows = [], [], [], []

        def quarter_row(i, player, team, opponent, day, game,
                        discipline=True):
            fga, fgm, fg3a, fg3m = 16, 7, 5, 2
            fta, ftm = 4, 3
            minutes = 30.0 + (i % 3)
            seconds = minutes * 60.0 / 4.0
            cells = [{"seconds": seconds, "attempts": [0, 0, 0],
                      "makes": [0, 0, 0]} for _ in range(4)]
            cells.append({"seconds": 0.0, "attempts": [0, 0, 0],
                          "makes": [0, 0, 0]})
            cells[2]["attempts"] = [fga - fg3a, fg3a, fta]
            cells[2]["makes"] = [fgm - fg3m, fg3m, ftm]
            return {
                "game": game, "date": day, "player": player, "team": team,
                "opponent": opponent, "min": minutes, "starter": True,
                "status": "played", "fga": fga, "fgm": fgm, "fg3a": fg3a,
                "fg3m": fg3m, "fta": fta, "ftm": ftm, "oreb": 1 + i % 2,
                "dreb": 4 + i % 3, "reb": 5 + i % 3 + i % 2,
                "ast": 3 + i % 4, "stl": 1 + i % 2, "blk": i % 2,
                "tov": 1 + i % 2, "pf": 2, "tf": 0, "ff": 0,
                "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
                "disciplineVerified": discipline,
                "quarter": cells,
                "periodCounts": {
                    stat: [0, 0, value, 0, 0]
                    for stat, value in (("oreb", 1), ("dreb", 4), ("ast", 3),
                                        ("stl", 1), ("blk", 0), ("tov", 1))},
            }

        start = date(2025, 11, 1)
        for i in range(16):
            day = (start + timedelta(days=2 * i)).isoformat()
            game = f"00225{i + 1:05d}"
            for player, team, opponent, primary in (
                    ("1001", "DEN", "LAL", "1001"),
                    ("1002", "LAL", "DEN", "1002")):
                # Eval block is 2025-11-29..2025-12-01 (i=14 -> Nov29).
                eval_target = i == 14
                train_target = i == 10  # 2025-11-21
                discipline = True
                if provisional_eval and eval_target:
                    discipline = False
                if provisional_train and train_target:
                    discipline = False
                row = quarter_row(i, player, team, opponent, day, game,
                                  discipline=discipline)
                db.execute(
                    "INSERT OR REPLACE INTO appearances"
                    "(game,player,date,body,known_from) VALUES (?,?,?,?,?)",
                    (game, player, day, service.pack(row),
                     "2025-10-31T00:00:00+00:00"))
                player_rows.append(_box_row(
                    game, day, player, team, opponent))
            for team, opponent in (("DEN", "LAL"), ("LAL", "DEN")):
                team_rows.append(_team_row(game, day, team, opponent))
                db.execute(
                    "INSERT OR REPLACE INTO team_games(game,team,body) "
                    "VALUES (?,?,?)",
                    (game, team, service.pack({
                        "game": game, "team": team, "date": day,
                        "opponent": opponent, "pace": 100.0,
                        "off_rating": 115.0, "def_rating": 110.0,
                        "opp_tov_per100": 13.0,
                        "opp_misses_per100": 45.0,
                        "opp_fta_per100": 22.0})))
            pbp_rows.extend(_pbp_rows(
                game, day, "DEN", "LAL", "1001", "1002", home_zero=False))
            poss_rows.extend(_possession_rows(
                game, "DEN", "LAL", "1001", "1002", home_zero=False))
        db.commit()
        pq.write_table(pa.Table.from_pylist(player_rows),
                       source / "llimllib_player_game_logs_2026.parquet")
        pq.write_table(pa.Table.from_pylist(team_rows),
                       source / "llimllib_team_game_logs_2026.parquet")
        pq.write_table(pa.Table.from_pylist(pbp_rows),
                       source / "ramiro_pbp_2026.parquet")
        pq.write_table(pa.Table.from_pylist(poss_rows),
                       source / "ramiro_possessions_2026.parquet")
        advanced_stats.extract_advanced_features(
            db, [2026], source_dir=source, cutoff="2025-11-29",
            source_revision=source_revision,
            computed_at="2025-11-30T00:00:00+00:00")
        # Origin-known scoring snapshot with discipline weights so the
        # provisional fixture is exercised under exact league scoring.
        snapshot_weights = {**WEIGHTS}
        issued = "2025-10-01T00:00:00+00:00"
        body = {
            "schemaVersion": 1, "modelVersion": VERSION,
            "scoringVersion": scoring_version(snapshot_weights),
            "issuedAt": issued, "scoringWeights": snapshot_weights,
            "people": {}, "forecasts": {}, "results": {}, "forms": {},
            "sources": {}, "state": "partial", "dataThrough": "2025-09-30",
            "validation": None, "scheduleWeeksByDate": {},
        }
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                   ("L", "7", issued, service.pack(body)))
        db.commit()
        return db

    def test_advanced_replay_excludes_provisional_fpts_keeps_stat_targets_and_cli(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "c16c-advanced.sqlite3"
            db = self._build_db(path)
            try:
                report = av.replay(
                    db, start="2025-11-29", end="2025-12-01",
                    train_start="2025-11-17", train_end="2025-11-27",
                    max_cases=2, max_train_cases=4, draws=20,
                    min_prior_games=8, min_opponent_games=5,
                    label_cutoff="2025-12-02T12:00:00+00:00",
                    fit_cutoff="2025-11-29T00:00:00+00:00")
                self.assertEqual(
                    report["configuration"]["scoringWeights"]["tf"], -0.5)
                self.assertEqual(report["sample"]["featureEvaluationCasesCollected"], 2)
                self.assertEqual(report["sample"]["authoritativeFptsEvaluationCases"], 1)
                self.assertEqual(
                    report["sample"]["diagnosticNonAuthoritativeEvaluationCases"], 1)
                self.assertEqual(report["baseline"]["metrics"]["n"], 1)
                self.assertEqual(report["baseline"]["authoritativeFptsCohort"], 1)
                self.assertIn("provisional",
                              report["labelEvidence"]["evaluationLabelStatusCounts"])
                self.assertGreater(
                    report["labelEvidence"]["thresholds"]["excludedTrainingRows"], 0)
                self.assertIn(
                    "DISCIPLINE_UNVERIFIED_REQUIRED",
                    report["labelEvidence"]["thresholds"]["exclusionReasons"])
                self.assertGreater(
                    report["labelEvidence"]["statTargetCaseCounts"]["evaluation"]["ast"], 0)
                self.assertFalse(
                    report["labelEvidence"]["fullFantasyScorePromotedFromStatTargets"])
                joint_arm = report["arms"]["joint"]
                self.assertEqual(joint_arm["sample"]["authoritativeFptsCases"], 1)
                self.assertEqual(joint_arm["sample"]["diagnosticCases"], 1)
                self.assertFalse(joint_arm["gate"]["passed"])
                self.assertIn("INSUFFICIENT_AUTHORITATIVE_EVALUATION_CASES",
                              joint_arm["gate"]["reason"])
                # Component stat metrics remain available on separately valid
                # stat targets even where full fantasy score is provisional.
                self.assertGreaterEqual(
                    joint_arm["componentMetrics"]["ast"]["n"], 1)
                self.assertEqual(
                    report["gateDecision"]["evidenceClassification"],
                    "historical_retrospective_ablation_not_real_evidence")
                self.assertFalse(report["gateDecision"]["realEvidenceBound"])
                self.assertFalse(report["gateDecision"]["candidateActivationAllowed"])

                # CLI entry point on the same temporary fixture DB.
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    av.main([
                        "--db", str(path), "--start", "2025-11-29",
                        "--end", "2025-12-01", "--train-start", "2025-11-17",
                        "--train-end", "2025-11-27", "--max-cases", "2",
                        "--max-train-cases", "4", "--draws", "20",
                        "--label-cutoff", "2025-12-02T12:00:00+00:00",
                        "--fit-cutoff", "2025-11-29T00:00:00+00:00"])
                cli_report = json.loads(output.getvalue())
                self.assertEqual(
                    cli_report["sample"]["authoritativeFptsEvaluationCases"], 1)
                self.assertEqual(
                    cli_report["labelEvidence"]["adapterVersion"],
                    replay_labels.ADAPTER_VERSION)
            finally:
                db.close()

    def test_advanced_replay_after_cutoff_correction_invariant_and_unverified_source(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "c16c-advanced-correction.sqlite3"
            db = self._build_db(path)
            try:
                # Save a post-cutoff correction to an evaluation target and a
                # training target; label cutoff stays before the correction.
                corrected_rows = []
                original_score = None
                corrected_score = None
                for (body,) in db.execute(
                        "SELECT body FROM appearances ORDER BY date, game, player"):
                    row = service.unpack(body)
                    if row["date"] == "2025-12-01" and row["player"] == "1002":
                        original_score = score(row, WEIGHTS)
                        row = _with_pts(row, row["pts"] + 10)
                        corrected_score = score(row, WEIGHTS)
                        corrected_rows.append(row)
                service._save_appearances(
                    db, corrected_rows, "2025-12-05T00:00:00+00:00")
                db.commit()
                early = replay_labels.resolve_target_label(
                    db=db, game_id="0022500016", player_id="1002",
                    as_of="2025-12-02T12:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2025-12-01")
                late = replay_labels.resolve_target_label(
                    db=db, game_id="0022500016", player_id="1002",
                    as_of="2025-12-06T00:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2025-12-01")
                self.assertAlmostEqual(early["authoritativeFpts"],
                                       original_score)
                self.assertAlmostEqual(late["authoritativeFpts"],
                                       corrected_score)
                self.assertNotEqual(early["labelRevisionId"],
                                    late["labelRevisionId"])
                report = av.replay(
                    db, start="2025-11-29", end="2025-12-01",
                    train_start="2025-11-17", train_end="2025-11-27",
                    max_cases=2, max_train_cases=4, draws=20,
                    min_prior_games=8, min_opponent_games=5,
                    label_cutoff="2025-12-02T12:00:00+00:00",
                    fit_cutoff="2025-11-29T00:00:00+00:00")
                # Provisional row's earlier revision is selected (still
                # provisional, not authorised), and authoritative cohort is 1.
                self.assertEqual(report["sample"]["authoritativeFptsEvaluationCases"], 1)
                self.assertEqual(
                    report["labelEvidence"]["evaluationLabelStatusCounts"].get(
                        "provisional"), 1)
                self.assertEqual(report["baseline"]["metrics"]["n"], 1)
            finally:
                db.close()

            path2 = Path(tmp) / "c16c-advanced-nosource.sqlite3"
            db2 = self._build_db(path2, source_revision=None)
            try:
                unverified_provenance = {
                    "verified": False,
                    "reason": "MISSING_SOURCE_REVISION",
                    "source": advanced_stats.SOURCE,
                    "provider": advanced_stats.PROVIDER,
                    "featureVersion": advanced_stats.FEATURE_VERSION,
                    "sourceRevision": None,
                    "availableFromMax": None,
                    "origin": "2025-11-29T00:00:00+00:00",
                }
                with mock.patch.object(av, "_source_provenance_check",
                                       return_value=unverified_provenance):
                    report2 = av.replay(
                        db2, start="2025-11-29", end="2025-12-01",
                        train_start="2025-11-17", train_end="2025-11-27",
                        max_cases=2, max_train_cases=4, draws=20,
                        min_prior_games=8, min_opponent_games=5,
                        label_cutoff="2025-12-02T12:00:00+00:00",
                        fit_cutoff="2025-11-29T00:00:00+00:00")
                self.assertEqual(
                    report2["labelEvidence"]["originInputProvenance"]
                    ["advancedFeatures"]["evaluationSourceUnverifiedCases"], 2)
                self.assertEqual(report2["sample"]["authoritativeFptsEvaluationCases"], 0)
                self.assertEqual(report2["baseline"]["metrics"],
                                 {"n": 0})
                self.assertFalse(report2["arms"]["joint"]["gate"]["passed"])
                self.assertTrue(any("source provenance" in blocker.lower()
                                    or "insufficient" in blocker.lower()
                                    for blocker in report2["coverageBlockers"]))
            finally:
                db2.close()


class ClosingValidationBehaviorTest(unittest.TestCase):
    def test_closing_validation_checked_functions_reject_missing_quarter_and_mismatch(self):
        # closing_validation is an official-gamebook quantitative
        # reconciliation helper, not a fantasy-score/gate path: demonstrate
        # that missing quarter and mismatched closing counts are rejected.
        fixture = closing_validation.load_official_examples()
        report = closing_validation.reconcile_fixture_examples(fixture)
        self.assertTrue(report["allOk"], report)
        example = fixture["examples"][0]
        official_q4 = (example.get("q4Box") or [None])[0]
        self.assertIsNotNone(official_q4)
        row_missing_q = {"min": 30.0, "quarter": []}
        mismatches = closing_validation._q4_closing_checks(
            row_missing_q, official_q4)
        self.assertIn("missing_quarter", mismatches)
        corrupted = dict(example)
        corrupted.pop("finalBox", None)
        self.assertFalse(closing_validation.fixture_integrity_checks(
            corrupted)["ok"])
        # Checked functions contain no raw FPTS scoring/threshold consumers.
        self.assertFalse(hasattr(closing_validation, "frozen_thresholds"))
        self.assertFalse(hasattr(closing_validation, "score_target"))
        self.assertTrue(hasattr(closing_validation,
                                "reconcile_official_example"))


if __name__ == "__main__":
    unittest.main()
