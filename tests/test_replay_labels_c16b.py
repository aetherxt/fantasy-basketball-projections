"""C16b acceptance tests: canonical replay labels for role, thin-history and
short-game replay paths.

All databases are temporary synthetic fixtures; none of these tests touch the
baseline/main database or make a real-evidence / activation claim.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from . import (replay_labels, role_validation, schedule, service, short_game,
               thin_history)
from . import test_grading_consumers as tgc
from .model import VERSION, scoring_version
from .test_form import fill_quarter_counts

SELECTED = dict(tgc.SELECTED_WEIGHTS)
ZERO_DISCIPLINE = dict(tgc.ZERO_DISCIPLINE_WEIGHTS)
ISSUED = "2026-08-01T00:00:00+00:00"
GRADING_CUTOFF = "2026-12-20T00:00:00+00:00"
EARLY_CUTOFF = "2026-12-05T00:00:00+00:00"


def _row(day, game, player="p0", *, minutes=30.0, pts=24,
         discipline=True, status="played", team="DEN", opponent="LAL"):
    if status == "dnp":
        return {
            "game": game, "date": day, "player": player, "team": team,
            "opponent": opponent, "min": 0, "status": "dnp",
            "disciplineVerified": bool(discipline),
        }
    row = tgc.row_for(
        day, game, player, status=status, discipline=discipline,
        minutes=minutes, pts=pts)
    row["team"] = team
    row["opponent"] = opponent
    row["starter"] = True
    row["reb"] = row["oreb"] + row["dreb"]
    # C18 profile donors require a coherent points identity; choose counts
    # nearest the standard fixture box for the requested synthetic points.
    int_pts = max(0, int(pts))
    best = None
    for cand_fgm in range(0, 18):
        for cand_fg3m in range(0, min(9, cand_fgm + 1)):
            if cand_fgm - cand_fg3m > 9:
                continue
            for cand_ftm in range(0, 7):
                if 2 * cand_fgm + cand_fg3m + cand_ftm != int_pts:
                    continue
                score = (abs(cand_fgm - 8) + abs(cand_fg3m - 3)
                         + abs(cand_ftm - 5))
                if best is None or score < best[0]:
                    best = (score, cand_fgm, cand_fg3m, cand_ftm)
    if best is None:
        cand_fgm = max(0, (int_pts - min(6, int_pts)) // 2)
        best = (0, cand_fgm, 0, min(6, int_pts))
    _score, fgm, fg3m, ftm = best
    row.update({"pts": int_pts, "fgm": fgm, "fga": 17,
                "fg3m": fg3m, "fg3a": 8, "ftm": ftm, "fta": 6})
    row["quarter"] = [
        {"seconds": row["min"] * 60 / 4, "attempts": [0, 0, 0],
         "makes": [0, 0, 0]}
        for _ in range(4)
    ]
    row["quarter"].append(
        {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    fill_quarter_counts(row, period=3)
    return row


def _missing_count_row(day, game, player="p0", *, missing="fgm", **kwargs):
    row = _row(day, game, player, **kwargs)
    row.pop(missing, None)
    return row


def _snapshot_body(weights, issued, people):
    return {
        "schemaVersion": 1, "modelVersion": VERSION,
        "scoringVersion": scoring_version(weights), "issuedAt": issued,
        "scoringWeights": dict(weights), "people": people or {},
        "forecasts": {}, "results": {}, "forms": {}, "sources": {},
        "state": "partial", "dataThrough": "2026-07-01",
        "validation": None, "scheduleWeeksByDate": {},
    }


def _make_db(path, rows, *, weights=SELECTED, issued=ISSUED, people=None,
             save=True):
    db = service.connect(path)
    body = _snapshot_body(weights, issued, people)
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               ("L", "R", issued, service.pack(body)))
    games = {}
    for row in rows:
        if row.get("date") and row.get("game"):
            games[(str(row["date"])[:10], str(row["game"]))] = row
    payload = {
        "season": "2026", "source": "synthetic_c16b_test_fixture",
        "teams": {"DEN": "DEN", "LAL": "LAL", "AAA": "AAA", "T1": "T1"},
        "games": [
            {"gameId": game, "week": 1, "date": day,
             "tipoff": day + "T19:00:00+00:00",
             "home": "DEN", "away": "LAL"}
            for (day, game) in sorted(games)
        ],
    }
    schedule.store_schedule_revision(
        db, payload, source="synthetic_c16b_test_fixture",
        known_from=issued, season="2026", recorded_at=issued)
    if save:
        service._save_appearances(db, rows, issued)
    db.commit()
    return db


def _role_prior_rows(players=("p0",), count=20):
    rows = []
    start = date(2026, 9, 2)
    for player in players:
        for i in range(count):
            day = (start + timedelta(days=i * 3)).isoformat()
            rows.append(_row(day, f"role-{player}-{i}", player, minutes=32,
                             pts=22))
    return rows


def _thin_base_rows(extra_players=()):
    rows = []
    start = date(2026, 9, 2)
    for i in range(12):
        day = (start + timedelta(days=i * 3)).isoformat()
        rows.append(_row(day, f"thin-base-{i}", "p_other", minutes=30,
                         pts=24))
    for player in ("p_thin",) + tuple(extra_players):
        for i in range(3):
            day = (start + timedelta(days=i * 3)).isoformat()
            rows.append(_row(day, f"thin-{player}-{i}", player, minutes=30,
                             pts=24))
    return rows


def _short_base_rows(players=("p_short",)):
    rows = []
    start = date(2026, 9, 2)
    for player in tuple(players) + ("p_donor",):
        for i in range(8):
            day = (start + timedelta(days=i * 3)).isoformat()
            rows.append(_row(day, f"short-{player}-{i}", player,
                             minutes=30, pts=24))
    rows.append(_row("2026-11-25", "short-donor-short", "p_donor",
                     minutes=10, pts=8))
    return rows


def _run_role(rows, *, weights=SELECTED, cutoff=GRADING_CUTOFF,
              start="2026-12-01", end="2026-12-01", max_cases=6, draws=4,
              focus="p0"):
    with tempfile.TemporaryDirectory() as tmp:
        db = _make_db(Path(tmp) / "role.db", rows, weights=weights)
        try:
            return role_validation.replay(
                db, start=start, end=end, max_cases=max_cases, draws=draws,
                focus=focus, grading_cutoff=cutoff)
        finally:
            db.close()


def _run_thin(rows, *, weights=SELECTED, cutoff=GRADING_CUTOFF,
              draws=4, max_cases=6):
    with tempfile.TemporaryDirectory() as tmp:
        db = _make_db(Path(tmp) / "thin.db", rows, weights=weights)
        try:
            return thin_history.replay(
                db, draws=draws, max_cases=max_cases, grading_cutoff=cutoff)
        finally:
            db.close()


def _run_short(rows, *, weights=SELECTED, cutoff=GRADING_CUTOFF,
               draws=4, max_cases=6):
    with tempfile.TemporaryDirectory() as tmp:
        db = _make_db(Path(tmp) / "short.db", rows, weights=weights)
        try:
            return short_game.replay(
                db, draws=draws, max_cases=max_cases, include_archive=False,
                grading_cutoff=cutoff)
        finally:
            db.close()


class SharedReplayLabelAdapterTest(unittest.TestCase):
    def test_label_statuses_and_metric_accessors(self):
        adapter = replay_labels.ReplayLabelAdapter(
            None, grading_cutoff=GRADING_CUTOFF,
            source_mode="histories_row")
        valid = _row("2026-12-01", "g1")
        valid["_known_from"] = "2026-12-02T05:00:00+00:00"

        auth = adapter.label_for_row(
            valid, scoring_weights=SELECTED, source_mode="histories_row",
            require_recorded_availability=True)
        self.assertEqual(auth["labelStatus"], "authoritative")
        self.assertEqual(auth["labelEligibility"], "authoritative")
        self.assertTrue(replay_labels.is_authoritative_label(auth))
        self.assertAlmostEqual(replay_labels.authoritative_fpts(auth), 25.1)
        self.assertEqual(replay_labels.verified_minutes(auth), 30.0)
        self.assertIsNone(replay_labels.diagnostic_fpts(auth))
        self.assertEqual(auth["labelContractVersion"],
                         replay_labels.CONTRACT_VERSION)
        self.assertIn("normalizedCounts", auth["boxCountEvidence"])

        provisional_row = _row("2026-12-01", "g1", discipline=False)
        provisional_row["_known_from"] = "2026-12-02T05:00:00+00:00"
        provisional = adapter.label_for_row(
            provisional_row, scoring_weights=SELECTED,
            source_mode="histories_row", require_recorded_availability=True)
        self.assertEqual(provisional["labelStatus"], "provisional")
        self.assertEqual(provisional["labelEligibility"],
                         "provisional_diagnostic")
        self.assertFalse(provisional["authoritative"])
        self.assertIsNone(replay_labels.authoritative_fpts(provisional))
        self.assertAlmostEqual(
            replay_labels.diagnostic_fpts(provisional), 25.1)
        self.assertEqual(replay_labels.verified_minutes(provisional), 30.0)
        self.assertIn("DISCIPLINE_UNVERIFIED_REQUIRED",
                      provisional["reasons"])

        zero_weights = adapter.label_for_row(
            provisional_row, scoring_weights=ZERO_DISCIPLINE,
            source_mode="histories_row", require_recorded_availability=True)
        self.assertEqual(zero_weights["labelStatus"], "authoritative")
        self.assertTrue(replay_labels.is_authoritative_label(zero_weights))

        legacy_row = _row("2026-12-01", "g1")
        legacy_row["_known_from"] = "2026-12-02T05:00:00+00:00"
        legacy = adapter.label_for_row(
            legacy_row, scoring_weights=SELECTED, source_mode="histories_row",
            require_recorded_availability=True,
            known_from="")
        self.assertEqual(legacy["labelStatus"], "legacy_diagnostic")
        self.assertFalse(legacy["authoritative"])
        self.assertIsNone(replay_labels.authoritative_fpts(legacy))
        self.assertAlmostEqual(replay_labels.diagnostic_fpts(legacy), 25.1)

        missing = adapter.label_for_row(
            _missing_count_row("2026-12-01", "g1"), scoring_weights=SELECTED,
            source_mode="histories_row", require_recorded_availability=False)
        self.assertEqual(missing["labelStatus"], "pending")
        self.assertEqual(missing["labelEligibility"],
                         "pending_unknown_incomplete")
        self.assertIsNone(missing["labelValue"])
        self.assertIsNone(replay_labels.authoritative_fpts(missing))
        self.assertEqual(replay_labels.verified_minutes(missing), 30.0)
        self.assertEqual(missing["missingInputs"], ["fgm"])

        dnp = adapter.label_for_row(
            _row("2026-12-01", "g1", status="dnp"), scoring_weights=SELECTED,
            source_mode="histories_row", require_recorded_availability=False)
        self.assertEqual(dnp["labelStatus"], "excluded_nonappearance")
        self.assertIsNone(dnp["labelValue"])
        self.assertFalse(dnp["playedVerified"])

        cutoff_row = _row("2026-12-01", "g1")
        cutoff_row["_known_from"] = "2026-12-25T05:00:00+00:00"
        future = adapter.label_for_row(
            cutoff_row, scoring_weights=SELECTED,
            source_mode="histories_row", require_recorded_availability=True)
        self.assertEqual(future["labelStatus"], "unavailable")
        self.assertEqual(future["labelEligibility"],
                         "future_after_grading_cutoff")
        self.assertFalse(future["playedVerified"])

    def test_frozen_thresholds_exclude_non_authoritative_labels(self):
        valid = _row("2026-11-20", "valid", discipline=True)
        valid["_known_from"] = "2026-11-21T05:00:00+00:00"
        provisional = _row("2026-11-21", "prov", discipline=False)
        provisional["_known_from"] = "2026-11-22T05:00:00+00:00"
        missing = _missing_count_row("2026-11-22", "missing")
        missing["_known_from"] = "2026-11-23T05:00:00+00:00"
        dnp = _row("2026-11-23", "dnp", status="dnp")
        dnp["_known_from"] = "2026-11-24T05:00:00+00:00"
        legacy = _row("2026-11-24", "legacy")
        late = _row("2026-11-25", "late")
        late["_known_from"] = "2026-12-10T05:00:00+00:00"
        zero_valid = _row("2026-11-20", "zero", discipline=False)
        zero_valid["_known_from"] = "2026-11-21T05:00:00+00:00"

        histories = {"p": [valid, provisional, missing, dnp, legacy, late]}
        for module in (thin_history, short_game):
            with self.subTest(module=module.__name__):
                thresholds, meta = module.frozen_thresholds(
                    histories, SELECTED, "2026-12-01",
                    grading_cutoff="2026-12-01T00:00:00+00:00",
                    require_recorded_availability=True)
                self.assertEqual(meta["trainingGames"], 1)
                self.assertEqual(thresholds[0], 25.1)
                counts = meta["labelCounts"]
                self.assertEqual(counts["authoritative"], 1)
                self.assertEqual(counts["provisional"], 1)
                self.assertEqual(counts["pending"], 1)
                self.assertEqual(counts["excludedNonappearance"], 1)
                self.assertEqual(counts["legacyBlank"], 1)
                self.assertEqual(counts["futureAfterCutoff"], 1)

                zero_thresholds, zero_meta = module.frozen_thresholds(
                    {"p": [zero_valid]}, ZERO_DISCIPLINE, "2026-12-01",
                    grading_cutoff="2026-12-01T00:00:00+00:00",
                    require_recorded_availability=True)
                self.assertEqual(zero_meta["trainingGames"], 1)
                self.assertEqual(len(zero_thresholds), 2)

        # Direct exploratory helper without revision history remains usable
        # for explicit in-memory rows, but is labelled accordingly.
        direct_thresholds, direct_meta = thin_history.frozen_thresholds(
            {"p": [_row("2026-11-20", "direct")]}, SELECTED, "2026-12-01")
        self.assertEqual(direct_meta["trainingGames"], 1)
        self.assertEqual(len(direct_thresholds), 2)


class RoleReplayLabelGateTest(unittest.TestCase):
    def test_role_authoritative_provisional_missing_dnp_and_zero_discipline(self):
        prior = _role_prior_rows()
        valid = _run_role(prior + [_row("2026-12-01", "target")])
        self.assertEqual(valid["readiness"]["authoritativeCases"], 1)
        self.assertTrue(valid["readiness"]["authoritativeFptsReady"])
        self.assertEqual(valid["all"]["models"]["currentModel"]["n"], 1)
        self.assertEqual(valid["labels"]["statusCounts"]["authoritative"], 1)
        self.assertFalse(valid["releaseGate"]["defaultModelChangedByReplay"])
        self.assertFalse(valid["releaseGate"]["promotedCandidate"])

        provisional = _run_role(prior + [
            _row("2026-12-01", "target", discipline=False)])
        self.assertEqual(provisional["readiness"]["authoritativeCases"], 0)
        self.assertEqual(provisional["readiness"]["provisionalCases"], 1)
        self.assertEqual(provisional["all"]["models"]["currentModel"]["n"], 0)
        self.assertIsNone(
            provisional["all"]["models"]["currentModel"]["crps"])
        self.assertEqual(
            provisional["all"]["models"]["currentModel"]["nMinutes"], 1)
        self.assertEqual(
            provisional["diagnosticCohorts"]["provisional"]["n"], 1)
        self.assertAlmostEqual(
            provisional["diagnosticCohorts"]["provisional"]["models"]
            ["currentModel"]["crps"],
            provisional["diagnosticCohorts"]["provisional"]["models"]
            ["currentModel"]["crps"])
        self.assertFalse(provisional["releaseGate"]["passed"])
        self.assertIsNone(provisional["releaseGate"]["promotedCandidate"])
        self.assertEqual(provisional["releaseGate"]["reason"],
                         "INSUFFICIENT_AUTHORITATIVE_FPTS_SAMPLE")
        self.assertFalse(provisional["releaseGate"]["defaultModelChangedByReplay"])

        zero = _run_role(prior + [
            _row("2026-12-01", "target", discipline=False)],
            weights=ZERO_DISCIPLINE)
        self.assertEqual(zero["readiness"]["authoritativeCases"], 1)
        self.assertEqual(zero["labels"]["statusCounts"]["authoritative"], 1)

        missing = _run_role(prior + [
            _missing_count_row("2026-12-01", "target")])
        self.assertEqual(missing["readiness"]["authoritativeCases"], 0)
        self.assertEqual(missing["readiness"]["pendingScoreCases"], 1)
        self.assertEqual(missing["readiness"]["minutesCases"], 1)
        self.assertEqual(missing["all"]["models"]["currentModel"]["n"], 0)
        self.assertIsNone(missing["all"]["models"]["currentModel"]["crps"])
        self.assertEqual(
            missing["all"]["models"]["currentModel"]["fieldCounts"]
            ["minutesAbsError"], 1)
        self.assertEqual(missing["labels"]["statusCounts"]["pending"], 1)
        self.assertTrue(
            any("MISSING_REQUIRED_SCORING_EVIDENCE" in reason
                for reason in missing["labels"]["missingReasonCounts"]))

        dnp = _run_role(prior + [
            _row("2026-12-01", "target", status="dnp")])
        self.assertEqual(dnp["sample"]["cases"], 0)
        self.assertEqual(dnp["labels"]["statusCounts"]
                         ["excluded_nonappearance"], 1)
        self.assertEqual(dnp["labels"]["outcomeExclusions"],
                         {"excluded_nonappearance": 1})
        self.assertEqual(dnp["readiness"]["authoritativeCases"], 0)
        self.assertFalse(dnp["releaseGate"]["passed"])

    def test_role_mixed_denominators_diagnostic_and_case_membership(self):
        prior = _role_prior_rows(players=("p0", "p1"))
        rows = prior + [
            _row("2026-12-01", "target-valid", "p0"),
            _row("2026-12-01", "target-prov", "p1", discipline=False),
        ]
        report = _run_role(rows)
        self.assertEqual(report["sample"]["cases"], 2)
        self.assertEqual(report["sample"]["authoritativeCases"], 1)
        self.assertEqual(report["sample"]["provisionalCases"], 1)
        self.assertEqual(report["sample"]["minutesCases"], 2)
        current = report["all"]["models"]["currentModel"]
        self.assertEqual(current["n"], 1)
        self.assertEqual(current["nMinutes"], 2)
        self.assertEqual(current["fieldCounts"]["crps"], 1)
        self.assertEqual(current["fieldCounts"]["minutesAbsError"], 2)
        paired = report["all"]["pairedChangeVsCurrent"]["fastRole"]
        self.assertEqual(paired["n"], 1)
        self.assertEqual(paired["nMinutes"], 2)
        self.assertEqual(paired["fieldCounts"]["crps"], 1)
        self.assertEqual(
            report["diagnosticCohorts"]["provisional"]["n"], 1)
        self.assertTrue(
            report["diagnosticCohorts"]["provisional"]["diagnosticOnly"])
        self.assertEqual(len(report["caseLedger"]), 2)
        self.assertEqual(
            {row["labelStatus"] for row in report["caseLedger"]},
            {"authoritative", "provisional"})

    def test_role_after_cutoff_correction_expired_and_future_revision(self):
        prior = _role_prior_rows()
        initial = _row("2026-12-01", "target", pts=24)
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(Path(tmp) / "role.db", prior + [initial])
            try:
                # Correction observed after EARLY_CUTOFF.
                corrected = _row("2026-12-01", "target", pts=40)
                corrected["fgm"] = 12
                corrected["fga"] = 20
                corrected["fg3m"] = 4
                corrected["fg3a"] = 8
                corrected["ftm"] = 6
                corrected["fta"] = 7
                # Complete box evidence: 2*12 + 4 + 6 = 34.
                corrected["pts"] = 34
                service._save_appearances(
                    db, [corrected], "2026-12-12T05:00:00+00:00")
                db.commit()
                before = role_validation.replay(
                    db, start="2026-12-01", end="2026-12-01",
                    max_cases=4, draws=4, focus="p0",
                    grading_cutoff=EARLY_CUTOFF)
                after = role_validation.replay(
                    db, start="2026-12-01", end="2026-12-01",
                    max_cases=4, draws=4, focus="p0",
                    grading_cutoff="2026-12-15T00:00:00+00:00")
                self.assertEqual(before["sample"]["authoritativeCases"], 1)
                self.assertEqual(after["sample"]["authoritativeCases"], 1)
                before_case = before["caseLedger"][0]
                after_case = after["caseLedger"][0]
                self.assertEqual(before_case["caseId"], after_case["caseId"])
                self.assertNotEqual(before_case["actualFpts"],
                                    after_case["actualFpts"])
                self.assertNotEqual(before_case["labelRevisionId"],
                                    after_case["labelRevisionId"])
                self.assertEqual(before_case["labelAvailableAt"], ISSUED)
                self.assertEqual(after_case["labelAvailableAt"],
                                 "2026-12-12T05:00:00+00:00")
                # Forecast draws are pinned across the outcome correction.
                self.assertEqual(before_case["forecastDrawSha256"],
                                 after_case["forecastDrawSha256"])
                # Earlier revision selected at EARLY_CUTOFF; later excluded.
                self.assertEqual(before["labels"]
                                 ["afterCutoffCorrectionExcluded"], 1)
                self.assertEqual(before["labels"]
                                 ["preservesEarlierRevision"], 1)
            finally:
                db.close()

        # Future-only (no revision known at cutoff) is unavailable.
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(Path(tmp) / "future.db", prior, save=True)
            try:
                service._save_appearances(
                    db, [_row("2026-12-01", "target")],
                    "2026-12-12T05:00:00+00:00")
                db.commit()
                report = role_validation.replay(
                    db, start="2026-12-01", end="2026-12-01",
                    max_cases=4, draws=4, focus="p0",
                    grading_cutoff=EARLY_CUTOFF)
                self.assertEqual(report["sample"]["cases"], 0)
                self.assertEqual(report["labels"]["futureAfterCutoff"], 1)
                self.assertEqual(
                    report["labels"]["outcomeExclusions"],
                    {"future_after_grading_cutoff": 1})
            finally:
                db.close()

        # Expired/pruned revision is explicit unavailable.
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(
                Path(tmp) / "expired.db",
                prior + [_row("2026-12-01", "target")])
            try:
                db.execute(
                    "DELETE FROM appearances WHERE game='target' AND player='p0'")
                db.execute(
                    "DELETE FROM appearance_revisions "
                    "WHERE game='target' AND player='p0'")
                db.commit()
                report = role_validation.replay(
                    db, start="2026-12-01", end="2026-12-01",
                    max_cases=4, draws=4, focus="p0",
                    grading_cutoff=GRADING_CUTOFF)
                self.assertEqual(report["sample"]["cases"], 0)
                self.assertEqual(report["labels"]["expiredRevisionUnavailable"], 1)
                self.assertEqual(
                    report["labels"]["outcomeExclusions"],
                    {"unavailable_expired_revision": 1})
            finally:
                db.close()


class ThinHistoryReplayLabelGateTest(unittest.TestCase):
    def test_thin_authoritative_provisional_missing_dnp_and_zero_discipline(self):
        base = _thin_base_rows()
        valid = _run_thin(base + [
            _row("2026-12-02", "thin-target", "p_thin", minutes=28, pts=20)])
        holdout = valid["blocks"]["holdout"]
        self.assertEqual(holdout["readiness"]["authoritativeCases"], 1)
        self.assertTrue(holdout["readiness"]["authoritativeFptsReady"])
        self.assertEqual(
            holdout["overall"]["models"]["rolePriorCandidate"]["n"], 1)
        self.assertEqual(holdout["labels"]["statusCounts"]["authoritative"], 1)
        self.assertFalse(valid["gateDecision"]["passed"])
        self.assertIsNone(valid["gateDecision"]["promotedCandidate"])
        self.assertFalse(valid["gateDecision"]["defaultModelChangedByReplay"])

        provisional = _run_thin(base + [
            _row("2026-12-02", "thin-target", "p_thin", minutes=28, pts=20,
                 discipline=False)])
        holdout = provisional["blocks"]["holdout"]
        self.assertEqual(holdout["readiness"]["authoritativeCases"], 0)
        self.assertEqual(holdout["readiness"]["provisionalCases"], 1)
        self.assertEqual(
            holdout["overall"]["models"]["rolePriorCandidate"]["n"], 0)
        self.assertIsNone(
            holdout["overall"]["models"]["rolePriorCandidate"]["fptsCrps"])
        self.assertEqual(
            holdout["overall"]["models"]["rolePriorCandidate"]["nMinutes"], 1)
        self.assertEqual(holdout["diagnosticCohorts"]["provisional"]["n"], 1)
        self.assertIsNotNone(
            holdout["diagnosticCohorts"]["provisional"]["models"]
            ["rolePriorCandidate"]["fptsCrps"])
        self.assertFalse(provisional["gateDecision"]["passed"])
        self.assertIsNone(provisional["gateDecision"]["promotedCandidate"])
        self.assertEqual(provisional["gateDecision"]["reason"],
                         "DEFAULT_KEPT_NO_THIN_HISTORY_CANDIDATE_PASSED_GATE")
        self.assertIn("INSUFFICIENT_AUTHORITATIVE_FPTS_SAMPLE",
                      [item["reason"] for item in
                       provisional["gateDecision"]
                       ["cohortComparisonsVsRoleAverage"].values()])

        zero = _run_thin(base + [
            _row("2026-12-02", "thin-target", "p_thin", minutes=28, pts=20,
                 discipline=False)], weights=ZERO_DISCIPLINE)
        holdout = zero["blocks"]["holdout"]
        self.assertEqual(holdout["readiness"]["authoritativeCases"], 1)
        self.assertEqual(
            holdout["labels"]["statusCounts"]["authoritative"], 1)

        missing = _run_thin(base + [
            _missing_count_row("2026-12-02", "thin-target", "p_thin",
                               minutes=28, pts=20)])
        holdout = missing["blocks"]["holdout"]
        self.assertEqual(holdout["readiness"]["pendingScoreCases"], 1)
        self.assertEqual(holdout["readiness"]["minutesCases"], 1)
        self.assertEqual(
            holdout["overall"]["models"]["rolePriorCandidate"]["n"], 0)
        self.assertEqual(
            holdout["overall"]["models"]["rolePriorCandidate"]["nMinutes"], 1)
        self.assertEqual(holdout["labels"]["statusCounts"]["pending"], 1)
        self.assertTrue(
            any("MISSING_REQUIRED_SCORING_EVIDENCE" in reason
                for reason in holdout["labels"]["missingReasonCounts"]))

        dnp = _run_thin(base + [
            _row("2026-12-02", "thin-target", "p_thin", status="dnp")])
        holdout = dnp["blocks"]["holdout"]
        self.assertEqual(holdout["sample"]["cases"], 0)
        self.assertEqual(holdout["labels"]["statusCounts"]
                         ["excluded_nonappearance"], 1)
        self.assertEqual(holdout["labels"]["outcomeExclusions"],
                         {"excluded_nonappearance": 1})
        self.assertFalse(dnp["gateDecision"]["passed"])

    def test_thin_mixed_denominators_and_subgroup_readiness(self):
        base = _thin_base_rows(extra_players=("p_thin2",))
        rows = base + [
            _row("2026-12-02", "thin-valid", "p_thin", minutes=28, pts=20),
            _row("2026-12-02", "thin-prov", "p_thin2", minutes=28, pts=20,
                 discipline=False),
        ]
        report = _run_thin(rows)
        holdout = report["blocks"]["holdout"]
        self.assertEqual(holdout["sample"]["cases"], 2)
        self.assertEqual(holdout["sample"]["authoritativeCases"], 1)
        self.assertEqual(holdout["sample"]["provisionalCases"], 1)
        self.assertEqual(holdout["sample"]["minutesCases"], 2)
        self.assertEqual(holdout["sample"]["cohortCounts"]["oneToSeven"], 2)
        current = holdout["overall"]["models"]["rolePriorCandidate"]
        self.assertEqual(current["n"], 1)
        self.assertEqual(current["nMinutes"], 2)
        self.assertEqual(current["fieldCounts"]["fptsCrps"], 1)
        self.assertEqual(current["fieldCounts"]["minutesMedianMae"], 2)
        paired = holdout["overall"]["paired"]["candidateMinusRoleAverage"]
        self.assertEqual(paired["n"], 1)
        self.assertEqual(paired["nMinutes"], 2)
        self.assertEqual(holdout["diagnosticCohorts"]["provisional"]["n"], 1)
        self.assertEqual(len(holdout["caseLedger"]), 2)

    def test_thin_outcome_correction_pins_membership_and_draws(self):
        base = _thin_base_rows()
        initial = _row("2026-12-02", "thin-target", "p_thin", minutes=28,
                       pts=20)
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(Path(tmp) / "thin.db", base + [initial])
            try:
                first = thin_history.replay(
                    db, draws=4, max_cases=6,
                    grading_cutoff=GRADING_CUTOFF)
                corrected = _row("2026-12-02", "thin-target", "p_thin",
                                 minutes=28, pts=34)
                service._save_appearances(
                    db, [corrected], "2026-12-12T05:00:00+00:00")
                db.commit()
                second = thin_history.replay(
                    db, draws=4, max_cases=6,
                    grading_cutoff=GRADING_CUTOFF)
                first_ledger = first["blocks"]["holdout"]["caseLedger"]
                second_ledger = second["blocks"]["holdout"]["caseLedger"]
                self.assertEqual(len(first_ledger), 1)
                self.assertEqual(len(second_ledger), 1)
                self.assertEqual(first_ledger[0]["caseId"],
                                 second_ledger[0]["caseId"])
                self.assertEqual(first_ledger[0]["cohorts"],
                                 second_ledger[0]["cohorts"])
                self.assertEqual(first_ledger[0]["forecastDrawSha256"],
                                 second_ledger[0]["forecastDrawSha256"])
                self.assertNotEqual(first_ledger[0]["actualFpts"],
                                    second_ledger[0]["actualFpts"])
                self.assertNotEqual(first_ledger[0]["labelRevisionId"],
                                    second_ledger[0]["labelRevisionId"])
            finally:
                db.close()

    def test_thin_future_expired_missing_origin_and_threshold_exclusion(self):
        base = _thin_base_rows()
        # Provisional training row strictly before holdout must not enter the
        # frozen threshold grid; valid row still does.
        training_prov = _row("2026-11-20", "thin-train-prov", "p_prov",
                             minutes=28, pts=30, discipline=False)
        training_valid = _row("2026-11-21", "thin-train-valid", "p_valid",
                              minutes=28, pts=20)
        rows = base + [training_prov, training_valid]
        report = _run_thin(rows)
        threshold_meta = report["blocks"]["holdout"]["thresholds"]
        self.assertEqual(threshold_meta["trainingGames"], 16)
        self.assertEqual(threshold_meta["excludedProvisional"], 1)
        self.assertTrue(threshold_meta["grid"])

        # Future-only outcome and expired revision.
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(Path(tmp) / "thin-future.db", base, save=True)
            try:
                service._save_appearances(
                    db, [_row("2026-12-02", "thin-future", "p_thin")],
                    "2026-12-15T05:00:00+00:00")
                db.commit()
                future = thin_history.replay(
                    db, draws=4, max_cases=6,
                    grading_cutoff="2026-12-10T00:00:00+00:00")
                holdout = future["blocks"]["holdout"]
                self.assertEqual(holdout["sample"]["cases"], 0)
                self.assertEqual(holdout["labels"]["futureAfterCutoff"], 1)
                self.assertEqual(holdout["labels"]["outcomeExclusions"],
                                 {"future_after_grading_cutoff": 1})
            finally:
                db.close()

        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(
                Path(tmp) / "thin-expired.db",
                base + [_row("2026-12-02", "thin-expired", "p_thin")])
            try:
                db.execute(
                    "DELETE FROM appearances "
                    "WHERE game='thin-expired' AND player='p_thin'")
                db.execute(
                    "DELETE FROM appearance_revisions "
                    "WHERE game='thin-expired' AND player='p_thin'")
                db.commit()
                expired = thin_history.replay(
                    db, draws=4, max_cases=6, grading_cutoff=GRADING_CUTOFF)
                holdout = expired["blocks"]["holdout"]
                self.assertEqual(holdout["labels"]
                                 ["expiredRevisionUnavailable"], 1)
                self.assertEqual(holdout["labels"]["outcomeExclusions"],
                                 {"unavailable_expired_revision": 1})
            finally:
                db.close()

        ghost = _row("2026-12-02", "ghost-game", "p_ghost", minutes=28,
                     pts=20)
        ghost_report = _run_thin(base + [ghost])
        holdout = ghost_report["blocks"]["holdout"]
        self.assertEqual(holdout["sample"]["cases"], 0)
        self.assertEqual(
            holdout["sample"]["identityExclusions"]["MISSING_ORIGIN_IDENTITY"],
            1)
        self.assertEqual(holdout["labels"]["statusCounts"]["authoritative"], 1)


class ShortGameReplayLabelGateTest(unittest.TestCase):
    def test_short_authoritative_provisional_missing_dnp_and_zero_discipline(self):
        base = _short_base_rows()
        valid = _run_short(base + [
            _row("2026-12-02", "short-target", "p_short", minutes=18,
                 pts=14)])
        holdout = valid["blocks"]["holdout"]
        self.assertEqual(holdout["readiness"]["authoritativeCases"], 1)
        self.assertTrue(holdout["readiness"]["authoritativeFptsReady"])
        self.assertEqual(holdout["sample"]["eligible"], 1)
        self.assertEqual(holdout["sample"]["short"], 1)
        self.assertEqual(holdout["all"]["models"]["current"]["n"], 1)
        self.assertEqual(valid["labels"]["statusCounts"]["authoritative"], 1)
        self.assertFalse(valid["gateDecision"]["passed"])
        self.assertIsNone(valid["gateDecision"]["promotedCandidate"])
        self.assertFalse(valid["gateDecision"]["defaultModelChangedByReplay"])

        provisional = _run_short(base + [
            _row("2026-12-02", "short-target", "p_short", minutes=18,
                 pts=14, discipline=False)])
        holdout = provisional["blocks"]["holdout"]
        self.assertEqual(holdout["readiness"]["authoritativeCases"], 0)
        self.assertEqual(holdout["readiness"]["provisionalCases"], 1)
        self.assertEqual(holdout["sample"]["eligible"], 0)
        self.assertEqual(holdout["sample"]["short"], 0)
        self.assertEqual(holdout["sample"]["minutesCases"], 1)
        self.assertEqual(holdout["all"]["models"]["current"]["n"], 0)
        self.assertIsNone(holdout["all"]["models"]["current"]["fptsCrps"])
        self.assertEqual(holdout["all"]["models"]["current"]["nMinutes"], 1)
        self.assertEqual(holdout["diagnosticCohorts"]["provisional"]["n"], 1)
        self.assertIsNotNone(
            holdout["diagnosticCohorts"]["provisional"]["models"]["current"]
            ["fptsCrps"])
        self.assertFalse(provisional["gateDecision"]["passed"])
        self.assertIsNone(provisional["gateDecision"]["promotedCandidate"])
        self.assertEqual(provisional["gateDecision"]["reason"],
                         "INSUFFICIENT_HOLDOUT_SAMPLE")

        zero = _run_short(base + [
            _row("2026-12-02", "short-target", "p_short", minutes=18,
                 pts=14, discipline=False)], weights=ZERO_DISCIPLINE)
        holdout = zero["blocks"]["holdout"]
        self.assertEqual(holdout["readiness"]["authoritativeCases"], 1)
        self.assertEqual(holdout["sample"]["eligible"], 1)
        self.assertEqual(holdout["labels"]["statusCounts"]["authoritative"], 1)

        missing = _run_short(base + [
            _missing_count_row("2026-12-02", "short-target", "p_short",
                               minutes=18, pts=14)])
        holdout = missing["blocks"]["holdout"]
        self.assertEqual(holdout["readiness"]["pendingScoreCases"], 1)
        self.assertEqual(holdout["readiness"]["minutesCases"], 1)
        self.assertEqual(holdout["sample"]["eligible"], 0)
        self.assertEqual(holdout["all"]["models"]["current"]["n"], 0)
        self.assertEqual(holdout["all"]["models"]["current"]["nMinutes"], 1)
        self.assertEqual(holdout["labels"]["statusCounts"]["pending"], 1)
        self.assertTrue(
            any("MISSING_REQUIRED_SCORING_EVIDENCE" in reason
                for reason in holdout["labels"]["missingReasonCounts"]))

        dnp = _run_short(base + [
            _row("2026-12-02", "short-target", "p_short", status="dnp")])
        holdout = dnp["blocks"]["holdout"]
        self.assertEqual(holdout["sample"]["playedLabelCases"], 0)
        self.assertEqual(holdout["labels"]["statusCounts"]
                         ["excluded_nonappearance"], 1)
        self.assertEqual(holdout["labels"]["outcomeExclusions"],
                         {"excluded_nonappearance": 1})
        self.assertFalse(dnp["gateDecision"]["passed"])

    def test_short_mixed_denominators_and_short_ordinary_subgroups(self):
        base = _short_base_rows(players=("p_short", "p_short2"))
        rows = base + [
            _row("2026-12-02", "short-valid", "p_short", minutes=18, pts=14),
            _row("2026-12-02", "short-prov", "p_short2", minutes=18, pts=14,
                 discipline=False),
        ]
        report = _run_short(rows)
        holdout = report["blocks"]["holdout"]
        self.assertEqual(holdout["sample"]["playedLabelCases"], 2)
        self.assertEqual(holdout["sample"]["authoritativeCases"], 1)
        self.assertEqual(holdout["sample"]["provisionalCases"], 1)
        self.assertEqual(holdout["sample"]["minutesCases"], 2)
        self.assertEqual(holdout["sample"]["eligible"], 1)
        self.assertEqual(holdout["sample"]["short"], 1)
        current = holdout["all"]["models"]["current"]
        self.assertEqual(current["n"], 1)
        self.assertEqual(current["nMinutes"], 2)
        self.assertEqual(current["fieldCounts"]["fptsCrps"], 1)
        self.assertEqual(current["fieldCounts"]["minutesMedianMae"], 2)
        paired = holdout["all"]["pairedChangeVsCurrent"]["twoComponent"]
        self.assertEqual(paired["n"], 1)
        self.assertEqual(paired["nMinutes"], 2)
        self.assertEqual(holdout["diagnosticCohorts"]["provisional"]["n"], 1)
        self.assertEqual(len(holdout["caseLedger"]), 2)
        self.assertEqual(holdout["short"]["sample"]["authoritativeCases"], 1)
        self.assertEqual(holdout["short"]["sample"]["provisionalCases"], 1)

    def test_short_outcome_correction_pins_membership_and_draws(self):
        base = _short_base_rows()
        initial = _row("2026-12-02", "short-target", "p_short", minutes=18,
                       pts=14)
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(Path(tmp) / "short.db", base + [initial])
            try:
                first = short_game.replay(
                    db, draws=4, max_cases=6, include_archive=False,
                    grading_cutoff=GRADING_CUTOFF)
                corrected = _row("2026-12-02", "short-target", "p_short",
                                 minutes=18, pts=26)
                service._save_appearances(
                    db, [corrected], "2026-12-12T05:00:00+00:00")
                db.commit()
                second = short_game.replay(
                    db, draws=4, max_cases=6, include_archive=False,
                    grading_cutoff=GRADING_CUTOFF)
                first_ledger = first["blocks"]["holdout"]["caseLedger"]
                second_ledger = second["blocks"]["holdout"]["caseLedger"]
                self.assertEqual(len(first_ledger), 1)
                self.assertEqual(len(second_ledger), 1)
                self.assertEqual(first_ledger[0]["caseId"],
                                 second_ledger[0]["caseId"])
                self.assertEqual(first_ledger[0]["actualShort"],
                                 second_ledger[0]["actualShort"])
                self.assertEqual(first_ledger[0]["forecastLineSha256"],
                                 second_ledger[0]["forecastLineSha256"])
                self.assertNotEqual(first_ledger[0]["actualFpts"],
                                    second_ledger[0]["actualFpts"])
                self.assertNotEqual(first_ledger[0]["labelRevisionId"],
                                    second_ledger[0]["labelRevisionId"])
            finally:
                db.close()

    def test_short_future_expired_missing_origin_and_threshold_exclusion(self):
        base = _short_base_rows()
        training_prov = _row("2026-11-20", "short-train-prov", "p_prov",
                             minutes=28, pts=30, discipline=False)
        training_valid = _row("2026-11-21", "short-train-valid", "p_valid",
                              minutes=28, pts=20)
        report = _run_short(base + [training_prov, training_valid])
        threshold_meta = report["blocks"]["holdout"]["thresholds"]
        self.assertEqual(threshold_meta["trainingGames"], 18)
        self.assertEqual(threshold_meta["excludedProvisional"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(Path(tmp) / "short-future.db", base, save=True)
            try:
                service._save_appearances(
                    db, [_row("2026-12-02", "short-future", "p_short",
                              minutes=18, pts=14)],
                    "2026-12-15T05:00:00+00:00")
                db.commit()
                future = short_game.replay(
                    db, draws=4, max_cases=6, include_archive=False,
                    grading_cutoff="2026-12-10T00:00:00+00:00")
                holdout = future["blocks"]["holdout"]
                self.assertEqual(holdout["sample"]["playedLabelCases"], 0)
                self.assertEqual(holdout["labels"]["futureAfterCutoff"], 1)
                self.assertEqual(holdout["labels"]["outcomeExclusions"],
                                 {"future_after_grading_cutoff": 1})
            finally:
                db.close()

        with tempfile.TemporaryDirectory() as tmp:
            db = _make_db(
                Path(tmp) / "short-expired.db",
                base + [_row("2026-12-02", "short-expired", "p_short",
                             minutes=18, pts=14)])
            try:
                db.execute(
                    "DELETE FROM appearances "
                    "WHERE game='short-expired' AND player='p_short'")
                db.execute(
                    "DELETE FROM appearance_revisions "
                    "WHERE game='short-expired' AND player='p_short'")
                db.commit()
                expired = short_game.replay(
                    db, draws=4, max_cases=6, include_archive=False,
                    grading_cutoff=GRADING_CUTOFF)
                holdout = expired["blocks"]["holdout"]
                self.assertEqual(holdout["labels"]
                                 ["expiredRevisionUnavailable"], 1)
                self.assertEqual(holdout["labels"]["outcomeExclusions"],
                                 {"unavailable_expired_revision": 1})
            finally:
                db.close()

        ghost = _row("2026-12-02", "ghost-game", "p_ghost", minutes=18,
                     pts=14)
        ghost_report = _run_short(base + [ghost])
        holdout = ghost_report["blocks"]["holdout"]
        self.assertEqual(holdout["sample"]["playedLabelCases"], 0)
        self.assertEqual(
            holdout["sample"]["identityExclusions"]["MISSING_ORIGIN_IDENTITY"],
            1)
        self.assertEqual(holdout["labels"]["statusCounts"]["authoritative"], 1)


class CliReplayEntryPointTest(unittest.TestCase):
    def test_cli_replay_against_temporary_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            role_db = root / "role.db"
            role_rows = _role_prior_rows() + [_row("2026-12-01", "target")]
            db = _make_db(role_db, role_rows)
            db.close()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                role_validation.main([
                    "--db", str(role_db), "--start", "2026-12-01",
                    "--end", "2026-12-01", "--max-cases", "2",
                    "--draws", "4", "--grading-cutoff", GRADING_CUTOFF,
                ])
            report = json.loads(out.getvalue())
            self.assertEqual(report["labelContractVersion"],
                             replay_labels.CONTRACT_VERSION)
            self.assertEqual(report["gradingCutoff"]["source"],
                             "explicit_argument")
            self.assertEqual(report["readiness"]["authoritativeCases"], 1)

            thin_db = root / "thin.db"
            thin_rows = _thin_base_rows() + [
                _row("2026-12-02", "thin-target", "p_thin",
                     minutes=28, pts=20)]
            db = _make_db(thin_db, thin_rows)
            db.close()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                thin_history.main([
                    "--db", str(thin_db), "--max-cases", "2", "--draws", "4",
                    "--grading-cutoff", GRADING_CUTOFF,
                ])
            report = json.loads(out.getvalue())
            self.assertEqual(report["labelContractVersion"],
                             replay_labels.CONTRACT_VERSION)
            self.assertEqual(
                report["blocks"]["holdout"]["readiness"]["authoritativeCases"],
                1)

            short_db = root / "short.db"
            short_rows = _short_base_rows() + [
                _row("2026-12-02", "short-target", "p_short",
                     minutes=18, pts=14)]
            db = _make_db(short_db, short_rows)
            db.close()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                short_game.main([
                    "--db", str(short_db), "--max-cases", "2", "--draws", "4",
                    "--no-archive", "--grading-cutoff", GRADING_CUTOFF,
                ])
            report = json.loads(out.getvalue())
            self.assertEqual(report["labelContractVersion"],
                             replay_labels.CONTRACT_VERSION)
            self.assertEqual(report["readiness"]["authoritativeCases"], 1)
            self.assertEqual(report["blocks"]["holdout"]["sample"]["eligible"], 1)


if __name__ == "__main__":
    unittest.main()
