"""Regression tests for model readiness."""
from __future__ import annotations

from datetime import datetime
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from . import evaluation
from . import form_replay as fr
from . import lock_in
from . import prospective_sample
from . import readiness
from . import retention
from . import scorecard
from . import service
from . import thresholds
from .model import VERSION as MODEL_VERSION
from .model import score
from .model import scoring_version
from .service import _save_appearances
from .service import connect
from .service import pack
from .service import unpack


# Prospective sample

STAMP = "2026-12-10T10:00:00+00:00"
STAMP_EARLY = "2026-12-10T09:00:00+00:00"
TIPOFF = "2026-12-12T23:00:00+00:00"
DECISION_AT = "2026-12-10T12:00:00+00:00"
AFTER_CUTOFF = "2026-12-15T12:00:00+00:00"
AFTER_FINAL = "2026-12-22T00:00:00+00:00"
WEIGHTS = {"pts": 1.0, "ast": 1.0, "reb": 1.0, "stl": 1.0, "blk": 1.0}


def game_row(game="0022600001", *, week=8, day="2026-12-12",
             tipoff=TIPOFF, forecast_id=None, draws=(10, 30),
             basis="assumes_playing", issued=STAMP):
    return {
        "gameId": game, "date": day, "week": week, "tipoff": tipoff,
        "forecastBasis": basis, "forecastId": forecast_id or f"f-{game}",
        "issuedAt": issued, "_draws": list(draws) if draws is not None else None,
    }


def add_forecast(db, player="p1", games=None, *, league="1", roster="7",
                 stamp=STAMP, scoring="s1", weights=None, season=None,
                 matchup=None):
    row = db.execute(
        "SELECT body FROM snapshots WHERE league=? AND roster=? AND issued=?",
        (league, roster, stamp)).fetchone()
    if row is None:
        snapshot = {
            "leagueId": league, "rosterId": roster, "issuedAt": stamp,
            "modelVersion": "m1", "scoringVersion": scoring,
            "scoringWeights": dict(weights or WEIGHTS),
            "scheduleVersion": "sched-1", "roster": [], "forecasts": {},
        }
        if season:
            snapshot["season"] = season
        if matchup:
            snapshot["matchupId"] = matchup
    else:
        snapshot = unpack(row[0])
    snapshot["forecasts"][player] = games or [game_row()]
    if player not in [item.get("playerId") for item in snapshot.get("roster", [])
                      if isinstance(item, dict)]:
        snapshot.setdefault("roster", []).append({"playerId": player})
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (league, roster, stamp, pack(snapshot)))
    db.commit()


def record_decision(db, player="p1", **overrides):
    kwargs = {
        "league": "1", "roster": "7", "player": player, "week": 8,
        "decision_at": DECISION_AT, "score_to_beat": 20,
        "game_ids": "0022600001", "action": "lock",
        "score_source": "user_entered", "eligibility_source": "user_entered",
        "now": DECISION_AT,
    }
    kwargs.update(overrides)
    return lock_in.record(db, **kwargs)


def evidence_payload(source_id="ev-1", *, observed="2026-12-10T12:02:00+00:00",
                     decision_at=DECISION_AT, player="p1", roster="7",
                     league="1", game_ids=("0022600001",), week=8,
                     score=20, action="lock", season="2026",
                     matchup="1:2026:8", detail=None, claim_only=False,
                     artifact_overrides=None, **overrides):
    payload = {
        "source": "sleeper_verified", "sourceEvidenceId": source_id,
        "observedAt": observed, "decisionAt": decision_at,
        "leagueId": league, "rosterId": roster, "season": season,
        "matchupId": matchup, "week": week, "playerId": player,
        "gameIds": list(game_ids), "scoreToBeat": score, "action": action,
        "deadline": None,
        "verifiedFields": ["score", "eligibility", "action",
                           "decisionTime", "games"],
        "detail": detail or {"provider": "a18c-test"},
    }
    payload.update(overrides)
    if claim_only:
        return payload
    export = {
        "channel": "sleeper_official_export",
        "exportVersion": "sleeper-decision-export-1",
        "provider": "sleeper",
        "exportKind": "sleeper_official_export",
        "source": payload["source"],
        "recordId": payload["sourceEvidenceId"],
        "publishedAt": payload["observedAt"],
        "timestampMethod": "provider_export_server_timestamp",
        "decisionAt": payload["decisionAt"],
        "leagueId": payload["leagueId"],
        "rosterId": payload["rosterId"],
        "season": payload.get("season"),
        "matchupId": payload.get("matchupId"),
        "week": payload["week"],
        "playerId": payload["playerId"],
        "gameIds": list(payload["gameIds"]),
        "action": payload["action"],
        "availableScore": payload["scoreToBeat"],
        "deadline": payload.get("deadline"),
        "eligible": True,
        "eligibleGameIds": list(payload["gameIds"]),
    }
    if isinstance(artifact_overrides, dict):
        export.update(artifact_overrides)
    payload["evidenceVersion"] = lock_in.EVIDENCE_RECORD_VERSION
    payload["channel"] = export.get("channel", "sleeper_official_export")
    payload["artifact"] = export
    return payload


def save_appearance(db, player="p1", game="0022600001", *,
                    day="2026-12-12", pts=25, known="2026-12-12T06:00:00+00:00",
                    status="played", minutes=30.0):
    # Keep the complete box internally consistent (D33): the shooting line
    # must reconcile pts == 2*fgm + fg3m + ftm.  Tests still choose the points
    # total; the makes are derived so each fixture grades authoritatively.
    points = max(0, int(pts))
    tpm = 2 if points >= 2 else 0
    remaining = points - tpm
    fgm = remaining // 2
    ftm = remaining - 2 * fgm
    _save_appearances(db, [{
        "game": game, "player": player, "date": day, "status": status,
        "min": minutes, "pts": points, "ast": 2, "reb": 3, "stl": 1, "blk": 0,
        "fgm": fgm, "fga": max(15, fgm + 3), "ftm": ftm,
        "fta": max(6, ftm + 1), "oreb": 1, "dreb": 2,
        "tpm": tpm, "tov": 1, "tf": 0, "ff": 0, "quarter": [[1]],
    }], known)


def import_and_attach(db, decision_id, payload, *,
                      import_now="2026-12-10T12:05:00+00:00",
                      attach_now="2026-12-10T12:06:00+00:00"):
    imported = lock_in.import_evidence_batch(
        db, [payload], now=import_now)[0]
    return lock_in.attach_evidence(
        db, decision_id, evidence_ids=[imported["evidenceId"]], now=attach_now)


class ProspectiveSampleTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db = connect(self.tmp / "prospective.db")

    def tearDown(self):
        self.db.close()
        self._tmp.cleanup()

    # -- Audit reproduction and provenance categories ----------------------

    def test_post_tip_claimed_pretip_self_asserted_excluded_from_sample(self):
        add_forecast(self.db)
        decision = record_decision(
            self.db, now="2026-12-20T12:00:00+00:00",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertTrue(decision["evidence"]["timing"]["claimTimeStatus"]
                        == "consistent")
        save_appearance(self.db)
        report = fr.prospective_report(self.db, now=AFTER_FINAL)
        self.assertTrue(report["available"])
        self.assertEqual(report["decisionCount"], 1)
        self.assertEqual(report["independentDecisionCount"], 1)
        row = report["results"][0]
        self.assertEqual(row["decisionId"], decision["decisionId"])
        self.assertEqual(row["timingClass"], "retrospective")
        self.assertEqual(row["evidenceClass"], "retrospective_local")
        self.assertEqual(row["prospectiveCategory"], "assertion_only")
        self.assertEqual(row["sampleGroup"], "assertion_only_unverified")
        self.assertTrue(row["assertionOnly"])
        self.assertTrue(row["sourceLabelOnly"])
        self.assertFalse(row["preOutcomeEligible"])
        self.assertFalse(row["authoritativePreOutcomeEligible"])
        self.assertIn("NOT_CONTEMPORANEOUS", row["blockingReasons"])
        self.assertIn("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      row["blockingReasons"])
        self.assertEqual(row["gradeStatus"], "graded")
        self.assertFalse(row["authoritativeGrade"])
        self.assertEqual(row["outcomeState"], "graded_authoritative")
        self.assertFalse(row["authoritativeSampleMember"])
        self.assertEqual(report["authoritativeGradedWeeklyCount"], 0)
        self.assertEqual(report["authoritativeSingleGameGradedCount"], 0)
        self.assertEqual(report["provenanceCounts"]["assertion_only"], 1)
        self.assertEqual(report["assertionOnly"]["totalDecisions"], 1)
        self.assertEqual(report["assertionOnly"]["authoritativeDecisions"], 0)
        self.assertFalse(report["sample"]["sufficient"])
        self.assertEqual(report["sample"]["blocker"], fr.INSUFFICIENT_PROSPECTIVE)
        self.assertIn("NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS",
                      report["sample"]["blockers"])
        self.assertEqual(report["verifiedCoverage"]["verifiedContemporaneousDecisions"], 0)
        self.assertEqual(report["verifiedCoverage"]["trueVerifiedCoverage"][
            "authoritativeGradedWeeklyEvents"], 0)
        # Old reported counts stay visible but never satisfy the gate.
        self.assertEqual(report["gradedWeeklyCount"], 1)
        self.assertEqual(report["reportedGradedWeeklyCount"], 1)
        # lock_in list summary exposes the same distinction additively.
        listed = lock_in.list_decisions(self.db)
        summary = listed["summary"]
        self.assertEqual(summary["prospectiveSample"]["totalDecisions"], 1)
        self.assertEqual(summary["prospectiveSample"]["provenanceCounts"][
            "assertion_only"], 1)
        self.assertEqual(summary["prospectiveSample"]["authoritativeSample"][
            "distinctWeeklyEvents"], 0)
        self.assertEqual(summary["evidenceProvenance"][
            "authoritativeSampleWeeklyEvents"], 0)
        self.assertEqual(summary["evidenceProvenance"][
            "assertionOnlyDecisions"], 1)
        self.assertEqual(listed["prospectiveSample"]["version"],
                         prospective_sample.PROSPECTIVE_SAMPLE_VERSION)
        item = listed["decisions"][0]
        self.assertEqual(item["prospectiveSample"]["prospectiveCategory"],
                         "assertion_only")
        self.assertFalse(item["prospectiveSample"][
            "authoritativePreOutcomeEligible"])
        self.assertTrue(item["prospectiveSample"]["assertionOnly"])
        # Old stored fields/IDs/odds preserved.
        self.assertEqual(item["decisionId"], decision["decisionId"])
        self.assertEqual(item["decisionAt"], DECISION_AT)
        self.assertEqual(item["recordedAt"], "2026-12-20T12:00:00+00:00")

    def test_honest_retrospective_real_pretip_local_and_exact_cutoffs(self):
        add_forecast(self.db)
        honest = record_decision(self.db, now="2026-12-20T12:00:00+00:00")
        local = record_decision(
            self.db, player="p1", now=DECISION_AT,
            decision_at=DECISION_AT, eligibility_source="sleeper_verified",
            action="lock")
        # Exact tipoff is rejected at recording (strictly before required).
        with self.assertRaises(ValueError):
            record_decision(
                self.db, decision_at=TIPOFF, now=DECISION_AT)
        # Exact deadline equality is accepted but not contemporaneous.
        deadline = "2026-12-11T12:00:00+00:00"
        exact = record_decision(
            self.db, deadline=deadline, decision_at=deadline, now=deadline)
        save_appearance(self.db)
        report = fr.prospective_report(self.db, now=AFTER_FINAL)
        by_id = {row["decisionId"]: row for row in report["results"]}
        honest_row = by_id[honest["decisionId"]]
        self.assertEqual(honest_row["prospectiveCategory"], "retrospective_local")
        self.assertFalse(honest_row["assertionOnly"])
        self.assertFalse(honest_row["preOutcomeEligible"])
        self.assertIn("NOT_CONTEMPORANEOUS", honest_row["blockingReasons"])
        local_row = by_id[local["decisionId"]]
        self.assertEqual(local_row["prospectiveCategory"], "contemporaneous_local")
        self.assertEqual(local_row["sampleGroup"],
                         "contemporaneous_local_self_reported")
        self.assertTrue(local_row["preOutcomeEligible"])
        self.assertFalse(local_row["authoritativePreOutcomeEligible"])
        self.assertTrue(local_row["assertionOnly"])  # declared label only
        self.assertIn("SELF_REPORTED_UNVERIFIED",
                      local_row["verificationBlockers"])
        self.assertFalse(local_row["authoritativeSampleMember"])
        exact_row = by_id[exact["decisionId"]]
        self.assertEqual(exact_row["prospectiveCategory"], "retrospective_local")
        self.assertFalse(exact_row["preOutcomeEligible"])
        self.assertIn("CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      exact_row["blockingReasons"])
        self.assertIn("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      exact_row["blockingReasons"])
        self.assertEqual(report["provenanceCounts"]["contemporaneous_local"], 1)
        self.assertEqual(report["provenanceCounts"]["retrospective_local"], 2)
        self.assertEqual(report["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(report["preOutcomeEligibility"][
            "preOutcomeEligibleDecisions"], 1)
        self.assertEqual(report["preOutcomeEligibility"][
            "authoritativePreOutcomeEligibleDecisions"], 0)
        self.assertFalse(report["sample"]["sufficient"])

    def test_inline_export_imported_later_remains_self_reported_and_future(self):
        add_forecast(self.db)
        add_forecast(self.db, "p2", [game_row("0022600002")])
        decision = record_decision(
            self.db, now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        imported = lock_in.import_evidence_batch(
            self.db,
            [evidence_payload("ev-inline-structural-1")],
            now="2026-12-20T12:05:00+00:00")
        self.assertEqual(imported[0]["observedAt"],
                         "2026-12-10T12:02:00+00:00")
        self.assertEqual(imported[0]["importedAt"],
                         "2026-12-20T12:05:00+00:00")
        self.assertFalse(imported[0]["verified"])
        self.assertTrue(imported[0]["structurallyValid"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      imported[0]["verificationBlockers"])
        attached = lock_in.attach_evidence(
            self.db, decision["decisionId"],
            evidence_ids=[imported[0]["evidenceId"]],
            now="2026-12-20T12:10:00+00:00")
        self.assertEqual(attached["evidenceClass"], "contemporaneous_local")
        self.assertEqual(attached["evidenceRevision"], 2)
        self.assertFalse(attached["authoritativeVerified"])
        self.assertFalse(attached["authoritativeProspectiveEligible"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      attached["evidenceVerificationBlockers"])
        # A retrospective inline export also stays local/assertion-only and
        # is excluded from the authoritative sample.
        retrospective = record_decision(
            self.db, player="p2", game_ids="0022600002",
            action="lock", eligibility_source="sleeper_verified",
            score_source="sleeper_verified", now=AFTER_CUTOFF,
            decision_at=DECISION_AT)
        retro_ev = evidence_payload(
            "ev-retro-1", observed="2026-12-14T12:00:00+00:00",
            player="p2", game_ids=["0022600002"])
        import_and_attach(
            self.db, retrospective["decisionId"], retro_ev,
            import_now="2026-12-15T12:00:00+00:00",
            attach_now="2026-12-15T12:05:00+00:00")
        save_appearance(self.db)
        save_appearance(self.db, "p2", "0022600002", pts=18)
        report = fr.prospective_report(self.db, now=AFTER_FINAL)
        by_id = {row["decisionId"]: row for row in report["results"]}
        genuine = by_id[decision["decisionId"]]
        self.assertEqual(genuine["prospectiveCategory"],
                         "contemporaneous_local")
        self.assertEqual(genuine["sampleGroup"],
                         "contemporaneous_local_self_reported")
        self.assertTrue(genuine["preOutcomeEligible"])
        self.assertFalse(genuine["authoritativePreOutcomeEligible"])
        self.assertFalse(genuine["authoritativeGrade"])
        self.assertFalse(genuine["authoritativeSampleMember"])
        self.assertFalse(genuine["authoritativeWeeklyPrimary"])
        self.assertTrue(genuine["assertionOnly"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      genuine["evidenceVerificationBlockers"])
        retro_row = by_id[retrospective["decisionId"]]
        self.assertEqual(retro_row["prospectiveCategory"], "assertion_only")
        self.assertEqual(retro_row["sampleGroup"], "assertion_only_unverified")
        self.assertFalse(retro_row["preOutcomeEligible"])
        self.assertFalse(retro_row["authoritativeSampleMember"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      retro_row["evidenceVerificationBlockers"])
        self.assertEqual(report["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(report["authoritativeSample"]["distinctPlayers"], 0)
        self.assertEqual(report["authoritativeSample"]["distinctSingleGameCases"], 0)
        self.assertEqual(report["verifiedCoverage"][
            "verifiedContemporaneousDecisions"], 0)
        self.assertEqual(report["provenanceCounts"][
            "independently_verified_retrospective"], 0)
        self.assertFalse(report["sample"]["sufficient"])
        self.assertIn(fr.INSUFFICIENT_PROSPECTIVE,
                      report["sample"]["blockers"])
        # Future claimed decisions are rejected at recording; a scheduled plan
        # may be recorded only as an explicitly labelled excluded case.
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            record_decision(
                self.db, player="p2", game_ids="0022600002",
                decision_at="2026-12-11T12:00:00+00:00",
                now=DECISION_AT)
        self.assertEqual(caught.exception.code,
                         "CLAIMED_DECISION_AFTER_RECORD")
        plan = record_decision(
            self.db, player="p2", game_ids="0022600002",
            decision_at="2026-12-11T12:00:00+00:00", now=DECISION_AT,
            case_kind="scheduled_plan", case_label="planned future action")
        self.assertEqual(plan["evidenceClass"], "excluded_scheduled_plan")
        self.assertTrue(plan["excludedFromEvidence"])
        self.assertFalse(plan["prospectiveEligible"])
        # Reading before the claimed decision/evidence rejects future grades
        # explicitly rather than leaking outcomes or crashing the report.
        report_after_plan = fr.prospective_report(self.db, now=AFTER_FINAL)
        excluded_plan = {
            row["decisionId"]: row for row in report_after_plan["results"]}[
                plan["decisionId"]]
        self.assertEqual(excluded_plan["sampleGroup"],
                         "excluded_fixture_or_plan")
        self.assertEqual(excluded_plan["prospectiveCategory"],
                         "excluded_scheduled_plan")
        before = fr.prospective_report(
            self.db, now="2026-12-09T00:00:00+00:00")
        # C05: no decision recorded by this cutoff is visible; later rows do
        # not leak backward into an earlier historical report.
        self.assertEqual(before["decisionCount"], 0)
        self.assertEqual(before["results"], [])
        self.assertEqual(before["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertFalse(before["sample"]["sufficient"])
        # A cutoff after local recording but before the excluded plan's
        # claimed decision time still rejects that future grade explicitly.
        plan_before_claim = fr.prospective_report(
            self.db, now="2026-12-10T12:30:00+00:00")
        plan_row = {
            row["decisionId"]: row
            for row in plan_before_claim["results"]}[plan["decisionId"]]
        self.assertEqual(plan_row["gradeStatus"], "blocked")
        self.assertEqual(plan_row["reason"], "FINALIZATION_BEFORE_DECISION")
        self.assertIn("FINALIZATION_BEFORE_DECISION",
                      plan_before_claim["sample"]["blockers"])

    def test_synthetic_fixture_evidence_never_enters_authoritative_gate(self):
        add_forecast(self.db)
        decision = record_decision(
            self.db, now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        synthetic = evidence_payload(
            "fixture-contemporaneous-p1",
            detail={"fixture": True, "note": "synthetic-only not real evidence"})
        # A18a accepts imported records; A18c rejects synthetic markers from
        # real gates.
        import_and_attach(self.db, decision["decisionId"], synthetic)
        fixture_decision = record_decision(
            self.db, player="p1", action="pass",
            decision_at="2026-12-10T12:01:00+00:00", now=DECISION_AT,
            case_kind="fixture", case_label="synthetic fixture")
        save_appearance(self.db)
        report = fr.prospective_report(self.db, now=AFTER_FINAL)
        by_id = {row["decisionId"]: row for row in report["results"]}
        synthetic_row = by_id[decision["decisionId"]]
        self.assertTrue(synthetic_row["syntheticOrExcluded"])
        self.assertEqual(synthetic_row["prospectiveCategory"], "excluded_fixture")
        self.assertEqual(synthetic_row["sampleGroup"],
                         "excluded_fixture_or_plan")
        self.assertIn("SYNTHETIC_FIXTURE_RECORD",
                      synthetic_row["blockingReasons"])
        self.assertFalse(synthetic_row["authoritativePreOutcomeEligible"])
        self.assertFalse(synthetic_row["authoritativeSampleMember"])
        fixture_row = by_id[fixture_decision["decisionId"]]
        self.assertEqual(fixture_row["prospectiveCategory"], "excluded_fixture")
        self.assertIn("EXCLUDED_FIXTURE", fixture_row["blockingReasons"])
        self.assertEqual(report["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(report["authoritativeSample"]["distinctSingleGameCases"], 0)
        self.assertEqual(report["verifiedCoverage"]["syntheticOrFixtureDecisions"], 2)
        self.assertEqual(report["provenanceCounts"]["excluded_fixture"], 2)
        self.assertEqual(report["sample"]["authoritative"]["distinctWeeklyEvents"], 0)
        # Synthetic markers never satisfy even a lowered gate.
        with _temporary_requirements():
            report_small = fr.prospective_report(self.db, now=AFTER_FINAL)
            self.assertFalse(report_small["sample"]["sufficient"])
            self.assertIn("NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS",
                          report_small["sample"]["blockers"])
        # Lock-in summary reports them as excluded, not authoritative.
        summary = lock_in.list_decisions(self.db)["summary"]
        self.assertEqual(summary["prospectiveSample"]["provenanceCounts"][
            "excluded_fixture"], 2)
        self.assertEqual(summary["prospectiveSample"]["authoritativeSample"][
            "distinctWeeklyEvents"], 0)
        self.assertEqual(summary["prospectiveSample"]["sample"]["sufficient"],
                         False)

    # -- Canonical identity, dedup and identity isolation ------------------

    def test_canonical_dedup_revisions_rosters_and_identity_isolation(self):
        add_forecast(self.db, "p1")
        add_forecast(self.db, "p2", [game_row("0022600002")])
        add_forecast(self.db, "p3", [game_row("0022600003")],
                     league="2", roster="8", scoring="s2")
        add_forecast(self.db, "p1", roster="9")
        add_forecast(self.db, "p4", [game_row("0022600004")],
                     roster="10", season="2025", scoring="s3")
        # p1 roster 7 genuine authoritative decision (evidence observed
        # pre-cutoff imported/attached later).
        d1 = record_decision(
            self.db, "p1", now="2026-12-20T12:00:00+00:00",
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        import_and_attach(
            self.db, d1["decisionId"], evidence_payload("ev-p1-r7"),
            import_now="2026-12-20T12:05:00+00:00",
            attach_now="2026-12-20T12:10:00+00:00")
        # Revised decision for the same canonical player-week group.
        revised = record_decision(
            self.db, "p1", action="pass", now="2026-12-20T12:20:00+00:00",
            decision_at="2026-12-10T12:10:00+00:00",
            revision_of=d1["decisionId"])
        # Cross-roster decision for the same player-week event with genuine
        # evidence -> must not inflate distinct sample counts.
        d9 = record_decision(
            self.db, "p1", roster="9", now=DECISION_AT,
            decision_at=DECISION_AT,
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        import_and_attach(
            self.db, d9["decisionId"], evidence_payload(
                "ev-p1-r9", roster="9", observed="2026-12-10T12:05:00+00:00"),
            import_now="2026-12-10T12:06:00+00:00",
            attach_now="2026-12-10T12:07:00+00:00")
        # Different league / roster / scoring identity.
        d_other = record_decision(
            self.db, "p3", league="2", roster="8", game_ids="0022600003",
            now=DECISION_AT, decision_at=DECISION_AT,
            eligibility_source="sleeper_verified")
        # Different season identity for the same player id "p4".
        d_season = record_decision(
            self.db, "p4", roster="10", game_ids="0022600004",
            now=DECISION_AT, decision_at=DECISION_AT,
            season="2025", matchup_id="1:2025:8",
            eligibility_source="sleeper_verified")
        # Same canonical group but different scoring configuration on a
        # separate saved revision -> representative chosen by frozen rule and
        # duplicate reason records scoring-configuration difference.
        add_forecast(self.db, "p1", stamp=STAMP_EARLY, scoring="s-alt",
                     weights={"pts": 2.0})
        alt_scoring = record_decision(
            self.db, "p1", now="2026-12-10T12:25:00+00:00",
            decision_at="2026-12-10T12:05:00+00:00",
            forecast_issued_at=STAMP_EARLY,
            score_source="user_entered", eligibility_source="user_entered")
        save_appearance(self.db, "p1", "0022600001", pts=25)
        save_appearance(self.db, "p2", "0022600002", pts=18)
        save_appearance(self.db, "p3", "0022600003", pts=30)
        save_appearance(self.db, "p4", "0022600004", pts=22)
        report = fr.prospective_report(self.db, now=AFTER_FINAL)
        self.assertEqual(report["decisionCount"], 6)
        # Canonical groups: p1/r7 (3 rows), p1/r9, p3/l2, p4/season2025.
        self.assertEqual(report["independentDecisionCount"], 4)
        self.assertEqual(report["duplicatePlayerWeekCount"], 2)
        self.assertGreaterEqual(report["duplicateEventWeekOutcomeCount"], 1)
        self.assertGreaterEqual(report["duplicatePlayerGameOutcomeCount"], 1)
        self.assertEqual(report["duplicateReasons"].get(
            "duplicate_player_week_decision"), 2)
        self.assertIn("duplicate_player_week_different_scoring_configuration",
                      report["duplicateReasons"])
        self.assertIn("duplicate_roster_player_week_outcome",
                      report["duplicateReasons"])
        self.assertIn("duplicate_player_game_outcome",
                      report["duplicateReasons"])
        by_id = {row["decisionId"]: row for row in report["results"]}
        self.assertEqual(by_id[d1["decisionId"]]["prospectiveCategory"],
                         "assertion_only")
        self.assertTrue(by_id[d1["decisionId"]]["primaryForPlayerWeek"])
        self.assertFalse(by_id[d1["decisionId"]]["authoritativePreOutcomeEligible"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      by_id[d1["decisionId"]]["evidenceVerificationBlockers"])
        self.assertEqual(by_id[d9["decisionId"]]["prospectiveCategory"],
                         "contemporaneous_local")
        self.assertTrue(by_id[revised["decisionId"]]["duplicatePlayerWeek"])
        self.assertEqual(by_id[revised["decisionId"]]["duplicateReasons"][0],
                         "duplicate_player_week_decision")
        self.assertTrue(by_id[alt_scoring["decisionId"]]["duplicatePlayerWeek"])
        self.assertIn(
            "duplicate_player_week_different_scoring_configuration",
            by_id[alt_scoring["decisionId"]]["duplicateReasons"])
        self.assertNotEqual(
            by_id[d1["decisionId"]]["canonicalIdentity"][
                "scoringConfigurationKey"],
            by_id[alt_scoring["decisionId"]]["canonicalIdentity"][
                "scoringConfigurationKey"])
        # Different league/season identities have distinct canonical groups.
        self.assertNotEqual(
            by_id[d1["decisionId"]]["groupKey"],
            by_id[d_other["decisionId"]]["groupKey"])
        self.assertNotEqual(
            by_id[d1["decisionId"]]["groupKey"],
            by_id[d_season["decisionId"]]["groupKey"])
        self.assertNotEqual(
            by_id[d1["decisionId"]]["canonicalIdentity"]["leagueId"],
            by_id[d_other["decisionId"]]["canonicalIdentity"]["leagueId"])
        self.assertEqual(
            by_id[d_season["decisionId"]]["canonicalIdentity"]["season"], "2025")
        # All imported inline exports are self-reported/unverified, so the
        # authoritative sample is zero even though canonical dedup/isolation
        # mechanics remain visible in the report.
        self.assertEqual(report["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(report["authoritativeSample"]["distinctSingleGameCases"], 0)
        self.assertEqual(report["authoritativeSample"]["distinctDecisions"], 0)
        self.assertEqual(report["authoritativeSample"]["distinctPlayers"], 0)
        self.assertEqual(report["authoritativeSample"]["distinctBlocks"], 0)
        self.assertTrue(any(
            row["duplicateEventWeek"] for row in report["results"]))
        self.assertEqual(report["verifiedCoverage"]["totalDecisionClaims"], 6)
        self.assertEqual(report["verifiedCoverage"]["distinctCanonicalGroups"], 4)
        self.assertEqual(report["verifiedCoverage"][
            "authoritativePreOutcomeEligibleDecisions"], 0)
        self.assertEqual(report["verifiedCoverage"]["trueVerifiedCoverage"][
            "authoritativeGradedWeeklyEvents"], 0)
        # Gradeable distinct decisions/cases/blocks reported explicitly.
        self.assertGreaterEqual(report["gradeable"]["distinctDecisions"], 1)
        self.assertEqual(report["preOutcomeEligibility"][
            "authoritativePreOutcomeEligibleDecisions"], 0)
        self.assertEqual(report["preOutcomeEligibility"][
            "authoritativePreOutcomeEligibleDistinctDecisions"], 0)
        self.assertFalse(report["sample"]["sufficient"])
        # Lock_in list summary consumes stored latest results: before any
        # finalize the authoritative sample is 0 but gradeable rows are visible.
        summary_before = lock_in.list_decisions(self.db)["summary"]
        self.assertEqual(summary_before["prospectiveSample"][
            "authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(summary_before["prospectiveSample"][
            "preOutcomeEligibility"]["authoritativePreOutcomeEligibleDecisions"],
            0)
        # Finalize all rows; the summary then mirrors canonical total/distinct
        # and deduplicated authoritative event counts (zero real authority).
        for item in lock_in.list_decisions(self.db)["decisions"]:
            lock_in.finalize(
                self.db, item["decisionId"], now=AFTER_FINAL)
        summary = lock_in.list_decisions(self.db)["summary"]
        psummary = summary["prospectiveSample"]
        self.assertEqual(psummary["totalDecisions"], 6)
        self.assertEqual(psummary["distinctDecisions"], 4)
        self.assertEqual(psummary["duplicateDecisionCount"], 2)
        self.assertEqual(psummary["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(summary["evidenceProvenance"][
            "distinctCanonicalGroups"], 4)
        self.assertEqual(summary["evidenceProvenance"][
            "authoritativeSampleWeeklyEvents"], 0)

    # -- Zero/insufficient real sample and mocked thresholds ----------------

    def test_zero_and_insufficient_real_sample_exposed(self):
        empty = fr.prospective_report(self.db, now=AFTER_FINAL)
        self.assertTrue(empty["available"])
        self.assertEqual(empty["decisionCount"], 0)
        self.assertEqual(empty["authoritativeGradedWeeklyCount"], 0)
        self.assertFalse(empty["sample"]["sufficient"])
        self.assertIn(fr.INSUFFICIENT_PROSPECTIVE, empty["sample"]["blockers"])
        self.assertIn("NO_REAL_RECORDED_DECISIONS",
                      empty["sample"]["blockers"])
        listed = lock_in.list_decisions(self.db)
        self.assertEqual(listed["summary"]["prospectiveSample"]["totalDecisions"], 0)
        self.assertFalse(listed["summary"]["prospectiveSample"]["sample"][
            "sufficient"])
        self.assertEqual(listed["summary"]["prospectiveSample"]["blockers"][0],
                         "NO_REAL_RECORDED_DECISIONS")

    def test_gate_requires_authoritative_sample_not_self_reported_rows(self):
        add_forecast(self.db, "p1")
        add_forecast(self.db, "p2", [game_row("0022600002")])
        # Two real pre-tip local entries with declared labels and full finals:
        # each grades, but none is independently verified.
        local1 = record_decision(
            self.db, "p1", now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        local2 = record_decision(
            self.db, "p2", game_ids="0022600002", now=DECISION_AT,
            decision_at=DECISION_AT, score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        save_appearance(self.db, "p1", "0022600001", pts=25)
        save_appearance(self.db, "p2", "0022600002", pts=24)
        with _temporary_requirements(1, 1, 1, 1):
            report = fr.prospective_report(self.db, now=AFTER_FINAL)
            self.assertEqual(
                report["provenanceCounts"]["contemporaneous_local"], 2)
            self.assertEqual(report["reportedGradedWeeklyCount"], 2)
            self.assertEqual(report["authoritativeGradedWeeklyCount"], 0)
            self.assertFalse(report["sample"]["sufficient"])
            self.assertIn("NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS",
                          report["sample"]["blockers"])
            # Attaching a caller-created inline export remains structurally
            # validated self-reported evidence; it cannot turn a synthetic
            # fixture into authoritative prospective sample.
            import_and_attach(
                self.db, local1["decisionId"],
                evidence_payload("ev-gate-p1-inline"),
                import_now="2026-12-10T12:05:00+00:00",
                attach_now="2026-12-10T12:06:00+00:00")
            report2 = fr.prospective_report(self.db, now=AFTER_FINAL)
            self.assertEqual(report2["authoritativeGradedWeeklyCount"], 0)
            self.assertEqual(report2["authoritativeSingleGameGradedCount"], 0)
            self.assertEqual(report2["authoritativeSample"]["distinctPlayers"], 0)
            self.assertFalse(report2["sample"]["sufficient"])
            self.assertIsNotNone(report2["sample"]["blocker"])
            self.assertEqual(report2["sample"]["authoritative"][
                "distinctWeeklyEvents"], 0)
            self.assertIn("NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS",
                          report2["sample"]["blockers"])
            by_id = {row["decisionId"]: row for row in report2["results"]}
            self.assertFalse(by_id[local1["decisionId"]][
                "authoritativeSampleMember"])
            self.assertFalse(by_id[local2["decisionId"]][
                "authoritativeSampleMember"])
            self.assertEqual(by_id[local2["decisionId"]]["prospectiveCategory"],
                             "contemporaneous_local")
            self.assertEqual(by_id[local1["decisionId"]]["prospectiveCategory"],
                             "contemporaneous_local")
            self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                          by_id[local1["decisionId"]]
                          ["evidenceVerificationBlockers"])
            # Release gate consumes the authoritative sample only and fails.
            gate = fr.evaluate_gate(
                game_cases=[], weekly_cases=[], thresholds=[20.0],
                holdout_available=False,
                holdout_blocker="PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:test",
                prospective=report2)
            self.assertFalse(gate["prospectiveSampleSufficient"])
            self.assertEqual(
                gate["prospectiveSample"]["authoritativeDistinctWeeklyEvents"], 0)
            gate_local = fr.evaluate_gate(
                game_cases=[], weekly_cases=[], thresholds=[20.0],
                holdout_available=False,
                holdout_blocker="PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:test",
                prospective=report)
            self.assertFalse(gate_local["prospectiveSampleSufficient"])
            self.assertEqual(
                gate_local["prospectiveSample"]["authoritativeDistinctWeeklyEvents"],
                0)


    def test_claim_only_evidence_never_counts_and_later_verified_correction_upgrades(self):
        add_forecast(self.db, "p1")
        add_forecast(self.db, "p2", [game_row("0022600002")])
        decision = record_decision(
            self.db, "p1", now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        claim = evidence_payload(
            "claim-only-p1", claim_only=True, detail=None)
        imported_claim = lock_in.import_evidence(
            self.db, claim, now="2026-12-20T12:05:00+00:00")
        self.assertFalse(imported_claim["verified"])
        self.assertIn("NO_BACKING_ARTIFACT",
                      imported_claim["verificationBlockers"])
        attached_claim = lock_in.attach_evidence(
            self.db, decision["decisionId"],
            evidence_ids=[imported_claim["evidenceId"]],
            now="2026-12-20T12:06:00+00:00")
        self.assertEqual(attached_claim["evidenceClass"],
                         "contemporaneous_local")
        self.assertFalse(attached_claim["authoritativeVerified"])
        self.assertFalse(attached_claim["authoritativeProspectiveEligible"])
        self.assertIn("NO_BACKING_ARTIFACT",
                      attached_claim["evidenceVerificationBlockers"])
        save_appearance(self.db, "p1", "0022600001", pts=25)
        save_appearance(self.db, "p2", "0022600002", pts=24)
        with _temporary_requirements(1, 1, 1, 1):
            report_claim = fr.prospective_report(self.db, now=AFTER_FINAL)
            self.assertEqual(report_claim["decisionCount"], 1)
            claim_row = report_claim["results"][0]
            self.assertEqual(claim_row["prospectiveCategory"],
                             "contemporaneous_local")
            self.assertFalse(claim_row["authoritativePreOutcomeEligible"])
            self.assertFalse(claim_row["authoritativeGrade"])
            self.assertFalse(claim_row["authoritativeSampleMember"])
            self.assertEqual(report_claim["authoritativeGradedWeeklyCount"], 0)
            self.assertEqual(report_claim["verifiedCoverage"]
                             ["verifiedContemporaneousDecisions"], 0)
            self.assertFalse(report_claim["sample"]["sufficient"])
            self.assertIn("NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS",
                          report_claim["sample"]["blockers"])
            gate_claim = fr.evaluate_gate(
                game_cases=[], weekly_cases=[], thresholds=[20.0],
                holdout_available=False,
                holdout_blocker="PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:test",
                prospective=report_claim)
            self.assertFalse(gate_claim["prospectiveSampleSufficient"])
            self.assertEqual(gate_claim["prospectiveSample"]
                             ["authoritativeDistinctWeeklyEvents"], 0)

            # A later caller-created inline export appended to the same
            # decision is structurally validated but still externally
            # unverified; it retains the earlier link/revision history and
            # never upgrades synthetic evidence to authority.
            structural = lock_in.import_evidence(
                self.db, evidence_payload("structural-inline-correction-p1"),
                now="2026-12-20T12:08:00+00:00")
            self.assertFalse(structural["verified"])
            self.assertTrue(structural["structurallyValid"])
            self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                          structural["verificationBlockers"])
            attached_structural = lock_in.attach_evidence(
                self.db, decision["decisionId"],
                evidence_ids=[structural["evidenceId"]],
                now="2026-12-20T12:10:00+00:00")
            self.assertEqual(attached_structural["evidenceClass"],
                             "contemporaneous_local")
            self.assertFalse(attached_structural["authoritativeVerified"])
            self.assertFalse(attached_structural
                             ["authoritativeProspectiveEligible"])
            self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                          attached_structural["evidenceVerificationBlockers"])
            self.assertEqual(
                [item["evidenceClass"]
                 for item in attached_structural["evidenceHistory"]],
                ["contemporaneous_local", "contemporaneous_local",
                 "contemporaneous_local"])
            report_structural = fr.prospective_report(
                self.db, now=AFTER_FINAL)
            structural_row = report_structural["results"][0]
            self.assertEqual(structural_row["prospectiveCategory"],
                             "contemporaneous_local")
            self.assertFalse(structural_row
                             ["authoritativePreOutcomeEligible"])
            self.assertFalse(structural_row["authoritativeGrade"])
            self.assertFalse(structural_row["authoritativeSampleMember"])
            self.assertEqual(
                report_structural["authoritativeGradedWeeklyCount"], 0)
            self.assertEqual(report_structural["verifiedCoverage"]
                             ["verifiedContemporaneousDecisions"], 0)
            self.assertEqual(report_structural["verifiedCoverage"]
                             ["trueVerifiedCoverage"]
                             ["authoritativeGradedWeeklyEvents"], 0)
            self.assertFalse(report_structural["sample"]["sufficient"])
            gate_structural = fr.evaluate_gate(
                game_cases=[], weekly_cases=[], thresholds=[20.0],
                holdout_available=False,
                holdout_blocker="PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:test",
                prospective=report_structural)
            self.assertFalse(gate_structural["prospectiveSampleSufficient"])
            self.assertEqual(
                gate_structural["prospectiveSample"]
                ["authoritativeDistinctWeeklyEvents"], 0)

    def test_legacy_row_readable_and_excluded_from_authoritative_sample(self):
        add_forecast(self.db)
        decision = record_decision(
            self.db, now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        row = self.db.execute(
            "SELECT " + ",".join(lock_in.DECISION_COLUMNS) +
            " FROM lock_in_decisions WHERE decision_id=?",
            (decision["decisionId"],)).fetchone()
        legacy_id = "li_legacy_a18c_row"
        values = list(row)
        values[0] = legacy_id
        self.db.execute(
            "INSERT INTO lock_in_decisions (" +
            ",".join(lock_in.DECISION_COLUMNS) + ") VALUES (" +
            ",".join("?" for _ in lock_in.DECISION_COLUMNS) + ")",
            tuple(values))
        self.db.commit()
        save_appearance(self.db)
        report = fr.prospective_report(self.db, now=AFTER_FINAL)
        by_id = {row["decisionId"]: row for row in report["results"]}
        legacy = by_id[legacy_id]
        self.assertEqual(legacy["prospectiveCategory"], "legacy_unverified")
        self.assertEqual(legacy["sampleGroup"], "legacy_unverified")
        self.assertIn("LEGACY_UNVERIFIED_EVIDENCE", legacy["blockingReasons"])
        self.assertFalse(legacy["authoritativePreOutcomeEligible"])
        self.assertFalse(legacy["authoritativeSampleMember"])
        self.assertEqual(legacy["gradeStatus"], "graded")
        listed = lock_in.list_decisions(self.db, decision_id=legacy_id)
        self.assertEqual(listed["decisions"][0]["evidenceClass"],
                         "legacy_unverified")
        self.assertEqual(listed["summary"]["prospectiveSample"][
            "provenanceCounts"]["legacy_unverified"], 1)
        self.assertEqual(listed["summary"]["prospectiveSample"][
            "authoritativeSample"]["distinctWeeklyEvents"], 0)
        # The original modern decision in the same canonical group is the
        # selected representative and remains readable.
        self.assertEqual(report["independentDecisionCount"], 1)
        self.assertTrue(by_id[decision["decisionId"]]["primaryForPlayerWeek"])
        self.assertTrue(by_id[legacy_id]["duplicatePlayerWeek"])

    def test_pending_unknown_and_provisional_outcomes_classified(self):
        # Discipline weights with unverified discipline remain provisional.
        add_forecast(
            self.db, "p1", weights={
                "pts": 1.0, "ast": 1.0, "reb": 1.0, "stl": 1.0, "blk": 1.0,
                "tf": -0.5, "ff": -1.0})
        add_forecast(self.db, "p2", [game_row("0022600002")])
        add_forecast(self.db, "p3", [game_row("0022600003")])
        provisional = record_decision(
            self.db, "p1", now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        missing = record_decision(
            self.db, "p2", game_ids="0022600002", now=DECISION_AT,
            decision_at=DECISION_AT, score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        unknown = record_decision(
            self.db, "p3", game_ids="0022600003", now=DECISION_AT,
            decision_at=DECISION_AT, score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        save_appearance(self.db, "p1", "0022600001", pts=25)
        # p2 has no final at all; p3 has an unrecognized blank status.
        save_appearance(self.db, "p3", "0022600003", pts=25, status="")
        report = fr.prospective_report(self.db, now=AFTER_FINAL)
        by_id = {row["decisionId"]: row for row in report["results"]}
        prov = by_id[provisional["decisionId"]]
        self.assertEqual(prov["outcomeState"], "pending_provisional")
        self.assertTrue(prov["provisional"])
        self.assertTrue(prov["prospectiveGradeable"])
        self.assertFalse(prov["authoritativeGrade"])
        self.assertFalse(prov["authoritativeSampleMember"])
        miss = by_id[missing["decisionId"]]
        self.assertEqual(miss["gradeStatus"], "pending")
        self.assertEqual(miss["reason"], "pending_final")
        self.assertTrue(miss["unknownOutcome"])
        self.assertIn(miss["outcomeState"],
                      {"pending_missing_final", "pending_unknown_or_incomplete"})
        self.assertTrue(miss["prospectiveGradeable"])
        unk = by_id[unknown["decisionId"]]
        self.assertEqual(unk["gradeStatus"], "pending")
        self.assertTrue(unk["pending"])
        self.assertEqual(unk["outcomeState"], "pending_unknown_or_incomplete")
        self.assertFalse(unk["authoritativeGrade"])
        self.assertEqual(report["authoritativeSample"]["distinctWeeklyEvents"], 0)
        self.assertEqual(report["gradeable"]["provisional"], 1)
        self.assertGreaterEqual(report["gradeable"]["unknown"], 2)
        self.assertGreaterEqual(report["gradeable"]["distinctDecisions"], 3)
        self.assertGreaterEqual(report["gradeable"]["distinctSingleGameCases"], 0)
        self.assertFalse(report["sample"]["sufficient"])
        self.assertIn(fr.INSUFFICIENT_PROSPECTIVE,
                      report["sample"]["blockers"])

    def test_normal_record_list_finalize_cli_and_weekly_validation_summary(self):
        add_forecast(self.db)
        decision = record_decision(
            self.db, now="2026-12-20T12:00:00+00:00",
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        save_appearance(self.db)
        finalized = lock_in.finalize(
            self.db, decision["decisionId"], now="2026-12-20T12:30:00+00:00")
        self.assertEqual(finalized["gradeStatus"], "graded")
        listed = lock_in.list_decisions(self.db)
        self.assertEqual(listed["decisions"][0]["latestResult"]["gradeStatus"],
                         "graded")
        self.assertFalse(listed["summary"]["prospectiveSample"][
            "authoritativeSample"]["sufficient"])
        self.assertEqual(listed["summary"]["prospectiveSample"][
            "verifiedCoverage"]["verifiedContemporaneousDecisions"], 0)
        from . import weekly_validation
        decision_log = weekly_validation._load_decisions(self.db)
        self.assertTrue(decision_log["available"])
        self.assertEqual(decision_log["decisionCount"], 1)
        self.assertIn("prospectiveSample", decision_log)
        self.assertFalse(decision_log[
            "authoritativeProspectiveSampleSufficient"])
        self.assertEqual(decision_log["decisions"][0]["prospectiveSample"][
            "prospectiveCategory"], "assertion_only")
        # Normal CLI entry points remain additive and readable.
        env = {"PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
        import os
        full_env = {**os.environ, **env}
        record = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "--db",
             str(self.tmp / "prospective.db"), "lock-in", "list",
             "--league", "1", "--roster", "7"],
            capture_output=True, text=True, env=full_env, check=True)
        payload = json.loads(record.stdout)
        self.assertEqual(payload["summary"]["prospectiveSample"][
            "totalDecisions"], 1)
        self.assertEqual(payload["decisions"][0]["prospectiveSample"][
            "prospectiveCategory"], "assertion_only")
        # Finalizing again is idempotent and old rows remain untouched.
        repeat = lock_in.finalize(
            self.db, decision["decisionId"], now="2026-12-20T12:30:00+00:00")
        self.assertFalse(repeat["appended"])
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM lock_in_decision_results"
                            ).fetchone()[0], 1)

    def test_direct_analyze_requirements_and_shape(self):
        add_forecast(self.db)
        decision = record_decision(
            self.db, now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        save_appearance(self.db)
        listed = lock_in.list_decisions(self.db)["decisions"]
        payload = fr.grade_decision(self.db, listed[0], now=AFTER_FINAL)
        analysis = prospective_sample.analyze_decisions(
            listed, db=self.db,
            extra_results={decision["decisionId"]: payload},
            requirements={"matchedWeeklyEvents": 1, "distinctPlayers": 1,
                          "independentWeeks": 1, "singleGameGraded": 1})
        self.assertFalse(analysis["summary"]["sample"]["sufficient"])
        self.assertEqual(analysis["summary"]["verifiedCoverage"][
            "verifiedContemporaneousDecisions"], 0)
        self.assertEqual(len(analysis["rows"]), 1)
        self.assertEqual(analysis["rows"][0]["prospectiveCategory"],
                         "contemporaneous_local")

    def test_readiness_gate_excludes_retrospective_and_counts_authoritative(self):
        try:
            from . import readiness
        except Exception as error:  # pragma: no cover - dependency absent
            self.skipTest(f"readiness adapter unavailable: {error}")
        add_forecast(self.db)
        decision = record_decision(
            self.db, now="2026-12-20T12:00:00+00:00",
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        save_appearance(self.db)
        lock_in.finalize(
            self.db, decision["decisionId"], now="2026-12-20T12:30:00+00:00")
        probe = readiness._prospective_decision_readiness(
            self.db, league="1", roster="7")
        self.assertEqual(probe["decisionCount"], 1)
        self.assertEqual(probe["authoritativeProspectiveEligibleCount"], 0)
        self.assertEqual(probe["gradedWeeklyCount"], 0)
        self.assertEqual(probe["reportedGradedWeeklyCount"], 1)
        self.assertFalse(probe["sample"]["sufficient"])
        self.assertIn("NO_INDEPENDENTLY_VERIFIED_CONTEMPORANEOUS_DECISIONS",
                      probe["blockers"])
        self.assertIn(fr.INSUFFICIENT_PROSPECTIVE, probe["blockers"])
        form = readiness._form_readiness(
            self.db, probe, providers=None, integration=[])
        self.assertFalse(form["realEvidenceReady"])
        self.assertIn("NO_INDEPENDENTLY_VERIFIED_CONTEMPORANEOUS_DECISIONS",
                      form["evidenceBlockers"])
        # Generate genuine evidence for a fresh player/decision and finalize.
        add_forecast(self.db, "p2", [game_row("0022600002")])
        genuine = record_decision(
            self.db, "p2", game_ids="0022600002",
            now=DECISION_AT, decision_at=DECISION_AT,
            score_source="sleeper_verified", eligibility_source="sleeper_verified")
        import_and_attach(
            self.db, genuine["decisionId"], evidence_payload(
                "ev-readiness", player="p2", game_ids=["0022600002"]))
        save_appearance(self.db, "p2", "0022600002", pts=26)
        lock_in.finalize(
            self.db, genuine["decisionId"], now="2026-12-13T00:00:00+00:00")
        probe2 = readiness._prospective_decision_readiness(
            self.db, league="1", roster="7")
        self.assertEqual(probe2["authoritativeProspectiveEligibleCount"], 0)
        self.assertEqual(probe2["gradedWeeklyCount"], 0)
        self.assertEqual(probe2["prospectiveSample"]["authoritativeSample"][
            "distinctWeeklyEvents"], 0)
        self.assertEqual(probe2["prospectiveSample"]["reportedSample"][
            "distinctWeeklyEvents"], 2)
        self.assertFalse(probe2["sample"]["sufficient"])
        self.assertIn(fr.INSUFFICIENT_PROSPECTIVE, probe2["blockers"])

    def test_restored_baseline_db_zero_real_sample(self):
        db_path = (Path(__file__).resolve().parent.parent /
                   "data" / "player-projections.sqlite3")
        if not db_path.exists():
            self.skipTest("baseline database not available")
        import shutil
        import sqlite3
        import tempfile
        # SQLite opens the immutable restored artifact in a read-only data
        # directory inconsistently with mode=ro; copy the read-only baseline
        # bytes to a temporary restored copy for the read-only report probe.
        with tempfile.TemporaryDirectory(prefix="a18c-restored-") as tmp:
            copy_path = Path(tmp) / "restored.sqlite3"
            shutil.copy2(db_path, copy_path)
            con = sqlite3.connect(f"file:{copy_path}?mode=ro", uri=True)
            try:
                report = fr.prospective_report(con)
                self.assertTrue(report["available"])
                self.assertEqual(report["decisionCount"], 0)
                self.assertEqual(report["authoritativeGradedWeeklyCount"], 0)
                self.assertFalse(report["sample"]["sufficient"])
                self.assertIn("NO_REAL_RECORDED_DECISIONS",
                              report["sample"]["blockers"])
                self.assertIn(fr.INSUFFICIENT_PROSPECTIVE,
                              report["sample"]["blockers"])
            finally:
                con.close()


class _TemporaryRequirements:
    def __init__(self, weekly=1, players=1, weeks=1, single=1):
        self.values = (weekly, players, weeks, single)

    def __enter__(self):
        self.original = (
            fr.MIN_WEEKLY_CASES, fr.MIN_WEEKLY_PLAYERS,
            fr.MIN_WEEKLY_BLOCKS, fr.MIN_SINGLE_GAME_CASES)
        (fr.MIN_WEEKLY_CASES, fr.MIN_WEEKLY_PLAYERS,
         fr.MIN_WEEKLY_BLOCKS, fr.MIN_SINGLE_GAME_CASES) = self.values
        return self

    def __exit__(self, *exc):
        (fr.MIN_WEEKLY_CASES, fr.MIN_WEEKLY_PLAYERS,
         fr.MIN_WEEKLY_BLOCKS, fr.MIN_SINGLE_GAME_CASES) = self.original


def _temporary_requirements(weekly=1, players=1, weeks=1, single=1):
    return _TemporaryRequirements(weekly, players, weeks, single)


# Readiness

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "a11c"


def _pack(value):
    return service.pack(value)


def _final_row(game="g1", day="2026-12-05", player="p1", pts=25):
    # Complete box evidence must reconcile pts == 2*fgm + fg3m + ftm (D33).
    points = int(pts)
    fg3m = points % 2
    fgm = (points - fg3m) // 2
    return {
        "game": game, "date": day, "player": player, "team": "1610612743",
        "opponent": "1610612747", "min": 30.0, "starter": True,
        "status": "played", "pts": points, "fgm": fgm,
        "fga": max(points, fgm + 4), "fg3m": fg3m, "fg3a": 1,
        "ftm": 0, "fta": 0, "oreb": 1, "dreb": 4,
        "ast": 3, "stl": 1, "blk": 0, "tov": 2, "pf": 1, "tf": 0, "ff": 0,
    }


def _snapshot(league="1", roster="7", issued="2026-12-04T12:00:00+00:00",
              forecast_draws=(20.0, 25.0, 30.0),
              minutes_draws=(24.0, 28.0, 32.0)):
    weights = {"pts": 1.0}
    scoring = scoring_version(weights)
    game_date = "2026-12-05"
    tipoff = "2026-12-05T12:00:00+00:00"
    forecast = {
        "playerId": "p1", "gameId": "g1", "week": 8, "date": game_date,
        "opponent": "LAL", "tipoff": tipoff,
        "forecastBasis": "assumes_playing", "issuedAt": issued,
        "forecastId": "f-g1", "projectedFpts": {"p10": 20, "p25": 25, "p50": 25,
                                                "p75": 30, "p90": 30},
        "_draws": list(forecast_draws),
        "_minutesDraws": list(minutes_draws),
        "thresholdStats": thresholds.forecast_statistics(
            list(forecast_draws), list(minutes_draws),
            scoring_version=scoring, model_version="m1", issued_at=issued),
    }
    return {
        "schemaVersion": 1, "modelVersion": "m1", "scoringVersion": scoring,
        "issuedAt": issued, "dataThrough": issued[:10],
        "leagueId": league, "leagueName": "Synthetic Contract League",
        "rosterId": roster, "currentWeek": 8, "sources": {}, "state": {},
        "scoringWeights": weights, "scheduleWeeksByDate": {},
        "people": {"p1": {"id": "p1", "name": "Synthetic Player",
                          "team": "DEN"}},
        "forecasts": {"p1": [forecast]}, "results": {},
        "roster": [{"playerId": "p1", "sleeperId": "s1",
                    "name": "Synthetic Player", "snapshotStarter": True}],
        "forms": {}, "weekSchedule": {},
    }


class ReadinessContractConsumerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = readiness.load_contract_fixture()

    def test_fixture_manifest_hashes_and_contract_shape(self):
        self.assertTrue(self.fixture["syntheticOnly"])
        self.assertTrue(self.fixture["notRealEvidence"])
        self.assertEqual(self.fixture["fixtureVersion"],
                         readiness.FIXTURE_VERSION)
        self.assertEqual(self.fixture["contractVersion"],
                         readiness.CONTRACT_VERSION)
        self.assertEqual(len(self.fixture["itemKeys"]), 9)
        self.assertEqual(len(set(self.fixture["itemKeys"])), 9)
        self.assertTrue(set(self.fixture["contractDependencies"]) >=
                        set(readiness.CONTRACT_SPECS))
        # SHA256SUMS, when present, must verify every fixture file.
        sums = FIXTURE_DIR / "SHA256SUMS"
        if sums.exists():
            for line in sums.read_text().splitlines():
                if not line.strip():
                    continue
                expected, relative = line.split(None, 1)
                digest = hashlib.sha256(
                    (FIXTURE_DIR / relative.strip()).read_bytes()).hexdigest()
                self.assertEqual(digest, expected, relative)

    def test_contract_matrix_injection_and_shared_fixture_verification(self):
        provider = {
            # Explicitly exercise the missing-contract branch for A01a even in
            # the fully integrated tree where replay_origin supplies it.
            "A01a": None,
            "A17a": {"CLASSIFIER_VERSION": "result-evidence-1",
                     "classify_result": lambda *a, **k: {},
                     "map_source_status": lambda *a, **k: {},
                     "authoritative_grade": lambda *a, **k: None},
            "A18a": {"EVIDENCE_VERSION": "lock-in-decision-evidence-1",
                     "import_evidence_batch": lambda *a, **k: {},
                     "attach_evidence": lambda *a, **k: {},
                     "decision_selection_report": lambda *a, **k: {},
                     "PROSPECTIVE_ELIGIBILITY_VERSION":
                         "lock-in-prospective-eligibility-1"},
        }
        matrix = readiness.contract_matrix(providers=provider)
        self.assertTrue(matrix["contracts"]["A17a"]["integrated"])
        self.assertTrue(matrix["contracts"]["A18a"]["integrated"])
        self.assertFalse(matrix["contracts"]["A01a"]["integrated"])
        self.assertIn("A17a", matrix["integrated"])
        self.assertIn("A01a", matrix["missing"])
        self.assertEqual(matrix["contracts"]["A17a"]["detectedVersion"],
                         "result-evidence-1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "contract").mkdir()
            target = root / "contract" / "sample.json"
            target.write_text('{"ok": true}\n')
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            (root / "SHA256SUMS").write_text(f"{digest}  contract/sample.json\n")
            result = readiness.verify_shared_fixtures(root)
            self.assertTrue(result["ok"])
            self.assertEqual(result["verified"], 1)
            target.write_text('{"ok": false}\n')
            result = readiness.verify_shared_fixtures(root)
            self.assertFalse(result["ok"])
            self.assertEqual(result["mismatched"], ["contract/sample.json"])
            target.unlink()
            result = readiness.verify_shared_fixtures(root)
            self.assertEqual(result["missing"], ["contract/sample.json"])

    def test_pit_cutoff_consumer_fallback_and_provider(self):
        for case in self.fixture["consumerCases"]["pitCutoff"]:
            result = readiness.consume_pit_cutoff(
                case["cutoff"], case["origin"],
                target_date=case.get("targetDate"), provider=None)
            # No A01a module in baseline; local conservative check applies.
            self.assertEqual(result["valid"], case["expectValid"], case["id"])
            if case["expectValid"] and case.get("expectBoundary"):
                self.assertEqual(result["resolved"]["boundary"],
                                 case["expectBoundary"], case["id"])
        calls = []

        def validator(cutoff, **kwargs):
            calls.append((cutoff, kwargs))
            if cutoff == "bad":
                raise ValueError("fit cutoff leakage")
            return "2026-11-15"

        provider = {"CUTOFF_CONTRACT_VERSION": "pit-cutoff-1",
                    "validate_information_cutoff": validator,
                    "resolve_cutoff": lambda cutoff: {
                        "value": cutoff, "boundary": "2026-11-16T00:00:00+00:00"}}
        result = readiness.consume_pit_cutoff(
            "2026-11-15", "2026-12-01T00:00:00+00:00",
            target_date="2026-12-01", provider=provider)
        self.assertTrue(result["integrated"])
        self.assertTrue(result["valid"])
        self.assertEqual(len(calls), 1)
        result = readiness.consume_pit_cutoff(
            "bad", "2026-12-01T00:00:00+00:00", provider=provider)
        self.assertFalse(result["valid"])
        self.assertIn("leakage", result["error"])

    def test_result_evidence_consumer_and_summary(self):
        classifications = {case["id"]: case for case in
                           self.fixture["consumerCases"]["resultEvidence"]}

        def classify(record, scoring_weights=None, source=None):
            case_id = record["caseId"]
            return dict(classifications[case_id]["classification"])

        provider = {
            "CLASSIFIER_VERSION": "result-evidence-1",
            "classify_result": classify,
            "authoritative_grade": lambda raw: (
                {"authoritative": raw["authoritativeGradeAvailable"]}
                if raw.get("authoritativeGradeAvailable") else None),
        }
        records = []
        for case in classifications.values():
            result = readiness.consume_result_evidence(
                {"caseId": case["id"]}, provider=provider)
            self.assertTrue(result["available"])
            self.assertTrue(result["classified"])
            self.assertEqual(result["authoritative"],
                             case["expectAuthoritative"], case["id"])
            records.append({"caseId": case["id"]})
        summary = readiness.summarize_result_evidence(records, provider=provider)
        self.assertEqual(summary["records"], 4)
        self.assertEqual(summary["authoritativeCount"], 1)
        self.assertEqual(summary["resultStateCounts"].get("verified_played"), 2)
        self.assertIn("DISCIPLINE_UNVERIFIED_REQUIRED",
                      summary["reasonCounts"])
        missing = readiness.consume_result_evidence(
            {"caseId": "x"}, provider={})
        self.assertFalse(missing["available"])
        self.assertEqual(missing["reason"],
                         "A17A_RESULT_EVIDENCE_MODULE_NOT_INTEGRATED")
        self.assertFalse(missing["authoritative"])

    def test_decision_evidence_consumer_fixture_cases(self):
        provider = {
            "EVIDENCE_VERSION": "lock-in-decision-evidence-1",
            "PROSPECTIVE_ELIGIBILITY_VERSION":
                "lock-in-prospective-eligibility-1",
            "import_evidence_batch": lambda *a, **k: {},
            "attach_evidence": lambda *a, **k: {},
            "decision_selection_report": lambda decisions: {
                "totalDecisions": len(decisions), "distinctGroups": len(decisions),
                "duplicateDecisionCount": 0},
        }
        for case in self.fixture["consumerCases"]["decisionEvidence"]:
            result = readiness.consume_decision_evidence(
                case["decision"], provider=provider)
            self.assertTrue(result["integrated"])
            self.assertTrue(result["hasEvidenceFields"])
            self.assertEqual(result["genuineAuthoritativeProspective"],
                             case["expectGenuineAuthoritative"], case["id"])
            self.assertEqual(result["syntheticOrExcluded"],
                             case["expectExcluded"], case["id"])
            self.assertEqual(result["selfReportedUnverified"],
                             case["expectSelfReported"], case["id"])
        missing = readiness.consume_decision_evidence({}, provider={})
        self.assertFalse(missing["integrated"])
        self.assertEqual(missing["reason"],
                         "A18A_DECISION_EVIDENCE_NOT_INTEGRATED")
        self.assertFalse(missing["genuineAuthoritativeProspective"])

    def test_game_set_coverage_consumer_fixture_cases(self):
        provider = {
            "COVERAGE_SCHEMA_VERSION": "lockin-game-set-coverage-1",
            "SEMANTICS_VERSION": "lockin-game-set-semantics-1",
            "coverage_from_odds": lambda odds, decision=None: {},
            "resolve_game_set": lambda *a, **k: {},
            "coverage_from_entries": lambda *a, **k: {},
        }
        for case in self.fixture["consumerCases"]["gameSetCoverage"]:
            result = readiness.consume_game_set_coverage(
                case["record"], provider=provider)
            self.assertTrue(result["integrated"])
            self.assertEqual(result["coverageStatus"],
                             case["expectCoverageStatus"], case["id"])
            self.assertEqual(result["complete"], case["expectComplete"], case["id"])
            self.assertEqual(result["partial"], case["expectPartial"], case["id"])
            self.assertEqual(result["probabilityStatus"],
                             case["expectProbabilityStatus"], case["id"])
            self.assertEqual(result["fields"].get("omittedGameIds"),
                             case["record"].get("omittedGameIds"))
        missing = readiness.consume_game_set_coverage(
            {"coverageStatus": "partial"}, provider={})
        self.assertFalse(missing["integrated"])
        self.assertEqual(missing["reason"],
                         "A19A_GAME_SET_COVERAGE_NOT_INTEGRATED")
        self.assertFalse(missing["contractComplete"])
        derived = readiness.consume_game_set_coverage(
            {"odds": {"games": []}, "coverageStatus": "complete"},
            provider={"COVERAGE_SCHEMA_VERSION": "lockin-game-set-coverage-1",
                      "coverage_from_odds": lambda odds, decision=None: {
                          "usableGameIds": ["g1"], "coverageStatus": "complete",
                          "probabilityStatus": "available"}})
        self.assertTrue(derived["usedProviderResolver"])
        self.assertEqual(derived["fields"]["usableGameIds"], ["g1"])

    def test_calendar_assignment_consumer_fixture_cases(self):
        provider = {
            "BKA_WEEK_SPAN_SOURCE": "bka_league_week_span",
            "boundary_assignment_source": (
                lambda source, verified=False:
                "sleeper_matchup_boundaries" if verified else
                ("bka_league_week_span_provisional"
                 if source == "bka_league_week_span"
                 else "sleeper_matchup_boundaries_provisional")),
            "bka_league_week_boundary_payload": lambda *a, **k: {},
        }
        for case in self.fixture["consumerCases"]["calendar"]:
            result = readiness.consume_calendar_assignment(
                case["source"], case["verified"], provider=provider)
            self.assertTrue(result["integrated"])
            self.assertEqual(result["label"], case["expectLabel"], case["id"])
            self.assertEqual(result["verified"], case["expectVerified"], case["id"])
            fallback = readiness.consume_calendar_assignment(
                case["source"], case["verified"], provider={})
            self.assertFalse(fallback["integrated"])
            self.assertEqual(fallback["label"], case["expectLabel"], case["id"])

    def test_revision_interval_resolution_and_origin_counts(self):
        case = self.fixture["consumerCases"]["revisionInterval"][0]
        current_flags = {
            "played": case["current"]["played"],
            "quarter": case["current"]["hasQuarter"],
            "periodCounts": case["current"]["hasPeriodCounts"],
            "periodEvidence": False, "closing": False,
            "closingReconciled": False, "quarterStatus": None,
            "periodCountStatus": None,
        }
        revision_flags = {
            "played": case["revision"]["played"],
            "quarter": case["revision"]["hasQuarter"],
            "periodCounts": case["revision"]["hasPeriodCounts"],
            "periodEvidence": False, "closing": False,
            "closingReconciled": False, "quarterStatus": None,
            "periodCountStatus": None,
        }
        current = [{
            "game": "g1", "player": "p1", "date": "2026-12-01",
            "knownFrom": readiness.parse_timestamp(case["current"]["knownFrom"]),
            "flags": current_flags,
        }]
        revisions = [{
            "game": "g1", "player": "p1", "date": "2026-12-01",
            "knownFrom": readiness._optional_ts(case["revision"]["knownFrom"]),
            "knownUntil": readiness._optional_ts(case["revision"]["knownUntil"]),
            "flags": revision_flags,
        }]
        for origin in case["origins"]:
            resolved = readiness._resolve_at_origin(
                current, revisions, origin["origin"])
            self.assertEqual(resolved["periodCountRows"],
                             origin["expectPeriodCountRows"], origin["origin"])
            self.assertEqual(resolved["quarterRows"],
                             origin["expectQuarterRows"], origin["origin"])
            self.assertEqual(resolved["playedRows"],
                             origin["expectPlayedRows"], origin["origin"])
        with tempfile.TemporaryDirectory() as tmp:
            con = sqlite3.connect(Path(tmp) / "rev.db")
            con.executescript("""
                CREATE TABLE appearances (
                    game TEXT, player TEXT, date TEXT, body BLOB, known_from TEXT,
                    PRIMARY KEY(game, player));
                CREATE TABLE appearance_revisions (
                    game TEXT, player TEXT, date TEXT, known_from TEXT,
                    known_until TEXT, body BLOB);
            """)
            con.execute(
                "INSERT INTO appearances VALUES (?,?,?,?,?)",
                ("g1", "p1", "2026-12-01",
                 _pack({"player": "p1", "game": "g1", "date": "2026-12-01",
                        "min": 30, "quarter": [[1]], "periodCounts": {"ast": [1]}}),
                 case["current"]["knownFrom"]))
            con.execute(
                "INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                ("g1", "p1", "2026-12-01", "", case["revision"]["knownUntil"],
                 _pack({"player": "p1", "game": "g1", "date": "2026-12-01",
                        "min": 30, "quarter": [[1]]})))
            con.commit()
            before = readiness.consume_revisions(
                con, readiness.parse_timestamp("2026-12-15T00:00:00+00:00"),
                provider={})
            after = readiness.consume_revisions(
                con, readiness.parse_timestamp("2026-12-17T00:00:00+00:00"),
                provider={})
            self.assertFalse(before["integrated"])
            self.assertEqual(before["periodCountRows"], 0)
            self.assertEqual(after["periodCountRows"], 1)
            self.assertEqual(after["playedRows"], 1)
            con.close()

    def test_report_edition_consumer_and_missing_dates(self):
        case = self.fixture["consumerCases"]["reportEdition"][0]
        with tempfile.TemporaryDirectory() as tmp:
            con = sqlite3.connect(Path(tmp) / "editions.db")
            con.execute("CREATE TABLE inputs (name TEXT PRIMARY KEY, body BLOB)")
            schedule = {
                "leagueSchedule": {"gameDates": [
                    {"games": [{"gameId": "0022600001",
                                "gameDateEst": "2026-11-16T00:00:00Z"}]},
                ]}}
            con.execute("INSERT INTO inputs VALUES (?,?)",
                        ("schedule", _pack([schedule, None])))
            con.execute(
                "INSERT INTO inputs VALUES (?,?)",
                ("source_coverage:a11b:report_edition:synthetic",
                 _pack(case["payload"])))
            con.commit()
            probe = readiness._report_editions_probe(con, provider={})
            self.assertEqual(probe["storedEditionPayloads"],
                             case["expectPayloads"])
            self.assertEqual(probe["editionsStored"], case["expectPayloads"])
            self.assertEqual(probe["reportDatesInPayloadCount"],
                             case["expectReportDatesInPayloads"])
            self.assertEqual(probe["reportDatesCovered"],
                             case["expectReportDatesCovered"])
            self.assertEqual(probe["missingReportDates"], 0)
            self.assertTrue(probe["historicalSeriesAvailable"])
            # Add the listed next report date plus an uncovered schedule date;
            # only dates with an edition issued that date count as covered.
            schedule["leagueSchedule"]["gameDates"].extend([
                {"games": [{"gameId": "0022600002",
                            "gameDateEst": "2026-11-17T00:00:00Z"}]},
                {"games": [{"gameId": "0022600003",
                            "gameDateEst": "2026-11-18T00:00:00Z"}]},
            ])
            con.execute("UPDATE inputs SET body=? WHERE name='schedule'",
                        (_pack([schedule, None]),))
            con.commit()
            probe = readiness._report_editions_probe(con, provider={})
            self.assertEqual(probe["reportDatesCovered"], 1)
            self.assertEqual(probe["missingReportDates"], 2)
            self.assertFalse(probe["historicalSeriesAvailable"])
            fake_provider = {
                "CONTRACT_VERSION": "a14b-injury-report-history-1",
                "coverage_report": lambda db, **kwargs: {
                    "summary": {"editions": 1, "reportDatesCovered": 2,
                                "missingReportDates": ["2026-11-18"]}},
                "status_as_of": lambda *a, **k: {},
                "report_rows_as_of": lambda *a, **k: [],
            }
            probe = readiness._report_editions_probe(
                con, provider=fake_provider)
            self.assertTrue(probe["integrated"])
            self.assertEqual(probe["providerEditions"], 1)
            con.close()


class ReadinessReportTest(unittest.TestCase):
    NOW = "2026-12-22T02:30:00+00:00"

    def _empty_db(self, tmp):
        path = Path(tmp) / "empty.sqlite3"
        db = service.connect(path)
        db.commit()
        db.close()
        return path

    def test_empty_database_report_structure_invariants_and_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._empty_db(tmp)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            with mock.patch.object(service, "refresh",
                                   side_effect=AssertionError("refresh called")):
                report = readiness.build_readiness_report(
                    path, league="1411448359499075584", roster="7",
                    now=self.NOW, evidence_label="synthetic_test_fixture_db")
            after = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(before, after)
            self.assertEqual(report["schemaVersion"],
                             readiness.SCHEMA_VERSION)
            self.assertEqual(report["evidenceKind"], "synthetic_test_fixture_db")
            self.assertFalse(report["notFixtureEvidence"])
            self.assertEqual(set(report["items"]),
                             set(self.fixture_item_keys()))
            self.assertTrue(report["invariants"]["defaultModelUnchanged"])
            self.assertEqual(report["invariants"]["defaultModelVersion"],
                             MODEL_VERSION)
            self.assertFalse(report["invariants"]["jointDefaultEnabled"])
            self.assertTrue(report["invariants"]["pruningDefaultOff"])
            self.assertEqual(report["invariants"]["strictLockInRule"],
                             "FPTS > scoreToBeat")
            self.assertEqual(report["invariants"]["attainmentOperator"], ">=")
            self.assertFalse(report["invariants"]["rawPbpRetainedInDatabase"])
            self.assertFalse(report["summary"]["refreshPerformed"])
            self.assertTrue(report["summary"]["noActivation"])
            self.assertTrue(report["summary"]["noDefaultsChanged"])
            self.assertIn("task4Scorecard", report["items"])
            self.assertIn("NO_REAL_RECORDED_DECISIONS",
                          report["summary"]["evidenceBlockers"])
            self.assertIn("INSUFFICIENT_HOLDOUT_SAMPLE",
                          report["summary"]["evidenceBlockers"])
            json.dumps(report, allow_nan=False)

    def fixture_item_keys(self):
        return readiness.load_contract_fixture()["itemKeys"]

    def test_prospective_decision_provider_exclusions_and_projection(self):
        decisions = [
            {"decisionId": "d1", "playerId": "p1", "week": 9,
             "evidenceClass": "independently_verified_contemporaneous",
             "timingClass": "contemporaneous",
             "verificationStatus": "independently_verified",
             "authoritativeVerified": True, "prospectiveEligible": True,
             "authoritativeProspectiveEligible": True,
             "prospectiveBlockers": [],
             "latestResult": {"gradeStatus": "graded"},
             "singleGame": [{"graded": True}],
             "odds": {"games": []}, "coverageStatus": "complete",
             "probabilityStatus": "available", "usableGameIds": ["g1"]},
            {"decisionId": "d2", "playerId": "p2", "week": 9,
             "evidenceClass": "contemporaneous_local",
             "timingClass": "contemporaneous",
             "verificationStatus": "self_reported_unverified",
             "authoritativeVerified": False, "prospectiveEligible": True,
             "authoritativeProspectiveEligible": False,
             "prospectiveBlockers": [], "coverageStatus": "complete",
             "probabilityStatus": "available", "usableGameIds": ["g1"]},
            {"decisionId": "d3", "playerId": "p3", "week": 9,
             "caseKind": "fixture", "caseLabel": "synthetic-only",
             "evidenceClass": "excluded_fixture", "timingClass": "excluded",
             "verificationStatus": "excluded",
             "authoritativeVerified": False, "prospectiveEligible": False,
             "authoritativeProspectiveEligible": False,
             "prospectiveBlockers": ["EXCLUDED_FIXTURE"],
             "coverageStatus": "complete", "probabilityStatus": "available",
             "usableGameIds": ["g1"]},
            {"decisionId": "d4", "playerId": "p4", "week": 9,
             "evidenceClass": "retrospective_local",
             "timingClass": "retrospective",
             "verificationStatus": "self_reported_unverified",
             "authoritativeVerified": False, "prospectiveEligible": False,
             "authoritativeProspectiveEligible": False,
             "prospectiveBlockers": ["NOT_CONTEMPORANEOUS"],
             "coverageStatus": "complete", "probabilityStatus": "available",
             "usableGameIds": ["g1"]},
        ]
        provider = {
            "A18a": {
                "EVIDENCE_VERSION": "lock-in-decision-evidence-1",
                "PROSPECTIVE_ELIGIBILITY_VERSION":
                    "lock-in-prospective-eligibility-1",
                "import_evidence_batch": lambda *a, **k: {},
                "attach_evidence": lambda *a, **k: {},
                "decision_selection_report": lambda rows: {
                    "totalDecisions": len(rows), "distinctGroups": len(rows),
                    "duplicateDecisionCount": 0},
                "list_decisions": lambda db, **kwargs: {
                    "decisions": decisions},
            },
            "A19a": {
                "COVERAGE_SCHEMA_VERSION": "lockin-game-set-coverage-1",
                "SEMANTICS_VERSION": "lockin-game-set-semantics-1",
                "coverage_from_odds": lambda odds, decision=None: {
                    "coverageStatus": "complete", "complete": True,
                    "probabilityStatus": "available", "usableGameIds": ["g1"]},
                "resolve_game_set": lambda *a, **k: {},
                "coverage_from_entries": lambda *a, **k: {},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = self._empty_db(tmp)
            con = sqlite3.connect(path)
            try:
                reachability = readiness._prospective_decision_readiness(
                    con, league="1", roster="7", providers=provider)
                empty = readiness._prospective_decision_readiness(
                    con, providers={})
            finally:
                con.close()
            self.assertEqual(reachability["decisionCount"], 4)
            # C03: provider-fixture decisions without canonical linked
            # verification records cannot claim authoritative eligibility.
            self.assertEqual(reachability["authoritativeProspectiveEligibleCount"], 0)
            self.assertEqual(reachability["excludedCount"], 1)
            self.assertEqual(reachability["evidenceClassCounts"][
                "excluded_fixture"], 1)
            self.assertFalse(reachability["sample"]["sufficient"])
            self.assertIn("INSUFFICIENT_PROSPECTIVE_EVIDENCE",
                          reachability["blockers"])
            self.assertEqual(reachability["gameSetCoverageCounts"].get(
                "complete"), 4)
            self.assertIn("NO_REAL_RECORDED_DECISIONS", empty["blockers"])

    def test_lead_assessment_requirements_and_timing_gate(self):
        buckets = ("nearTip", "twoToFourDays", "fivePlusDays")
        cases = []
        for index in range(150):
            bucket = buckets[index % 3]
            cases.append({
                "bucket": bucket, "week": 7 + (index % 4),
                "date": f"2026-12-{(index % 14) + 1:02d}",
                "timingVerified": index < 121,
                "timingStatus": "verified_actual" if index < 121
                else "scheduled_fallback",
            })
        assessment = readiness._lead_assessment({
            "selectedCases": cases, "counts": {}})
        self.assertTrue(assessment["ready"], assessment["blockers"])
        self.assertEqual(assessment["selectedCases"], 150)
        self.assertEqual(assessment["buckets"], {
            "nearTip": 50, "twoToFourDays": 50, "fivePlusDays": 50})
        self.assertGreaterEqual(assessment["verifiedTimingCoverage"], 0.80)
        self.assertEqual(assessment["blockers"], [])

        short = readiness._lead_assessment({
            "selectedCases": cases[:115],
            "counts": {"unmatchedFinals": 1002}})
        self.assertFalse(short["ready"])
        self.assertIn("NO_SAVED_PROSPECTIVE_OUTCOMES", short["blockers"])
        self.assertIn("INSUFFICIENT_HOLDOUT_CASES", short["blockers"])
        for bucket in ("nearTip", "twoToFourDays", "fivePlusDays"):
            self.assertIn(f"INSUFFICIENT_HOLDOUT_BUCKET_{bucket}",
                          short["blockers"])

        timing_fail = readiness._lead_assessment({
            "selectedCases": [dict(case, timingVerified=index < 100,
                                   timingStatus="scheduled_fallback")
                              for index, case in enumerate(cases)],
            "counts": {}})
        self.assertIn("VERIFIED_TIMING_COVERAGE_BELOW_80_PERCENT",
                      timing_fail["blockers"])

        blocks = readiness._lead_assessment({
            "selectedCases": [
                dict(case, week=8, date=f"2026-12-{1 + index % 6:02d}")
                for index, case in enumerate(cases)],
            "counts": {}})
        # Six dates satisfy the alternative block minimum even with one week.
        self.assertNotIn("INSUFFICIENT_HOLDOUT_BLOCKS", blocks["blockers"])
        blocks = readiness._lead_assessment({
            "selectedCases": [
                dict(case, week=8, date=f"2026-12-{1 + index % 5:02d}")
                for index, case in enumerate(cases)],
            "counts": {}})
        self.assertIn("INSUFFICIENT_HOLDOUT_BLOCKS", blocks["blockers"])

    def test_absence_readiness_missing_archive_and_injected_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._empty_db(tmp)
            con = sqlite3.connect(path)
            try:
                item = readiness._task6_readiness(
                    con, None, {"editionsStored": 0, "missingReportDates": 161},
                    ["A14_CONTRACT_NOT_INTEGRATED"])
            finally:
                con.close()
            self.assertFalse(item["realEvidenceReady"])
            self.assertIn("INSUFFICIENT_HOLDOUT_SAMPLE", item["evidenceBlockers"])
            self.assertIn("MISSING_HISTORICAL_REPORT_EDITION_SERIES",
                          item["evidenceBlockers"])
            self.assertEqual(item["counts"]["gateReason"],
                             "INSUFFICIENT_HOLDOUT_SAMPLE")
        # Inject a synthetic 30-team-game scan result to verify the boundary.
        with mock.patch.object(
                readiness, "_absence_scan", return_value={
                    "scanPerformed": True, "reason": "SCAN_COMPLETED",
                    "holdoutVerifiedDnpConfirmedAnyHighUsageTeamGames": 30,
                    "gateReason": "FULL_PREDECLARED_REPLAY_GATE_REQUIRED",
                    "holdoutHighUsageCases": 1}):
            with tempfile.TemporaryDirectory() as tmp:
                con = sqlite3.connect(":memory:")
                item = readiness._task6_readiness(
                    con, None, {"editionsStored": 1, "missingReportDates": 0},
                    [])
                con.close()
            self.assertNotIn("INSUFFICIENT_HOLDOUT_SAMPLE",
                             item["evidenceBlockers"])
            self.assertIn("FULL_PREDECLARED_REPLAY_GATE_PENDING",
                          item["evidenceBlockers"])

    def test_scorecard_expiry_correction_and_threshold_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "restored-copy.sqlite3"
            db = service.connect(path)
            try:
                snap = _snapshot()
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "7", snap["issuedAt"], _pack(snap)))
                final = _final_row()
                service._save_appearances(
                    db, [final], "2026-12-06T12:00:00+00:00")
                db.commit()
                before = scorecard.update_scorecard(
                    db, "1", roster="7",
                    now=datetime(2026, 12, 6, 13, tzinfo=timezone.utc))
                self.assertEqual(before["written"], 1)
                record_before = scorecard.scorecard(db, "1", roster="7")
                self.assertEqual(record_before["recordCount"], 1)
                self.assertEqual(record_before["drawsStatus"], "available")
                stored = db.execute(
                    "SELECT threshold_stats FROM scorecard_inputs").fetchone()[0]
                stored_json = json.loads(stored)
                self.assertIsNotNone(stored_json)
                self.assertEqual(stored_json["minutes"]["thresholds"][0]
                                 ["threshold"], 25.0)
                self.assertTrue(all(entry["available"] for entry in
                                    stored_json["minutes"]["thresholds"]))
                model_before = record_before["models"][0]
                self.assertEqual(model_before["attainment"]["minutes"]
                                 ["coverage"], "available")
                minutes_before = {
                    entry["threshold"]: entry["meanPredicted"]
                    for entry in model_before["attainment"]["minutes"]
                    ["thresholds"]}
                metrics_before = {
                    key: model_before.get(key) for key in ("crps", "medianMae")}
                # Pruning stays off by default; opt-in maintenance on this
                # restored copy expires draws and keeps compact evidence.
                with mock.patch.dict(os.environ, {}, clear=True):
                    self.assertIsNone(retention.resolve_retention_days())
                dry = retention.run_maintenance(
                    db, retention_days=14, now="2026-12-20T12:00:00+00:00",
                    league="1", roster="7", dry_run=True)
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_inputs "
                    "WHERE draws_expired_at IS NOT NULL").fetchone()[0], 0)
                applied = retention.run_maintenance(
                    db, retention_days=14, now="2026-12-20T12:00:00+00:00",
                    league="1", roster="7", dry_run=False)
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["expiredInputs"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM scorecard_inputs "
                    "WHERE draws_expired_at IS NOT NULL").fetchone()[0], 1)
                self.assertEqual(json.loads(db.execute(
                    "SELECT threshold_stats FROM scorecard_inputs"
                ).fetchone()[0]), stored_json)
                record_after = scorecard.scorecard(db, "1", roster="7")
                self.assertEqual(record_after["recordCount"], 1)
                self.assertEqual(record_after["drawsStatus"],
                                 "partial_draws_expired")
                self.assertEqual(record_after["expiredDrawInputs"], 1)
                model_after = record_after["models"][0]
                metrics_after = {
                    key: model_after.get(key) for key in ("crps", "medianMae")}
                for key in ("crps", "medianMae"):
                    self.assertIsNotNone(metrics_before[key])
                    self.assertAlmostEqual(metrics_before[key],
                                           metrics_after[key], places=6)
                self.assertEqual(model_after["attainment"]["minutes"]
                                 ["coverage"], "available")
                minutes_after = {
                    entry["threshold"]: entry["meanPredicted"]
                    for entry in model_after["attainment"]["minutes"]
                    ["thresholds"]}
                self.assertEqual(minutes_before, minutes_after)
                evaluated = evaluation.evaluate(db, "1", roster="7")
                self.assertEqual(len(evaluated["models"]), 1)
                self.assertIsNotNone(evaluated["models"][0].get("crps"))
                self.assertEqual(evaluated["models"][0]["crps"],
                                 metrics_after["crps"])
                # Threshold reconstruction from compact evidence survives expiry.
                reconstructed = thresholds.forecast_view_statistics(
                    {"forecastBasis": "assumes_playing",
                     "thresholdStats": stored_json},
                    scoring_version=snap["scoringVersion"])
                self.assertTrue(reconstructed["fpts"]["available"])
                self.assertTrue(reconstructed["minutes"]["available"])
                self.assertEqual(
                    reconstructed["minutes"]["thresholds"][0]["probability"],
                    thresholds.forecast_statistics(
                        list(snap["forecasts"]["p1"][0]["_draws"]),
                        list(snap["forecasts"]["p1"][0]["_minutesDraws"]),
                        scoring_version=snap["scoringVersion"])
                    ["minutes"]["thresholds"][0]["probability"])
                # Correction: append a revised final and regrade append-only.
                corrected = _final_row(pts=35)
                service._save_appearances(
                    db, [corrected], "2026-12-07T12:00:00+00:00")
                db.commit()
                scorecard.update_scorecard(
                    db, "1", roster="7",
                    now=datetime(2026, 12, 7, 13, tzinfo=timezone.utc))
                audit_rows = db.execute(
                    "SELECT COUNT(*) FROM scorecard_grade_audit").fetchone()[0]
                self.assertGreaterEqual(audit_rows, 1)
                actual = db.execute(
                    "SELECT actual_fpts FROM scorecard_records").fetchone()[0]
                self.assertEqual(actual, 35.0)
                # Readiness probe on the synthetic/engineering copy is labelled.
                report = readiness.build_readiness_report(
                    path, league="1", roster="7", now=self.NOW,
                    evidence_label="synthetic_test_fixture_db")
                self.assertGreaterEqual(
                    report["items"]["task4Scorecard"]["counts"]["records"], 1)
                self.assertNotIn(
                    "NO_SCORECARD_RECORDS",
                    report["items"]["task4Scorecard"]["evidenceBlockers"])
                self.assertTrue(report["items"]["task4Scorecard"]["counts"][
                    "pruningDefaultOff"])
            finally:
                db.close()

    def test_cli_entrypoints_and_output_without_database_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._empty_db(tmp)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            output = Path(tmp) / "readiness.json"
            cwd = Path(__file__).resolve().parent.parent
            env = {**os.environ, "PYTHONPATH": str(cwd)}
            env.pop(retention.ENV_RETENTION_DAYS, None)
            command = [
                sys.executable, "-m", "fantasy_projections", "--db", str(path),
                "part-i-readiness", "--league", "1411448359499075584",
                "--roster", "7", "--now", self.NOW, "--output", str(output),
            ]
            completed = subprocess.run(
                command, cwd=cwd, env=env, capture_output=True, text=True,
                check=True)
            self.assertEqual(completed.stdout, "")
            payload = json.loads(output.read_text())
            self.assertEqual(payload["schemaVersion"], readiness.SCHEMA_VERSION)
            self.assertEqual(payload["generatedAt"], self.NOW)
            output2 = Path(tmp) / "standalone.json"
            subprocess.run(
                [sys.executable, "-m", "fantasy_projections.readiness",
                 "--db", str(path), "--league", "1411448359499075584",
                 "--roster", "7", "--now", self.NOW, "--output", str(output2)],
                cwd=cwd, env=env, capture_output=True, text=True, check=True)
            payload2 = json.loads(output2.read_text())
            self.assertEqual(payload2["summary"]["itemCount"], 9)
            after = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(before, after)

    def test_baseline_restored_copy_readiness_smoke(self):
        source_db = Path(__file__).resolve().parent.parent / "data" / "player-projections.sqlite3"
        if not source_db.exists():
            self.skipTest("baseline database not present")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "restored.sqlite3"
            target.write_bytes(source_db.read_bytes())
            before = hashlib.sha256(target.read_bytes()).hexdigest()
            with mock.patch.object(service, "refresh",
                                   side_effect=AssertionError("refresh called")):
                report = readiness.build_readiness_report(
                    target, league="1411448359499075584", roster="7",
                    now=self.NOW)
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(),
                             before)
            self.assertEqual(report["evidenceKind"],
                             "real_restored_db_readiness_summary")
            self.assertTrue(report["notFixtureEvidence"])
            self.assertEqual(len(report["items"]), 9)
            self.assertFalse(report["summary"]["refreshPerformed"])
            self.assertTrue(report["summary"]["pruningDefaultOff"])
            self.assertTrue(report["invariants"]["noActivationPerformed"])
            self.assertIn("NO_SCORECARD_RECORDS",
                          report["summary"]["evidenceBlockers"])
            self.assertIn("INSUFFICIENT_HOLDOUT_SAMPLE",
                          report["summary"]["evidenceBlockers"])
            self.assertFalse(report["summary"]["fixtureEvidenceCountedAsReal"])
            self.assertFalse(
                report["summary"]["retrospectiveReplayLabeledUntouched"])
            json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
