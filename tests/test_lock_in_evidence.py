"""Corrective A18a decision evidence, provenance and migration tests."""
import json
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import hashlib

from . import form_replay as fr, lock_in, lock_in_migrations, prospective_sample
from .service import _save_appearances, connect, pack

ROOT = Path(__file__).resolve().parent.parent
STAMP = "2026-12-10T10:00:00+00:00"
TIPOFF = "2026-12-12T23:00:00+00:00"
DECISION_AT = "2026-12-10T12:00:00+00:00"
GAME = "0022600001"


def game_row(game=GAME, *, week=8, day="2026-12-12", tipoff=TIPOFF,
             forecast_id=None, draws=(10, 30), basis="assumes_playing"):
    return {
        "gameId": game, "date": day, "week": week, "tipoff": tipoff,
        "forecastBasis": basis, "forecastId": forecast_id or f"f-{game}",
        "issuedAt": STAMP, "_draws": list(draws) if draws is not None else None,
    }


def save_snapshot(db, forecasts, *, stamp=STAMP, league="1", roster="7",
                  model="m1", scoring="s1", weights=None):
    snapshot = {
        "leagueId": league, "rosterId": roster, "issuedAt": stamp,
        "modelVersion": model, "scoringVersion": scoring,
        "scoringWeights": weights if weights is not None else {"pts": 1.0},
        "scheduleVersion": "sched-1",
        "roster": [{"playerId": player} for player in forecasts],
        "forecasts": forecasts,
    }
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
               (str(league), str(roster), stamp, pack(snapshot)))
    db.commit()


def standard_snapshot(db, *, league="1", roster="7", players=("p1", "p2"),
                      stamp=STAMP, scoring="s1"):
    forecasts = {}
    for index, player in enumerate(players):
        game_id = GAME if index == 0 else f"002260000{index + 1}"
        forecasts[player] = [game_row(
            game_id, day="2026-12-12", tipoff=TIPOFF,
            forecast_id=f"f-{player}")]
    save_snapshot(db, forecasts, stamp=stamp, league=league, roster=roster,
                  scoring=scoring)
    return forecasts


def evidence_payload(**overrides):
    payload = {
        "source": "sleeper_verified",
        "sourceEvidenceId": "sleeper-decision-0001",
        "observedAt": "2026-12-10T12:02:00+00:00",
        "decisionAt": DECISION_AT,
        "leagueId": "1",
        "rosterId": "7",
        "season": "2026",
        "matchupId": "1:2026:8",
        "week": 8,
        "playerId": "p1",
        "gameIds": [GAME],
        "scoreToBeat": 20,
        "action": "lock",
        "deadline": None,
        "verifiedFields": [
            "score", "eligibility", "action", "decisionTime", "games",
        ],
        "detail": None,
    }
    payload.update(overrides)
    return payload


def provider_export(**overrides):
    """Synthetic provider-export fixture used only to exercise verification path."""
    export = {
        "channel": "sleeper_official_export",
        "exportVersion": "sleeper-decision-export-1",
        "provider": "sleeper",
        "exportKind": "sleeper_official_export",
        "source": "sleeper_verified",
        "recordId": "sleeper-decision-0001",
        "publishedAt": "2026-12-10T12:02:00+00:00",
        "timestampMethod": "provider_export_server_timestamp",
        "decisionAt": DECISION_AT,
        "leagueId": "1",
        "rosterId": "7",
        "season": "2026",
        "matchupId": "1:2026:8",
        "week": 8,
        "playerId": "p1",
        "gameIds": [GAME],
        "action": "lock",
        "availableScore": 20,
        "deadline": None,
        "eligible": True,
        "eligibleGameIds": [GAME],
    }
    export.update(overrides)
    return export


def verified_evidence_payload(**overrides):
    """Build a claim plus a matching synthetic provider-export backing artifact."""
    artifact_overrides = overrides.pop("artifact", None)
    payload = evidence_payload(**overrides)
    payload["detail"] = overrides.get(
        "detail", {"provider": "sleeper", "note": "provider export adapter"})
    export = provider_export(
        recordId=payload["sourceEvidenceId"],
        publishedAt=payload["observedAt"],
        decisionAt=payload["decisionAt"],
        source=payload["source"],
        leagueId=payload["leagueId"],
        rosterId=payload["rosterId"],
        season=payload.get("season"),
        matchupId=payload.get("matchupId"),
        week=payload["week"],
        playerId=payload["playerId"],
        gameIds=list(payload["gameIds"]),
        action=payload["action"],
        availableScore=payload["scoreToBeat"],
        deadline=payload.get("deadline"),
        eligible=True,
        eligibleGameIds=list(payload["gameIds"]),
    )
    if isinstance(artifact_overrides, dict):
        export.update(artifact_overrides)
    payload["evidenceVersion"] = lock_in.EVIDENCE_RECORD_VERSION
    payload["channel"] = export.get("channel", "sleeper_official_export")
    payload["artifact"] = export
    return payload


def record_decision(db, player="p1", *, game_id=GAME, now="2026-12-20T12:00:00+00:00",
                    decision_at=DECISION_AT, score=20, action="lock",
                    score_source="user_entered", eligibility_source="user_entered",
                    league="1", roster="7", **kwargs):
    return lock_in.record(
        db, league=league, roster=roster, player=player, week=8,
        decision_at=decision_at, score_to_beat=score, game_ids=game_id,
        action=action, score_source=score_source,
        eligibility_source=eligibility_source, now=now, **kwargs)


class LockInDecisionEvidenceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "evidence.db"
        self.db = connect(self.db_path)
        standard_snapshot(self.db)

    def tearDown(self):
        self.db.close()
        self._tmp.cleanup()

    # -- Reproduction of the audit finding and core recording invariants ----

    def test_post_tip_entry_with_claimed_decision_and_self_asserted_sources(self):
        decision = record_decision(
            self.db, now="2026-12-20T12:00:00+00:00",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        self.assertEqual(decision["decisionAt"], DECISION_AT)
        self.assertEqual(decision["recordedAt"], "2026-12-20T12:00:00+00:00")
        self.assertEqual(decision["forecastIssuedAt"], STAMP)
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertEqual(decision["timingClass"], "retrospective")
        self.assertTrue(decision["retrospective"])
        self.assertFalse(decision["contemporaneous"])
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertFalse(decision["prospectiveEligible"])
        self.assertIn("NOT_CONTEMPORANEOUS", decision["prospectiveBlockers"])
        self.assertIn("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      decision["prospectiveBlockers"])
        evidence = decision["evidence"]
        self.assertEqual(evidence["version"], lock_in.EVIDENCE_VERSION)
        self.assertEqual(evidence["claimed"]["decisionAt"], DECISION_AT)
        self.assertEqual(evidence["claimed"]["scoreToBeat"], 20)
        self.assertEqual(evidence["claimed"]["action"], "lock")
        self.assertEqual(evidence["claimed"]["eligibleGameIds"], [GAME])
        self.assertEqual(evidence["actualRecord"]["recordedAt"],
                         "2026-12-20T12:00:00+00:00")
        self.assertEqual(evidence["timing"]["claimTimeStatus"], "consistent")
        self.assertEqual(evidence["timing"]["actualRecordedAt"],
                         "2026-12-20T12:00:00+00:00")
        self.assertFalse(evidence["timing"]["recordedBeforeRelevantCutoff"])
        self.assertTrue(evidence["timing"]["claimedBeforeRelevantCutoff"])
        self.assertEqual(evidence["timing"]["relevantCutoffBasis"],
                         "earliest_listed_game_tipoff")
        self.assertEqual(evidence["sources"]["score"]["declared"],
                         "sleeper_verified")
        self.assertEqual(evidence["sources"]["score"]["verificationStatus"],
                         "declared_label_only")
        self.assertTrue(evidence["sources"]["score"]["sourceLabelOnly"])
        self.assertFalse(evidence["sources"]["score"]["authoritativeVerified"])
        self.assertEqual(evidence["sources"]["eligibility"]["verificationStatus"],
                         "declared_label_only")
        self.assertTrue(decision["evidencePersisted"])
        self.assertEqual(decision["evidenceRevision"], 1)
        self.assertEqual(decision["evidenceRevisionCount"], 1)
        self.assertIn("SOURCES_SELF_REPORTED_UNVERIFIED",
                      evidence["prospectiveEligibility"]["advisories"])
        self.assertNotIn("TIMESTAMPS_LOCAL_SELF_REPORTED",
                         evidence["prospectiveEligibility"]["advisories"])

        # Persisted independently of the decision row.
        row = self.db.execute(
            "SELECT decision_at, recorded_at, forecast_issued_at, score_to_beat, "
            "action, score_source, eligibility_source FROM lock_in_decisions "
            "WHERE decision_id=?", (decision["decisionId"],)).fetchone()
        self.assertEqual(row, (DECISION_AT, "2026-12-20T12:00:00+00:00", STAMP,
                               20.0, "lock", "sleeper_verified",
                               "sleeper_verified"))
        stored = self.db.execute(
            "SELECT evidence_class, verification_status, authoritative_verified, "
            "excluded_from_evidence FROM lock_in_decision_evidence "
            "WHERE decision_id=?", (decision["decisionId"],)).fetchone()
        self.assertEqual(stored, ("retrospective_local",
                                  "self_reported_unverified", 0, 0))

    def test_honest_retrospective_and_real_pretip_contemporaneous_entry(self):
        retro = record_decision(
            self.db, player="p1", now="2026-12-20T12:00:00+00:00",
            decision_at="2026-12-10T12:00:00+00:00")
        self.assertEqual(retro["evidenceClass"], "retrospective_local")
        self.assertEqual(retro["evidenceClass"],
                         "retrospective_local")
        pre = record_decision(
            self.db, player="p2", game_id="0022600002",
            now="2026-12-10T12:05:00+00:00",
            decision_at="2026-12-10T12:00:00+00:00")
        self.assertEqual(pre["evidenceClass"], "contemporaneous_local")
        self.assertEqual(pre["timingClass"], "contemporaneous")
        self.assertFalse(pre["retrospective"])
        self.assertTrue(pre["contemporaneous"])
        self.assertTrue(pre["prospectiveEligible"])
        self.assertFalse(pre["authoritativeProspectiveEligible"])
        self.assertFalse(pre["authoritativeVerified"])
        self.assertEqual(pre["prospectiveBlockers"], [])
        self.assertIn("TIMESTAMPS_LOCAL_SELF_REPORTED",
                      pre["evidence"]["prospectiveEligibility"]["advisories"])

    def test_future_claimed_decision_rejected_unless_labelled_and_excluded(self):
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            record_decision(
                self.db, now="2026-12-20T12:00:00+00:00",
                decision_at="2026-12-22T12:00:00+00:00")
        self.assertEqual(caught.exception.code, "CLAIMED_DECISION_AFTER_RECORD")
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 0)
        self.assertEqual(
            self.db.execute(
                "SELECT COUNT(*) FROM lock_in_decision_evidence").fetchone()[0], 0)

        # Fixture/scheduled planning cases need an explicit label and are
        # excluded from evidence.
        with self.assertRaises(lock_in.DecisionEvidenceError) as missing_label:
            record_decision(
                self.db, now="2026-12-20T12:00:00+00:00",
                decision_at="2026-12-22T12:00:00+00:00",
                case_kind="fixture")
        self.assertEqual(missing_label.exception.code, "CASE_LABEL_REQUIRED")

        # Planning fixtures need a snapshot whose tipoff is after the claimed
        # future decision time, and stay explicitly labelled and excluded.
        future_stamp = "2026-12-10T11:00:00+00:00"
        save_snapshot(self.db, {
            "p1": [game_row(GAME, day="2026-12-30",
                            tipoff="2026-12-30T23:00:00+00:00",
                            forecast_id="f-p1-future")],
            "p2": [game_row("0022600002", day="2026-12-30",
                            tipoff="2026-12-30T23:00:00+00:00",
                            forecast_id="f-p2-future")],
        }, stamp=future_stamp)
        fixture = record_decision(
            self.db, now="2026-12-20T12:00:00+00:00",
            decision_at="2026-12-22T12:00:00+00:00",
            case_kind="fixture", case_label="TEST-ONLY future fixture")
        self.assertEqual(fixture["evidenceClass"], "excluded_fixture")
        self.assertEqual(fixture["timingClass"], "excluded")
        self.assertTrue(fixture["excludedFromEvidence"])
        self.assertEqual(fixture["exclusionReason"], "fixture")
        self.assertFalse(fixture["prospectiveEligible"])
        self.assertIn("EXCLUDED_FIXTURE", fixture["prospectiveBlockers"])
        self.assertEqual(
            fixture["evidence"]["actualRecord"]["caseLabel"],
            "TEST-ONLY future fixture")
        self.assertEqual(
            fixture["evidence"]["timing"]["claimTimeStatus"],
            "claimed_after_record")
        self.assertTrue(fixture["evidence"]["timing"]["claimTimeExempt"])
        self.assertNotIn("CLAIMED_DECISION_AFTER_ACTUAL_RECORD",
                         fixture["prospectiveBlockers"])

        plan = record_decision(
            self.db, player="p2", game_id="0022600002",
            now="2026-12-20T12:00:00+00:00",
            decision_at="2026-12-22T12:00:00+00:00",
            case_kind="scheduled_plan", case_label="planned lineup case")
        self.assertEqual(plan["evidenceClass"], "excluded_scheduled_plan")
        self.assertTrue(plan["excludedFromEvidence"])
        self.assertFalse(plan["prospectiveEligible"])
        self.assertIn("EXCLUDED_SCHEDULED_PLAN", plan["prospectiveBlockers"])

    def test_exact_tipoff_and_deadline_are_not_contemporaneous(self):
        with self.assertRaises(ValueError):
            record_decision(
                self.db, decision_at=TIPOFF,
                now="2026-12-10T12:05:00+00:00")
        exact_deadline = record_decision(
            self.db, deadline="2026-12-11T12:00:00+00:00",
            decision_at="2026-12-11T12:00:00+00:00",
            now="2026-12-11T12:00:00+00:00")
        self.assertEqual(exact_deadline["evidenceClass"], "retrospective_local")
        self.assertFalse(exact_deadline["evidence"]["timing"]
                         ["recordedBeforeRelevantCutoff"])
        self.assertFalse(exact_deadline["evidence"]["timing"]
                         ["claimedBeforeRelevantCutoff"])
        self.assertIn("CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      exact_deadline["prospectiveBlockers"])
        self.assertIn("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      exact_deadline["prospectiveBlockers"])

    # -- Authoritative evidence import and provenance ------------------------

    def test_authoritative_import_requires_stable_source_id_and_dates(self):
        imported = lock_in.import_evidence(
            self.db, verified_evidence_payload(),
            now="2026-12-20T12:05:00+00:00")
        self.assertEqual(imported["evidenceId"], "sleeper_verified:sleeper-decision-0001")
        self.assertEqual(imported["importedAt"], "2026-12-20T12:05:00+00:00")
        self.assertEqual(imported["observedAt"], "2026-12-10T12:02:00+00:00")
        self.assertEqual(imported["source"], "sleeper_verified")
        self.assertEqual(imported["sourceEvidenceId"], "sleeper-decision-0001")
        # C03: a caller-created inline export is structurally valid only;
        # it is not independently verified external provenance.
        self.assertFalse(imported["verified"])
        self.assertEqual(imported["verificationStatus"],
                         "self_reported_unverified")
        self.assertEqual(imported["verificationMethod"],
                         "inline_export_structural_only")
        self.assertEqual(imported["structuralStatus"], "structurally_valid")
        self.assertTrue(imported["structurallyValid"])
        self.assertFalse(imported["independentVerified"])
        self.assertEqual(imported["verificationResult"],
                         "structurally_valid_self_reported")
        self.assertIsNotNone(imported["sourceIdentity"])
        self.assertEqual(imported["sourceIdentity"]["sourceRecordId"],
                         "sleeper-decision-0001")
        self.assertRegex(imported["artifactDigest"], r"^[0-9a-f]{64}$")
        self.assertIn("UNVERIFIED_INLINE_EXPORT",
                      imported["verificationBlockers"])
        self.assertIn("PROVIDER_TIMESTAMP_UNVERIFIED",
                      imported["verificationBlockers"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      imported["verificationBlockers"])
        self.assertIsNone(imported["verifiedAt"])
        self.assertIsNone(imported["verifiedSourcePublishedAt"])
        self.assertIsNone(imported["actualObservedAt"])
        self.assertIsNone(imported["providerPublishedAt"])
        self.assertEqual(len(imported["payloadHash"]), 64)
        replay = lock_in.import_evidence(
            self.db, verified_evidence_payload(),
            now="2026-12-20T13:00:00+00:00")
        self.assertTrue(replay["idempotentReplay"])
        self.assertEqual(replay["importedAt"], imported["importedAt"])
        self.assertEqual(replay["payloadHash"], imported["payloadHash"])
        listed = lock_in.list_evidence(self.db)
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["verifiedCount"], 0)
        self.assertEqual(listed["unverifiedCount"], 1)
        self.assertEqual(listed["evidenceRecords"][0]["evidenceId"],
                         imported["evidenceId"])
        self.assertEqual(listed["evidenceRecords"][0]["verificationResult"],
                         "structurally_valid_self_reported")
        self.assertEqual(lock_in.list_evidence(
            self.db, source="nba_official_record")["count"], 0)

        # Same stable identifier with different content is an immutable conflict.
        with self.assertRaises(lock_in.EvidenceRecordConflict) as conflict:
            lock_in.import_evidence(
                self.db, verified_evidence_payload(scoreToBeat=21),
                now="2026-12-20T12:06:00+00:00")
        self.assertEqual(conflict.exception.code, "EVIDENCE_RECORD_CONFLICT")
        with self.assertRaises(lock_in.EvidenceRecordConflict):
            lock_in.import_evidence(
                self.db, verified_evidence_payload(
                    observedAt="2026-12-10T12:03:00+00:00"),
                now="2026-12-20T12:06:00+00:00")

    def test_import_rejects_non_authoritative_future_and_predecision_records(self):
        cases = [
            ({"source": "user_entered"}, "EVIDENCE_SOURCE_NOT_AUTHORITATIVE"),
            ({"sourceEvidenceId": ""}, "EVIDENCE_RECORD_INVALID"),
            ({"observedAt": "2026-12-10T11:59:00+00:00"},
             "EVIDENCE_OBSERVED_BEFORE_DECISION"),
            ({"observedAt": "2026-12-21T00:00:00+00:00"},
             "EVIDENCE_OBSERVED_IN_FUTURE"),
            ({"verifiedFields": ["not_a_field"]}, "EVIDENCE_RECORD_INVALID"),
        ]
        for overrides, code in cases:
            payload = evidence_payload(
                sourceEvidenceId=overrides.get("sourceEvidenceId", "case-" + code),
                **{key: value for key, value in overrides.items()
                   if key != "sourceEvidenceId"})
            with self.subTest(code=code):
                with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
                    lock_in.import_evidence(
                        self.db, payload, now="2026-12-20T12:05:00+00:00")
                self.assertEqual(caught.exception.code, code)
        self.assertEqual(lock_in.list_evidence(self.db)["count"], 0)

    def test_independently_dated_evidence_imported_later_is_contemporaneous(self):
        imported = lock_in.import_evidence(
            self.db, verified_evidence_payload(),
            now="2026-12-20T12:05:00+00:00")
        decision = record_decision(
            self.db, now="2026-12-20T12:10:00+00:00",
            evidence_id=imported["evidenceId"],
            score_source="user_entered", eligibility_source="user_entered")
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertFalse(decision["independentSourceVerified"])
        self.assertEqual(decision["evidenceVerificationMethod"],
                         "inline_export_structural_only")
        self.assertEqual(decision["evidenceArtifactDigest"],
                         imported["artifactDigest"])
        self.assertEqual(decision["evidenceSourceIdentity"]["sourceRecordId"],
                         "sleeper-decision-0001")
        self.assertEqual(decision["timingClass"], "retrospective")
        self.assertFalse(decision["authoritativeVerified"])
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertFalse(decision["prospectiveEligible"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("NOT_CONTEMPORANEOUS",
                      decision["prospectiveBlockers"])
        self.assertIn("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      decision["prospectiveBlockers"])
        self.assertEqual(decision["evidenceRecordIds"],
                         [imported["evidenceId"]])
        self.assertEqual(decision["evidence"]["timing"]["actualRecordedAt"],
                         "2026-12-20T12:10:00+00:00")
        self.assertFalse(decision["evidence"]["timing"]
                         ["recordedBeforeRelevantCutoff"])
        self.assertIsNone(decision["evidence"]["timing"]
                          ["evidenceObservedBeforeRelevantCutoff"])
        self.assertEqual(
            decision["evidence"]["sources"]["score"]["verificationStatus"],
            "self_reported")
        self.assertIsNone(
            decision["evidence"]["sources"]["score"]["verifiedSource"])
        self.assertIsNone(
            decision["evidence"]["sources"]["score"]["evidenceId"])
        self.assertTrue(decision["evidence"]["verification"]["sourceLabelOnly"])
        self.assertEqual(
            decision["evidence"]["evidenceRecord"]["observedAt"],
            "2026-12-10T12:02:00+00:00")
        self.assertFalse(decision["evidence"]["evidenceRecord"]["verified"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      decision["evidence"]["evidenceRecord"]
                      ["verificationBlockers"])

    def test_authoritative_evidence_observed_after_cutoff_is_retrospective(self):
        imported = lock_in.import_evidence(
            self.db, verified_evidence_payload(
                sourceEvidenceId="sleeper-late-0002",
                observedAt="2026-12-13T12:00:00+00:00"),
            now="2026-12-20T12:05:00+00:00")
        decision = record_decision(
            self.db, now="2026-12-20T12:10:00+00:00",
            evidence_id=imported["evidenceId"])
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertEqual(decision["timingClass"], "retrospective")
        self.assertFalse(decision["authoritativeVerified"])
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertFalse(decision["prospectiveEligible"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("NOT_CONTEMPORANEOUS", decision["prospectiveBlockers"])
        self.assertIn("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      decision["prospectiveBlockers"])
        self.assertIsNone(decision["evidence"]["timing"]
                          ["evidenceObservedBeforeRelevantCutoff"])
        self.assertIn("UNVERIFIED_INLINE_EXPORT",
                      decision["evidenceVerificationBlockers"])

    def test_partial_authoritative_evidence_does_not_verify_all_sources(self):
        imported = lock_in.import_evidence(
            self.db, verified_evidence_payload(
                sourceEvidenceId="sleeper-partial-0003",
                verifiedFields=["score"]),
            now="2026-12-20T12:05:00+00:00")
        decision = record_decision(
            self.db, now="2026-12-10T12:05:00+00:00",
            evidence_id=imported["evidenceId"],
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        self.assertEqual(decision["evidenceClass"], "contemporaneous_local")
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertFalse(decision["evidence"]["verification"]["scoreVerified"])
        self.assertFalse(decision["evidence"]["verification"]
                         ["eligibilityVerified"])
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertEqual(
            decision["evidence"]["sources"]["score"]["verificationStatus"],
            "declared_label_only")
        self.assertEqual(
            decision["evidence"]["sources"]["eligibility"]["verificationStatus"],
            "declared_label_only")
        self.assertIn("UNVERIFIED_INLINE_EXPORT",
                      decision["evidence"]["verification"]
                      ["verificationBlockers"])
        # A structurally valid but externally unverified export remains a
        # usable local contemporaneous record, never partial authority.
        self.assertTrue(decision["prospectiveEligible"])

    def test_evidence_mismatch_and_missing_record_rejected(self):
        imported = lock_in.import_evidence(
            self.db, verified_evidence_payload(),
            now="2026-12-20T12:05:00+00:00")
        with self.assertRaises(lock_in.DecisionEvidenceError) as mismatch:
            record_decision(
                self.db, player="p2", game_id="0022600002",
                now="2026-12-20T12:10:00+00:00",
                evidence_id=imported["evidenceId"])
        self.assertEqual(mismatch.exception.code, "EVIDENCE_RECORD_MISMATCH")
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 0)
        with self.assertRaises(lock_in.EvidenceRecordNotFound) as missing:
            record_decision(
                self.db, now="2026-12-20T12:10:00+00:00",
                evidence_id="sleeper_verified:unknown")
        self.assertEqual(missing.exception.code, "EVIDENCE_RECORD_NOT_FOUND")

    # -- Append-only evidence revisions and legacy migration -----------------

    def test_attach_evidence_appends_revision_and_preserves_original_rows(self):
        decision = record_decision(
            self.db, now="2026-12-20T12:00:00+00:00",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        decision_id = decision["decisionId"]
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        decision_row_before = self.db.execute(
            "SELECT * FROM lock_in_decisions WHERE decision_id=?",
            (decision_id,)).fetchone()
        evidence_rows_before = self.db.execute(
            "SELECT * FROM lock_in_decision_evidence WHERE decision_id=? "
            "ORDER BY evidence_revision", (decision_id,)).fetchall()
        self.assertEqual(len(evidence_rows_before), 1)

        imported = lock_in.import_evidence(
            self.db, verified_evidence_payload(),
            now="2026-12-20T12:05:00+00:00")
        attached = lock_in.attach_evidence(
            self.db, decision_id, evidence_ids=[imported["evidenceId"]],
            now="2026-12-20T12:10:00+00:00")
        self.assertTrue(attached["evidenceAttached"])
        self.assertEqual(attached["evidenceRevision"], 2)
        self.assertEqual(attached["evidenceRevisionCount"], 2)
        self.assertEqual(attached["evidenceClass"], "retrospective_local")
        self.assertFalse(attached["authoritativeVerified"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      attached["evidenceVerificationBlockers"])
        self.assertEqual(attached["recordedAt"], "2026-12-20T12:00:00+00:00")
        self.assertEqual(attached["decisionAt"], DECISION_AT)
        self.assertEqual(
            [item["evidenceClass"] for item in attached["evidenceHistory"]],
            ["retrospective_local", "retrospective_local"])
        self.assertEqual(attached["evidenceHistory"][0]["evidenceRecordIds"], [])
        self.assertEqual(attached["evidenceHistory"][1]["evidenceRecordIds"],
                         [imported["evidenceId"]])
        self.assertEqual(
            attached["evidence"]["actualRecord"]["evidenceAttachedAt"],
            "2026-12-20T12:10:00+00:00")

        decision_row_after = self.db.execute(
            "SELECT * FROM lock_in_decisions WHERE decision_id=?",
            (decision_id,)).fetchone()
        self.assertEqual(decision_row_before, decision_row_after)
        evidence_rows_after = self.db.execute(
            "SELECT * FROM lock_in_decision_evidence WHERE decision_id=? "
            "ORDER BY evidence_revision", (decision_id,)).fetchall()
        self.assertEqual(len(evidence_rows_after), 2)
        self.assertEqual(evidence_rows_after[0], evidence_rows_before[0])

        replay = lock_in.attach_evidence(
            self.db, decision_id, evidence_ids=[imported["evidenceId"]],
            now="2026-12-20T12:20:00+00:00")
        self.assertTrue(replay["idempotentReplay"])
        self.assertEqual(replay["evidenceRevision"], 2)
        self.assertEqual(
            self.db.execute(
                "SELECT COUNT(*) FROM lock_in_decision_evidence "
                "WHERE decision_id=?", (decision_id,)).fetchone()[0], 2)

        # Replaying the original record call returns the original decision
        # without duplicating rows, and attaching a new evidence ID appends.
        replayed = record_decision(
            self.db, now="2026-12-20T12:30:00+00:00",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        self.assertTrue(replayed["idempotentReplay"])
        self.assertEqual(replayed["decisionId"], decision_id)
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 1)

        # Finalize carries the evidence fields additively and leaves the
        # append-only evidence rows untouched.
        # Complete box evidence: pts == 2*7 + 2 + 4 = 20.  The earlier 25
        # point total contradicted the shooting line and D33 made the outcome
        # corrupt rather than gradeable.
        appearance = {
            "game": GAME, "player": "p1", "date": "2026-12-12", "team": "DEN",
            "status": "played", "min": 30.0, "pts": 20, "fgm": 7, "fga": 16,
            "fg3m": 2, "fg3a": 5, "ftm": 4, "fta": 4, "oreb": 1, "dreb": 4,
            "ast": 6, "stl": 1, "blk": 0, "tov": 2, "pf": 1, "tf": 0, "ff": 0,
        }
        _save_appearances(self.db, [appearance], "2026-12-13T06:00:00+00:00")
        self.db.commit()
        finalized = lock_in.finalize(
            self.db, decision_id, now="2026-12-20T12:40:00+00:00")
        self.assertEqual(finalized["gradeStatus"], "graded")
        self.assertEqual(finalized["evidenceClass"], "retrospective_local")
        self.assertFalse(finalized["authoritativeVerified"])
        self.assertEqual(finalized["decision"]["evidenceRevision"], 2)
        self.assertEqual(
            self.db.execute(
                "SELECT * FROM lock_in_decision_evidence WHERE decision_id=? "
                "ORDER BY evidence_revision", (decision_id,)).fetchall(),
            evidence_rows_after)

    def test_migration_twice_preserves_legacy_rows_and_existing_evidence(self):
        legacy_path = self.tmp / "legacy.db"
        db = connect(legacy_path)
        try:
            # Simulate a task-4 baseline database with only the original tables.
            db.executescript("""
              DROP TABLE IF EXISTS lock_in_decision_evidence;
              DROP TABLE IF EXISTS lock_in_evidence_records;
              DROP TABLE IF EXISTS lock_in_decisions;
              DROP TABLE IF EXISTS lock_in_decision_results;
              CREATE TABLE lock_in_decisions (
                decision_id TEXT PRIMARY KEY,
                league_id TEXT NOT NULL,
                roster_id TEXT NOT NULL,
                player_id TEXT NOT NULL,
                week INTEGER NOT NULL,
                decision_at TEXT NOT NULL,
                deadline TEXT,
                score_to_beat REAL NOT NULL,
                game_ids TEXT NOT NULL,
                action TEXT NOT NULL,
                score_source TEXT NOT NULL,
                eligibility_source TEXT NOT NULL,
                forecast_issued_at TEXT NOT NULL,
                schedule_version TEXT,
                model_version TEXT,
                scoring_version TEXT NOT NULL,
                scoring_weights TEXT NOT NULL,
                comparison_scope TEXT NOT NULL,
                odds TEXT NOT NULL,
                game_inputs TEXT NOT NULL,
                recorded_at TEXT NOT NULL
              ) WITHOUT ROWID;
              CREATE TABLE lock_in_decision_results (
                decision_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                grade_status TEXT NOT NULL,
                reason TEXT NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY(decision_id, recorded_at)
              ) WITHOUT ROWID;
            """)
            odds = {
                "scoreToBeat": 20.0, "week": 8, "scope": "assumed_eligible_if_plays",
                "dependence": "independent_played_game_draws",
                "rule": "FPTS > scoreToBeat",
                "games": [{
                    "gameId": GAME, "forecastId": "f-p1",
                    "forecastBasis": "assumes_playing",
                    "pBeatsScoreIfPlays": 0.5,
                }],
                "selectedGameIds": [GAME], "missingGameIds": [],
                "pBeatsScoreIfPlaysSelectedGames": 0.5,
                "weeklyBestIfPlays": None, "pathModelVersion": "weekly-lockin-independent-1",
            }
            game_inputs = [{
                "gameId": GAME, "forecastId": "f-p1",
                "forecastBasis": "assumes_playing", "week": 8,
                "date": "2026-12-12", "tipoff": TIPOFF,
            }]
            db.execute(
                "INSERT INTO lock_in_decisions VALUES (" +
                ",".join("?" for _ in range(21)) + ")",
                ("legacy-dec-1", "1", "7", "p1", 8, DECISION_AT, None, 20.0,
                 json.dumps([GAME]), "lock", "sleeper_verified",
                 "sleeper_verified", STAMP, "sched-1", "m1", "s1",
                 json.dumps({"pts": 1.0}), lock_in.SCOPE, json.dumps(odds),
                 json.dumps(game_inputs), "2026-12-10T12:05:00+00:00"))
            db.execute(
                "INSERT INTO lock_in_decision_results VALUES (?,?,?,?,?)",
                ("legacy-dec-1", "2026-12-13T07:00:00+00:00", "graded",
                 "graded", json.dumps({"gradeStatus": "graded"})))
            db.commit()

            first = lock_in_migrations.migrate(db)
            self.assertEqual(first["schemaVersion"], 4)
            second = lock_in_migrations.migrate(db)
            self.assertEqual(second, first)
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 1)
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM lock_in_decision_results").fetchone()[0], 1)
            evidence_pk = [row[1] for row in sorted(
                (row for row in db.execute(
                    "PRAGMA table_info(lock_in_decision_evidence)").fetchall()
                 if row[5]), key=lambda row: row[5])]
            self.assertEqual(evidence_pk, ["decision_id", "evidence_revision"])
            imported_pk = [row[1] for row in sorted(
                (row for row in db.execute(
                    "PRAGMA table_info(lock_in_evidence_records)").fetchall()
                 if row[5]), key=lambda row: row[5])]
            self.assertEqual(imported_pk, ["evidence_id"])
        finally:
            db.close()

        reopened = connect(legacy_path)
        try:
            standard_snapshot(reopened, players=("p1",))
            listed = lock_in.list_decisions(reopened, league="1", roster="7")
            self.assertEqual(len(listed["decisions"]), 1)
            legacy = listed["decisions"][0]
            self.assertEqual(legacy["decisionId"], "legacy-dec-1")
            self.assertEqual(legacy["decisionAt"], DECISION_AT)
            self.assertEqual(legacy["recordedAt"], "2026-12-10T12:05:00+00:00")
            self.assertEqual(legacy["evidenceClass"], "legacy_unverified")
            self.assertEqual(legacy["timingClass"], "unknown_legacy")
            self.assertEqual(legacy["verificationStatus"], "legacy_unverified")
            self.assertFalse(legacy["authoritativeVerified"])
            self.assertFalse(legacy["prospectiveEligible"])
            self.assertFalse(legacy["evidencePersisted"])
            self.assertTrue(legacy["evidence"]["legacy"])
            self.assertEqual(legacy["evidence"]["actualRecord"]["recordedAt"],
                             "2026-12-10T12:05:00+00:00")
            self.assertIn("LEGACY_UNVERIFIED_EVIDENCE",
                          legacy["prospectiveBlockers"])
            self.assertEqual(
                listed["summary"]["evidenceProvenance"]
                ["legacyUnverifiedDecisions"], 1)
            self.assertEqual(legacy["latestResult"]["gradeStatus"], "graded")

            # A new decision plus a later evidence revision survives repeated
            # migrations without rewriting stored payloads.
            new_decision = record_decision(
                reopened, now="2026-12-20T12:00:00+00:00")
            imported = lock_in.import_evidence(
                reopened, verified_evidence_payload(),
                now="2026-12-20T12:05:00+00:00")
            lock_in.attach_evidence(
                reopened, new_decision["decisionId"],
                evidence_ids=[imported["evidenceId"]],
                now="2026-12-20T12:10:00+00:00")
            before_rows = reopened.execute(
                "SELECT decision_id, evidence_revision, evidence_class, payload "
                "FROM lock_in_decision_evidence ORDER BY decision_id, evidence_revision"
            ).fetchall()
            lock_in_migrations.migrate(reopened)
            lock_in_migrations.migrate(reopened)
            after_rows = reopened.execute(
                "SELECT decision_id, evidence_revision, evidence_class, payload "
                "FROM lock_in_decision_evidence ORDER BY decision_id, evidence_revision"
            ).fetchall()
            self.assertEqual(before_rows, after_rows)
            self.assertEqual(len(after_rows), 2)
            # Attaching authoritative evidence to the legacy row appends a new
            # revision while leaving the original decision row untouched.
            legacy_attached = lock_in.attach_evidence(
                reopened, "legacy-dec-1", evidence_ids=[imported["evidenceId"]],
                now="2026-12-20T12:15:00+00:00")
            self.assertEqual(legacy_attached["evidenceRevision"], 1)
            self.assertEqual(legacy_attached["evidenceRevisionCount"], 1)
            self.assertEqual(legacy_attached["evidenceClass"],
                             "contemporaneous_local")
            self.assertFalse(legacy_attached["authoritativeVerified"])
            self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                          legacy_attached["evidenceVerificationBlockers"])
            self.assertEqual(legacy_attached["recordedAt"],
                             "2026-12-10T12:05:00+00:00")
        finally:
            reopened.close()

    def test_baseline_legacy_decision_id_idempotent_replay(self):
        original = record_decision(
            self.db, now="2026-12-10T12:05:00+00:00")
        legacy_fields = {
            key: original[key]
            for key in (
                "leagueId", "rosterId", "playerId", "week", "decisionAt",
                "deadline", "scoreToBeat", "gameIds", "action", "scoreSource",
                "eligibilitySource", "forecastIssuedAt", "scheduleVersion",
                "modelVersion", "scoringVersion", "scoringWeights",
                "comparisonScope", "odds", "gameInputs")
        }
        legacy_id = lock_in._decision_id(legacy_fields)
        self.assertNotEqual(legacy_id, original["decisionId"])

        legacy_path = self.tmp / "baseline-replay.db"
        legacy_db = connect(legacy_path)
        try:
            standard_snapshot(legacy_db)
            row = self.db.execute(
                "SELECT " + ",".join(lock_in.DECISION_COLUMNS) +
                " FROM lock_in_decisions WHERE decision_id=?",
                (original["decisionId"],)).fetchone()
            legacy_db.execute(
                "INSERT INTO lock_in_decisions (" +
                ",".join(lock_in.DECISION_COLUMNS) + ") VALUES (" +
                ",".join("?" for _ in lock_in.DECISION_COLUMNS) + ")",
                (legacy_id,) + tuple(row[1:]))
            legacy_db.commit()

            replayed = record_decision(
                legacy_db, now="2026-12-21T12:00:00+00:00")
            self.assertTrue(replayed["idempotentReplay"])
            self.assertEqual(replayed["decisionId"], legacy_id)
            self.assertEqual(replayed["recordedAt"],
                             "2026-12-10T12:05:00+00:00")
            self.assertEqual(replayed["evidenceClass"], "legacy_unverified")
            self.assertFalse(replayed["evidencePersisted"])
            self.assertIsNone(replayed["evidenceRevision"])
            self.assertEqual(
                legacy_db.execute(
                    "SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 1)
            self.assertEqual(
                legacy_db.execute(
                    "SELECT COUNT(*) FROM lock_in_decision_evidence").fetchone()[0],
                0)
        finally:
            legacy_db.close()

    # -- Canonical identity and frozen duplicate selection -------------------

    def test_canonical_identity_and_frozen_duplicate_selection(self):
        first = record_decision(
            self.db, now="2026-12-10T12:05:00+00:00")
        revised = record_decision(
            self.db, now="2026-12-10T12:15:00+00:00",
            decision_at="2026-12-10T12:10:00+00:00", action="pass",
            revision_of=first["decisionId"])
        excluded = record_decision(
            self.db, now="2026-12-10T12:20:00+00:00",
            decision_at="2026-12-10T12:01:00+00:00", case_kind="fixture",
            case_label="same group fixture")
        self.assertEqual(first["groupKey"], revised["groupKey"])
        self.assertEqual(first["groupKey"], excluded["groupKey"])
        self.assertNotEqual(first["decisionId"], revised["decisionId"])
        self.assertEqual(revised["evidence"]["selection"]["revisionOf"],
                         first["decisionId"])
        identity = first["evidence"]["canonicalIdentity"]
        self.assertEqual(identity["identityVersion"],
                         lock_in.CANONICAL_IDENTITY_VERSION)
        self.assertEqual(identity["leagueId"], "1")
        self.assertEqual(identity["rosterId"], "7")
        self.assertEqual(identity["season"], "2026")
        self.assertEqual(identity["matchupId"], "1:2026:8")
        self.assertEqual(identity["matchupWeek"], 8)
        self.assertEqual(identity["playerId"], "p1")
        self.assertEqual(identity["gameIds"], [GAME])
        self.assertIn(GAME, identity["playerGameKeys"])
        self.assertIn(GAME, identity["eventGameKeys"])
        self.assertEqual(len(identity["scoringConfigurationKey"]), 30)

        listed = lock_in.list_decisions(self.db, league="1", roster="7")
        self.assertEqual(len(listed["decisions"]), 3)
        selection = listed["decisionSelection"]
        self.assertEqual(selection["totalDecisions"], 3)
        self.assertEqual(selection["distinctGroups"], 1)
        self.assertEqual(selection["duplicateDecisionCount"], 2)
        self.assertTrue(selection["selectionRule"]["frozen"])
        group = selection["groups"][0]
        self.assertEqual(group["representativeDecisionId"],
                         first["decisionId"])
        self.assertEqual(group["duplicateDecisionIds"],
                         [revised["decisionId"], excluded["decisionId"]])
        # Excluded rows sort last even when their claimed decision time is
        # earlier; selection is deterministic under reversed input order.
        forward = [listed["decisions"][0], listed["decisions"][1],
                   listed["decisions"][2]]
        reverse = list(reversed(forward))
        self.assertEqual(
            lock_in.decision_groups(forward),
            lock_in.decision_groups(reverse))
        self.assertEqual(
            lock_in.select_representative_decisions(reverse)[0]["decisionId"],
            first["decisionId"])

        # Different roster, league, season, matchup and scoring configuration
        # carry distinct canonical identities.
        standard_snapshot(self.db, roster="8", players=("p1",))
        other_roster = record_decision(
            self.db, roster="8", now="2026-12-10T12:05:00+00:00")
        self.assertNotEqual(other_roster["groupKey"], first["groupKey"])
        standard_snapshot(self.db, league="2", roster="7", players=("p1",))
        other_league = record_decision(
            self.db, league="2", now="2026-12-10T12:05:00+00:00")
        self.assertNotEqual(other_league["groupKey"], first["groupKey"])
        other_season = record_decision(
            self.db, now="2026-12-10T12:10:00+00:00",
            decision_at="2026-12-10T12:06:00+00:00", season="2025")
        self.assertNotEqual(other_season["groupKey"], first["groupKey"])
        other_matchup = record_decision(
            self.db, now="2026-12-10T12:10:00+00:00",
            decision_at="2026-12-10T12:07:00+00:00",
            matchup_id="explicit-matchup-9")
        self.assertNotEqual(other_matchup["groupKey"], first["groupKey"])
        self.assertEqual(
            other_matchup["evidence"]["canonicalIdentity"]["matchupSource"],
            "explicit_input")
        # A different scoring configuration is visible in canonical identity.
        scoring_stamp = "2026-12-10T11:00:00+00:00"
        standard_snapshot(self.db, stamp=scoring_stamp, players=("p1",),
                          scoring="s2")
        # Decide at a later instant so the s2 snapshot is selected.
        other_scoring = record_decision(
            self.db, now="2026-12-10T12:35:00+00:00",
            decision_at="2026-12-10T12:30:00+00:00")
        self.assertNotEqual(
            other_scoring["evidence"]["canonicalIdentity"]
            ["scoringConfigurationKey"],
            first["evidence"]["canonicalIdentity"]["scoringConfigurationKey"])
        self.assertEqual(
            other_scoring["evidence"]["canonicalIdentity"]
            ["scoringConfiguration"]["scoringVersion"], "s2")
        self.assertEqual(other_scoring["forecastIssuedAt"], scoring_stamp)
        # The same underlying player-week remains one canonical group even
        # under a scoring revision, and is reported as a duplicate.
        self.assertEqual(other_scoring["groupKey"], first["groupKey"])

    def test_list_summary_counts_evidence_classes_without_changing_legacy_keys(self):
        record_decision(self.db, player="p1", now="2026-12-10T12:05:00+00:00")
        record_decision(self.db, player="p1", now="2026-12-20T12:00:00+00:00",
                        decision_at="2026-12-10T12:06:00+00:00")
        imported = lock_in.import_evidence(
            self.db, verified_evidence_payload(
                sourceEvidenceId="sleeper-contemp-0004",
                observedAt="2026-12-10T12:02:00+00:00",
                playerId="p2", gameIds=["0022600002"]),
            now="2026-12-20T12:05:00+00:00")
        record_decision(
            self.db, player="p2", game_id="0022600002",
            now="2026-12-20T12:10:00+00:00", decision_at="2026-12-10T12:00:00+00:00",
            evidence_id=imported["evidenceId"])
        listed = lock_in.list_decisions(self.db, league="1", roster="7")
        summary = listed["summary"]
        # Pre-existing summary keys keep their baseline shape and values.
        self.assertEqual(summary["decisions"], 3)
        self.assertEqual(summary["eligibilitySourceCounts"],
                         {"user_entered": 3, "sleeper_verified": 0})
        self.assertEqual(summary["scoreSourceCounts"],
                         {"user_entered": 3, "sleeper_verified": 0})
        self.assertEqual(set(summary["evidenceClassCounts"]),
                         set(lock_in.EVIDENCE_CLASSES))
        self.assertEqual(summary["evidenceClassCounts"]["contemporaneous_local"], 1)
        self.assertEqual(summary["evidenceClassCounts"]["retrospective_local"], 2)
        self.assertEqual(
            summary["evidenceClassCounts"]
            ["independently_verified_contemporaneous"], 0)
        self.assertEqual(summary["evidenceTimingCounts"]["contemporaneous"], 1)
        self.assertEqual(summary["evidenceTimingCounts"]["retrospective"], 2)
        self.assertEqual(summary["evidenceVerificationStatusCounts"]
                         ["independently_verified"], 0)
        self.assertEqual(summary["evidenceVerificationStatusCounts"]
                         ["self_reported_unverified"], 3)
        provenance = summary["evidenceProvenance"]
        self.assertEqual(provenance["totalDecisions"], 3)
        self.assertEqual(provenance["distinctCanonicalGroups"], 2)
        self.assertEqual(provenance["duplicateDecisionCount"], 1)
        self.assertEqual(provenance["authoritativeVerifiedDecisions"], 0)
        self.assertEqual(provenance["contemporaneousDecisions"], 1)
        self.assertEqual(provenance["retrospectiveDecisions"], 2)
        self.assertEqual(provenance["excludedDecisions"], 0)
        self.assertEqual(provenance["legacyUnverifiedDecisions"], 0)
        self.assertEqual(provenance["sourceLabelOnlyOrUnverifiedDecisions"], 3)
        self.assertEqual(provenance["selfReportedDecisions"], 3)
        self.assertEqual(provenance["authoritativeProspectiveEligibleDecisions"], 0)
        self.assertEqual(provenance["selectionRuleVersion"],
                         lock_in.SELECTION_RULE_VERSION)

    # -- CLI contract --------------------------------------------------------

    def test_cli_import_evidence_record_attach_and_list(self):
        cli_path = self.tmp / "cli-evidence.db"
        db = connect(cli_path)
        try:
            # Use past dates so CLI actual-clock validation is deterministic.
            stamp = "2020-01-10T10:00:00+00:00"
            game = game_row("0022000001", week=8, day="2020-01-12",
                            tipoff="2020-01-12T23:00:00+00:00",
                            forecast_id="f-cli")
            game["issuedAt"] = stamp
            snapshot = {
                "leagueId": "1", "rosterId": "7", "issuedAt": stamp,
                "modelVersion": "m1", "scoringVersion": "s1",
                "scoringWeights": {"pts": 1.0}, "scheduleVersion": "sched-1",
                "roster": [{"playerId": "p1"}],
                "forecasts": {"p1": [game]},
            }
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                       ("1", "7", stamp, pack(snapshot)))
            db.commit()
        finally:
            db.close()

        evidence = verified_evidence_payload(
            sourceEvidenceId="cli-evidence-0001",
            observedAt="2020-01-10T12:02:00+00:00",
            decisionAt="2020-01-10T12:00:00+00:00",
            season="2019", matchupId="1:2019:8",
            week=8, playerId="p1", gameIds=["0022000001"])
        evidence_file = self.tmp / "evidence.json"
        evidence_file.write_text(json.dumps({"evidenceRecords": [evidence]}))
        evidence_id = "sleeper_verified:cli-evidence-0001"

        def run(*args):
            return subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "--db",
                 str(cli_path), *args],
                cwd=str(ROOT), capture_output=True, text=True, check=False)

        imported = run("lock-in", "import-evidence", "--file", str(evidence_file))
        self.assertEqual(imported.returncode, 0, imported.stderr)
        import_result = json.loads(imported.stdout)
        self.assertEqual(import_result["count"], 1)
        self.assertEqual(import_result["verifiedCount"], 0)
        self.assertEqual(import_result["evidenceRecords"][0]["evidenceId"],
                         evidence_id)
        self.assertEqual(
            import_result["evidenceRecords"][0]["verificationResult"],
            "structurally_valid_self_reported")
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      import_result["evidenceRecords"][0]
                      ["verificationBlockers"])

        listed_evidence = run("lock-in", "list-evidence", "--source",
                              "sleeper_verified")
        self.assertEqual(listed_evidence.returncode, 0, listed_evidence.stderr)
        self.assertEqual(json.loads(listed_evidence.stdout)["count"], 1)
        self.assertEqual(
            json.loads(listed_evidence.stdout)["verifiedCount"], 0)

        recorded = run(
            "lock-in", "record", "--league", "1", "--roster", "7",
            "--player", "p1", "--week", "8",
            "--decision-at", "2020-01-10T12:00:00+00:00",
            "--score-to-beat", "20", "--game-ids", "0022000001",
            "--action", "lock", "--season", "2019",
            "--matchup-id", "1:2019:8", "--evidence-id", evidence_id)
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        decision = json.loads(recorded.stdout)
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["prospectiveEligible"])
        self.assertIn("UNVERIFIED_INLINE_EXPORT",
                      decision["evidenceVerificationBlockers"])
        self.assertEqual(decision["evidenceRecordIds"], [evidence_id])
        self.assertEqual(decision["evidence"]["canonicalIdentity"]["season"],
                         "2019")
        self.assertEqual(decision["evidence"]["canonicalIdentity"]["matchupId"],
                         "1:2019:8")
        decision_id = decision["decisionId"]

        # Normal CLI list includes evidence fields and additive summaries.
        listed = run("lock-in", "list", "--league", "1", "--roster", "7")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        data = json.loads(listed.stdout)
        self.assertEqual(data["decisions"][0]["evidenceClass"],
                         "retrospective_local")
        self.assertIn("evidenceClassCounts", data["summary"])
        self.assertEqual(data["decisionSelection"]["distinctGroups"], 1)

        # Normal CLI finalize remains available with evidence attached.
        finalized = run("lock-in", "finalize", "--decision-id", decision_id)
        self.assertEqual(finalized.returncode, 0, finalized.stderr)
        final_result = json.loads(finalized.stdout)
        self.assertEqual(final_result["gradeStatus"], "pending")
        self.assertEqual(final_result["evidenceClass"],
                         "retrospective_local")

        # Label-only and future-claim errors keep the JSON error contract.
        future_snapshot = {
            "leagueId": "1", "rosterId": "7", "issuedAt": "2999-12-01T10:00:00+00:00",
            "modelVersion": "m1", "scoringVersion": "s1",
            "scoringWeights": {"pts": 1.0}, "scheduleVersion": "sched-1",
            "roster": [{"playerId": "p_future"}],
            "forecasts": {"p_future": [{
                "gameId": "0022990001", "date": "2999-12-12", "week": 8,
                "tipoff": "2999-12-12T23:00:00+00:00",
                "forecastBasis": "assumes_playing",
                "forecastId": "f-future",
                "issuedAt": "2999-12-01T10:00:00+00:00",
                "_draws": [10, 30],
            }]},
        }
        db = connect(cli_path)
        try:
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                       ("1", "7", "2999-12-01T10:00:00+00:00", pack(future_snapshot)))
            db.commit()
        finally:
            db.close()
        future = run(
            "lock-in", "record", "--league", "1", "--roster", "7",
            "--player", "p_future", "--week", "8",
            "--decision-at", "2999-12-10T12:00:00+00:00",
            "--score-to-beat", "20", "--game-ids", "0022990001",
            "--action", "lock")
        self.assertNotEqual(future.returncode, 0)
        error = json.loads(future.stderr)
        self.assertEqual(error["code"], "CLAIMED_DECISION_AFTER_RECORD")

        fixture = run(
            "lock-in", "record", "--league", "1", "--roster", "7",
            "--player", "p_future", "--week", "8",
            "--decision-at", "2999-12-10T12:00:00+00:00",
            "--score-to-beat", "20", "--game-ids", "0022990001",
            "--action", "lock", "--case-kind", "scheduled_plan",
            "--case-label", "CLI scheduling fixture")
        self.assertEqual(fixture.returncode, 0, fixture.stderr)
        excluded = json.loads(fixture.stdout)
        self.assertEqual(excluded["evidenceClass"], "excluded_scheduled_plan")
        self.assertFalse(excluded["prospectiveEligible"])

        # Attaching evidence through the CLI also appends an immutable revision.
        second = verified_evidence_payload(
            sourceEvidenceId="cli-evidence-0002",
            observedAt="2020-01-12T23:30:00+00:00",
            decisionAt="2020-01-10T12:00:00+00:00",
            season="2019", matchupId="1:2019:8",
            week=8, playerId="p1", gameIds=["0022000001"],
            verifiedFields=["score", "eligibility", "action", "decisionTime",
                            "games"])
        second_file = self.tmp / "second-evidence.json"
        second_file.write_text(json.dumps(second))
        imported_second = run("lock-in", "import-evidence", "--file",
                              str(second_file))
        self.assertEqual(imported_second.returncode, 0, imported_second.stderr)
        attached = run("lock-in", "attach-evidence", "--decision-id", decision_id,
                       "--evidence-id", "sleeper_verified:cli-evidence-0002")
        self.assertEqual(attached.returncode, 0, attached.stderr)
        attached_result = json.loads(attached.stdout)
        self.assertEqual(attached_result["evidenceRevision"], 2)
        self.assertEqual(attached_result["evidenceClass"],
                         "retrospective_local")
        self.assertFalse(attached_result["authoritativeVerified"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      attached_result["evidenceVerificationBlockers"])
        self.assertEqual(attached_result["recordedAt"], decision["recordedAt"])


    # -- B06 verification contract, reproduction and migration ---------------

    def test_unverified_manual_claim_reproduction_not_authoritative(self):
        imported = lock_in.import_evidence(
            self.db,
            evidence_payload(
                sourceEvidenceId="unverified-manual-claim", detail=None),
            now="2026-12-20T12:05:00+00:00")
        self.assertFalse(imported["verified"])
        self.assertEqual(imported["verificationStatus"],
                         "self_reported_unverified")
        self.assertEqual(imported["verificationMethod"],
                         "claim_only_declaration")
        self.assertIn("NO_BACKING_ARTIFACT", imported["verificationBlockers"])
        self.assertIsNone(imported["artifactDigest"])
        self.assertEqual(imported["sourceIdentity"]["source"],
                         "sleeper_verified")
        self.assertEqual(imported["sourceIdentity"]["sourceEvidenceId"],
                         "unverified-manual-claim")
        self.assertEqual(imported["importedAt"], "2026-12-20T12:05:00+00:00")
        self.assertEqual(imported["claimedSourcePublishedAt"],
                         "2026-12-10T12:02:00+00:00")
        self.assertIsNone(imported["verifiedSourcePublishedAt"])
        self.assertIsNone(imported["verifiedAt"])
        listed_evidence = lock_in.list_evidence(self.db)
        self.assertEqual(listed_evidence["count"], 1)
        self.assertEqual(listed_evidence["verifiedCount"], 0)
        self.assertEqual(listed_evidence["unverifiedCount"], 1)

        decision = record_decision(
            self.db, now="2026-12-20T12:10:00+00:00",
            evidence_id=imported["evidenceId"])
        self.assertNotEqual(decision["evidenceClass"],
                            "independently_verified_contemporaneous")
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["independentSourceVerified"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("NOT_CONTEMPORANEOUS", decision["prospectiveBlockers"])
        self.assertIn("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
                      decision["prospectiveBlockers"])
        summary_record = decision["evidence"]["evidenceRecord"]
        self.assertFalse(summary_record["verified"])
        self.assertEqual(summary_record["verificationStatus"],
                         "self_reported_unverified")
        self.assertEqual(summary_record["verificationMethod"],
                         "claim_only_declaration")
        self.assertEqual(summary_record["verificationBlockers"],
                         ["NO_BACKING_ARTIFACT"])
        self.assertEqual(summary_record["claimedSourcePublishedAt"],
                         "2026-12-10T12:02:00+00:00")
        self.assertEqual(summary_record["importedAt"],
                         "2026-12-20T12:05:00+00:00")
        self.assertIsNone(summary_record["observedBeforeRelevantCutoff"])
        # Persisted verification provenance is stored in dedicated columns.
        row = self.db.execute(
            "SELECT verified, verification_status, verification_method, "
            "artifact_digest, verification_blockers, claimed_source_published_at, "
            "verified_source_published_at FROM lock_in_evidence_records "
            "WHERE evidence_id=?", (imported["evidenceId"],)).fetchone()
        self.assertEqual(row[0], 0)
        self.assertEqual(row[1], "self_reported_unverified")
        self.assertEqual(row[2], "claim_only_declaration")
        self.assertIsNone(row[3])
        self.assertIn("NO_BACKING_ARTIFACT", json.loads(row[4]))
        self.assertEqual(row[5], "2026-12-10T12:02:00+00:00")
        self.assertIsNone(row[6])

        analysis = prospective_sample.analyze_decisions(
            lock_in.list_decisions(self.db)["decisions"], db=self.db)
        summary = analysis["summary"]
        self.assertEqual(summary["verifiedCoverage"]
                         ["verifiedContemporaneousDecisions"], 0)
        self.assertEqual(summary["authoritativeSample"]
                         ["distinctWeeklyEvents"], 0)
        self.assertFalse(summary["sample"]["sufficient"])
        row = analysis["rows"][0]
        self.assertNotEqual(row["prospectiveCategory"],
                            "independently_verified_contemporaneous")
        self.assertFalse(row["authoritativePreOutcomeEligible"])
        self.assertFalse(row["authoritativeProspectiveEligible"])
        self.assertTrue(row["selfReported"])
        self.assertIn("NO_BACKING_ARTIFACT",
                      row["verificationBlockers"])
        report = fr.prospective_report(
            self.db, now="2026-12-22T00:00:00+00:00")
        self.assertTrue(report["available"])
        self.assertEqual(report["decisionCount"], 1)
        self.assertEqual(report["authoritativeGradedWeeklyCount"], 0)
        self.assertFalse(report["sample"]["sufficient"])
        self.assertNotEqual(
            report["results"][0]["prospectiveCategory"],
            "independently_verified_contemporaneous")
        self.assertFalse(report["results"][0]
                         ["authoritativeProspectiveEligible"])

    def test_claim_only_pretip_preserves_local_decision_and_snapshot(self):
        imported = lock_in.import_evidence(
            self.db,
            evidence_payload(
                sourceEvidenceId="claim-only-pretip", detail=None),
            now="2026-12-10T12:05:00+00:00")
        decision = record_decision(
            self.db, now="2026-12-10T12:10:00+00:00",
            decision_at=DECISION_AT, evidence_id=imported["evidenceId"],
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified")
        self.assertEqual(decision["evidenceClass"], "contemporaneous_local")
        self.assertEqual(decision["timingClass"], "contemporaneous")
        self.assertTrue(decision["prospectiveEligible"])
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertIn("NO_BACKING_ARTIFACT",
                      decision["evidence"]["verification"]
                      ["verificationBlockers"])
        self.assertFalse(decision["evidence"]["verification"]
                         ["independentSourceVerified"])
        self.assertEqual(decision["evidence"]["forecast"]
                         ["snapshotIssuedAt"], STAMP)
        self.assertEqual(decision["evidence"]["actualRecord"]["recordedAt"],
                         "2026-12-10T12:10:00+00:00")
        self.assertEqual(
            self.db.execute(
                "SELECT COUNT(*) FROM snapshots WHERE league='1' AND roster='7'"
            ).fetchone()[0], 1)
        analysis = prospective_sample.analyze_decisions(
            lock_in.list_decisions(self.db)["decisions"], db=self.db)
        row = analysis["rows"][0]
        self.assertEqual(row["prospectiveCategory"], "contemporaneous_local")
        self.assertTrue(row["preOutcomeEligible"])
        self.assertFalse(row["authoritativePreOutcomeEligible"])
        self.assertEqual(analysis["summary"]["verifiedCoverage"]
                         ["verifiedContemporaneousDecisions"], 0)

    def test_verified_provider_export_fixture_and_snapshot_binding(self):
        payload = verified_evidence_payload(
            sourceEvidenceId="provider-contemporaneous-0001",
            artifact={"snapshot": {
                "forecastIssuedAt": STAMP,
                "forecastIds": [
                    {"gameId": GAME, "forecastId": "f-p1"}],
            }})
        imported = lock_in.import_evidence(
            self.db, payload, now="2026-12-20T12:05:00+00:00")
        # C03: synthetic provider-export fixture is structurally validated
        # for snapshot binding but remains externally unverified.
        self.assertFalse(imported["verified"])
        self.assertEqual(imported["verificationStatus"],
                         "self_reported_unverified")
        self.assertEqual(imported["verificationMethod"],
                         "inline_export_structural_only")
        self.assertEqual(imported["structuralStatus"], "structurally_valid")
        self.assertTrue(imported["structurallyValid"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      imported["verificationBlockers"])
        self.assertEqual(imported["sourceIdentity"]["provider"], "sleeper")
        self.assertEqual(imported["sourceIdentity"]["sourceRecordId"],
                         "provider-contemporaneous-0001")
        self.assertEqual(imported["sourceIdentity"]["channel"],
                         "sleeper_official_export")
        self.assertEqual(imported["sourceIdentity"]["artifactSha256"],
                         imported["artifactDigest"])
        self.assertIsNone(imported["verifiedSourcePublishedAt"])
        self.assertEqual(imported["importedAt"], "2026-12-20T12:05:00+00:00")
        self.assertIsNone(imported["verifiedAt"])
        self.assertEqual(imported["snapshotIssuedAt"], STAMP)
        self.assertEqual(imported["forecastIds"],
                         [{"gameId": GAME, "forecastId": "f-p1"}])

        decision = record_decision(
            self.db, now="2026-12-20T12:10:00+00:00",
            evidence_id=imported["evidenceId"])
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertEqual(decision["verificationStatus"],
                         "self_reported_unverified")
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["independentSourceVerified"])
        self.assertFalse(decision["prospectiveEligible"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("NOT_CONTEMPORANEOUS", decision["prospectiveBlockers"])
        self.assertEqual(decision["evidenceVerificationMethod"],
                         "inline_export_structural_only")
        self.assertEqual(decision["evidenceSourceIdentity"]["sourceRecordId"],
                         "provider-contemporaneous-0001")
        self.assertEqual(decision["evidenceArtifactDigest"],
                         imported["artifactDigest"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      decision["evidenceVerificationBlockers"])
        self.assertEqual(
            decision["evidence"]["sources"]["score"]["verificationStatus"],
            "self_reported")
        self.assertIsNone(
            decision["evidence"]["sources"]["score"]["verificationMethod"])
        self.assertIsNone(
            decision["evidence"]["evidenceRecord"]["verifiedSourcePublishedAt"])
        self.assertIsNone(decision["evidence"]["evidenceRecord"]
                          ["observedBeforeRelevantCutoff"])
        analysis = prospective_sample.analyze_decisions(
            lock_in.list_decisions(self.db)["decisions"], db=self.db)
        self.assertEqual(analysis["summary"]["verifiedCoverage"]
                         ["verifiedContemporaneousDecisions"], 0)
        self.assertEqual(analysis["summary"]["preOutcomeEligibility"]
                         ["authoritativePreOutcomeEligibleDecisions"], 0)
        self.assertEqual(analysis["summary"]["sampleGroupCounts"]
                         ["authoritative_independently_verified"], 0)

    def test_wrong_identity_choice_score_snapshot_and_artifact_conflicts_rejected(self):
        imported = lock_in.import_evidence(
            self.db,
            verified_evidence_payload(
                sourceEvidenceId="provider-identity-0002"),
            now="2026-12-20T12:05:00+00:00")
        mismatch_cases = [
            {"player": "p2", "game_id": "0022600002"},
            {"score": 21},
            {"action": "pass"},
        ]
        for overrides in mismatch_cases:
            kwargs = dict(overrides)
            player = kwargs.pop("player", "p1")
            game_id = kwargs.pop("game_id", GAME)
            with self.subTest(record_mismatch=overrides):
                with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
                    record_decision(
                        self.db, player=player, game_id=game_id,
                        now="2026-12-20T12:10:00+00:00",
                        evidence_id=imported["evidenceId"], **kwargs)
                self.assertEqual(caught.exception.code,
                                 "EVIDENCE_RECORD_MISMATCH")
        # Claim/artifact identity/choice/score conflicts are rejected at import.
        artifact_conflicts = [
            {"playerId": "p2"},
            {"gameIds": ["0022600002"]},
            {"availableScore": 21},
            {"action": "pass"},
            {"recordId": "different-source-record"},
            {"leagueId": "2"},
            {"week": 9},
        ]
        for index, override in enumerate(artifact_conflicts):
            payload = verified_evidence_payload(
                sourceEvidenceId=f"provider-conflict-{index}",
                artifact=override)
            with self.subTest(artifact_conflict=override):
                with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
                    lock_in.import_evidence(
                        self.db, payload,
                        now="2026-12-20T12:05:00+00:00")
                self.assertEqual(caught.exception.code,
                                 "EVIDENCE_ARTIFACT_MISMATCH")
        # Snapshot binding must match the recorded decision's saved revision.
        bad_issued = verified_evidence_payload(
            sourceEvidenceId="provider-snapshot-issued-bad",
            artifact={"snapshot": {
                "forecastIssuedAt": "2026-12-10T09:00:00+00:00",
                "forecastIds": [
                    {"gameId": GAME, "forecastId": "f-p1"}],
            }})
        imported_bad = lock_in.import_evidence(
            self.db, bad_issued, now="2026-12-20T12:05:00+00:00")
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            record_decision(
                self.db, now="2026-12-20T12:10:00+00:00",
                evidence_id=imported_bad["evidenceId"])
        self.assertEqual(caught.exception.code, "EVIDENCE_RECORD_MISMATCH")
        bad_forecast = verified_evidence_payload(
            sourceEvidenceId="provider-snapshot-forecast-bad",
            artifact={"snapshot": {
                "forecastIssuedAt": STAMP,
                "forecastIds": [
                    {"gameId": GAME, "forecastId": "f-wrong"}],
            }})
        imported_forecast = lock_in.import_evidence(
            self.db, bad_forecast, now="2026-12-20T12:05:00+00:00")
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            record_decision(
                self.db, now="2026-12-20T12:10:00+00:00",
                evidence_id=imported_forecast["evidenceId"])
        self.assertEqual(caught.exception.code, "EVIDENCE_RECORD_MISMATCH")
        self.assertEqual(
            self.db.execute(
                "SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0], 0)

    def test_later_genuine_original_observation_vs_late_assertion(self):
        genuine = lock_in.import_evidence(
            self.db,
            verified_evidence_payload(
                sourceEvidenceId="provider-genuine-original-0003"),
            now="2026-12-20T12:05:00+00:00")
        late_claim = lock_in.import_evidence(
            self.db,
            evidence_payload(
                sourceEvidenceId="late-assertion-0004", detail=None,
                playerId="p2", gameIds=["0022600002"]),
            now="2026-12-20T12:06:00+00:00")
        late_verified = lock_in.import_evidence(
            self.db,
            verified_evidence_payload(
                sourceEvidenceId="provider-late-observation-0005",
                observedAt="2026-12-13T12:00:00+00:00",
                playerId="p2", gameIds=["0022600002"], action="pass"),
            now="2026-12-20T12:07:00+00:00")
        self.assertFalse(genuine["verified"])
        self.assertTrue(genuine["structurallyValid"])
        self.assertEqual(genuine["verificationResult"],
                         "structurally_valid_self_reported")
        self.assertEqual(genuine["observedAt"],
                         "2026-12-10T12:02:00+00:00")
        self.assertIsNone(genuine["verifiedSourcePublishedAt"])
        self.assertEqual(genuine["importedAt"], "2026-12-20T12:05:00+00:00")
        self.assertFalse(late_claim["verified"])
        self.assertEqual(late_claim["verificationResult"],
                         "claim_only_unverified")
        self.assertIn("NO_BACKING_ARTIFACT", late_claim["verificationBlockers"])
        self.assertFalse(late_verified["verified"])
        self.assertTrue(late_verified["structurallyValid"])
        self.assertEqual(late_verified["observedAt"],
                         "2026-12-13T12:00:00+00:00")
        self.assertIsNone(late_verified["verifiedSourcePublishedAt"])

        contemporaneous = record_decision(
            self.db, now="2026-12-20T12:10:00+00:00",
            evidence_id=genuine["evidenceId"])
        self.assertEqual(contemporaneous["evidenceClass"],
                         "retrospective_local")
        self.assertFalse(contemporaneous["authoritativeProspectiveEligible"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      contemporaneous["evidenceVerificationBlockers"])
        assertion = record_decision(
            self.db, player="p2", game_id="0022600002",
            now="2026-12-20T12:11:00+00:00",
            evidence_id=late_claim["evidenceId"])
        self.assertEqual(assertion["evidenceClass"], "retrospective_local")
        self.assertFalse(assertion["authoritativeVerified"])
        self.assertFalse(assertion["authoritativeProspectiveEligible"])
        retrospective = record_decision(
            self.db, player="p2", game_id="0022600002", action="pass",
            now="2026-12-20T12:12:00+00:00",
            evidence_id=late_verified["evidenceId"])
        self.assertEqual(retrospective["evidenceClass"],
                         "retrospective_local")
        self.assertFalse(retrospective["authoritativeVerified"])
        self.assertFalse(retrospective["prospectiveEligible"])
        self.assertFalse(retrospective["authoritativeProspectiveEligible"])
        self.assertIn("UNVERIFIED_INLINE_EXPORT",
                      retrospective["evidenceVerificationBlockers"])

    def test_after_tipoff_future_retention_and_expired_snapshot(self):
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db,
                verified_evidence_payload(
                    sourceEvidenceId="provider-after-tipoff",
                    artifact={"tipoffAt": "2026-12-10T11:00:00+00:00"}),
                now="2026-12-20T12:05:00+00:00")
        self.assertEqual(caught.exception.code,
                         "EVIDENCE_CLAIMED_AT_OR_AFTER_TIPOFF")
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db,
                verified_evidence_payload(
                    sourceEvidenceId="provider-future",
                    observedAt="2026-12-21T00:00:00+00:00"),
                now="2026-12-20T12:05:00+00:00")
        self.assertEqual(caught.exception.code, "EVIDENCE_OBSERVED_IN_FUTURE")
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db,
                verified_evidence_payload(
                    sourceEvidenceId="provider-retention-expired",
                    artifact={
                        "retentionExpiresAt": "2026-12-19T00:00:00+00:00"}),
                now="2026-12-20T12:05:00+00:00")
        self.assertEqual(caught.exception.code, "EVIDENCE_RETENTION_EXPIRED")
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db,
                evidence_payload(
                    sourceEvidenceId="claim-retention-expired", detail=None,
                    retentionExpiresAt="2026-12-19T00:00:00+00:00"),
                now="2026-12-20T12:05:00+00:00")
        self.assertEqual(caught.exception.code, "EVIDENCE_RETENTION_EXPIRED")
        with self.assertRaises(ValueError):
            record_decision(
                self.db, decision_at=TIPOFF,
                now="2026-12-10T12:05:00+00:00")
        # Snapshot expired under retention: linking evidence preserves the
        # decision but cannot establish an authoritative prospective record.
        decision = record_decision(
            self.db, now="2026-12-10T12:05:00+00:00",
            decision_at=DECISION_AT)
        self.assertTrue(decision["prospectiveEligible"])
        self.db.execute("DELETE FROM snapshots WHERE league='1' AND roster='7'")
        self.db.commit()
        imported = lock_in.import_evidence(
            self.db,
            verified_evidence_payload(
                sourceEvidenceId="provider-snapshot-expired",
                observedAt="2026-12-10T12:02:00+00:00"),
            now="2026-12-20T12:05:00+00:00")
        attached = lock_in.attach_evidence(
            self.db, decision["decisionId"],
            evidence_ids=[imported["evidenceId"]],
            now="2026-12-20T12:10:00+00:00")
        self.assertFalse(attached["authoritativeVerified"])
        self.assertFalse(attached["authoritativeProspectiveEligible"])
        self.assertIn("SNAPSHOT_RETENTION_EXPIRED",
                      attached["prospectiveBlockers"])
        self.assertEqual(attached["recordedAt"],
                         "2026-12-10T12:05:00+00:00")
        report = fr.prospective_report(
            self.db, now="2026-12-22T00:00:00+00:00")
        row = report["results"][0]
        self.assertIs(row["snapshotVerified"], False)
        self.assertEqual(row["snapshotReason"], "FORECAST_REVISION_EXPIRED")
        self.assertIn("SNAPSHOT_UNAVAILABLE_OR_MISMATCH",
                      row["blockingReasons"])
        self.assertFalse(row["authoritativeProspectiveEligible"])

    def test_synthetic_unknown_channel_bad_timestamp_and_duplicate_conflicts(self):
        synthetic = verified_evidence_payload(
            sourceEvidenceId="synthetic-artifact-0006",
            artifact={"syntheticOnly": True})
        imported_synthetic = lock_in.import_evidence(
            self.db, synthetic, now="2026-12-20T12:05:00+00:00")
        self.assertFalse(imported_synthetic["verified"])
        self.assertTrue(imported_synthetic["synthetic"])
        self.assertIn("SYNTHETIC_ARTIFACT",
                      imported_synthetic["verificationBlockers"])
        synthetic_decision = record_decision(
            self.db, now="2026-12-20T12:10:00+00:00",
            evidence_id=imported_synthetic["evidenceId"])
        self.assertFalse(synthetic_decision["authoritativeVerified"])
        self.assertFalse(synthetic_decision["authoritativeProspectiveEligible"])
        report = fr.prospective_report(
            self.db, now="2026-12-22T00:00:00+00:00")
        self.assertTrue(report["results"][0]["syntheticOrExcluded"])
        self.assertEqual(report["results"][0]["prospectiveCategory"],
                         "excluded_fixture")

        unknown = evidence_payload(
            sourceEvidenceId="unknown-channel-0007", detail=None)
        unknown["evidenceVersion"] = lock_in.EVIDENCE_RECORD_VERSION
        unknown["channel"] = "unknown_channel"
        unknown["artifact"] = {"foo": "bar"}
        imported_unknown = lock_in.import_evidence(
            self.db, unknown, now="2026-12-20T12:05:00+00:00")
        self.assertFalse(imported_unknown["verified"])
        self.assertIn("UNSUPPORTED_EVIDENCE_CHANNEL",
                      imported_unknown["verificationBlockers"])

        bad_timestamp = verified_evidence_payload(
            sourceEvidenceId="bad-timestamp-method-0008",
            artifact={"timestampMethod": "user_claimed_local_clock"})
        imported_ts = lock_in.import_evidence(
            self.db, bad_timestamp, now="2026-12-20T12:05:00+00:00")
        self.assertFalse(imported_ts["verified"])
        self.assertIn("UNVERIFIED_TIMESTAMP_METHOD",
                      imported_ts["verificationBlockers"])

        batch = [
            verified_evidence_payload(sourceEvidenceId="batch-duplicate-0009"),
            verified_evidence_payload(
                sourceEvidenceId="batch-duplicate-0009", scoreToBeat=21),
        ]
        with self.assertRaises(lock_in.EvidenceRecordConflict):
            lock_in.import_evidence_batch(
                self.db, batch, now="2026-12-20T12:05:00+00:00")
        self.assertIsNone(lock_in._fetch_evidence_record(
            self.db, "sleeper_verified:batch-duplicate-0009"))

    def test_trusted_retained_artifact_verification_tamper_and_root_boundary(self):
        root = self.tmp / "artifacts"
        root.mkdir()
        export = provider_export(
            recordId="retained-artifact-0010",
            publishedAt="2026-12-10T12:02:00+00:00",
            timestampMethod="trusted_artifact_capture_timestamp")
        export.pop("channel", None)
        artifact_path = root / "provider-export.json"
        artifact_bytes = json.dumps(
            export, sort_keys=True, separators=(",", ":")).encode()
        artifact_path.write_bytes(artifact_bytes)
        digest = hashlib.sha256(artifact_bytes).hexdigest()
        payload = evidence_payload(
            sourceEvidenceId="retained-artifact-0010",
            detail={"provider": "sleeper", "note": "retained export"})
        payload["evidenceVersion"] = lock_in.EVIDENCE_RECORD_VERSION
        payload["channel"] = "trusted_retained_artifact"
        payload["artifact"] = {
            "channel": "trusted_retained_artifact",
            "path": "provider-export.json",
            "sha256": digest,
        }
        imported = lock_in.import_evidence(
            self.db, payload, now="2026-12-20T12:05:00+00:00",
            trusted_artifact_roots=[root])
        # C03: a caller-chosen root plus matching caller digest is a path
        # constraint only; it never upgrades the record to authority.
        self.assertFalse(imported["verified"])
        self.assertEqual(imported["verificationStatus"],
                         "self_reported_unverified")
        self.assertEqual(imported["verificationMethod"],
                         "retained_artifact_path_structural_only")
        self.assertEqual(imported["structuralStatus"], "structurally_valid")
        self.assertTrue(imported["structurallyValid"])
        self.assertEqual(imported["artifactDigest"], digest)
        self.assertIn("CALLER_CHOSEN_ARTIFACT_ROOT_ONLY",
                      imported["verificationBlockers"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      imported["verificationBlockers"])
        self.assertEqual(imported["sourceIdentity"]["artifactPath"],
                         "provider-export.json")
        self.assertEqual(imported["sourceIdentity"]["artifactSha256"], digest)
        decision = record_decision(
            self.db, now="2026-12-20T12:10:00+00:00",
            evidence_id=imported["evidenceId"])
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      decision["evidenceVerificationBlockers"])

        # Tampered retained bytes fail digest verification.
        artifact_path.write_bytes(artifact_bytes + b" ")
        tampered = dict(payload)
        tampered["sourceEvidenceId"] = "retained-artifact-tampered"
        tampered["artifact"] = dict(payload["artifact"])
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db, tampered, now="2026-12-20T12:06:00+00:00",
                trusted_artifact_roots=[root])
        self.assertEqual(caught.exception.code,
                         "EVIDENCE_ARTIFACT_DIGEST_MISMATCH")

        # Paths outside the configured trusted root are rejected.
        outside = self.tmp / "outside-export.json"
        outside_export = provider_export(
            recordId="outside-artifact-0011",
            publishedAt="2026-12-10T12:02:00+00:00",
            timestampMethod="trusted_artifact_capture_timestamp")
        outside_export.pop("channel", None)
        outside_bytes = json.dumps(
            outside_export, sort_keys=True, separators=(",", ":")).encode()
        outside.write_bytes(outside_bytes)
        outside_digest = hashlib.sha256(outside_bytes).hexdigest()
        outside_payload = evidence_payload(
            sourceEvidenceId="outside-artifact-0011", detail=None)
        outside_payload["evidenceVersion"] = lock_in.EVIDENCE_RECORD_VERSION
        outside_payload["channel"] = "trusted_retained_artifact"
        outside_payload["artifact"] = {
            "channel": "trusted_retained_artifact",
            "path": str(outside),
            "sha256": outside_digest,
        }
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db, outside_payload,
                now="2026-12-20T12:06:00+00:00",
                trusted_artifact_roots=[root])
        self.assertEqual(caught.exception.code, "EVIDENCE_ARTIFACT_UNTRUSTED")
        with self.assertRaises(lock_in.DecisionEvidenceError) as caught:
            lock_in.import_evidence(
                self.db, payload, now="2026-12-20T12:06:00+00:00",
                trusted_artifact_roots=[])
        self.assertEqual(caught.exception.code, "EVIDENCE_ARTIFACT_UNTRUSTED")

    def test_migration_reclassifies_legacy_evidence_and_preserves_correction_history(self):
        # A pre-v3 table without the new provenance columns must read
        # conservatively even before migration.
        raw_path = self.tmp / "pre-v3-evidence.db"
        raw = sqlite3.connect(raw_path)
        try:
            raw.executescript("""
              CREATE TABLE lock_in_evidence_records (
                evidence_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                source_evidence_id TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                imported_at TEXT NOT NULL,
                evidence_type TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                verified INTEGER NOT NULL,
                payload TEXT NOT NULL,
                UNIQUE(source, source_evidence_id)
              ) WITHOUT ROWID;
            """)
            old_payload = {
                "evidenceVersion": "lock-in-evidence-record-1",
                "evidenceType": "lock_in_decision",
                "source": "sleeper_verified",
                "sourceEvidenceId": "pre-v3-claim",
                "observedAt": "2026-12-10T12:02:00+00:00",
                "decisionAt": DECISION_AT,
                "leagueId": "1", "rosterId": "7", "season": "2026",
                "matchupId": "1:2026:8", "week": 8, "playerId": "p1",
                "gameIds": [GAME], "scoreToBeat": 20.0, "action": "lock",
                "deadline": None, "scoreSource": None,
                "eligibilitySource": None,
                "verifiedFields": ["score", "eligibility"],
                "detail": None,
            }
            raw.execute(
                "INSERT INTO lock_in_evidence_records VALUES (?,?,?,?,?,?,?,?,?)",
                ("sleeper_verified:pre-v3-claim", "sleeper_verified",
                 "pre-v3-claim", "2026-12-10T12:02:00+00:00",
                 "2026-12-20T12:05:00+00:00", "lock_in_decision",
                 "legacyhash", 1, json.dumps(old_payload)))
            raw.commit()
            before = lock_in._fetch_evidence_record(
                raw, "sleeper_verified:pre-v3-claim")
            self.assertFalse(before["verified"])
            self.assertEqual(before["verificationStatus"],
                             "legacy_unverified")
            self.assertIn("LEGACY_DECLARATION_ONLY_UNVERIFIED",
                          before["verificationBlockers"])
        finally:
            raw.close()

        decision = record_decision(
            self.db, now="2026-12-10T12:05:00+00:00",
            decision_at=DECISION_AT)
        decision_row_before = self.db.execute(
            "SELECT * FROM lock_in_decisions WHERE decision_id=?",
            (decision["decisionId"],)).fetchone()
        old_payload = {
            "evidenceVersion": "lock-in-evidence-record-1",
            "evidenceType": "lock_in_decision",
            "source": "sleeper_verified",
            "sourceEvidenceId": "legacy-claim-1",
            "observedAt": "2026-12-10T12:02:00+00:00",
            "decisionAt": DECISION_AT,
            "leagueId": "1", "rosterId": "7", "season": "2026",
            "matchupId": "1:2026:8", "week": 8, "playerId": "p1",
            "gameIds": [GAME], "scoreToBeat": 20.0, "action": "lock",
            "deadline": None, "scoreSource": None,
            "eligibilitySource": None,
            "verifiedFields": ["score", "eligibility", "action",
                               "decisionTime", "games"],
            "detail": None,
        }
        old_evidence_payload = json.loads(self.db.execute(
            "SELECT payload FROM lock_in_decision_evidence "
            "WHERE decision_id=?", (decision["decisionId"],)).fetchone()[0])
        old_evidence_payload.update({
            "version": "lock-in-decision-evidence-1",
            "evidenceRecordIds": ["sleeper_verified:legacy-claim-1"],
            "evidenceRecord": {
                "evidenceId": "sleeper_verified:legacy-claim-1",
                "verified": True,
                "observedAt": "2026-12-10T12:02:00+00:00",
            },
        })
        old_evidence_payload.setdefault("classification", {}).update({
            "evidenceClass": "independently_verified_contemporaneous",
            "timingClass": "contemporaneous",
            "verificationClass": "independently_verified",
        })
        old_evidence_payload.setdefault("verification", {}).update({
            "verificationStatus": "independently_verified",
            "verificationClass": "independently_verified",
            "authoritativeVerified": True,
            "independentSourceVerified": True,
            "scoreVerified": True,
            "eligibilityVerified": True,
            "sourceLabelOnly": False,
            "verificationBasis": "imported_authoritative_evidence",
        })
        old_evidence_payload.setdefault("prospectiveEligibility", {}).update({
            "eligible": True,
            "authoritativeEligible": True,
            "evidenceClass": "independently_verified_contemporaneous",
            "blockers": [],
        })
        for field in ("score", "eligibility"):
            source_entry = old_evidence_payload.setdefault(
                "sources", {}).setdefault(field, {})
            source_entry.update({
                "verificationStatus": "verified_authoritative",
                "authoritativeVerified": True,
                "sourceLabelOnly": False,
                "verifiedSource": "sleeper_verified",
                "evidenceId": "sleeper_verified:legacy-claim-1",
                "observedAt": "2026-12-10T12:02:00+00:00",
            })
        self.db.execute(
            "INSERT INTO lock_in_evidence_records ("
            "evidence_id, source, source_evidence_id, observed_at, imported_at, "
            "evidence_type, payload_hash, verified, payload) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            ("sleeper_verified:legacy-claim-1", "sleeper_verified",
             "legacy-claim-1", "2026-12-10T12:02:00+00:00",
             "2026-12-20T12:05:00+00:00", "lock_in_decision",
             "legacyhash", 1, json.dumps(old_payload)))
        self.db.execute(
            "UPDATE lock_in_decision_evidence SET "
            "evidence_version='lock-in-decision-evidence-1', "
            "evidence_class='independently_verified_contemporaneous', "
            "verification_status='independently_verified', "
            "authoritative_verified=1, payload=? "
            "WHERE decision_id=? AND evidence_revision=1",
            (json.dumps(old_evidence_payload), decision["decisionId"]))
        self.db.commit()

        first = lock_in_migrations.migrate(
            self.db, now="2026-12-24T00:00:00+00:00")
        self.assertEqual(first["schemaVersion"], 4)
        self.assertEqual(first["verificationContractVersion"],
                         "lock-in-evidence-verification-3")
        evidence_row = self.db.execute(
            "SELECT verified, verification_status, verification_method, "
            "verification_blockers, source_identity, evidence_version, "
            "structural_status, verification_result "
            "FROM lock_in_evidence_records WHERE evidence_id=?",
            ("sleeper_verified:legacy-claim-1",)).fetchone()
        self.assertEqual(evidence_row[0], 0)
        self.assertEqual(evidence_row[1], "legacy_unverified")
        self.assertEqual(evidence_row[2], "legacy_declaration_only_v1")
        self.assertIn("LEGACY_DECLARATION_ONLY_UNVERIFIED",
                      json.loads(evidence_row[3]))
        self.assertIn("NO_INDEPENDENT_CAPTURE_PROOF",
                      json.loads(evidence_row[3]))
        self.assertTrue(json.loads(evidence_row[4])["legacyClaimOnly"])
        self.assertEqual(evidence_row[5], "lock-in-evidence-record-3")
        self.assertEqual(evidence_row[6], "legacy_unvalidated")
        self.assertEqual(evidence_row[7], "legacy_downgraded")
        # C03 append-only downgrade: original independent revision remains
        # untouched as labelled history; a new revision is appended at actual
        # migration time.
        original_evidence_row = self.db.execute(
            "SELECT evidence_class, verification_status, "
            "authoritative_verified, payload FROM lock_in_decision_evidence "
            "WHERE decision_id=? AND evidence_revision=1",
            (decision["decisionId"],)).fetchone()
        self.assertEqual(original_evidence_row[0],
                         "independently_verified_contemporaneous")
        self.assertEqual(original_evidence_row[1], "independently_verified")
        self.assertEqual(original_evidence_row[2], 1)
        self.assertEqual(json.loads(original_evidence_row[3]),
                         old_evidence_payload)
        decision_evidence_row = self.db.execute(
            "SELECT evidence_class, verification_status, "
            "authoritative_verified, payload, recorded_at "
            "FROM lock_in_decision_evidence "
            "WHERE decision_id=? AND evidence_revision=2",
            (decision["decisionId"],)).fetchone()
        self.assertEqual(decision_evidence_row[0], "contemporaneous_local")
        self.assertEqual(decision_evidence_row[1],
                         "self_reported_unverified")
        self.assertEqual(decision_evidence_row[2], 0)
        self.assertEqual(decision_evidence_row[4],
                         "2026-12-24T00:00:00+00:00")
        migrated_payload = json.loads(decision_evidence_row[3])
        self.assertTrue(migrated_payload["migration"]["reclassified"])
        self.assertTrue(migrated_payload["migration"]
                        ["appendOnlyDowngrade"])
        self.assertEqual(
            migrated_payload["migration"]["previousEvidenceRevision"], 1)
        self.assertEqual(
            migrated_payload["migration"]["previousEvidenceClass"],
            "independently_verified_contemporaneous")
        self.assertIn("LEGACY_DECLARATION_ONLY_UNVERIFIED",
                      migrated_payload["verification"]["verificationBlockers"])
        self.assertIn("NO_INDEPENDENT_CAPTURE_PROOF",
                      migrated_payload["verification"]["verificationBlockers"])
        self.assertFalse(migrated_payload["prospectiveEligibility"]
                         ["authoritativeEligible"])
        audit = lock_in.list_evidence_migration_audit(self.db)
        self.assertEqual(audit["count"], 2)
        decision_audit = lock_in.list_evidence_migration_audit(
            self.db, decision_id=decision["decisionId"])
        self.assertEqual(decision_audit["count"], 1)
        audit_row = decision_audit["rows"][0]
        self.assertEqual(audit_row["previousEvidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertTrue(audit_row["previousAuthoritativeVerified"])
        self.assertEqual(audit_row["previousPayload"],
                         json.dumps(old_evidence_payload))
        self.assertEqual(audit_row["auditDetail"]["newEvidenceRevision"], 2)
        self.assertEqual(audit_row["migratedAt"],
                         "2026-12-24T00:00:00+00:00")
        # Idempotent on repeat and preserves the immutable decision row.
        before_repeat = self.db.execute(
            "SELECT decision_id, evidence_revision, evidence_class, "
            "verification_status, authoritative_verified, payload "
            "FROM lock_in_decision_evidence ORDER BY decision_id, evidence_revision"
        ).fetchall()
        lock_in_migrations.migrate(self.db)
        after_repeat = self.db.execute(
            "SELECT decision_id, evidence_revision, evidence_class, "
            "verification_status, authoritative_verified, payload "
            "FROM lock_in_decision_evidence ORDER BY decision_id, evidence_revision"
        ).fetchall()
        self.assertEqual(before_repeat, after_repeat)
        self.assertEqual(
            self.db.execute(
                "SELECT * FROM lock_in_decisions WHERE decision_id=?",
                (decision["decisionId"],)).fetchone(),
            decision_row_before)

        opened = lock_in.list_decisions(self.db)
        item = opened["decisions"][0]
        self.assertEqual(item["evidenceClass"], "contemporaneous_local")
        self.assertEqual(item["verificationStatus"],
                         "self_reported_unverified")
        self.assertFalse(item["authoritativeVerified"])
        self.assertFalse(item["authoritativeProspectiveEligible"])
        self.assertEqual(item["evidenceRevision"], 2)
        self.assertEqual(item["evidenceRevisionCount"], 2)
        self.assertEqual(item["evidenceHistory"][0]["evidenceClass"],
                         "independently_verified_contemporaneous")
        self.assertFalse(item["evidenceHistory"][0]
                         ["migrationReclassified"])
        self.assertEqual(item["evidenceHistory"][1]["evidenceClass"],
                         "contemporaneous_local")
        self.assertTrue(item["evidenceHistory"][1]
                        ["migrationReclassified"])
        self.assertEqual(
            item["evidenceHistory"][1]["previousEvidenceClass"],
            "independently_verified_contemporaneous")
        self.assertEqual(opened["summary"]["prospectiveSample"]
                         ["verifiedCoverage"]
                         ["verifiedContemporaneousDecisions"], 0)

        # A later structural export (still caller-created) appends history
        # without silently upgrading or rewriting earlier revisions.
        correction = lock_in.import_evidence(
            self.db,
            verified_evidence_payload(
                sourceEvidenceId="legacy-correction-verified",
                observedAt="2026-12-10T12:02:00+00:00"),
            now="2026-12-20T12:08:00+00:00")
        self.assertFalse(correction["verified"])
        attached = lock_in.attach_evidence(
            self.db, decision["decisionId"],
            evidence_ids=[correction["evidenceId"]],
            now="2026-12-20T12:10:00+00:00")
        self.assertEqual(attached["evidenceRevision"], 3)
        self.assertEqual(attached["evidenceClass"], "contemporaneous_local")
        self.assertFalse(attached["authoritativeVerified"])
        self.assertFalse(attached["authoritativeProspectiveEligible"])
        self.assertIn("UNVERIFIED_INLINE_EXPORT",
                      attached["evidenceVerificationBlockers"])
        self.assertEqual(
            [entry["evidenceClass"] for entry in attached["evidenceHistory"]],
            ["independently_verified_contemporaneous",
             "contemporaneous_local", "contemporaneous_local"])
        self.assertEqual(attached["evidenceHistory"][0]["evidenceRevision"], 1)
        self.assertEqual(attached["evidenceHistory"][1]["evidenceRevision"], 2)
        self.assertEqual(attached["evidenceHistory"][2]["evidenceRevision"], 3)
        self.assertEqual(attached["recordedAt"],
                         decision_row_before[20])
        self.assertEqual(
            self.db.execute(
                "SELECT * FROM lock_in_decisions WHERE decision_id=?",
                (decision["decisionId"],)).fetchone(),
            decision_row_before)

    def test_cli_claim_only_import_is_diagnostic_and_retained_artifact_flag(self):
        cli_path = self.tmp / "cli-b06.db"
        db = connect(cli_path)
        try:
            stamp = "2020-01-10T10:00:00+00:00"
            tipoff = "2020-01-12T23:00:00+00:00"
            game = game_row("0022000011", week=8, day="2020-01-12",
                            tipoff=tipoff, forecast_id="f-cli-b06")
            game["issuedAt"] = stamp
            snapshot = {
                "leagueId": "1", "rosterId": "7", "issuedAt": stamp,
                "modelVersion": "m1", "scoringVersion": "s1",
                "scoringWeights": {"pts": 1.0}, "scheduleVersion": "sched-1",
                "roster": [{"playerId": "p1"}],
                "forecasts": {"p1": [game]},
            }
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                       ("1", "7", stamp, pack(snapshot)))
            db.commit()
        finally:
            db.close()
        claim = evidence_payload(
            sourceEvidenceId="cli-claim-only",
            observedAt="2020-01-10T12:02:00+00:00",
            decisionAt="2020-01-10T12:00:00+00:00",
            season="2019", matchupId="1:2019:8", week=8,
            playerId="p1", gameIds=["0022000011"], detail=None)
        claim_file = self.tmp / "cli-claim.json"
        claim_file.write_text(json.dumps({"evidenceRecords": [claim]}))

        def run(*args):
            return subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "--db",
                 str(cli_path), *args],
                cwd=str(ROOT), capture_output=True, text=True, check=False)

        imported = run("lock-in", "import-evidence", "--file", str(claim_file))
        self.assertEqual(imported.returncode, 0, imported.stderr)
        result = json.loads(imported.stdout)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["verifiedCount"], 0)
        self.assertEqual(result["unverifiedCount"], 1)
        record = result["evidenceRecords"][0]
        self.assertFalse(record["verified"])
        self.assertEqual(record["verificationStatus"],
                         "self_reported_unverified")
        self.assertIn("NO_BACKING_ARTIFACT", record["verificationBlockers"])
        recorded = run(
            "lock-in", "record", "--league", "1", "--roster", "7",
            "--player", "p1", "--week", "8",
            "--decision-at", "2020-01-10T12:00:00+00:00",
            "--score-to-beat", "20", "--game-ids", "0022000011",
            "--action", "lock", "--season", "2019",
            "--matchup-id", "1:2019:8",
            "--evidence-id", "sleeper_verified:cli-claim-only")
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        decision = json.loads(recorded.stdout)
        self.assertEqual(decision["evidenceClass"], "retrospective_local")
        self.assertIn("NOT_CONTEMPORANEOUS", decision["prospectiveBlockers"])
        self.assertFalse(decision["authoritativeVerified"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("NO_BACKING_ARTIFACT",
                      decision["evidenceVerificationBlockers"])

        # Normal CLI retained-artifact import uses --artifact-root.
        root = self.tmp / "cli-artifacts"
        root.mkdir()
        export = provider_export(
            recordId="cli-retained-0001",
            publishedAt="2020-01-10T12:02:00+00:00",
            decisionAt="2020-01-10T12:00:00+00:00",
            leagueId="1", rosterId="7", season="2019",
            matchupId="1:2019:8", week=8, playerId="p1",
            gameIds=["0022000011"], eligibleGameIds=["0022000011"],
            timestampMethod="trusted_artifact_capture_timestamp")
        export.pop("channel", None)
        raw_bytes = json.dumps(
            export, sort_keys=True, separators=(",", ":")).encode()
        (root / "retained.json").write_bytes(raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        retained = evidence_payload(
            sourceEvidenceId="cli-retained-0001",
            observedAt="2020-01-10T12:02:00+00:00",
            decisionAt="2020-01-10T12:00:00+00:00",
            season="2019", matchupId="1:2019:8", week=8,
            playerId="p1", gameIds=["0022000011"],
            detail={"provider": "sleeper", "note": "retained CLI export"})
        retained["evidenceVersion"] = lock_in.EVIDENCE_RECORD_VERSION
        retained["channel"] = "trusted_retained_artifact"
        retained["artifact"] = {
            "channel": "trusted_retained_artifact",
            "path": "retained.json",
            "sha256": digest,
        }
        retained_file = self.tmp / "cli-retained.json"
        retained_file.write_text(json.dumps(retained))
        imported_retained = run(
            "lock-in", "import-evidence", "--file", str(retained_file),
            "--artifact-root", str(root))
        self.assertEqual(imported_retained.returncode, 0,
                         imported_retained.stderr)
        retained_result = json.loads(imported_retained.stdout)
        self.assertEqual(retained_result["verifiedCount"], 0)
        self.assertEqual(retained_result["unverifiedCount"], 1)
        retained_record = retained_result["evidenceRecords"][0]
        self.assertFalse(retained_record["verified"])
        self.assertEqual(retained_record["verificationMethod"],
                         "retained_artifact_path_structural_only")
        self.assertEqual(retained_record["structuralStatus"],
                         "structurally_valid")
        self.assertIn("CALLER_CHOSEN_ARTIFACT_ROOT_ONLY",
                      retained_record["verificationBlockers"])
        self.assertIn("INDEPENDENT_SOURCE_UNAVAILABLE",
                      retained_record["verificationBlockers"])


if __name__ == "__main__":
    unittest.main()
