"""Tests and engineering fixture verification for A11c readiness adapters.

All synthetic databases and fixture records in this module are engineering
fixtures only.  They verify adapter logic and scorecard expiry/reconstruction
mechanics; they are never real evidence and never count toward prospective
samples or release gates.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from . import evaluation, readiness, retention, scorecard, service, thresholds
from .model import VERSION as MODEL_VERSION, score, scoring_version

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
