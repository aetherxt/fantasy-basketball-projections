"""B03b origin-universe corrected dataset/CLI/manifest regression tests.

All fixtures are synthetic contract data only.  The real saved database is
never modified or used for fitting; no candidate is activated.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from . import injury_report_history
from . import ml_features as mf
from . import ml_replay as mr
from . import replay_origin as replay
from . import schedule, service

FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "goal_corrective_b03b"
    / "origin_universe_fixture.json"
)
ROOT = Path(__file__).resolve().parent.parent


def load_fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def build_fixture_db(path, fixture, *, omit_sources=False):
    path = Path(path)
    if path.exists():
        path.unlink()
    db = service.connect(path)
    try:
        schedule.migrate(db)
        if not omit_sources:
            snapshot = copy.deepcopy(fixture["snapshot"])
            snapshot["body"]["scoringWeights"] = copy.deepcopy(
                fixture["scoring"]["weights"])
            db.execute(
                "INSERT INTO snapshots(league, roster, issued, body) "
                "VALUES (?,?,?,?)",
                (snapshot["league"], snapshot["roster"], snapshot["issued"],
                 replay.pack(snapshot["body"])))
            for revision in fixture["scheduleRevisions"]:
                schedule.store_schedule_revision(
                    db,
                    {"games": copy.deepcopy(revision["games"]),
                     "teams": copy.deepcopy(revision["teams"]),
                     "season": revision["season"],
                     "source": revision["source"]},
                    source=revision["source"],
                    known_from=revision["knownFrom"],
                    season=revision["season"],
                    recorded_at=revision["knownFrom"])
            for item in fixture.get("injuries") or ():
                entry = copy.deepcopy(item["entry"])
                published = (entry.get("statusPublishedAt")
                             or entry.get("publishedAt"))
                game_id = str(item["game"])
                player_id = str(item["player"])
                team = entry.get("team") or "LAL"
                payload = {
                    "schemaVersion": "report-edition-a14b-1",
                    "parserVersion": "test-parser-1",
                    "issued": published,
                    "observedAt": published,
                    "reportDate": "2027-02-09",
                    "reportDates": ["2027-02-09", "2027-02-11"],
                    "games": [{
                        "gameId": game_id, "date": "2027-02-11",
                        "home": "BOS", "away": "LAL", "matchup": "LAL@BOS",
                        "tipoff": "2027-02-11T00:30:00Z",
                        "slots": [
                            {"team": "BOS", "opponent": "LAL",
                             "status": "unknown",
                             "explicitNotYetSubmitted": False,
                             "statusRowSeen": False,
                             "teamNamedInReport": False},
                            {"team": "LAL", "opponent": "BOS",
                             "status": "unknown",
                             "explicitNotYetSubmitted": False,
                             "statusRowSeen": False,
                             "teamNamedInReport": False},
                        ],
                    }],
                    "matchedReports": [{
                        "gameId": game_id, "playerId": player_id,
                        "team": team, "status": entry.get("status"),
                        "detail": entry.get("detail"),
                        "statusSource": entry.get("source")
                        or "NBA_INJURY_REPORT",
                    }],
                }
                injury_report_history.ingest_edition(
                    db, payload,
                    source=entry.get("source") or "NBA_INJURY_REPORT",
                    observed_at=published, recorded_at=published)
        for item in fixture["appearances"]["current"]:
            body = copy.deepcopy(item["body"])
            db.execute(
                "INSERT OR REPLACE INTO appearances"
                "(game, player, date, body, known_from) VALUES (?,?,?,?,?)",
                (str(body["game"]), str(body["player"]), str(body["date"]),
                 replay.pack(body), item["known_from"]))
        for item in fixture["appearances"]["revisions"]:
            db.execute(
                "INSERT INTO appearance_revisions"
                "(game, player, date, known_from, known_until, body) "
                "VALUES (?,?,?,?,?,?)",
                (item["game"], item["player"], item["date"],
                 item["known_from"], item["known_until"],
                 replay.pack(copy.deepcopy(item["body"]))))
        db.commit()
    finally:
        db.close()
    return path


def run_cli(args):
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
    }
    result = subprocess.run(
        [sys.executable, "-m", "fantasy_projections", "ml", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    if result.returncode != 0:
        raise AssertionError(
            f"CLI failed ({result.returncode}): {args}\n"
            f"stdout={result.stdout}\nstderr={result.stderr}")
    return json.loads(result.stdout)


def build_cli_dataset(db_path, output_dir, *, extra=(), league=None,
                      season=None):
    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    fixture_defaults = load_fixture()
    league = league or fixture_defaults["league"]
    season = season or fixture_defaults["season"]
    summary = run_cli([
        "build-corrected-features", "--db", str(db_path),
        "--start", "2027-01-18", "--end", "2027-02-12",
        "--league", str(league), "--season", str(season),
        "--output", str(output_dir), *extra])
    dataset = mf.read_feature_dataset(output_dir)
    manifest = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8"))
    return summary, dataset, manifest


def _rewrite_outcomes(db_path, mutation):
    conn = sqlite3.connect(str(db_path))
    rows = list(conn.execute(
        "SELECT game,player,date,body,known_from FROM appearances "
        "ORDER BY date DESC, game DESC, player DESC"))
    current_rows = []
    for game, player, date_text, body, known_from in rows:
        row = replay.unpack(body)
        current_rows.append((game, player, date_text, row, known_from))
    conn.execute("DELETE FROM appearances")
    for game, player, date_text, row, known_from in current_rows:
        row = copy.deepcopy(row)
        is_target = (str(row.get("player")) == "900001"
                     and str(row.get("date")) == "2027-02-11")
        if mutation == "remove" and is_target:
            continue
        if mutation == "correct" and is_target:
            row["pts"] = 41
            from .test_ml_corrected_dataset import _coherent_scoring_counts
            (row["fgm"], row["fga"], row["fg3m"], row["fg3a"],
             row["ftm"], row["fta"]) = _coherent_scoring_counts(41)
        conn.execute(
            "INSERT INTO appearances"
            "(game, player, date, body, known_from) VALUES (?,?,?,?,?)",
            (game, player, date_text, replay.pack(row), known_from))
    conn.commit()
    conn.close()


class OriginUniverseCliFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture()
        cls.tmp = tempfile.TemporaryDirectory(prefix="b03b-origin-universe-")
        cls.tmp_path = Path(cls.tmp.name)
        cls.db_path = build_fixture_db(
            cls.tmp_path / "fixture.sqlite3", cls.fixture)
        cls.summary, cls.dataset, cls.manifest = build_cli_dataset(
            cls.db_path, cls.tmp_path / "baseline-out")
        cls.cases = cls.dataset["cases"]
        cls.outcomes = cls.dataset["outcomes"]
        cls.case_manifest = cls.dataset["caseManifest"]
        cls.attachment = cls.dataset["outcomeAttachmentManifest"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _case_for(self, player_id, target_date=None, origin=None):
        matches = [
            case for case in self.cases
            if str(case["playerId"]) == str(player_id)
            and (target_date is None
                 or case["targetDate"] == target_date)
            and (origin is None or case["origin"] == origin)]
        return matches

    def test_cli_origin_universe_manifest_hashes_and_contract(self):
        expected = self.fixture["expected"]
        self.assertEqual(self.summary["datasetMode"], "origin_universe")
        self.assertEqual(self.summary["authoritativeCaseCount"],
                         expected["authoritativeCaseCount"])
        self.assertEqual(self.summary["diagnosticCaseCount"], 0)
        self.assertEqual(self.manifest["datasetMode"], "origin_universe")
        self.assertEqual(self.case_manifest["caseManifestVersion"],
                         mr.CANONICAL_CASE_MANIFEST_VERSION)
        self.assertEqual(self.case_manifest["caseUniverseVersion"],
                         mf.CASE_UNIVERSE_VERSION)
        self.assertEqual(self.case_manifest["originUniverseVersion"],
                         mf.CASE_UNIVERSE_VERSION)
        self.assertEqual(self.case_manifest["counts"]["caseCount"],
                         expected["caseCount"])
        self.assertEqual(self.case_manifest["authoritativeCaseCount"],
                         expected["authoritativeCaseCount"])
        self.assertEqual(self.case_manifest["diagnosticCaseCount"],
                         expected["diagnosticCaseCount"])
        self.assertEqual(self.case_manifest["forecastOpportunityCaseCount"],
                         expected["forecastOpportunityCaseCount"])
        for key in ("caseIdsSha256", "membershipSha256"):
            self.assertEqual(self.case_manifest[key], expected[key], key)
        pregame = self.case_manifest["pregameOpportunityMembership"]
        self.assertEqual(pregame["membershipSha256"],
                         expected["pregameMembershipSha256"])
        self.assertEqual(pregame["caseIdsSha256"],
                         expected["caseIdsSha256"])
        self.assertEqual(pregame["inputProvenanceSha256"],
                         expected["pregameInputProvenanceSha256"])
        self.assertEqual(
            self.case_manifest["pregameInputProvenanceSha256"],
            expected["pregameInputProvenanceSha256"])
        self.assertEqual(
            self.case_manifest["splitManifestSha256"],
            self.manifest["immutability"]["generatedManifestSha256"])
        self.assertEqual(
            self.manifest["companionManifests"]["caseManifest"]["file"],
            "case_manifest.json")
        self.assertEqual(
            self.manifest["companionManifests"][
                "outcomeAttachmentManifest"]["file"],
            "outcome_attachment_manifest.json")
        self.assertIn("case_manifest.json", self.summary["files"])
        self.assertIn("outcome_attachment_manifest.json", self.summary["files"])
        self.assertEqual(
            self.attachment["outcomeAttachmentManifestVersion"],
            mr.OUTCOME_ATTACHMENT_MANIFEST_VERSION)
        self.assertEqual(
            self.attachment["outcomeAttachmentManifestSha256"],
            expected["outcomeAttachmentManifestSha256"])
        self.assertEqual(self.attachment["caseMembershipSha256"],
                         pregame["membershipSha256"])
        self.assertEqual(self.attachment["caseIdsSha256"],
                         pregame["caseIdsSha256"])
        self.assertEqual(self.attachment["caseInputProvenanceSha256"],
                         pregame["inputProvenanceSha256"])
        self.assertEqual(self.attachment["caseManifestSha256"],
                         self.case_manifest["caseManifestSha256"])
        self.assertEqual(self.attachment["splitManifestSha256"],
                         self.manifest["immutability"][
                             "generatedManifestSha256"])
        # Canonical hashes recompute from the stored manifest body.
        body = copy.deepcopy(self.case_manifest)
        body["caseManifestSha256"] = None
        body["immutability"]["generatedManifestSha256"] = None
        self.assertEqual(replay.canonical_sha256(body),
                         self.case_manifest["caseManifestSha256"])
        self.assertEqual(
            self.case_manifest["immutability"]["generatedManifestSha256"],
            self.case_manifest["caseManifestSha256"])
        att_body = copy.deepcopy(self.attachment)
        att_body["outcomeAttachmentManifestSha256"] = None
        att_body["caseManifestSha256"] = None
        att_body["splitManifestSha256"] = None
        att_body.pop("generatedAtUtc", None)
        self.assertEqual(replay.canonical_sha256(att_body),
                         self.attachment["outcomeAttachmentManifestSha256"])
        split_body = copy.deepcopy(self.manifest)
        split_body["immutability"]["generatedManifestSha256"] = None
        self.assertEqual(replay.canonical_sha256(split_body),
                         self.manifest["immutability"][
                             "generatedManifestSha256"])
        # Canonical case rows carry pregame membership + input provenance.
        self.assertEqual(len(self.case_manifest["cases"]),
                         expected["caseCount"])
        self.assertEqual(len(pregame["entries"]), expected["caseCount"])
        for row in self.case_manifest["cases"]:
            prov = row["inputProvenance"]
            self.assertTrue(prov["authoritative"])
            self.assertEqual(row["inputProvenanceStatus"],
                             "authoritative_eligible")
            self.assertTrue(row["inputProvenanceAuthoritative"])
            sources = {item["source"] for item in prov["inputs"]}
            self.assertIn("identityRoster", sources)
            self.assertIn("schedule", sources)
            self.assertIn("scoring", sources)
            self.assertEqual(row["caseUniverseStatus"],
                             "authoritative_eligible")
            self.assertTrue(row["caseUniverseEligibleAuthoritative"])
            self.assertTrue(row["caseUniverse"]["forecastOpportunity"])
            self.assertTrue(row["caseUniverse"][
                "authoritativeActivationEligible"])
            self.assertTrue(row["sourceObservations"])
            self.assertEqual(row["sourceObservationDigest"],
                             replay.canonical_sha256(
                                 row["sourceObservations"]))
            self.assertEqual(row["caseSha256"],
                             replay.canonical_sha256({
                                 key: value for key, value in row.items()
                                 if key != "caseSha256"}))
        # Dataset leak audit sees no outcome-only keys on pregame cases.
        audit = mf.audit_feature_dataset(self.dataset)
        self.assertEqual(
            audit["columnLeakAudit"]["casesWithForbiddenOutcomeKeys"], {})
        self.assertEqual(
            audit["columnLeakAudit"]["teamSourceOutcomeIdentityFallbackCases"], 0)
        self.assertEqual(
            audit["columnLeakAudit"][
                "coverageTeamResolutionActualIdentityKeysCases"], 0)
        for case in self.cases:
            for forbidden in ("actualTeam", "actualOpponent", "grading",
                              "gradingByCase", "targetOutcome"):
                self.assertNotIn(forbidden, case)

    def test_cases_follow_origin_known_schedule_and_universe_only(self):
        self.assertEqual(len(self.cases), self.fixture["expected"]["caseCount"])
        # Later traded/called-up players never become forecast opportunities.
        self.assertEqual(self._case_for("900003"), [])
        self.assertEqual(self._case_for("900004"), [])
        # Missing origin roster date has zero cases (later snapshot not used).
        self.assertEqual(
            [case for case in self.cases
             if case["targetDate"] == "2027-01-19"], [])
        report = self.case_manifest["originUniverseReport"]
        self.assertEqual(report["originEnumerationCount"],
                         self.fixture["expected"]["originUniverse"][
                             "originEnumerationCount"])
        self.assertEqual(report["authoritativeOriginCount"],
                         self.fixture["expected"]["originUniverse"][
                             "authoritativeOriginCount"])
        self.assertEqual(report["unknownOrNonAuthoritativeOriginCount"], 3)
        self.assertEqual(report["statusCounts"],
                         self.fixture["expected"]["originUniverse"][
                             "statusCounts"])
        self.assertEqual(report["reasonCounts"],
                         self.fixture["expected"]["originUniverse"][
                             "reasonCounts"])
        missing_roster = [
            record for record in report["origins"]
            if record["targetDate"] == "2027-01-19"]
        self.assertEqual(len(missing_roster), 3)
        for record in missing_roster:
            self.assertEqual(record["status"],
                             "unknown_origin_roster_unavailable")
            self.assertFalse(record["authoritative"])
            self.assertEqual(record["opportunityCount"], 0)
        # Feb 11: origin Feb 4 uses the old schedule revision (G2 on Feb 11),
        # later origins use the Feb 8 revision (G2 moved to Feb 12).
        rev1 = next(rev for rev in self.fixture["scheduleRevisions"]
                    if rev["knownFrom"] == "2027-01-10T00:00:00+00:00")
        rev2 = next(rev for rev in self.fixture["scheduleRevisions"]
                    if rev["knownFrom"] == "2027-02-08T06:00:00+00:00")
        early_g2 = self._case_for(
            "900005", target_date="2027-02-11",
            origin="2027-02-04T12:00:00+00:00")
        self.assertEqual(len(early_g2), 1)
        self.assertEqual(early_g2[0]["gameId"], "0022700202")
        self.assertEqual(early_g2[0]["opponent"], "1610612745")
        self.assertEqual(early_g2[0]["originUniverse"]["scheduleKnownFrom"],
                         rev1["knownFrom"])
        self.assertNotEqual(
            early_g2[0]["originUniverse"]["scheduleRevisionId"],
            rev2["knownFrom"])
        self.assertEqual(
            self._case_for("900005", target_date="2027-02-11",
                           origin="2027-02-08T12:00:00+00:00"), [])
        self.assertEqual(
            self._case_for("900005", target_date="2027-02-11",
                           origin="2027-02-10T12:00:00+00:00"), [])
        # Feb 12: D-7 origin (Feb 5) still saw rev1 (no game); later origins
        # see rev2 and enumerate the rescheduled game.
        self.assertEqual(
            self._case_for("900005", target_date="2027-02-12",
                           origin="2027-02-05T12:00:00+00:00"), [])
        later_g2 = self._case_for(
            "900005", target_date="2027-02-12",
            origin="2027-02-09T12:00:00+00:00")
        self.assertEqual(len(later_g2), 1)
        self.assertEqual(later_g2[0]["originUniverse"]["scheduleKnownFrom"],
                         rev2["knownFrom"])
        # Every case persists origin/universe/schedule revisions and reasons.
        for case in self.cases:
            universe = case["caseUniverse"]
            self.assertEqual(universe["universeVersion"],
                             mf.ORIGIN_UNIVERSE_VERSION)
            self.assertTrue(universe["forecastOpportunity"])
            self.assertTrue(universe["authoritativeActivationEligible"])
            self.assertEqual(universe["universeStatus"], "authoritative")
            self.assertEqual(universe["scheduleStatus"], "authoritative")
            self.assertTrue(universe["universeRevision"].startswith(
                "origin-universe:"))
            self.assertEqual(universe["rosterSnapshotIssuedAt"],
                             self.fixture["snapshot"]["issued"])
            self.assertTrue(universe["scheduleRevisionId"])
            origin_universe = case["originUniverse"]
            self.assertEqual(origin_universe["origin"], case["origin"])
            self.assertEqual(origin_universe["targetDate"],
                             case["targetDate"])
            self.assertEqual(origin_universe["team"], case["team"])
            self.assertEqual(origin_universe["opponent"], case["opponent"])
            self.assertEqual(origin_universe["gameId"], case["gameId"])
            self.assertEqual(origin_universe["playerId"], case["playerId"])
            self.assertLess(
                replay.parse_timestamp(origin_universe["scheduleKnownFrom"]),
                replay.parse_timestamp(case["origin"]))
            prov = case["inputProvenance"]
            self.assertLess(
                replay.parse_timestamp(prov["maxInputAvailability"]),
                replay.parse_timestamp(case["origin"]))

    def test_outcome_attachment_categories_and_eligibility(self):
        expected = self.fixture["expected"]
        counts = self.attachment["counts"]
        self.assertEqual(counts["byAttachmentStatus"],
                         expected["attachmentCounts"]["byAttachmentStatus"])
        self.assertEqual(counts["byResultState"],
                         expected["attachmentCounts"]["byResultState"])
        self.assertEqual(counts["byScoringEvidenceStatus"],
                         expected["attachmentCounts"][
                             "byScoringEvidenceStatus"])
        self.assertEqual(counts["attachmentCount"],
                         expected["attachmentCounts"]["attachmentCount"])
        self.assertEqual(counts["missingOutcomeCases"],
                         expected["attachmentCounts"]["missingOutcomeCases"])
        self.assertEqual(counts["postponedCases"],
                         expected["attachmentCounts"]["postponedCases"])
        self.assertEqual(counts["dnpCases"],
                         expected["attachmentCounts"]["dnpCases"])
        self.assertEqual(counts["injuryStatusZeroCases"],
                         expected["attachmentCounts"]["injuryStatusZeroCases"])
        self.assertEqual(counts["correctedCases"],
                         expected["attachmentCounts"]["correctedCases"])
        self.assertEqual(counts["excludedCases"],
                         expected["attachmentCounts"]["excludedCases"])
        self.assertEqual(counts["playedCases"],
                         expected["attachmentCounts"]["playedCases"])
        self.assertEqual(self.attachment["eligibility"],
                         expected["eligibility"])
        entries = self.attachment["entries"]
        by_case = {entry["caseId"]: entry for entry in entries}
        self.assertEqual(len(by_case), len(self.cases))
        # Scheduled player later played at every origin.
        for entry in entries:
            if entry["playerId"] == "900001":
                self.assertEqual(entry["attachmentStatus"], "played")
                self.assertTrue(entry["pairedPlayedEligible"])
                self.assertTrue(entry["scoringEligible"])
                self.assertTrue(entry["gradingUsable"])
            if entry["playerId"] == "900002":
                self.assertEqual(entry["attachmentStatus"], "dnp")
                self.assertFalse(entry["pairedPlayedEligible"])
                self.assertFalse(entry["scoringEligible"])
                self.assertTrue(entry["outcomePresent"])
            if entry["playerId"] == "900007":
                self.assertEqual(entry["attachmentStatus"], "missing")
                self.assertFalse(entry["outcomePresent"])
                self.assertFalse(entry["pairedPlayedEligible"])
            if entry["playerId"] == "900008":
                self.assertEqual(entry["attachmentStatus"], "excluded")
                self.assertIn("provisional_unverified_discipline",
                              entry["exclusionReasons"])
                self.assertFalse(entry["pairedPlayedEligible"])
            if entry["playerId"] == "900010":
                self.assertEqual(entry["attachmentStatus"], "corrected")
                self.assertTrue(entry["corrected"])
                self.assertTrue(entry["pairedPlayedEligible"])
                self.assertGreaterEqual(entry["correctionTransitionCount"], 1)
            if (entry["playerId"] == "900006"
                    and entry["origin"] == "2027-02-10T12:00:00+00:00"):
                self.assertEqual(entry["attachmentStatus"],
                                 "injury_status_zero")
                self.assertTrue(entry["statusOverride"])
                self.assertTrue(entry["officialStatusZero"])
            if (entry["playerId"] == "900006"
                    and entry["origin"] != "2027-02-10T12:00:00+00:00"):
                self.assertEqual(entry["attachmentStatus"], "dnp")
            if (entry["playerId"] == "900005"
                    and entry["targetDate"] == "2027-02-11"):
                self.assertEqual(entry["attachmentStatus"], "postponed")
                self.assertIn("scheduled_game_rescheduled_after_origin",
                              entry["postponedReasons"])
                self.assertTrue(entry["scheduleChangesAfterOrigin"])
                self.assertFalse(entry["outcomePresent"])
            if (entry["playerId"] == "900005"
                    and entry["targetDate"] == "2027-02-12"):
                self.assertEqual(entry["attachmentStatus"], "played")
                self.assertTrue(entry["pairedPlayedEligible"])
        # Played pairing and other eligibility are reported separately.
        self.assertEqual(self.attachment["eligibility"][
            "pairedPlayedCaseCount"], 8)
        self.assertEqual(self.attachment["eligibility"][
            "pairedPlayedOutcomeCount"], 3)
        self.assertEqual(self.attachment["eligibility"][
            "nonPlayedCaseCount"], 12)
        self.assertEqual(self.attachment["eligibility"][
            "statusOverrideCaseCount"], 1)
        # Out-of-universe observed outcomes are distinguished from unknown.
        unmatched = self.attachment["unmatchedObservedOutcomes"]
        self.assertEqual(unmatched["observedOutcomeCount"],
                         expected["unmatchedObservedOutcomes"][
                             "observedOutcomeCount"])
        self.assertEqual(unmatched["matchedObservedOutcomeCount"], 6)
        self.assertEqual(unmatched["unmatchedObservedOutcomeCount"], 3)
        self.assertEqual(unmatched["classifiedOutOfUniverseCount"], 2)
        self.assertEqual(unmatched["classifiedUnknownCount"], 1)
        self.assertEqual(
            sorted(entry["outcomeId"] for entry in unmatched["entries"]
                   if entry["classification"] == "out_of_universe"),
            expected["outOfUniverseOutcomeIds"])
        self.assertEqual(
            sorted(entry["outcomeId"] for entry in unmatched["entries"]
                   if entry["classification"] == "unknown"),
            expected["unknownObservedOutcomeIds"])
        by_unmatched = {entry["outcomeId"]: entry
                        for entry in unmatched["entries"]}
        self.assertEqual(
            by_unmatched["2027-02-11|0022700201|900003"]["reasons"],
            ["player_not_in_origin_roster_snapshot_or_team_spell_universe"])
        self.assertEqual(
            by_unmatched["2027-02-11|0022700201|900004"]["reasons"],
            ["player_not_matched_to_origin_scheduled_matchup_or_verified_team_spell"])
        self.assertIn("ORIGIN_ROSTER_SNAPSHOT_UNAVAILABLE",
                      by_unmatched["2027-01-19|0022700203|900011"]["reasons"])
        # Origin-universe limitations do not claim retrospective cohort rules.
        self.assertFalse(any(
            "retrospective_matched_played_cohort" in item
            for item in self.attachment["selectionLimitations"]))

    def test_reordering_removing_or_correcting_outcome_rows_preserves_membership(self):
        base_cases = {case["caseId"]: case for case in self.cases}
        base_pregame = self.case_manifest["pregameOpportunityMembership"]
        base_pregame_hash = base_pregame["membershipSha256"]
        base_provenance = base_pregame["inputProvenanceSha256"]
        base_case_ids = self.case_manifest["caseIdsSha256"]
        base_attachment_hash = self.attachment[
            "outcomeAttachmentManifestSha256"]
        results = {}
        for mutation in ("reorder", "remove", "correct"):
            db_copy = self.tmp_path / f"mutated-{mutation}.sqlite3"
            shutil.copyfile(self.db_path, db_copy)
            _rewrite_outcomes(db_copy, mutation)
            summary, dataset, manifest = build_cli_dataset(
                db_copy, self.tmp_path / f"mutated-{mutation}-out")
            results[mutation] = (summary, dataset, manifest)
            dataset_cm = dataset["caseManifest"]
            self.assertEqual(
                dataset_cm["pregameOpportunityMembership"][
                    "membershipSha256"], base_pregame_hash, mutation)
            self.assertEqual(
                dataset_cm["pregameOpportunityMembership"][
                    "inputProvenanceSha256"], base_provenance, mutation)
            self.assertEqual(
                dataset_cm["pregameOpportunityMembership"]["entries"],
                base_pregame["entries"], mutation)
            self.assertEqual(dataset_cm["caseIdsSha256"], base_case_ids,
                             mutation)
            self.assertEqual(dataset["outcomeAttachmentManifest"][
                "caseMembershipSha256"], base_pregame_hash, mutation)
            self.assertEqual(dataset["outcomeAttachmentManifest"][
                "caseIdsSha256"], base_case_ids, mutation)
            mutated_cases = {case["caseId"]: case
                             for case in dataset["cases"]}
            self.assertEqual(set(mutated_cases), set(base_cases), mutation)
            # Pregame case content is frozen; outcome-dependent split cohort
            # weights may differ when an outcome row is removed.
            outcome_dependent_keys = {
                "membershipWeights", "legacyCaseWeight", "caseWeight",
                "correctedCaseWeight", "outcomeWeight",
                "diagnosticCohortWeights",
            }
            for case_id, case in base_cases.items():
                other = mutated_cases[case_id]
                self.assertEqual(
                    {key: value for key, value in case.items()
                     if key not in outcome_dependent_keys},
                    {key: value for key, value in other.items()
                     if key not in outcome_dependent_keys},
                    mutation)
        # Reordering rows changes nothing in the attachment manifest either.
        self.assertEqual(
            results["reorder"][1]["outcomeAttachmentManifest"][
                "outcomeAttachmentManifestSha256"],
            base_attachment_hash)
        # Removing an outcome changes attachment only, not case membership.
        remove_att = results["remove"][1]["outcomeAttachmentManifest"]
        self.assertNotEqual(remove_att["outcomeAttachmentManifestSha256"],
                            base_attachment_hash)
        self.assertEqual(
            remove_att["caseMembershipSha256"], base_pregame_hash)
        self.assertEqual(remove_att["counts"]["byAttachmentStatus"][
            "missing"], 9)
        self.assertEqual(remove_att["counts"]["byAttachmentStatus"][
            "played"], 2)
        self.assertEqual(remove_att["eligibility"][
            "pairedPlayedCaseCount"], 5)
        # Correcting an outcome changes attachment hashes/outcome sha only.
        correct_att = results["correct"][1]["outcomeAttachmentManifest"]
        self.assertNotEqual(correct_att["outcomeAttachmentManifestSha256"],
                            base_attachment_hash)
        self.assertEqual(
            correct_att["caseMembershipSha256"], base_pregame_hash)
        base_900001 = next(
            entry for entry in self.attachment["entries"]
            if entry["playerId"] == "900001"
            and entry["origin"] == "2027-02-04T12:00:00+00:00")
        corrected_900001 = next(
            entry for entry in correct_att["entries"]
            if entry["playerId"] == "900001"
            and entry["origin"] == "2027-02-04T12:00:00+00:00")
        self.assertNotEqual(base_900001["outcomeSha256"],
                            corrected_900001["outcomeSha256"])
        self.assertEqual(corrected_900001["attachmentStatus"], "played")

    def test_retrospective_diagnostic_mode_is_explicit_and_non_authoritative(self):
        for extra in (("--mode", "retrospective_diagnostic"),
                      ("--retrospective-diagnostic",)):
            summary, dataset, manifest = build_cli_dataset(
                self.db_path, self.tmp_path / f"retro-{'-'.join(extra)}",
                extra=extra)
            self.assertEqual(summary["datasetMode"],
                             "retrospective_diagnostic")
            self.assertEqual(summary["authoritativeCaseCount"], 0)
            self.assertEqual(manifest["datasetMode"],
                             "retrospective_diagnostic")
            case_manifest = dataset["caseManifest"]
            attachment = dataset["outcomeAttachmentManifest"]
            self.assertEqual(case_manifest["datasetMode"],
                             "retrospective_diagnostic")
            self.assertTrue(case_manifest["retrospectiveMatchedCohort"])
            self.assertFalse(case_manifest["originUniverseAuthoritative"])
            self.assertEqual(case_manifest["authoritativeCaseCount"], 0)
            self.assertEqual(case_manifest["diagnosticCaseCount"],
                             case_manifest["counts"]["caseCount"])
            self.assertEqual(case_manifest["counts"]["caseCount"], 27)
            self.assertEqual(case_manifest["forecastOpportunityCaseCount"], 0)
            self.assertTrue(any(
                "retrospective_matched_played_cohort" in item
                for item in case_manifest["selectionLimitations"]))
            self.assertEqual(manifest["originUniverse"]["mode"],
                             "retrospective_diagnostic")
            self.assertFalse(manifest["originUniverse"][
                "originUniverseAuthoritative"])
            self.assertEqual(
                attachment["outcomeAttachmentManifestVersion"],
                mr.OUTCOME_ATTACHMENT_MANIFEST_VERSION)
            self.assertEqual(
                attachment["caseMembershipSha256"],
                case_manifest["pregameOpportunityMembership"][
                    "membershipSha256"])
            for case in dataset["cases"]:
                self.assertFalse(case["caseUniverse"]["forecastOpportunity"])
                self.assertTrue(
                    case["caseUniverse"]["retrospectiveMatchedCohort"])
                self.assertEqual(case["originUniverse"]["mode"],
                                 "retrospective_diagnostic")
                self.assertEqual(
                    case["originUniverse"]["universeStatus"],
                    "diagnostic_retrospective_matched_cohort")
        bad = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "build-corrected-features", "--db", str(self.db_path),
             "--start", "2027-01-18", "--end", "2027-02-12",
             "--mode", "origin_universe", "--retrospective-diagnostic",
             "--output", str(self.tmp_path / "conflict-out")],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True, text=True, timeout=120)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("conflicts", bad.stderr)

    def test_missing_sources_saved_db_strict_and_retrospective_zero_authoritative(self):
        db_missing = build_fixture_db(
            self.tmp_path / "missing-sources.sqlite3", self.fixture,
            omit_sources=True)
        strict_summary, strict_dataset, strict_manifest = build_cli_dataset(
            db_missing, self.tmp_path / "missing-strict-out")
        self.assertEqual(strict_summary["datasetMode"], "origin_universe")
        self.assertEqual(strict_summary["authoritativeCaseCount"], 0)
        self.assertEqual(strict_summary["diagnosticCaseCount"], 0)
        self.assertEqual(strict_dataset["cases"], [])
        strict_cm = strict_dataset["caseManifest"]
        strict_att = strict_dataset["outcomeAttachmentManifest"]
        self.assertEqual(strict_cm["counts"]["caseCount"], 0)
        self.assertEqual(strict_cm["authoritativeCaseCount"], 0)
        self.assertFalse(strict_manifest["originUniverse"][
            "originUniverseAuthoritative"])
        self.assertEqual(
            strict_manifest["originUniverse"]["statusCounts"],
            {"unknown_schedule_unavailable": 78})
        self.assertEqual(
            strict_manifest["originUniverse"]["reasonCounts"],
            {"SCHEDULE_UNAVAILABLE_AT_ORIGIN": 78})
        unmatched = strict_att["unmatchedObservedOutcomes"]
        self.assertEqual(unmatched["classifiedOutOfUniverseCount"], 0)
        self.assertEqual(unmatched["classifiedUnknownCount"], 9)
        self.assertEqual(unmatched["unmatchedObservedOutcomeCount"], 9)
        retro_summary, retro_dataset, retro_manifest = build_cli_dataset(
            db_missing, self.tmp_path / "missing-retro-out",
            extra=("--mode", "retrospective_diagnostic"))
        self.assertEqual(retro_summary["datasetMode"],
                         "retrospective_diagnostic")
        self.assertEqual(retro_summary["authoritativeCaseCount"], 0)
        retro_cm = retro_dataset["caseManifest"]
        retro_att = retro_dataset["outcomeAttachmentManifest"]
        self.assertEqual(retro_cm["authoritativeCaseCount"], 0)
        self.assertEqual(retro_cm["diagnosticCaseCount"], 27)
        self.assertEqual(len(retro_dataset["cases"]), 27)
        for case in retro_dataset["cases"]:
            self.assertFalse(case["caseUniverse"]["forecastOpportunity"])
            self.assertTrue(case["caseUniverse"][
                "retrospectiveMatchedCohort"])
        self.assertIn("played", retro_att["counts"]["byAttachmentStatus"])
        self.assertIn("dnp", retro_att["counts"]["byAttachmentStatus"])
        # Existing diagnostic audit subcommand remains explicitly available.
        audit_env = {
            **os.environ, "PYTHONPATH": str(ROOT),
            "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"}
        audit = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "corrected-audit", "--db", str(db_missing),
             "--start", "2027-01-18", "--end", "2027-02-12",
             "--allow-diagnostic-only"],
            cwd=ROOT, env=audit_env, capture_output=True, text=True,
            timeout=180)
        self.assertEqual(audit.returncode, 0, audit.stderr)
        audit_payload = json.loads(audit.stdout)
        self.assertEqual(audit_payload["reportVersion"],
                         "pit-ml-real-data-audit-1")
        self.assertTrue(audit_payload["databaseReadOnly"])


class OriginUniverseEnumerationUnitTest(unittest.TestCase):
    def _base_evidence(self):
        origin = "2027-01-15T12:00:00+00:00"
        return {
            "origin": origin,
            "informationCutoff": origin,
            "knownDateBound": "2027-01-15",
            "histories": {
                "222": [{
                    "player": "222", "game": "0022700001",
                    "date": "2027-01-10", "team": "1610612738",
                    "opponent": "1610612745", "status": "played",
                    "min": 24.0, "starter": True, "fgm": 4, "fga": 8,
                    "fg3m": 1, "fg3a": 2, "ftm": 2, "fta": 2, "oreb": 1,
                    "dreb": 3, "ast": 2, "stl": 1, "blk": 0, "tov": 1,
                    "pf": 2, "tf": 0, "ff": 0,
                    "known_from": "2027-01-11T12:00:00+00:00"}],
            },
            "teamRows": [], "teamHistory": None, "roleEvents": {},
            "injuries": {}, "opportunityFeatures": [],
            "schedule": {
                "available": True, "source": "synthetic_origin_schedule",
                "knownFrom": "2027-01-15T00:00:00+00:00",
                "revisionId": "sched-1", "strictProspective": True,
                "approximations": [],
                "games": [{
                    "gameId": "0022700100", "id": "0022700100",
                    "date": "2027-01-16", "home": "1610612738",
                    "away": "1610612747",
                    "tipoff": "2027-01-16T00:30:00+00:00",
                }],
                "teams": {"1610612738": "BOS", "1610612747": "LAL"},
            },
            "scoring": {"pts": 1.0}, "scoringVersion": "score-test",
            "scoringProvenance": {"source": "synthetic"},
            "approximations": [], "unavailable": [],
            # Roster snapshot has only player 111 (BOS), no 222 entry.
            "peopleAtOrigin": {
                "111": {"team": "BOS", "nbaTeamId": "1610612738"},
            },
            "teamIdByAbbr": {"BOS": "1610612738", "LAL": "1610612747"},
            "teamAbbrById": {"1610612738": "BOS", "1610612747": "LAL"},
            "teamDomain": ["1610612738", "1610612747"],
            "sources": {
                "identity": {
                    "snapshotIssuedAt": "2027-01-14T00:00:00+00:00",
                    "knownAtOrigin": True, "strictPointInTime": True,
                },
            },
        }

    def test_team_spell_candidate_without_snapshot_row_is_in_universe(self):
        evidence = self._base_evidence()
        enumeration = mf.enumerate_origin_universe(
            evidence, target_date="2027-01-16")
        self.assertTrue(enumeration["authoritative"])
        players = {item["player"]: item
                   for item in enumeration["opportunities"]}
        self.assertIn("222", players)
        self.assertTrue(players["222"]["membershipVerified"])
        self.assertIn("origin_team_spell",
                      players["222"]["universeSource"])
        self.assertTrue(players["222"]["forecastOpportunity"])
        # Snapshot-only player has provisional identity: in the diagnostic
        # universe but not yet an authoritative forecast opportunity.
        self.assertIn("111", players)
        self.assertFalse(players["111"]["membershipVerified"])
        self.assertEqual(players["111"]["universeStatus"],
                         "unverified_identity")
        self.assertFalse(players["111"]["forecastOpportunity"])
        self.assertEqual(
            sorted(item["player"] for item in
                   mf.origin_known_player_game_targets(
                       evidence, target_date="2027-01-16")),
            ["111", "222"])

    def test_missing_roster_and_non_authoritative_schedule_are_explicit_unknown(self):
        evidence = self._base_evidence()
        evidence["peopleAtOrigin"] = {}
        missing_roster = mf.enumerate_origin_universe(
            evidence, target_date="2027-01-16")
        self.assertFalse(missing_roster["authoritative"])
        self.assertEqual(missing_roster["status"],
                         "unknown_origin_roster_unavailable")
        self.assertEqual(missing_roster["opportunities"], [])
        self.assertIn("ORIGIN_ROSTER_SNAPSHOT_UNAVAILABLE",
                      missing_roster["reasons"])
        self.assertEqual(
            mf.origin_known_player_game_targets(
                evidence, target_date="2027-01-16"), [])
        # A legacy saved schedule fetched after origin never becomes an
        # authoritative universe or is backfilled from later data.
        legacy_evidence = self._base_evidence()
        legacy_evidence["schedule"] = {
            **legacy_evidence["schedule"],
            "source": "legacy_saved_schedule",
            "strictProspective": False,
            "approximations": [
                "SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE"],
        }
        legacy = mf.enumerate_origin_universe(
            legacy_evidence, target_date="2027-01-16")
        self.assertFalse(legacy["authoritative"])
        self.assertEqual(
            legacy["status"],
            "diagnostic_retrospective_schedule_non_authoritative")
        self.assertEqual(legacy["opportunities"], [])
        self.assertIn("ORIGIN_SCHEDULE_NON_AUTHORITATIVE",
                      legacy["reasons"])
        self.assertEqual(
            mf.origin_known_player_game_targets(
                legacy_evidence, target_date="2027-01-16"), [])

    def test_no_scheduled_games_is_authoritative_empty_even_without_roster(self):
        evidence = self._base_evidence()
        evidence["peopleAtOrigin"] = {}
        enumeration = mf.enumerate_origin_universe(
            evidence, target_date="2027-01-17")
        self.assertTrue(enumeration["authoritative"])
        self.assertEqual(enumeration["status"],
                         "authoritative_no_scheduled_games")
        self.assertEqual(enumeration["opportunities"], [])
        self.assertIn("NO_SCHEDULED_GAME_ON_TARGET_DATE",
                      enumeration["reasons"])


if __name__ == "__main__":
    unittest.main()
