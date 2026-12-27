"""C04 acceptance tests: weekly release-gate source binding.

All databases, events and exports created here are synthetic temporary
contract fixtures.  They exercise structural resolution only and never count
as real predictive evidence or model activation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from . import final_coverage, lock_in, ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_replay as mr, model, service, weekly_gate as wg
from .service import connect, pack

STAMP = "2026-12-10T10:00:00+00:00"
DECISION_AT = "2026-12-10T12:00:00+00:00"
TIP1 = "2026-12-12T23:00:00+00:00"
TIP2 = "2026-12-13T23:00:00+00:00"
DEADLINE = "2026-12-12T22:00:00+00:00"
EVAL_CUTOFF = "2026-12-15T00:00:00+00:00"
GRADE_CUTOFF = "2026-12-14T12:00:00+00:00"
CALENDAR = {
    "revisionId": "cal-c04-1",
    "verified": True,
    "knownFrom": STAMP,
    "source": "sleeper_matchup_calendar",
    "sourceVersion": "c04-cal-1",
    "sourceHash": "c" * 64,
    "weekOrder": [8],
    "boundaries": [{
        "week": 8,
        "startAt": "2026-12-07T00:00:00+00:00",
        "endAt": "2026-12-14T00:00:00+00:00",
    }],
}
DEFAULT_GAMES = (
    {"gameId": "g1", "tipoff": TIP1, "date": "2026-12-12", "week": 8,
     "baselineDraws": [10, 20, 20, 30], "candidateDraws": [30, 30, 30, 30],
     "pts": 25, "known": "2026-12-13T06:00:00+00:00"},
    {"gameId": "g2", "tipoff": TIP2, "date": "2026-12-13", "week": 8,
     "baselineDraws": [20, 40], "candidateDraws": [30, 30],
     "pts": 10, "known": "2026-12-14T06:00:00+00:00"},
)


def _played_row(game, opts):
    points = opts.get("pts", game.get("pts", 10))
    return {
        "game": game["gameId"], "player": opts.get("player", "p1"),
        "date": game["date"], "team": "DEN", "opponent": "LAL",
        "status": "played", "statusSource": "nba_final_box", "statusRaw": "1",
        "min": 30.0, "pts": points, "fgm": points // 2, "fga": max(15, points // 2 + 5),
        "fg3m": 0, "fg3a": 5, "ftm": points % 2, "fta": 5,
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0,
        "tov": 1, "pf": 2, "tf": 0, "ff": 0, "disciplineVerified": True,
    }


def _dnp_row(game, opts):
    return {
        "game": game["gameId"], "player": opts.get("player", "p1"),
        "date": game["date"], "team": "DEN", "status": "OUT", "min": 0,
    }


def _sql(db_path, sql, args=()):
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def make_fixture(tmp, *, games=None, players=("p1",), deadline=DEADLINE,
                 include_calendar=True, calendar=None,
                 scoring_weights=None, scoring_version="s1",
                 decision_at=DECISION_AT, record_now=DECISION_AT,
                 score_to_beat=20.0, week=8, evidence_kind="synthetic_fixture",
                 candidate_rows=None, candidate_export_overrides=None,
                 manifest_overrides=None, event_overrides=None,
                 row_hashes=False, fixture_markers=True,
                 record_kwargs=None, extra_events=None):
    """Create a temporary synthetic canonical source store + manifest."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    db_path = tmp / "c04-source.sqlite3"
    db = connect(db_path)
    weights = dict(scoring_weights or {"pts": 1.0})
    games = [dict(item) for item in (games or DEFAULT_GAMES)]
    snapshot = {
        "leagueId": "1", "rosterId": "7", "issuedAt": STAMP,
        "modelVersion": "m1", "scoringVersion": scoring_version,
        "scoringWeights": weights, "scheduleVersion": "sched-1",
        "season": "2026", "roster": [],
        "forecasts": {},
    }
    if include_calendar:
        snapshot["scheduleCalendar"] = copy.deepcopy(
            calendar if calendar is not None else CALENDAR)
    for player in players:
        snapshot["roster"].append({"playerId": player})
        snapshot["forecasts"][player] = []
        for index, game in enumerate(games):
            snapshot["forecasts"][player].append({
                "gameId": game["gameId"],
                "date": game["date"],
                "week": int(game.get("week", week)),
                "tipoff": game["tipoff"],
                "forecastBasis": "assumes_playing",
                "forecastId": game.get("forecastId", f"f-{player}-{game['gameId']}"),
                "issuedAt": STAMP,
                "_draws": list(game["baselineDraws"]),
                **({"scheduleCalendar": copy.deepcopy(calendar)}
                   if False else {}),
            })
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
               ("1", "7", STAMP, pack(snapshot)))
    db.commit()
    decisions = []
    for player in players:
        kwargs = {
            "league": "1", "roster": "7", "player": player, "week": week,
            "decision_at": decision_at, "score_to_beat": score_to_beat,
            "game_ids": ",".join(game["gameId"] for game in games),
            "deadline": deadline, "forecast_issued_at": STAMP,
            "action": "lock", "eligibility_source": "sleeper_verified",
            "now": record_now,
        }
        if record_kwargs:
            kwargs.update(record_kwargs)
        decisions.append(lock_in.record(db, **kwargs))
        for game in games:
            opts = dict(game)
            opts["player"] = player
            if game.get("appearance") == "dnp":
                row = _dnp_row(game, opts)
            elif game.get("appearance") == "missing":
                continue
            else:
                if "appearancePts" in game:
                    opts["pts"] = game["appearancePts"]
                row = _played_row(game, opts)
            service._save_appearances(
                db, [row],
                game.get("known", "2026-12-13T06:00:00+00:00"))
    db.commit()
    db.close()
    primary_player = players[0]
    rows = []
    if candidate_rows is None:
        for decision in decisions:
            player = decision["playerId"]
            for game in games:
                rows.append({
                    "decisionId": decision["decisionId"],
                    "gameId": game["gameId"], "playerId": player,
                    "leagueId": "1", "rosterId": "7", "season": "2026",
                    "week": int(game.get("week", week)),
                    "forecastId": f"cand-{player}-{game['gameId']}",
                    "issuedAt": "2026-12-10T11:00:00+00:00",
                    "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
                    "candidateId": "cand-c04", "candidateVersion": "v1",
                    "artifactSha256": "b" * 64,
                    "scoringVersion": scoring_version,
                    "scoringWeights": dict(weights),
                    "tipoff": game["tipoff"],
                    "pathModelVersion": "weekly-lockin-independent-2",
                    "draws": list(game["candidateDraws"]),
                })
    else:
        rows = copy.deepcopy(candidate_rows)
    export = {
        "forecastVersion": wg.WEEKLY_CANDIDATE_FORECAST_EXPORT_VERSION,
        "candidateId": "cand-c04", "candidateVersion": "v1",
        "artifactSha256": "b" * 64,
        "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
        "scoringVersion": scoring_version,
        "scoringWeights": dict(weights),
        "rows": rows,
    }
    if candidate_export_overrides:
        export.update(copy.deepcopy(candidate_export_overrides))
    events = []
    for decision in decisions:
        event = {
            "referenceId": f"ref-{decision['decisionId']}",
            "decisionId": decision["decisionId"],
            "evidenceRevision": 1,
        }
        if event_overrides:
            event.update(copy.deepcopy(event_overrides))
        events.append(event)
    events.extend(copy.deepcopy(extra_events or []))
    manifest = {
        "manifestVersion": wg.WEEKLY_REFERENCE_MANIFEST_VERSION,
        "contractVersion": wg.WEEKLY_GATE_CONTRACT_VERSION,
        "evidenceKind": evidence_kind,
        "evaluationCutoff": EVAL_CUTOFF,
        "gradeCutoff": GRADE_CUTOFF,
        "sourceStore": {
            "kind": "sqlite_read_only", "path": str(db_path),
            "sha256": hashlib.sha256(db_path.read_bytes()).hexdigest(),
        },
        "candidate": {
            "candidateId": "cand-c04", "candidateVersion": "v1",
            "artifactSha256": "b" * 64,
            "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
            "forecastExport": export,
            "forecastExportSha256": wg.sha256_canonical(export),
            "scoringVersion": scoring_version,
            "pathModelVersion": "weekly-lockin-independent-2",
            "protocol": "paired_pretip_as_issued",
        },
        "events": events,
    }
    if fixture_markers:
        manifest["contractFixtureOnly"] = True
        manifest["syntheticOnly"] = True
        manifest["provenance"] = {"contractFixtureOnly": True}
    if manifest_overrides:
        manifest.update(copy.deepcopy(manifest_overrides))
    fixture = {
        "tmp": tmp, "dbPath": db_path, "snapshot": snapshot,
        "decisions": decisions, "primaryDecision": decisions[0],
        "games": games, "candidateExport": export, "manifest": manifest,
        "weights": weights,
    }
    fixture["refresh_row_hashes"] = lambda: _refresh_row_hashes(fixture)
    if row_hashes:
        _refresh_row_hashes(fixture)
    return fixture


def _refresh_fixture(fixture, *, update_hash=True, update_export_hash=True):
    db_path = Path(fixture["dbPath"])
    manifest = fixture["manifest"]
    if update_hash:
        manifest["sourceStore"]["sha256"] = hashlib.sha256(
            db_path.read_bytes()).hexdigest()
    if update_export_hash:
        manifest["candidate"]["forecastExport"] = fixture["candidateExport"]
        manifest["candidate"]["forecastExportSha256"] = wg.sha256_canonical(
            fixture["candidateExport"])
    return manifest


def _refresh_row_hashes(fixture):
    manifest = fixture["manifest"]
    _refresh_fixture(fixture)
    resolution = wg.resolve_reference_manifest(
        manifest, evidence_kind="synthetic_fixture",
        base_dir=fixture["tmp"])
    row_hashes = {}
    for event in resolution.get("canonicalEvents") or []:
        binding = event["canonicalBinding"]
        decision_id = event["decisionId"]
        row_hashes[f"decision:{decision_id}"] = binding["decisionRowSha256"]
        row_hashes[
            f"evidence:{decision_id}:{binding['evidenceRevision']}"] = (
                binding["evidenceRowSha256"])
        row_hashes[
            f"snapshot:1:7:{binding['baselineForecast']['snapshot']['issuedAt']}"
        ] = binding["baselineForecast"]["snapshotSha256"]
        row_hashes[f"gradePayload:{decision_id}"] = binding["grade"][
            "payloadSha256"]
        for gid, row_sha in binding["candidateForecast"]["rowHashes"].items():
            row_hashes[f"candidateForecast:{decision_id}:{gid}"] = row_sha
    manifest["sourceStore"]["rowHashes"] = row_hashes
    fixture["rowHashes"] = row_hashes
    return row_hashes


def _evaluate(fixture, *, evidence_kind="synthetic_fixture", manifest=None):
    return wg.evaluate_reference_manifest(
        manifest if manifest is not None else fixture["manifest"],
        evidence_kind=evidence_kind, base_dir=fixture["tmp"])


def _rejected_reasons(result):
    reasons = []
    for item in result.get("rejected") or []:
        reasons.extend(item.get("reasons") or [])
    return reasons


def _fictional_events():
    digest = "a" * 64
    rows = (
        ("li-w8", 8, 25.0, 20.0, 0.8, 0.5),
        ("li-w9", 9, 20.0, 20.0, 0.1, 0.5),
        ("li-w10", 10, 18.0, 15.5, 0.75, 0.4),
    )
    events = []
    for i, (decision_id, week, actual, beat, prob, base_prob) in enumerate(rows):
        events.append({
            "decisionId": decision_id, "evidenceKind": "real",
            "evidenceType": "saved_lock_in_decision",
            "verificationStatus": "independently_verified",
            "evidenceClass": "independently_verified_contemporaneous",
            "authoritativeVerified": True, "prospectiveEligible": True,
            "authoritativeProspectiveEligible": True,
            "prospectiveBlockers": [], "excludedFromEvidence": False,
            "source": "trusted_retained_provider_artifact",
            "sourceEvidenceId": f"provider-record-{i}-{digest[:8]}",
            "contentSha256": digest, "payloadHash": digest,
            "verificationMethod": "trusted_retained_provider_artifact_sha256",
            "decisionAt": "2026-12-19T18:00:00+00:00",
            "observedAt": "2026-12-19T18:00:05+00:00",
            "deadline": "2026-12-20T13:00:00+00:00",
            "season": "2026", "week": week, "periodVerified": True,
            "weekAssignmentVerified": True, "groupKey": f"group-{i}",
            "savedEligibleGameIds": [f"g{i}a", f"g{i}b"],
            "gradedGameIds": [f"g{i}a", f"g{i}b"], "gameSetVerified": True,
            "scoreToBeat": beat, "actualWeeklyBest": actual,
            "verifiedFinal": True, "gradeStatus": "graded",
            "gradingEvidence": {
                "finalVerified": True, "completionVerified": True,
                "gradeStatus": "graded", "resultRevisionId": f"grade-rev-{i}"},
            "resultRevisionId": f"grade-rev-{i}",
            "pBeatsScoreIfPlaysSelectedGames": prob,
            "baselinePBeatsScoreIfPlaysSelectedGames": base_prob,
            "pathModelVersion": "weekly-lockin-independent-2",
        })
    return events


class C04WeeklyGateBindingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_audit_fictional_three_events_real_mode_rejected(self):
        events = _fictional_events()
        result = a10b.evaluate_weekly_lock_in_events(
            events, evidence_kind="real")
        self.assertFalse(result["evaluated"])
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["verifiedProspectiveEvidence"])
        self.assertFalse(result.get("activationAllowed", False))
        self.assertEqual(result["usableSavedEvents"], 0)
        self.assertEqual(result["realEvidenceBlocker"],
                         "weekly_reference_manifest_required")
        self.assertEqual(len(result["rejected"]), 3)
        self.assertEqual(result["status"],
                         "pending_unverifiable_saved_weekly_lock_in_events")
        without_deadline = copy.deepcopy(events)
        for event in without_deadline:
            event.pop("deadline", None)
        deleted = a10b.evaluate_weekly_lock_in_events(
            without_deadline, evidence_kind="real")
        self.assertEqual(deleted["usableSavedEvents"], 0)
        self.assertFalse(deleted["fullEvidencePass"])
        self.assertEqual(deleted["rejected"], result["rejected"])
        # Explicitly fixture-marked fictional events raise C02 conflict.
        marked = copy.deepcopy(events)
        marked[0]["contractFixtureOnly"] = True
        marked[1]["source"] = "synthetic_fixture_builder"
        with self.assertRaises(ValueError) as ctx:
            a10b.evaluate_weekly_lock_in_events(marked, evidence_kind="real")
        self.assertIn("synthetic_real_evidence_conflict", str(ctx.exception))
        self.assertIn("synthetic/fixture", str(ctx.exception))
        diagnostic = a10b.evaluate_weekly_lock_in_events(
            marked, evidence_kind="synthetic_fixture")
        self.assertFalse(diagnostic["fullEvidencePass"])
        self.assertFalse(diagnostic["activationAllowed"])
        self.assertFalse(diagnostic["verifiedProspectiveEvidence"])
        self.assertFalse(
            diagnostic["evidenceDisposition"]["authoritativeEligible"])

    def test_canonical_diagnostic_arithmetic_and_real_blockers(self):
        fixture = make_fixture(self.tmp)
        resolution = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=self.tmp)
        self.assertEqual(resolution["usableEvents"], 1)
        self.assertEqual(resolution["rejected"], [])
        self.assertFalse(resolution["realEvidenceBound"])
        self.assertFalse(resolution["authoritativeEligible"])
        self.assertEqual(resolution["sourceStore"]["readOnly"], True)
        self.assertEqual(resolution["sourceStore"]["queryOnly"], True)
        event = resolution["canonicalEvents"][0]
        binding = event["canonicalBinding"]
        self.assertAlmostEqual(
            event["baselinePBeatsScoreIfPlaysSelectedGames"], 0.625)
        self.assertAlmostEqual(
            event["pBeatsScoreIfPlaysSelectedGames"], 1.0)
        self.assertEqual(event["actualWeeklyBest"], 25.0)
        self.assertTrue(binding["grade"]["beat"])
        self.assertTrue(binding["period"]["verified"])
        self.assertIn("decisionRowSha256", binding)
        self.assertIn("evidenceRowSha256", binding)
        self.assertTrue(any(
            key.startswith("snapshot:") for key in binding["sourceRows"]))
        self.assertTrue(binding["baselineForecast"]["drawsSha256"])
        self.assertTrue(binding["candidateForecast"]["drawsSha256"])
        self.assertTrue(binding["grade"]["payloadSha256"])
        self.assertIsInstance(binding["linkedEvidenceRecords"], list)
        result = _evaluate(fixture)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        self.assertEqual(result["status"], "evaluated_passed")
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["verifiedProspectiveEvidence"])
        self.assertFalse(result["realEvidenceBound"])
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticOnly"])
        self.assertAlmostEqual(
            result["metrics"]["observedStrictBeatRate"], 1.0)
        self.assertAlmostEqual(result["metrics"]["meanBrier"], 0.0)
        self.assertAlmostEqual(result["metrics"]["baselineMeanBrier"],
                               0.140625)
        self.assertEqual(result["binding"]["resolvedBy"],
                         "weekly_gate.resolve_reference_manifest")
        self.assertEqual(result["binding"]["eventCount"], 1)
        self.assertTrue(result["binding"]["canonicalEventSetSha256"])
        validation = wg.validate_weekly_gate_summary(result)
        self.assertFalse(validation["realFullPass"])
        # The same synthetic manifest in real mode is rejected by C02.
        with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
            wg.resolve_reference_manifest(
                fixture["manifest"], evidence_kind="real", base_dir=self.tmp)
        self.assertEqual(ctx.exception.code, wg.CONFLICT_CODE)
        # Even without fixture markers, real mode cannot pass without the
        # integrated C03/C05/C09 evidence contracts.
        unmarked = copy.deepcopy(fixture["manifest"])
        for key in ("contractFixtureOnly", "syntheticOnly", "provenance"):
            unmarked.pop(key, None)
        unmarked["evidenceKind"] = "real"
        real_result = wg.evaluate_reference_manifest(
            unmarked, evidence_kind="real", base_dir=self.tmp)
        self.assertFalse(real_result["fullEvidencePass"])
        self.assertFalse(real_result["realEvidenceBound"])
        self.assertFalse(real_result["authoritativeEligible"])
        self.assertEqual(real_result["usableSavedEvents"], 0)
        reasons = _rejected_reasons(real_result)
        self.assertTrue(any(
            reason in reasons for reason in (
                "legacy_or_unverified_decision_evidence_contract",
                "c03_verification_contract_not_integrated_or_legacy",
                "verification_status_not_independently_verified")), reasons)

    def test_missing_deadline_tipoff_and_corrupted_deadline_rejected(self):
        fixture = make_fixture(self.tmp / "no-deadline", deadline=None)
        # No explicit deadline, but valid saved game tipoffs derive the cutoff
        # exactly as the existing strict Lock-In semantics.
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertEqual(res["usableEvents"], 1)
        timing = res["canonicalEvents"][0]["canonicalBinding"]["timing"]
        self.assertEqual(timing["deadlineBasis"], "earliest_verified_game_tipoff")
        # Remove all tipoffs as well -> explicit rejection.
        _sql(fixture["dbPath"],
             "UPDATE lock_in_decisions SET game_inputs=? WHERE decision_id=?",
             (json.dumps([{"gameId": "g1"}, {"gameId": "g2"}]),
              fixture["primaryDecision"]["decisionId"]))
        _refresh_fixture(fixture)
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        reasons = [reason for item in res["rejected"]
                   for reason in item.get("reasons") or []]
        self.assertIn("missing_verified_deadline_or_tipoff", reasons)
        # Removing the recorded deadline while evidence still claims one is an
        # evidence/decision mismatch and rejected.
        fixture_mismatch = make_fixture(self.tmp / "deadline-removed")
        _sql(fixture_mismatch["dbPath"],
             "UPDATE lock_in_decisions SET deadline=NULL WHERE decision_id=?",
             (fixture_mismatch["primaryDecision"]["decisionId"],))
        _refresh_fixture(fixture_mismatch)
        res_m = wg.resolve_reference_manifest(
            fixture_mismatch["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture_mismatch["tmp"])
        self.assertEqual(res_m["usableEvents"], 0)
        self.assertIn("evidence_deadline_mismatch",
                      [reason for item in res_m["rejected"]
                       for reason in item.get("reasons") or []])
        # Corrupted deadline string in both decision and immutable evidence.
        fixture2 = make_fixture(self.tmp / "corrupt")
        conn = sqlite3.connect(fixture2["dbPath"])
        conn.execute(
            "UPDATE lock_in_decisions SET deadline=? WHERE decision_id=?",
            ("not-a-timestamp", fixture2["primaryDecision"]["decisionId"]))
        row = conn.execute(
            "SELECT evidence_revision, payload FROM lock_in_decision_evidence "
            "WHERE decision_id=? ORDER BY evidence_revision DESC LIMIT 1",
            (fixture2["primaryDecision"]["decisionId"],)).fetchone()
        payload = json.loads(row[1])
        payload.setdefault("claimed", {})["deadline"] = "not-a-timestamp"
        conn.execute(
            "UPDATE lock_in_decision_evidence SET payload=? WHERE decision_id=? "
            "AND evidence_revision=?",
            (json.dumps(payload), fixture2["primaryDecision"]["decisionId"],
             row[0]))
        conn.commit()
        conn.close()
        _refresh_fixture(fixture2)
        res2 = wg.resolve_reference_manifest(
            fixture2["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture2["tmp"])
        self.assertEqual(res2["usableEvents"], 0)
        reasons2 = [reason for item in res2["rejected"]
                    for reason in item.get("reasons") or []]
        self.assertIn("corrupted_deadline_timestamp", reasons2)

    def test_false_digest_record_id_forecast_id_and_row_hash_rejected(self):
        fixture = make_fixture(self.tmp)
        # False evidence revision id.
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["evidenceRevisionId"] = "false-rev-id"
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertEqual(res["usableEvents"], 0)
        reasons = [r for item in res["rejected"] for r in item.get("reasons") or []]
        self.assertIn("evidence_revision_id_mismatch", reasons)
        # False source record id.
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["sourceRecordId"] = "missing-record-999"
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertIn("declared_source_record_id_mismatch",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # False baseline forecast ID claim.
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["baselineForecastRef"] = {
            "forecastIds": {"g1": "wrong-forecast-id"}}
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertIn("declared_baseline_forecast_id_mismatch:g1",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # False candidate forecast ID claim.
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["candidateForecastRef"] = {
            "forecastIds": {"g1": "wrong-candidate-forecast"}}
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertIn("declared_candidate_forecast_id_mismatch:g1",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Digest-shaped but wrong source row hash clears canonical events.
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["sourceStore"]["rowHashes"] = {
            f"decision:{fixture['primaryDecision']['decisionId']}": "d" * 64}
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertEqual(res["usableEvents"], 0)
        self.assertTrue(any(
            r.startswith("source_row_hash_mismatch:decision:")
            for item in res["rejected"] for r in item.get("reasons") or []))
        # Wrong frozen source store hash is an explicit manifest rejection.
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["sourceStore"]["sha256"] = "e" * 64
        rejected = wg.evaluate_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertFalse(rejected["fullEvidencePass"])
        self.assertFalse(rejected["evaluated"])
        self.assertEqual(rejected["usableSavedEvents"], 0)
        self.assertIn("WEEKLY_GATE_SOURCE_STORE_HASH_MISMATCH",
                      rejected["realEvidenceBlocker"])

    def test_supplied_probability_and_actual_never_replace_derivation(self):
        # Candidate supplied probability contradicted by exact draws.
        rows = []
        for game, draws in (("g1", [30, 30, 30, 30]), ("g2", [30, 30])):
            rows.append({
                "decisionId": "PLACEHOLDER", "gameId": game,
                "playerId": "p1", "leagueId": "1", "rosterId": "7",
                "season": "2026", "week": 8,
                "forecastId": f"cand-p1-{game}",
                "issuedAt": "2026-12-10T11:00:00+00:00",
                "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
                "candidateId": "cand-c04", "candidateVersion": "v1",
                "artifactSha256": "b" * 64, "scoringVersion": "s1",
                "scoringWeights": {"pts": 1.0},
                "tipoff": TIP1 if game == "g1" else TIP2,
                "pathModelVersion": "weekly-lockin-independent-2",
                "draws": draws,
                "pBeatsScoreIfPlaysSelectedGames": 0.0,
            })
        base = make_fixture(self.tmp / "template")
        for row in rows:
            row["decisionId"] = base["primaryDecision"]["decisionId"]
        fixture = make_fixture(self.tmp / "bad_prob", candidate_rows=rows)
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        self.assertIn("candidate_supplied_probability_derivation_mismatch",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Tampered expected candidate probability / actual in manifest event.
        fixture = make_fixture(self.tmp / "expected")
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["expected"] = {
            "candidatePBeatsScoreIfPlaysSelectedGames": 0.0,
            "baselinePBeatsScoreIfPlaysSelectedGames": 0.625,
        }
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=fixture["tmp"])
        reasons = [r for item in res["rejected"] for r in item.get("reasons") or []]
        self.assertIn("supplied_value_mismatch:candidateProbability", reasons)
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["expected"] = {"actualWeeklyBest": 99.0}
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=fixture["tmp"])
        self.assertIn("supplied_value_mismatch:actualWeeklyBest",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Raw outcome/probability fields on a manifest event are not proof.
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["pBeatsScoreIfPlaysSelectedGames"] = 0.0
        fake = wg.evaluate_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=fixture["tmp"])
        self.assertFalse(fake["fullEvidencePass"])
        self.assertEqual(fake["usableSavedEvents"], 0)
        self.assertEqual(fake["realEvidenceBlocker"],
                         "WEEKLY_GATE_RAW_EVENT_FIELDS_NOT_ALLOWED")

    def test_arbitrary_odds_changed_outcome_and_revision_mismatch(self):
        fixture = make_fixture(self.tmp)
        evidence = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])["canonicalEvents"][0]["canonicalBinding"]
        old_grade_revision = evidence["grade"]["resultIdentity"]
        old_actual = evidence["grade"]["realizedBestFpts"]
        # Arbitrary caller-modified saved baseline odds in source row.
        conn = sqlite3.connect(fixture["dbPath"])
        odds = json.loads(conn.execute(
            "SELECT odds FROM lock_in_decisions WHERE decision_id=?",
            (fixture["primaryDecision"]["decisionId"],)).fetchone()[0])
        odds["pBeatsScoreIfPlaysSelectedGames"] = 0.01
        conn.execute(
            "UPDATE lock_in_decisions SET odds=? WHERE decision_id=?",
            (json.dumps(odds), fixture["primaryDecision"]["decisionId"]))
        conn.commit()
        conn.close()
        _refresh_fixture(fixture)
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        self.assertIn("baseline_saved_probability_derivation_mismatch",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Changed verified final outcome changes result identity and actual.
        fixture = make_fixture(self.tmp / "outcome")
        conn = sqlite3.connect(fixture["dbPath"])
        # Add a new appearance revision known before grade cutoff.
        changed_row = _played_row(
            {"gameId": "g1", "date": "2026-12-12"}, {"pts": 15})
        self.assertEqual(changed_row["pts"], 15)
        self.assertEqual(changed_row["pts"],
                         2 * changed_row["fgm"] + changed_row["fg3m"]
                         + changed_row["ftm"])
        service._save_appearances(
            conn, [changed_row], "2026-12-14T06:00:00+00:00")
        conn.commit()
        conn.close()
        _refresh_fixture(fixture)
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["gradeRevisionId"] = old_grade_revision
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        self.assertIn("grade_revision_mismatch",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["expected"] = {"actualWeeklyBest": old_actual}
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertIn("supplied_value_mismatch:actualWeeklyBest",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])

    def test_game_set_missing_pretip_forecast_scoring_threshold_and_time(self):
        fixture = make_fixture(self.tmp)
        decision_id = fixture["primaryDecision"]["decisionId"]
        # Missing candidate game row leaves gate pending (no comparable forecast).
        compact = make_fixture(
            self.tmp / "compact", candidate_rows=[
                {"decisionId": decision_id, "gameId": "g1", "playerId": "p1",
                 "leagueId": "1", "rosterId": "7", "season": "2026", "week": 8,
                 "forecastId": "cand-p1-g1",
                 "issuedAt": "2026-12-10T11:00:00+00:00",
                 "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
                 "candidateId": "cand-c04", "candidateVersion": "v1",
                 "artifactSha256": "b" * 64, "scoringVersion": "s1",
                 "scoringWeights": {"pts": 1.0}, "tipoff": TIP1,
                 "pathModelVersion": "weekly-lockin-independent-2",
                 "draws": [30, 30]}])
        res = wg.resolve_reference_manifest(
            compact["manifest"], evidence_kind="synthetic_fixture",
            base_dir=compact["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        self.assertIn("missing_comparable_candidate_forecast",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Extra candidate game row / game-set mismatch.
        rows = copy.deepcopy(fixture["candidateExport"]["rows"])
        extra = copy.deepcopy(rows[0])
        extra["gameId"] = "g3"
        extra["forecastId"] = "cand-p1-g3"
        rows.append(extra)
        fixture_extra = make_fixture(self.tmp / "extra", candidate_rows=rows)
        res = wg.resolve_reference_manifest(
            fixture_extra["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture_extra["tmp"])
        self.assertIn("candidate_forecast_game_set_mismatch",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Candidate forecast issued after decision origin is not pre-tip saved.
        rows = copy.deepcopy(fixture["candidateExport"]["rows"])
        for row in rows:
            row["issuedAt"] = "2026-12-10T12:30:00+00:00"
        fixture_late = make_fixture(self.tmp / "late", candidate_rows=rows)
        res = wg.resolve_reference_manifest(
            fixture_late["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture_late["tmp"])
        self.assertIn("candidate_forecast_after_decision_origin",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Wrong scoring weights/version.
        rows = copy.deepcopy(fixture["candidateExport"]["rows"])
        for row in rows:
            row["scoringWeights"] = {"pts": 2.0}
        fixture_score = make_fixture(
            self.tmp / "score", candidate_rows=rows,
            candidate_export_overrides={"scoringWeights": {"pts": 1.0}})
        res = wg.resolve_reference_manifest(
            fixture_score["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture_score["tmp"])
        self.assertIn("candidate_vs_decision_scoring_weights_mismatch",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Wrong threshold claim in saved decision odds.
        conn = sqlite3.connect(fixture["dbPath"])
        odds = json.loads(conn.execute(
            "SELECT odds FROM lock_in_decisions WHERE decision_id=?",
            (decision_id,)).fetchone()[0])
        odds["scoreToBeat"] = 19.0
        conn.execute("UPDATE lock_in_decisions SET odds=? WHERE decision_id=?",
                     (json.dumps(odds), decision_id))
        conn.commit()
        conn.close()
        fixture_thr = make_fixture(self.tmp / "threshold")
        conn = sqlite3.connect(fixture_thr["dbPath"])
        odds = json.loads(conn.execute(
            "SELECT odds FROM lock_in_decisions WHERE decision_id=?",
            (fixture_thr["primaryDecision"]["decisionId"],)).fetchone()[0])
        odds["scoreToBeat"] = 19.0
        conn.execute("UPDATE lock_in_decisions SET odds=? WHERE decision_id=?",
                     (json.dumps(odds), fixture_thr["primaryDecision"]["decisionId"]))
        conn.commit()
        conn.close()
        _refresh_fixture(fixture_thr)
        res = wg.resolve_reference_manifest(
            fixture_thr["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture_thr["tmp"])
        self.assertIn("odds_threshold_mismatch",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])

    def test_period_boundary_missing_out_of_period_and_invalid_week(self):
        # Missing calendar verification -> period not verified.
        fixture = make_fixture(self.tmp / "nocal", include_calendar=False)
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        self.assertIn("missing_verified_period_boundary",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Out-of-period game tipoff outside declared week boundary.
        bad_calendar = copy.deepcopy(CALENDAR)
        bad_calendar["boundaries"][0]["endAt"] = "2026-12-12T00:00:00+00:00"
        fixture = make_fixture(self.tmp / "outperiod", calendar=bad_calendar)
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertIn("game_outside_verified_period_boundary:g1",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Invalid week 0 on decision row is rejected as missing period.
        fixture = make_fixture(self.tmp / "badweek", include_calendar=True)
        _sql(fixture["dbPath"],
             "UPDATE lock_in_decisions SET week=0 WHERE decision_id=?",
             (fixture["primaryDecision"]["decisionId"],))
        _refresh_fixture(fixture)
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertIn("missing_or_invalid_period_week",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])

    def test_duplicate_decision_group_source_record_and_decision_ref(self):
        fixture = make_fixture(self.tmp)
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"].append(copy.deepcopy(manifest["events"][0]))
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertEqual(res["usableEvents"], 1)
        self.assertEqual(len(res["deduplicated"]), 1)
        self.assertEqual(res["deduplicated"][0]["reason"],
                         "duplicate_decision_reference")
        # Two decisions in the same complete player-week group are deduplicated.
        fixture2 = make_fixture(self.tmp / "group")
        db_path = fixture2["dbPath"]
        conn = sqlite3.connect(db_path)
        # A second decision for the same player/week (different decision id).
        decision2 = lock_in.record(
            conn, league="1", roster="7", player="p1", week=8,
            decision_at="2026-12-10T12:05:00+00:00", score_to_beat=21.0,
            game_ids="g1,g2", deadline=DEADLINE,
            forecast_issued_at=STAMP, action="lock",
            eligibility_source="sleeper_verified",
            now="2026-12-10T12:05:00+00:00")
        conn.commit()
        conn.close()
        fixture2["decisions"].append(decision2)
        for game in fixture2["games"]:
            row = copy.deepcopy(fixture2["candidateExport"]["rows"][0])
            row.update({
                "decisionId": decision2["decisionId"],
                "gameId": game["gameId"],
                "forecastId": f"cand-p1-second-{game['gameId']}",
                "tipoff": game["tipoff"],
                "draws": list(game["candidateDraws"]),
            })
            fixture2["candidateExport"]["rows"].append(row)
        _refresh_fixture(fixture2)
        fixture2["manifest"] = copy.deepcopy(fixture2["manifest"])
        fixture2["manifest"]["candidate"]["forecastExport"] = copy.deepcopy(
            fixture2["candidateExport"])
        fixture2["manifest"]["candidate"]["forecastExportSha256"] = (
            wg.sha256_canonical(fixture2["candidateExport"]))
        manifest2 = copy.deepcopy(fixture2["manifest"])
        manifest2["events"].append({
            "referenceId": "ref-second",
            "decisionId": decision2["decisionId"],
            "evidenceRevision": 1,
        })
        res = wg.resolve_reference_manifest(
            manifest2, evidence_kind="synthetic_fixture",
            base_dir=fixture2["tmp"])
        self.assertEqual(res["usableEvents"], 1)
        self.assertTrue(any(
            item["reason"] == "duplicate_complete_decision_group"
            for item in res["deduplicated"]))
        evaluation = wg.evaluate_reference_manifest(
            manifest2, evidence_kind="synthetic_fixture",
            base_dir=fixture2["tmp"])
        self.assertTrue(evaluation["partial"])
        self.assertFalse(evaluation["fullEvidencePass"])
        # Two distinct decision groups sharing one source record identity are
        # deduplicated by source record identity.
        fixture3 = make_fixture(self.tmp / "source", players=("p1", "p2"))
        conn = sqlite3.connect(fixture3["dbPath"])
        for decision in fixture3["decisions"]:
            row = conn.execute(
                "SELECT evidence_revision, payload FROM lock_in_decision_evidence "
                "WHERE decision_id=? ORDER BY evidence_revision DESC LIMIT 1",
                (decision["decisionId"],)).fetchone()
            payload = json.loads(row[1])
            verification = payload.get("verification")
            if not isinstance(verification, dict):
                verification = {}
                payload["verification"] = verification
            identity = verification.get("sourceIdentity")
            if not isinstance(identity, dict):
                identity = {}
                verification["sourceIdentity"] = identity
            identity["sourceRecordId"] = "shared-source-rec"
            conn.execute(
                "UPDATE lock_in_decision_evidence SET payload=? "
                "WHERE decision_id=? AND evidence_revision=?",
                (json.dumps(payload), decision["decisionId"], row[0]))
        conn.commit()
        conn.close()
        _refresh_fixture(fixture3)
        res = wg.resolve_reference_manifest(
            fixture3["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture3["tmp"])
        self.assertEqual(res["usableEvents"], 1)
        self.assertTrue(any(
            item["reason"] == "duplicate_source_record_identity"
            for item in res["deduplicated"]))

    def test_retention_missing_outcome_correction_dnp_and_one_game_tie(self):
        # Absent retention evidence: deleted snapshot revision.
        fixture = make_fixture(self.tmp / "retention")
        _sql(fixture["dbPath"], "DELETE FROM snapshots")
        _refresh_fixture(fixture)
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        reasons = [r for item in res["rejected"] for r in item.get("reasons") or []]
        self.assertIn("forecast_snapshot_revision_expired_or_missing", reasons)
        self.assertIn("absent_retention_evidence", reasons)
        # Missing outcome is pending, never imputed as DNP.
        missing = make_fixture(
            self.tmp / "missing", games=[
                DEFAULT_GAMES[0],
                {**DEFAULT_GAMES[1], "appearance": "missing"},
            ])
        res = wg.resolve_reference_manifest(
            missing["manifest"], evidence_kind="synthetic_fixture",
            base_dir=missing["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        item = res["rejected"][0]
        reasons = item.get("reasons") or []
        self.assertTrue(any(
            reason in reasons for reason in (
                "pending_or_blocked_grade", "pending_final",
                "missing_or_incomplete_game_outcome")), reasons)
        self.assertNotIn("knownDnpGameIds", item)
        self.assertNotEqual(
            (item.get("outcomeDetails") or {}).get("detectedOutcome"),
            "verified_dnp_non_appearance")
        # Verified DNP is reported separately as known nonappearance.
        dnp = make_fixture(
            self.tmp / "dnp", games=[
                DEFAULT_GAMES[0],
                {**DEFAULT_GAMES[1], "appearance": "dnp"},
            ])
        res = wg.resolve_reference_manifest(
            dnp["manifest"], evidence_kind="synthetic_fixture",
            base_dir=dnp["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        item = res["rejected"][0]
        self.assertIn("verified_dnp_non_appearance", item["reasons"])
        self.assertEqual(item.get("knownDnpGameIds"), ["g2"])
        self.assertEqual(
            (item.get("outcomeDetails") or {}).get("detectedOutcome"),
            "verified_dnp_non_appearance")
        # Later-corrected final: earlier grade cutoff keeps old revision.
        correction = make_fixture(
            self.tmp / "correction", games=[
                DEFAULT_GAMES[0],
                {**DEFAULT_GAMES[1],
                 "known": "2026-12-13T05:00:00+00:00"},
            ])
        early_manifest = copy.deepcopy(correction["manifest"])
        early_manifest["gradeCutoff"] = "2026-12-13T12:00:00+00:00"
        early_manifest["evaluationCutoff"] = "2026-12-13T13:00:00+00:00"
        early = wg.resolve_reference_manifest(
            early_manifest, evidence_kind="synthetic_fixture",
            base_dir=correction["tmp"])
        self.assertEqual(early["usableEvents"], 1)
        self.assertEqual(
            early["canonicalEvents"][0]["canonicalBinding"]["grade"][
                "realizedBestFpts"], 25.0)
        # Later correction changes g1 from 25 to 10 (max now 10).
        conn = sqlite3.connect(correction["dbPath"])
        service._save_appearances(conn, [{
            **_played_row({"gameId": "g1", "date": "2026-12-12"},
                          {"pts": 10})}], "2026-12-14T06:00:00+00:00")
        conn.commit()
        conn.close()
        _refresh_fixture(correction)
        early_manifest["sourceStore"]["sha256"] = hashlib.sha256(
            correction["dbPath"].read_bytes()).hexdigest()
        # Historical cutoff still sees the earlier revision (25).
        still_early = wg.resolve_reference_manifest(
            early_manifest, evidence_kind="synthetic_fixture",
            base_dir=correction["tmp"])
        self.assertEqual(still_early["usableEvents"], 1)
        self.assertEqual(
            still_early["canonicalEvents"][0]["canonicalBinding"]["grade"][
                "realizedBestFpts"], 25.0)
        # Current cutoff sees the corrected final (10).
        current = wg.resolve_reference_manifest(
            correction["manifest"], evidence_kind="synthetic_fixture",
            base_dir=correction["tmp"])
        self.assertEqual(current["usableEvents"], 1)
        self.assertEqual(
            current["canonicalEvents"][0]["canonicalBinding"]["grade"][
                "realizedBestFpts"], 10.0)
        # One-game week strict exact tie does not beat.
        one = make_fixture(
            self.tmp / "one", games=[{
                **DEFAULT_GAMES[0],
                "baselineDraws": [20, 25, 30],
                "candidateDraws": [25, 25, 30],
                "pts": 25,
            }], score_to_beat=25.0)
        one_res = wg.resolve_reference_manifest(
            one["manifest"], evidence_kind="synthetic_fixture",
            base_dir=one["tmp"])
        self.assertEqual(one_res["usableEvents"], 1)
        event = one_res["canonicalEvents"][0]
        self.assertAlmostEqual(
            event["pBeatsScoreIfPlaysSelectedGames"], 1.0 / 3.0)
        self.assertAlmostEqual(
            event["baselinePBeatsScoreIfPlaysSelectedGames"], 1.0 / 3.0)
        self.assertEqual(event["actualWeeklyBest"], 25.0)
        self.assertFalse(event["canonicalBinding"]["grade"]["beat"])
        one_eval = wg.evaluate_reference_manifest(
            one["manifest"], evidence_kind="synthetic_fixture",
            base_dir=one["tmp"])
        self.assertTrue(one_eval["evaluated"])
        self.assertAlmostEqual(
            one_eval["metrics"]["observedStrictBeatRate"], 0.0)

    def test_c09_blocked_completion_blocks_authoritative_observation(self):
        fixture = make_fixture(self.tmp / "c09")
        # Seed canonical current completion rows with verified final g2 but
        # unavailable p1 player status at the declared grade cutoff.
        conn = sqlite3.connect(fixture["dbPath"])
        conn.execute(
            "INSERT OR REPLACE INTO final_game_coverage (game, season, date, "
            "verified_final, box_complete, dnp_status_complete, "
            "player_coverage_complete, coverage_status, stale, "
            "required_players, available_players, missing_players, "
            "unresolved_reasons, final_source, final_revision, "
            "final_known_from, final_observed_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("g2", "2026", "2026-12-13", 1, 1, 0, 0, "incomplete", 0,
             json.dumps(["p1"]), json.dumps([]), json.dumps(["p1"]),
             json.dumps(["missing_player_status"]), "nba_final_box",
             "rev-c04-g2", "2026-12-14T06:00:00+00:00",
             "2026-12-14T06:00:00+00:00", "2026-12-14T06:00:00+00:00"))
        conn.execute(
            "INSERT OR REPLACE INTO final_player_coverage (game, player, "
            "team, opponent, required, available, status, status_source, "
            "status_raw, status_canonical, status_documented, "
            "status_complete, result_state, box_complete, observed_at, "
            "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("g2", "p1", "DEN", "LAL", 1, 0, "unknown",
             "nba_final_box", "unknown", "unknown", 0, 0,
             "unknown_incomplete", 0, "2026-12-14T06:00:00+00:00",
             "2026-12-14T06:00:00+00:00"))
        conn.commit()
        conn.close()
        _refresh_fixture(fixture)
        res = wg.resolve_reference_manifest(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=fixture["tmp"])
        self.assertEqual(res["usableEvents"], 0)
        reasons = [r for item in res["rejected"]
                   for r in item.get("reasons") or []]
        self.assertTrue(any(
            "completion" in reason or "pending" in reason
            or "verified_final_missing_player_status" in reason
            for reason in reasons), reasons)

    def test_c03_migration_downgrade_and_c05_late_attachment(self):
        from .test_lock_in_evidence import (
            evidence_payload, standard_snapshot, verified_evidence_payload)
        db_path = self.tmp / "c03.db"
        db = connect(db_path)
        try:
            standard_snapshot(db)
            payload = verified_evidence_payload(
                sourceEvidenceId="fabricated-inline-export")
            imported = lock_in.import_evidence_batch(
                db, [payload], now="2026-12-10T12:02:00+00:00")[0]
            decision = lock_in.record(
                db, league="1", roster="7", player="p1", week=8,
                decision_at=DECISION_AT, score_to_beat=20, game_ids="0022600001",
                action="lock", eligibility_source="sleeper_verified",
                evidence_ids=[imported["evidenceId"]],
                now="2026-12-10T12:05:00+00:00")
            db.commit()
        finally:
            db.close()
        snapshot_issue = STAMP
        # Build a manifest around this v2 inline evidence DB and candidate
        # rows (synthetic contract only) to exercise C03 real blockers.
        fixture = make_fixture(self.tmp / "c03-manifest")
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["sourceStore"]["path"] = str(db_path)
        manifest["sourceStore"]["sha256"] = hashlib.sha256(
            db_path.read_bytes()).hexdigest()
        manifest["events"] = [{
            "referenceId": "c03-ref", "decisionId": decision["decisionId"],
            "evidenceRevision": 1}]
        manifest["candidate"]["forecastExport"] = {
            "forecastVersion": wg.WEEKLY_CANDIDATE_FORECAST_EXPORT_VERSION,
            "candidateId": "cand-c04", "candidateVersion": "v1",
            "artifactSha256": "b" * 64,
            "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
            "scoringVersion": "s1", "scoringWeights": {"pts": 1.0},
            "rows": [{
                "decisionId": decision["decisionId"], "gameId": "0022600001",
                "playerId": "p1", "leagueId": "1", "rosterId": "7",
                "season": "2026", "week": 8, "forecastId": "f-p1",
                "issuedAt": "2026-12-10T09:00:00+00:00",
                "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
                "candidateId": "cand-c04", "candidateVersion": "v1",
                "artifactSha256": "b" * 64, "scoringVersion": "s1",
                "scoringWeights": {"pts": 1.0}, "tipoff": TIP1,
                "pathModelVersion": "weekly-lockin-independent-2",
                "draws": [30, 30]}]}
        manifest["candidate"]["forecastExportSha256"] = wg.sha256_canonical(
            manifest["candidate"]["forecastExport"])
        for key in ("contractFixtureOnly", "syntheticOnly", "provenance"):
            manifest.pop(key, None)
        manifest["evidenceKind"] = "real"
        # C03 current-contract enforcement blocks baseline v2 inline evidence.
        real = wg.evaluate_reference_manifest(
            manifest, evidence_kind="real", base_dir=self.tmp)
        self.assertFalse(real["fullEvidencePass"])
        self.assertFalse(real["realEvidenceBound"])
        reasons = _rejected_reasons(real)
        self.assertTrue(any(
            reason in reasons for reason in (
                "legacy_or_unverified_decision_evidence_contract",
                "c03_verification_contract_not_integrated_or_legacy",
                "verification_status_not_independently_verified")), reasons)
        # Simulate C03 migration downgrade: append a conservative downgrade
        # evidence revision at a later actual migration time.
        conn = sqlite3.connect(db_path)
        row = conn.execute(
            "SELECT evidence_version, payload FROM lock_in_decision_evidence "
            "WHERE decision_id=? ORDER BY evidence_revision DESC LIMIT 1",
            (decision["decisionId"],)).fetchone()
        payload = json.loads(row[1])
        payload["migration"] = {
            "reclassified": True, "downgraded": True,
            "previousEvidenceClass": "independently_verified_contemporaneous",
            "migratedAt": "2026-12-20T00:00:00+00:00",
        }
        conn.execute(
            "INSERT INTO lock_in_decision_evidence (decision_id, "
            "evidence_revision, evidence_version, evidence_class, "
            "verification_status, authoritative_verified, "
            "excluded_from_evidence, group_key, selection_rule_version, "
            "canonical_identity, payload, recorded_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (decision["decisionId"], 2,
             payload.get("version") or row[0], "legacy_unverified",
             "legacy_unverified", 0, 0, payload.get("groupKey"),
             payload.get("selectionRuleVersion") or "lock-in-decision-selection-1",
             json.dumps(payload.get("canonicalIdentity") or {}),
             json.dumps(payload), "2026-12-20T00:00:00+00:00"))
        conn.commit()
        conn.close()
        manifest["sourceStore"]["sha256"] = hashlib.sha256(
            db_path.read_bytes()).hexdigest()
        manifest["evaluationCutoff"] = "2026-12-21T00:00:00+00:00"
        manifest["gradeCutoff"] = "2026-12-21T00:00:00+00:00"
        manifest["events"][0]["evidenceRevision"] = 2
        # Diagnostic resolution binds revision 2 but records downgrade.
        diag = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertFalse(diag["realEvidenceBound"])
        # Real mode sees the downgraded revision and rejects authority.
        real2 = wg.evaluate_reference_manifest(
            manifest, evidence_kind="real", base_dir=self.tmp)
        reasons2 = _rejected_reasons(real2)
        self.assertTrue(any(
            reason in reasons2 for reason in (
                "evidence_revision_downgraded_by_migration",
                "legacy_or_unverified_decision_evidence_contract",
                "verification_status_not_independently_verified",
                "evidence_class_not_independently_verified_contemporaneous")),
            reasons2)
        # C05 late attachment: append revision visible only after later cutoff.
        late_db = self.tmp / "c05.db"
        db = connect(late_db)
        try:
            standard_snapshot(db)
            dec = lock_in.record(
                db, league="1", roster="7", player="p1", week=8,
                decision_at=DECISION_AT, score_to_beat=20,
                game_ids="0022600001", action="lock",
                eligibility_source="sleeper_verified",
                now="2026-12-10T12:00:00+00:00")
            db.commit()
        finally:
            db.close()
        fixture5 = make_fixture(self.tmp / "c05-manifest")
        manifest5 = copy.deepcopy(fixture5["manifest"])
        manifest5["sourceStore"]["path"] = str(late_db)
        manifest5["sourceStore"]["sha256"] = hashlib.sha256(
            late_db.read_bytes()).hexdigest()
        manifest5["events"] = [{
            "referenceId": "c05-ref", "decisionId": dec["decisionId"],
            "evidenceRevision": 1}]
        manifest5["evidenceKind"] = "synthetic_fixture"
        # Historical cutoff 12:03 still binds revision 1; after appending
        # revision 2 at 12:10, historical read remains revision 1.
        res_before = wg.resolve_reference_manifest(
            manifest5, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        if res_before["usableEvents"]:
            self.assertEqual(
                res_before["canonicalEvents"][0]["canonicalBinding"][
                    "evidenceRevision"], 1)
        else:
            self.assertEqual(
                res_before["rejected"][0]["evidenceRevision"], 1)
        conn = sqlite3.connect(late_db)
        row = conn.execute(
            "SELECT evidence_version, payload FROM lock_in_decision_evidence "
            "WHERE decision_id=? ORDER BY evidence_revision DESC LIMIT 1",
            (dec["decisionId"],)).fetchone()
        payload = json.loads(row[1])
        payload["version"] = "lock-in-decision-evidence-3"
        payload.setdefault("verification", {})["contractVersion"] = (
            "lock-in-evidence-verification-3")
        conn.execute(
            "INSERT INTO lock_in_decision_evidence (decision_id, "
            "evidence_revision, evidence_version, evidence_class, "
            "verification_status, authoritative_verified, "
            "excluded_from_evidence, group_key, selection_rule_version, "
            "canonical_identity, payload, recorded_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (dec["decisionId"], 2, "lock-in-decision-evidence-3",
             "independently_verified_contemporaneous",
             "independently_verified", 1, 0, payload.get("groupKey"),
             payload.get("selectionRuleVersion") or "lock-in-decision-selection-1",
             json.dumps(payload.get("canonicalIdentity") or {}),
             json.dumps(payload), "2026-12-10T12:10:00+00:00"))
        conn.commit()
        conn.close()
        manifest5["sourceStore"]["sha256"] = hashlib.sha256(
            late_db.read_bytes()).hexdigest()
        manifest5["evaluationCutoff"] = "2026-12-10T12:03:00+00:00"
        manifest5["gradeCutoff"] = "2026-12-10T12:03:00+00:00"
        manifest5["events"][0]["evidenceRevision"] = None
        res_after = wg.resolve_reference_manifest(
            manifest5, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        # At 12:03 only revision 1 was available (even though rev 2 exists).
        if res_after["usableEvents"]:
            self.assertEqual(
                res_after["canonicalEvents"][0]["canonicalBinding"][
                    "evidenceRevision"], 1)
        else:
            # Grade at 12:03 is pre-game pending, but the selected evidence
            # revision recorded on the rejection must be revision 1.
            self.assertEqual(res_after["rejected"][0]["evidenceRevision"], 1)
        # Later evaluation cutoff sees revision 2 selected.
        manifest5["evaluationCutoff"] = "2026-12-10T12:20:00+00:00"
        manifest5["gradeCutoff"] = "2026-12-10T12:20:00+00:00"
        res_later = wg.resolve_reference_manifest(
            manifest5, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        if res_later["usableEvents"]:
            self.assertEqual(
                res_later["canonicalEvents"][0]["canonicalBinding"][
                    "evidenceRevision"], 2)
        else:
            self.assertEqual(res_later["rejected"][0]["evidenceRevision"], 2)
        conn = sqlite3.connect(late_db)
        revs = [r[0] for r in conn.execute(
            "SELECT evidence_revision FROM lock_in_decision_evidence "
            "WHERE decision_id=? ORDER BY evidence_revision",
            (dec["decisionId"],))]
        conn.close()
        self.assertEqual(revs, [1, 2])

    def test_c06_labels_forged_summary_pipeline_cli_and_main_probe(self):
        fixture = make_fixture(self.tmp)
        manifest = copy.deepcopy(fixture["manifest"])
        manifest["events"][0]["storedResultView"] = {
            "historicalReplay": True, "authoritativeCurrent": True,
            "supersededByLaterResult": True}
        res = wg.resolve_reference_manifest(
            manifest, evidence_kind="synthetic_fixture", base_dir=self.tmp)
        self.assertIn("inconsistent_historical_replay_response_labels",
                      [r for item in res["rejected"]
                       for r in item.get("reasons") or []])
        # Forged real full pass summary is rejected at validation, candidate
        # gate and metadata consumers.
        diag = _evaluate(fixture)
        forged = copy.deepcopy(diag)
        forged.update({
            "evidenceKind": "real", "passed": True, "fullEvidencePass": True,
            "verifiedProspectiveEvidence": True, "partial": False,
            "verificationRequired": True,
            "gatePolicyVersion": me.GATE_POLICY_VERSION,
            "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
        })
        with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
            wg.validate_weekly_gate_summary(forged)
        self.assertEqual(ctx.exception.code,
                         "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")
        # Metadata save refuses a forged activation claim.
        with tempfile.TemporaryDirectory() as meta_tmp:
            with self.assertRaises(wg.WeeklyGateResolutionError):
                me.save_ensemble_metadata(
                    Path(meta_tmp) / "forged-meta",
                    {"weights": {"w": 1.0}, "weeklyLockIn": forged,
                     "activationAllowed": True,
                     "activationStatus": "passed"},
                    scoring_version="s1", scoring_weights={"pts": 1.0},
                    component_ids=["w"], training_cutoff="2026-12-01",
                    evidence_kind="real", created_utc="2026-12-20T00:00:00Z")
            # Metadata written with raw save_artifact then loaded is rejected too.
            payload = {
                "weights": {"w": 1.0}, "weeklyLockIn": forged,
                "activationAllowed": True,
                "activationStatus": "passed",
                "weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
                "calibrationMetadataVersion": me.CALIBRATION_METADATA_VERSION,
                "gatePolicyVersion": me.GATE_POLICY_VERSION,
                "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
                "evidenceKind": "real", "rawPredictiveDrawsRetained": False,
                "defaultModelUnchanged": True,
            }
            # Use save_artifact with a valid fit manifest to verify load path.
            fit = mr.make_consumer_fit_manifest(
                model_version=me.ENSEMBLE_VERSION,
                training_cutoff="2026-12-01",
                training_outcome_ids=[],
                feature_version=__import__(
                    "fantasy_projections.ml_features",
                    fromlist=["FEATURE_VERSION"]).FEATURE_VERSION,
                preprocessing_version="ensemble_metadata_preprocessing_1",
                calibration_version="none",
                calibration_information_cutoff=None,
                execution_timestamp="2026-12-20T00:00:00Z",
                context="forged metadata fixture")
            payload["fitManifest"] = fit
            mr.save_artifact(
                Path(meta_tmp) / "forged-load", payload,
                candidate_id="part2-task8_distribution_ensemble",
                candidate_version=me.ENSEMBLE_VERSION,
                training_cutoff="2026-12-01", scoring_version="s1",
                fit_manifest=fit, source_versions={"evidenceKind": "real"})
            with self.assertRaises(wg.WeeklyGateResolutionError):
                me.load_ensemble_metadata(Path(meta_tmp) / "forged-load")
        # run_package_pipeline consumes canonical diagnostic reference manifest.
        try:
            from . import ml_ensemble_evidence as mee
            package = mee.build_synthetic_evidence_package(
                ensemble_kind="score_only")
        except Exception:
            package = None
        if package is not None:
            package = copy.deepcopy(package)
            package["weeklyLockInEvents"] = copy.deepcopy(fixture["manifest"])
            package["_weeklyLockInBaseDir"] = str(self.tmp)
            pipeline = me.run_package_pipeline(
                package, bootstrap_replicates=20,
                created_utc="2026-12-22T00:00:00Z")
            weekly = pipeline["activation"]["weeklyLockIn"]
            self.assertTrue(weekly["evaluated"])
            self.assertTrue(weekly["passed"])
            self.assertFalse(weekly["fullEvidencePass"])
            self.assertFalse(weekly["realEvidenceBound"])
            self.assertFalse(weekly["activationAllowed"])
            self.assertEqual(weekly["binding"]["resolvedBy"],
                             "weekly_gate.resolve_reference_manifest")
            self.assertFalse(pipeline["activation"]["activationAllowed"])
            self.assertEqual(
                pipeline["activation"]["activationStatus"],
                "experimental_blocked_non_real_evidence")
            # Raw list in a real-mode pipeline never sets a real weekly pass.
            raw = a10b.evaluate_weekly_lock_in_events(
                _fictional_events(), evidence_kind="real")
            self.assertFalse(raw["fullEvidencePass"])
            self.assertEqual(raw["realEvidenceBlocker"],
                             "weekly_reference_manifest_required")
        # Normal CLI consumes the versioned reference manifest.
        manifest_path = self.tmp / "cli-manifest.json"
        manifest_path.write_text(json.dumps(fixture["manifest"]),
                                 encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "weekly-lockin-evaluate", "--input", str(manifest_path),
             "--evidence-kind", "synthetic_fixture"],
            capture_output=True, text=True, cwd=str(
                Path(__file__).resolve().parent.parent),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli = json.loads(proc.stdout)
        self.assertTrue(cli["evaluated"])
        self.assertFalse(cli["fullEvidencePass"])
        self.assertEqual(cli["binding"]["resolvedBy"],
                         "weekly_gate.resolve_reference_manifest")
        # Read-only probe of current main: zero Lock-In decisions stays pending.
        main_db = Path(
            "/home/aether/Documents/fantasy/fantasy-projections/data/"
            "player-projections.sqlite3")
        if main_db.is_file():
            before = hashlib.sha256(main_db.read_bytes()).hexdigest()
            main_manifest = {
                "manifestVersion": wg.WEEKLY_REFERENCE_MANIFEST_VERSION,
                "contractVersion": wg.WEEKLY_GATE_CONTRACT_VERSION,
                "evidenceKind": "real",
                "evaluationCutoff": EVAL_CUTOFF,
                "sourceStore": {
                    "kind": "sqlite_read_only", "path": str(main_db),
                    "sha256": before},
                "candidate": {
                    "candidateId": "probe", "candidateVersion": "probe",
                    "artifactSha256": "f" * 64,
                    "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
                    "forecastExport": {
                        "forecastVersion":
                            wg.WEEKLY_CANDIDATE_FORECAST_EXPORT_VERSION,
                        "rows": []},
                    "forecastExportSha256": wg.sha256_canonical({
                        "forecastVersion":
                            wg.WEEKLY_CANDIDATE_FORECAST_EXPORT_VERSION,
                        "rows": []}),
                },
                "events": [],
            }
            probe = wg.evaluate_reference_manifest(
                main_manifest, evidence_kind="real")
            self.assertFalse(probe["fullEvidencePass"])
            self.assertFalse(probe["realEvidenceBound"])
            self.assertEqual(probe["status"],
                             "pending_no_saved_weekly_lock_in_decisions")
            self.assertEqual(probe["usableSavedEvents"], 0)
            after = hashlib.sha256(main_db.read_bytes()).hexdigest()
            self.assertEqual(before, after)
        self.assertEqual(model.VERSION, "quarter-role-closing-6")

    def test_candidate_gate_forged_summary_and_defaults_preserved(self):
        # Direct evaluate_candidate_a10b rejects a forged real weekly pass.
        try:
            from . import ml_ensemble_evidence as mee
            package = mee.build_synthetic_evidence_package(
                ensemble_kind="score_only")
            validated = mee.validate_ensemble_package(package)
        except Exception:
            self.skipTest("A10a package validator unavailable")
        cases = validated["cohort"]["cases"]
        dev = [case for case in cases if case["split"] == "development"]
        conf = [case for case in cases if case["split"] == "confirmation"]
        hold = [case for case in cases if case["split"] == "untouched_holdout"]
        component_ids = validated["componentIds"]
        baseline = validated["baselineComponentId"]
        weights = {cid: (1.0 if cid == "task2_direct_score" else 0.0)
                   for cid in component_ids}
        if baseline not in weights:
            weights[baseline] = 0.0
        diagnostics = {"minima": {
            "development": (1, 1), "confirmation": (1, 1),
            "untouchedHoldout": (1, 1)}}
        forged = {
            "evaluated": True, "pending": False, "partial": False,
            "passed": True, "fullEvidencePass": True,
            "verifiedProspectiveEvidence": True, "verificationRequired": True,
            "status": "evaluated_passed",
            "gatePolicyVersion": me.GATE_POLICY_VERSION,
            "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
            "evidenceKind": "real", "usableSavedEvents": 3,
        }
        with self.assertRaises(wg.WeeklyGateResolutionError):
            a10b.evaluate_candidate_a10b(
                dev, conf, weights, component_ids=component_ids,
                baseline_component_id=baseline,
                evidence_kind="synthetic_fixture",
                untouched_holdout_cases=hold,
                diagnostic_options=diagnostics,
                weekly_lock_in_result=forged)
        self.assertEqual(model.VERSION, "quarter-role-closing-6")
        self.assertEqual(lock_in.RULE, "FPTS > scoreToBeat")
        self.assertEqual(lock_in.TIE_RULE,
                         "strictly greater; ties do not count as a beat")


if __name__ == "__main__":
    unittest.main()
