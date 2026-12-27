"""A13c compact historical input retention, protections and as-of expiry tests."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from . import input_retention, replay_origin, retention, revision_store, scorecard, service
from .model import VERSION
from .service import _save_appearances, _save_team_games, connect, pack, unpack
from .test_revision_store import app_row, team_row

T0 = "2026-12-01T00:00:00+00:00"
T1 = "2026-12-05T00:00:00+00:00"
T2 = "2026-12-07T00:00:00+00:00"
T3 = "2026-12-10T00:00:00+00:00"
T4 = "2026-12-15T00:00:00+00:00"
T5 = "2026-12-20T00:00:00+00:00"
STANDARD_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0}


def _insert_snapshot(db, league, roster, issued, *, forecasts=None,
                     scoring="s1", weights=None):
    snapshot = {
        "leagueId": str(league), "rosterId": str(roster),
        "issuedAt": issued, "modelVersion": "m1",
        "scoringVersion": scoring,
        "scoringWeights": weights if weights is not None else {"pts": 1.0},
        "roster": [{"playerId": "p1"}],
        "forecasts": forecasts or {},
    }
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (str(league), str(roster), issued, pack(snapshot)))


def _insert_scorecard_record(db, issued_at, *, result_known_from=None,
                             game="g1", player="p1"):
    db.execute(
        """INSERT OR REPLACE INTO scorecard_records
           (league,roster,player,game,date,week,scoring_version,model_version,
            forecast_id,issued_at,tipoff,lead_hours,actual_fpts,quantiles,
            probabilities,crps,median_abs_error,recorded_at,result_known_from,
            result_hash,resolved_timing,evidence_source)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("L", "7", player, game, "2026-12-01", 8, "s1", "m1", "f1",
         issued_at, "2026-12-02T00:00:00+00:00", 12.0, 25.0, "{}", "{}",
         0.1, 0.2, issued_at, result_known_from, "hash", "explicit", "test"))


def _insert_grade_audit(db, issued_at, *, result_known_from=None):
    db.execute(
        """INSERT INTO scorecard_grade_audit
           (league,roster,player,game,scoring_version,model_version,issued_at,
            grade_status,result_known_from,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        ("L", "7", "p1", "g1", "s1", "m1", issued_at, "graded",
         result_known_from, issued_at))


def _insert_distribution_evidence(db, issued_at):
    payload = {"formatVersion": 1, "scores": [20.0], "frequencies": [1],
               "sampleCount": 1, "precision": 1}
    db.execute(
        """INSERT OR REPLACE INTO scorecard_distribution_evidence
           (league,roster,player,game,scoring_version,model_version,issued_at,
            format_version,sample_count,precision,payload,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("L", "7", "p1", "g1", "s1", "m1", issued_at, 1, 1, 1,
         pack(payload), issued_at))


def _insert_lock_in_decision(db, decision_id, *, forecast_issued_at,
                             decision_at, odds="{}", game_inputs="{}"):
    db.execute(
        """INSERT OR REPLACE INTO lock_in_decisions
           (decision_id,league_id,roster_id,player_id,week,decision_at,deadline,
            score_to_beat,game_ids,action,score_source,eligibility_source,
            forecast_issued_at,schedule_version,model_version,scoring_version,
            scoring_weights,comparison_scope,odds,game_inputs,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (decision_id, "1", "7", "p1", 8, decision_at, decision_at, 25.0,
         json.dumps(["g1"]), "start", "test", "test", forecast_issued_at,
         None, "m1", "s1", "{}", "roster", odds, game_inputs, decision_at))


def _insert_advanced(db, available_from, usage, *, game="g1", player="p1",
                     version="v1", day="2026-12-01"):
    db.execute(
        """INSERT OR REPLACE INTO player_advanced_features
           (game,player,team,opponent,date,feature_version,available_from,
            source,computed_at,body) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (game, player, "DEN", "LAL", day, version, available_from, "test",
         available_from, pack({"usage": usage})))


def _insert_role_event(db, known_from, *, player="1001", event_type="trade",
                       effective_date="2026-12-01"):
    event = {"player": player, "type": event_type,
             "effectiveDate": effective_date, "knownFrom": known_from,
             "endDate": None, "team": "DEN", "source": "test"}
    db.execute(
        """INSERT OR REPLACE INTO role_events
           (player,effective_date,event_type,known_from,body)
           VALUES (?,?,?,?,?)""",
        (player, effective_date, event_type, known_from, pack(event)))


def _appearance_evidence(db, origin, target_date):
    index = replay_origin.EvidenceIndex(db)
    return index.evidence(
        origin, target_date=target_date, policy="strict",
        fallback_weights=STANDARD_WEIGHTS,
        fallback_scoring_provenance="predeclared_test_fallback",
        model_version=VERSION, calibration_mode="none",
        include_team=True, include_role_events=False, include_injuries=False,
        include_schedule=False)


def _baseline_db_path():
    explicit = os.environ.get("FANTASY_PROJECTIONS_BASELINE_DB")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    project = Path(__file__).resolve().parents[1]
    baseline = project / "data/backups/player-projections-main-backup-20261221-022627.sqlite3"
    if baseline.is_file():
        return baseline
    return None


class InputRetentionRegistryTest(unittest.TestCase):
    def test_migration_idempotent_and_registry_contract(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "migrate.db")
            try:
                status = input_retention.migration_status(db)
                self.assertEqual(status["currentVersion"], 1)
                self.assertEqual(len(status["applied"]), 1)
                again = input_retention.migrate(db)
                self.assertFalse(again["applied"])
                status2 = input_retention.migration_status(db)
                self.assertEqual(status2["currentVersion"], 1)
                self.assertEqual(len(status2["applied"]), 1)
                kinds = {desc["kind"]: desc for desc in input_retention.input_kinds(db)}
                self.assertTrue(kinds["appearance"]["expirable"])
                self.assertFalse(kinds["opportunity_features"]["expirable"])
                self.assertFalse(kinds["closing_evidence"]["dateAware"])
                self.assertTrue(kinds["role_events"]["expirable"])
                self.assertTrue(kinds["schedule_revisions"]["expirable"])
                self.assertFalse(kinds["inputs"]["expirable"])
                contract = input_retention.registry_contract()
                self.assertEqual(contract["discovery"]["tableSuffix"], "_revisions")
                self.assertIn("opportunity_features",
                              contract["revisionTableCandidates"])
                # Explicit registration API.
                descriptor = {
                    "kind": "legacy_signal", "table": "legacy_signal_table",
                    "entityColumns": ("signal_key",),
                    "versionColumn": "available_from",
                    "validUntilColumn": "known_until",
                    "bodyColumn": "body", "strategy": "revisions",
                    "expirable": True, "dateAware": False,
                }
                input_retention.register_input_kind(descriptor)
                try:
                    registered = {d["kind"]: d for d in input_retention.input_kinds(db)}
                    self.assertIn("legacy_signal", registered)
                    self.assertEqual(registered["legacy_signal"]["registrySource"],
                                     "registered")
                finally:
                    input_retention.unregister_input_kind("legacy_signal")
                self.assertNotIn("legacy_signal",
                                 {d["kind"] for d in input_retention.input_kinds(db)})
                # db=None introspection works for builtins without table access.
                self.assertTrue(any(d["kind"] == "appearance"
                                    for d in input_retention.input_kinds(None)))
                reopened = connect(Path(tmp) / "migrate.db")
                try:
                    self.assertEqual(
                        reopened.execute(
                            "SELECT COUNT(*) FROM input_retention_migrations"
                        ).fetchone()[0], 1)
                finally:
                    reopened.close()
            finally:
                db.close()

    def test_normal_refresh_retains_compact_inputs_across_snapshot_window(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "refresh.db")
            try:
                _save_appearances(db, [app_row(25, day="2026-12-10")], T0)
                _save_appearances(db, [app_row(30, day="2026-12-10")], T4)
                _save_team_games(db, [team_row(100.0, day="2026-12-10")], T0)
                _save_team_games(db, [team_row(102.0, day="2026-12-10")], T4)
                _insert_advanced(db, T0, 0.15)
                _insert_advanced(db, T4, 0.30)
                _insert_role_event(db, T0)
                _insert_role_event(db, T4)
                base = datetime(2026, 12, 1, tzinfo=timezone.utc)
                for offset in range(26):
                    stamp = (base + timedelta(hours=offset)).isoformat()
                    _insert_snapshot(db, "L", "7", stamp)
                db.commit()
                counts_before = {
                    table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("appearance_revisions", "team_game_revisions",
                                  "player_advanced_features", "role_events")}
                service._apply_refresh_retention(
                    db, "L", "7",
                    now=datetime(2026, 12, 5, tzinfo=timezone.utc),
                    retention_days=None)
                db.commit()
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0], 24)
                for table, count in counts_before.items():
                    self.assertEqual(
                        db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0],
                        count, table)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_expirations")
                    .fetchone()[0], 0)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM compact_input_expirations")
                    .fetchone()[0], 0)
                old_origin = "2026-12-12T12:00:00+00:00"
                resolved = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1", old_origin)
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["body"]["pts"], 25)
                team_resolved = revision_store.resolve_at(
                    db, revision_store.TEAM_GAME, "g1", "DEN", old_origin)
                self.assertEqual(team_resolved["body"]["pace"], 100.0)
                evidence = _appearance_evidence(db, old_origin, "2026-12-13")
                self.assertEqual(evidence["appearanceRows"][("g1", "p1")]["pts"], 25)
                self.assertEqual(evidence["teamRows"][0]["pace"], 100.0)
                self.assertNotIn("compactInputProvenance", evidence)
                self.assertNotIn("compactInputs", evidence["sources"])
                coverage = input_retention.compact_input_coverage(
                    db, as_of=old_origin)
                self.assertTrue(coverage["strictPointInTime"])
                self.assertEqual(coverage["expiredCount"], 0)
                self.assertGreater(
                    coverage["kinds"]["appearance"]["availableRows"], 0)
                self.assertGreater(
                    coverage["kinds"]["player_advanced_features"]["availableRows"], 0)
            finally:
                db.close()

    def test_protection_pins_and_selective_opt_in_expiry(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "pins.db")
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({
                "datasetVersion": "test",
                "origins": [{"origin": "2026-12-12T12:00:00+00:00"}],
            }), encoding="utf-8")
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            Path(str(manifest) + ".sha256").write_text(
                f"{digest}  {manifest.name}\n", encoding="utf-8")
            bad_manifest = Path(tmp) / "bad.json"
            bad_manifest.write_text("{}", encoding="utf-8")
            Path(str(bad_manifest) + ".sha256").write_text(
                "0" * 64 + "\n", encoding="utf-8")
            try:
                for index, stamp in enumerate((T0, T1, T2, T3, T4, T5)):
                    _save_appearances(
                        db, [app_row(20 + index, day="2026-12-01",
                                     game="g1", player="p1")], stamp)
                    _save_appearances(
                        db, [app_row(30 + index, day="2026-12-01",
                                     game="g2", player="p_keep")], stamp)
                    _save_team_games(
                        db, [team_row(100.0 + index, day="2026-12-01",
                                      game="g1", team="DEN")], stamp)
                    _insert_advanced(db, stamp, 0.1 + index * 0.05)
                    _insert_role_event(db, stamp)
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0},
                    fit_cutoff="2026-12-04",
                    available_at="2026-12-06T12:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1")
                db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                           (replay_origin.artifact_key(artifact), pack(artifact)))
                _insert_snapshot(db, "L", "7", "2026-12-02T12:00:00+00:00")
                _insert_lock_in_decision(
                    db, "dec-1",
                    forecast_issued_at="2026-12-16T00:00:00+00:00",
                    decision_at="2026-12-16T06:00:00+00:00",
                    odds=json.dumps({"decisionAt": "2026-12-16T06:00:00+00:00"}))
                _insert_scorecard_record(
                    db, "2026-12-18T00:00:00+00:00", result_known_from=T0)
                _insert_distribution_evidence(
                    db, "2026-12-18T01:00:00+00:00")
                _insert_grade_audit(
                    db, "2026-12-18T02:00:00+00:00", result_known_from=T0)
                pin = input_retention.add_protection_pin(
                    db, kind="team_game", entity_key=["g1", "DEN"],
                    version_key=T0, reason="explicit_test_pin")
                self.assertIn("pin-", pin["pinId"])
                self.assertEqual(len(input_retention.list_protection_pins(db)), 1)
                self.assertEqual(
                    input_retention.add_protection_pin(
                        db, kind="team_game", entity_key=["g1", "DEN"],
                        version_key=T0, reason="explicit_test_pin")["pinId"],
                    pin["pinId"])
                db.commit()
                with self.assertRaises(ValueError):
                    input_retention.collect_protection_pins(
                        db, extra_manifests=[bad_manifest])
                pins = input_retention.collect_protection_pins(
                    db, extra_manifests=[manifest])
                reasons = pins["summary"]["reasons"]
                self.assertEqual(reasons.get("retained_snapshot_origin"), 1)
                self.assertGreaterEqual(reasons.get("artifact_fit_cutoff", 0), 1)
                self.assertGreaterEqual(reasons.get("artifact_available_at", 0), 1)
                self.assertTrue(any(key.startswith("manifest:")
                                    for key in reasons))
                self.assertGreaterEqual(reasons.get("saved_decision_forecast_origin", 0), 1)
                self.assertGreaterEqual(reasons.get("saved_record_forecast_origin", 0), 1)
                self.assertGreaterEqual(reasons.get("saved_grade_result_revision", 0), 1)
                self.assertGreaterEqual(reasons.get("explicit_test_pin", 0), 1)
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest],
                    extra_pins=[{
                        "kind": "appearance", "entityKey": ["g2", "p_keep"],
                        "versionKey": T2, "reason": "extra_keep",
                        "source": "extraPin:test",
                    }], dry_run=True)
                self.assertTrue(dry["dryRun"])
                self.assertEqual(dry["expiredRows"], 0)
                self.assertEqual(dry["kinds"]["appearance"]["candidateRows"], 1)
                self.assertEqual(dry["kinds"]["team_game"]["candidateRows"], 1)
                self.assertEqual(
                    dry["kinds"]["player_advanced_features"]["candidateRows"], 1)
                self.assertEqual(dry["kinds"]["role_events"]["candidateRows"], 1)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest],
                    extra_pins=[{
                        "kind": "appearance", "entityKey": ["g2", "p_keep"],
                        "versionKey": T2, "reason": "extra_keep",
                        "source": "extraPin:test",
                    }])
                db.commit()
                self.assertEqual(applied["expiredRows"], 4)
                self.assertEqual(applied["auditRowsWritten"], 4)
                self.assertEqual(applied["sourceRevisionAuditRowsWritten"], 2)
                self.assertLess(applied["bodyBytesAfter"],
                                applied["bodyBytesBefore"])
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(applied["kinds"]["team_game"]["expiredRows"], 1)
                self.assertEqual(
                    applied["kinds"]["player_advanced_features"]["expiredRows"], 1)
                self.assertEqual(applied["kinds"]["role_events"]["expiredRows"], 1)
                self.assertTrue(input_retention.retention_runs(db))
                self.assertEqual(
                    input_retention.retention_runs(db)[0]["summary"]["totals"]
                    ["expiredRows"], 4)
                # Only the unprotected R3 interval was removed; protected and
                # current versions remain.
                appearance_versions = {
                    row[0] for row in db.execute(
                        """SELECT known_from FROM appearance_revisions
                           WHERE game='g1' AND player='p1'""")}
                self.assertEqual(appearance_versions, {T0, T1, T3, T4})
                keep_versions = {
                    row[0] for row in db.execute(
                        """SELECT known_from FROM appearance_revisions
                           WHERE game='g2' AND player='p_keep'""")}
                self.assertEqual(keep_versions, {T0, T1, T2, T3, T4})
                self.assertEqual(
                    unpack(db.execute(
                        "SELECT body FROM appearances WHERE game='g1' AND player='p1'"
                    ).fetchone()[0])["pts"], 25)
                audit_rows = input_retention.expiry_audit_trail(db)
                self.assertEqual(len(audit_rows), 4)
                by_kind = {row["kind"]: row for row in audit_rows}
                appearance_audit = by_kind["appearance"]
                self.assertEqual(appearance_audit["entityKey"], ["g1", "p1"])
                self.assertEqual(appearance_audit["versionKey"], T2)
                self.assertEqual(appearance_audit["validUntil"], T3)
                self.assertEqual(appearance_audit["firstKnownFrom"], T0)
                self.assertEqual(
                    appearance_audit["bodySha256"],
                    revision_store.body_digest(
                        app_row(22, day="2026-12-01", game="g1", player="p1")))
                self.assertEqual(
                    input_retention.first_known_indicators(db, "appearance")
                    ["g1|p1"], T0)
                # Explicit coverage/expiry at the lost interval; surviving
                # intervals and first-known indicators remain reproducible.
                lost_at = "2026-12-07T12:00:00+00:00"
                coverage = input_retention.compact_input_coverage(
                    db, as_of=lost_at)
                self.assertFalse(coverage["strictPointInTime"])
                self.assertTrue(coverage["expired"])
                for kind in ("appearance", "team_game",
                             "player_advanced_features", "role_events"):
                    entry = coverage["kinds"][kind]
                    self.assertTrue(entry["expired"], kind)
                    self.assertEqual(entry["expiredCount"], 1, kind)
                    self.assertFalse(entry["strictPointInTime"], kind)
                    self.assertEqual(
                        entry["missingEvidence"][0]["firstKnownFrom"], T0, kind)
                self.assertIn("g1|p1", coverage["kinds"]["appearance"]
                              ["firstKnownIndicators"])
                evidence = input_retention.expired_evidence_at(
                    db, lost_at, bound_date="2026-12-08")
                self.assertEqual(evidence["expiredCount"], 4)
                self.assertEqual(evidence["strictPointInTime"], False)
                self.assertIn("APPEARANCE_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertIn("TEAM_GAME_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertIn(
                    "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED",
                    evidence["approximations"])
                self.assertIn("ROLE_EVENTS_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertTrue(evidence["firstKnownIndicators"])
                # Later surviving interval is strict again.
                later = input_retention.compact_input_coverage(
                    db, as_of="2026-12-10T12:00:00+00:00")
                self.assertTrue(later["strictPointInTime"])
                self.assertFalse(later["expired"])
                # Idempotent repeat expiry removes nothing further.
                again = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest],
                    extra_pins=[{
                        "kind": "appearance", "entityKey": ["g2", "p_keep"],
                        "versionKey": T2, "reason": "extra_keep",
                        "source": "extraPin:test",
                    }])
                self.assertEqual(again["expiredRows"], 0)
                self.assertEqual(again["auditRowsWritten"], 0)
                self.assertEqual(len(input_retention.retention_runs(db)), 2)
                self.assertTrue(input_retention.remove_protection_pin(
                    db, pin["pinId"]))
                self.assertEqual(input_retention.list_protection_pins(db), [])
            finally:
                db.close()

    def test_feature_revision_expiry_coverage_and_replay_labels(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "features.db")
            try:
                for stamp in (T0, T1, T2):
                    _insert_advanced(db, stamp, 0.1 if stamp == T0 else 0.3)
                    _insert_role_event(db, stamp)
                db.execute("""CREATE TABLE opportunity_feature_revisions (
                    game TEXT NOT NULL, team TEXT NOT NULL, feature_version TEXT NOT NULL,
                    date TEXT NOT NULL, known_from TEXT NOT NULL,
                    known_until TEXT, body BLOB NOT NULL,
                    PRIMARY KEY(game, team, feature_version, known_from)
                  ) WITHOUT ROWID""")
                for stamp, until, usage in ((T0, T1, 0.2), (T1, T2, 0.35),
                                           (T2, None, 0.5)):
                    db.execute(
                        """INSERT INTO opportunity_feature_revisions
                           VALUES (?,?,?,?,?,?,?)""",
                        ("g1", "DEN", "v1", "2026-12-01", stamp, until,
                         pack({"usage": usage})))
                for index, (stamp, payload) in enumerate((
                        (T0, {"games": [], "teams": {}}),
                        (T1, {"games": [], "teams": {}}),
                        (T2, {"games": [], "teams": {}}))):
                    db.execute(
                        """INSERT INTO schedule_revisions
                           (revision_id,kind,source,known_from,season,payload_hash,
                            payload,recorded_at)
                           VALUES (?,?,?,?,?,?,?,?)""",
                        (f"rev-{index}", "nba_schedule", "test", stamp,
                         "2026-27", "hash", pack(payload), stamp))
                db.commit()
                discovered = {
                    d["kind"]: d for d in input_retention.input_kinds(db)}
                self.assertIn("opportunity_feature_revision", discovered)
                self.assertEqual(
                    discovered["opportunity_feature_revision"]["baseKind"],
                    "opportunity_features")
                self.assertFalse(
                    discovered["opportunity_feature_revision"]["dateAware"])
                self.assertTrue(discovered["opportunity_feature_revision"]["expirable"])
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertEqual(
                    applied["kinds"]["player_advanced_features"]["expiredRows"], 2)
                self.assertEqual(applied["kinds"]["role_events"]["expiredRows"], 2)
                self.assertEqual(
                    applied["kinds"]["opportunity_feature_revision"]["expiredRows"], 2)
                self.assertEqual(
                    applied["kinds"]["schedule_revisions"]["expiredRows"], 2)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM opportunity_feature_revisions")
                    .fetchone()[0], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM schedule_revisions").fetchone()[0], 1)
                mid = "2026-12-05T12:00:00+00:00"
                coverage = input_retention.compact_input_coverage(db, as_of=mid)
                self.assertFalse(coverage["strictPointInTime"])
                for kind in ("player_advanced_features", "role_events",
                             "opportunity_feature_revision", "schedule_revisions"):
                    entry = coverage["kinds"][kind]
                    self.assertTrue(entry["expired"], kind)
                    self.assertEqual(entry["expiredCount"], 1, kind)
                    self.assertFalse(entry["strictPointInTime"], kind)
                    self.assertTrue(entry["firstKnownIndicators"], kind)
                # Before first-known origin: future unknown, not expired.
                before = input_retention.compact_input_coverage(
                    db, as_of="2026-11-01T00:00:00+00:00")
                self.assertTrue(before["strictPointInTime"])
                self.assertGreaterEqual(
                    before["kinds"]["role_events"]["futureUnknown"], 1)
                evidence = input_retention.expired_evidence_at(db, mid)
                self.assertTrue(evidence["expired"])
                self.assertIn(
                    "OPPORTUNITY_FEATURES_HISTORICAL_REVISION_EXPIRED",
                    evidence["approximations"])
                self.assertIn("SCHEDULE_REVISIONS_HISTORICAL_REVISION_EXPIRED",
                              evidence["approximations"])
                self.assertEqual(
                    input_retention.first_known_indicators(db, "role_events"),
                    {"1001|2026-12-01|trade": T0})
                # Replay evidence reports the lost compact inputs explicitly.
                index = replay_origin.EvidenceIndex(db)
                replay = index.evidence(
                    mid, target_date="2026-12-06", policy="strict",
                    fallback_weights=STANDARD_WEIGHTS,
                    fallback_scoring_provenance="predeclared_test_fallback",
                    model_version=VERSION, calibration_mode="none",
                    include_team=False, include_role_events=True,
                    include_injuries=False, include_opportunity=True,
                    include_schedule=True)
                self.assertFalse(replay["strictProspective"])
                self.assertIn("compactInputProvenance", replay)
                self.assertEqual(replay["sources"]["compactInputs"]["status"],
                                 "expired_evidence")
                self.assertFalse(
                    replay["sources"]["roleEvents"]["strictPointInTime"])
                self.assertFalse(
                    replay["sources"]["opportunityFeatures"]["strictPointInTime"])
                self.assertEqual(
                    replay["sources"]["opportunityFeatures"]["approximation"],
                    "OPPORTUNITY_FEATURES_HISTORICAL_REVISION_EXPIRED")
                self.assertFalse(
                    replay["sources"]["schedule"]["strictPointInTime"])
                self.assertIn(
                    "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED",
                    replay["approximations"])
                self.assertIn(
                    "OPPORTUNITY_FEATURES_HISTORICAL_REVISION_EXPIRED",
                    replay["approximations"])
                self.assertIn(
                    "SCHEDULE_REVISIONS_HISTORICAL_REVISION_EXPIRED",
                    replay["approximations"])
                self.assertIn(
                    "ROLE_EVENTS_HISTORICAL_REVISION_EXPIRED",
                    replay["approximations"])
            finally:
                db.close()

    def test_dry_run_is_read_only_and_expiry_requires_explicit_opt_in(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "readonly.db"
            db = connect(path)
            try:
                _save_appearances(db, [app_row(20, day="2020-01-01")],
                                  "2020-01-01T00:00:00+00:00")
                _save_appearances(db, [app_row(25, day="2020-01-01")],
                                  "2020-01-02T00:00:00+00:00")
                db.commit()
            finally:
                db.close()
            before_bytes = path.read_bytes()
            with self.assertRaises(ValueError):
                with sqlite3.connect(
                        "file:" + str(path.resolve()) + "?mode=ro", uri=True) as ro:
                    input_retention.expire_compact_inputs(ro)
            uri = "file:" + str(path.resolve()) + "?mode=ro"
            ro = sqlite3.connect(uri, uri=True)
            try:
                dry = input_retention.expire_compact_inputs(
                    ro, retention_days=1, now="2026-12-20T00:00:00+00:00",
                    dry_run=True)
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(dry["expiredRows"], 0)
                self.assertEqual(dry["wouldExpireRows"], 1)
                self.assertEqual(dry["kinds"]["appearance"]["wouldExpireRows"], 1)
                coverage = input_retention.compact_input_coverage(
                    ro, include_pins=False)
                self.assertEqual(coverage["totals"]["expiredAuditRows"], 0)
            finally:
                ro.close()
            self.assertEqual(path.read_bytes(), before_bytes)
            self.assertIsNone(input_retention.resolve_retention_days(
                env={}))
            self.assertEqual(input_retention.resolve_retention_days(
                env={input_retention.ENV_COMPACT_RETENTION_DAYS: "3"}), 3.0)
            with self.assertRaises(ValueError):
                input_retention.resolve_retention_days(
                    env={input_retention.ENV_COMPACT_RETENTION_DAYS: "-1"})
            db = sqlite3.connect(path)
            try:
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-20T00:00:00+00:00")
                db.commit()
                self.assertEqual(applied["expiredRows"], 1)
                self.assertIsNotNone(applied["databaseBytesBefore"])
                self.assertEqual(applied["auditRowsWritten"], 1)
                self.assertEqual(applied["sourceRevisionAuditRowsWritten"], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                    0)
                row = db.execute(
                    """SELECT kind,entity_key,entity_label,version_key,
                              valid_until,first_known_from,body_bytes,
                              body_sha256,reason,run_id
                       FROM compact_input_expirations""").fetchone()
                self.assertEqual(row[0], "appearance")
                self.assertEqual(json.loads(row[1]), ["g1", "p1"])
                self.assertEqual(row[2], "g1|p1")
                self.assertEqual(row[3], "2020-01-01T00:00:00+00:00")
                self.assertEqual(row[4], "2020-01-02T00:00:00+00:00")
                self.assertEqual(row[5], "2020-01-01T00:00:00+00:00")
                self.assertGreater(row[6], 0)
                self.assertEqual(len(row[7] or ""), 64)
                self.assertEqual(row[8], "opt_in_compact_input_retention")
                self.assertEqual(row[9], applied["runId"])
                source = db.execute(
                    """SELECT kind,game,subject,reason,body_sha256
                       FROM source_revision_expirations""").fetchone()
                self.assertEqual(source[0:2], ("appearance", "g1"))
                self.assertEqual(source[2:4],
                                 ("p1", "opt_in_compact_input_retention"))
                self.assertEqual(source[4], row[7])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM input_retention_runs")
                    .fetchone()[0], 1)
            finally:
                db.close()

    def test_grid_fallback_pin_and_manifest_sidecar(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "grid.db")
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps({"fitCutoff": "2026-12-02"}),
                                encoding="utf-8")
            try:
                _save_appearances(db, [app_row(20, day="2026-12-01")], T0)
                _save_appearances(db, [app_row(25, day="2026-12-01")], T1)
                issued = "2026-12-02T12:00:00+00:00"
                _insert_snapshot(
                    db, "L", "7", issued,
                    forecasts={"p1": [{
                        "gameId": "g1", "date": "2026-12-01",
                        "tipoff": "2026-12-03T00:00:00+00:00",
                        "issuedAt": issued,
                        "forecastBasis": "assumes_playing",
                    }]})
                db.commit()
                pins = input_retention.collect_protection_pins(
                    db, extra_manifests=[manifest])
                self.assertGreaterEqual(
                    pins["summary"]["reasons"].get("missing_unfrozen_grid_evidence", 0),
                    1)
                self.assertGreaterEqual(
                    pins["summary"]["reasons"].get("manifest:fitCutoff", 0), 1)
                scorecard._store_grid_evidence(
                    db, "L", "s1", issued,
                    {"formatVersion": 1, "scores": []})
                db.commit()
                pins2 = input_retention.collect_protection_pins(db)
                self.assertNotIn("missing_unfrozen_grid_evidence",
                                 pins2["summary"]["reasons"])
            finally:
                db.close()

    def test_cli_maintenance_compact_flags_dry_run_apply_and_coverage(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cli-inputs.db"
            db = connect(path)
            try:
                _save_appearances(db, [app_row(20, day="2020-01-01")],
                                  "2020-01-01T00:00:00+00:00")
                _save_appearances(db, [app_row(25, day="2020-01-01")],
                                  "2020-01-02T00:00:00+00:00")
                db.commit()
            finally:
                db.close()
            before_bytes = path.read_bytes()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            with mock.patch.dict(os.environ, {}, clear=True):
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1"]):
                    with self.assertRaises(ValueError):
                        cli_main.cli()
                self.assertEqual(path.read_bytes(), before_bytes)
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1",
                        "--input-retention-days", "1", "--dry-run"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    dry = json.loads(buffer.getvalue())
                self.assertTrue(dry["dryRun"])
                self.assertFalse(dry["applied"])
                self.assertEqual(dry["inputRetentionDays"], 1.0)
                self.assertEqual(dry["inputRetention"]["wouldExpireRows"], 1)
                self.assertEqual(dry["inputRetention"]["expiredRows"], 0)
                self.assertEqual(path.read_bytes(), before_bytes)
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1",
                        "--input-retention-days", "1"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    applied = json.loads(buffer.getvalue())
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["inputRetention"]["expiredRows"], 1)
                check = sqlite3.connect(path)
                try:
                    self.assertEqual(
                        check.execute(
                            "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0],
                        0)
                    self.assertEqual(
                        check.execute(
                            "SELECT COUNT(*) FROM compact_input_expirations").fetchone()[0],
                        1)
                finally:
                    check.close()
                after_apply_bytes = path.read_bytes()
                with mock.patch.object(sys, "argv", [
                        "fantasy_projections", "--db", str(path),
                        "maintenance", "--league", "1",
                        "--input-retention-coverage",
                        "--input-retention-kind", "appearance",
                        "--input-retention-as-of", "2020-01-01T12:00:00+00:00"]):
                    buffer = io.StringIO()
                    with redirect_stdout(buffer):
                        cli_main.cli()
                    covered = json.loads(buffer.getvalue())
                self.assertIn("compactInputCoverage", covered)
                entry = covered["compactInputCoverage"]["kinds"]["appearance"]
                self.assertTrue(entry["expired"])
                self.assertFalse(entry["strictPointInTime"])
                self.assertEqual(path.read_bytes(), after_apply_bytes)
                # Environment variable opts in without the flag.
                with mock.patch.dict(os.environ, {
                        input_retention.ENV_COMPACT_RETENTION_DAYS: "1"}, clear=True):
                    with mock.patch.object(sys, "argv", [
                            "fantasy_projections", "--db", str(path),
                            "maintenance", "--league", "1", "--dry-run"]):
                        buffer = io.StringIO()
                        with redirect_stdout(buffer):
                            cli_main.cli()
                        env_dry = json.loads(buffer.getvalue())
                self.assertEqual(env_dry["inputRetentionDays"], 1.0)
                self.assertEqual(env_dry["inputRetention"]["wouldExpireRows"], 0)

    @unittest.skipUnless(_baseline_db_path() is not None,
                         "frozen baseline DB not available")
    def test_restored_baseline_db_exceeding_snapshot_window(self):
        source = _baseline_db_path()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "restored.sqlite3"
            shutil.copyfile(source, path)
            db = connect(path)
            try:
                league, roster = db.execute(
                    "SELECT league,roster FROM snapshots ORDER BY issued LIMIT 1"
                ).fetchone()
                total_revisions = db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
                self.assertGreater(total_revisions, 0)
                # Locate one pre-migration revision that was valid before the
                # baseline correction windows and is visible at a strict origin.
                chosen = None
                rows = db.execute(
                    """SELECT game,player,date,known_from,known_until,body
                       FROM appearance_revisions
                       WHERE known_from != '' AND known_until > known_from
                       ORDER BY known_from, game, player""").fetchall()
                for game, player, day, known_from, known_until, body in rows:
                    start = datetime.fromisoformat(known_from)
                    end = datetime.fromisoformat(known_until)
                    origin = start + (end - start) / 2
                    bound = (origin.date() if origin.hour >= 12
                             else origin.date() - timedelta(days=1))
                    if str(day)[:10] < bound.isoformat():
                        chosen = (game, player, day, known_from, known_until,
                                  origin.isoformat(), body)
                        break
                self.assertIsNotNone(chosen)
                game, player, day, known_from, known_until, old_origin, body = chosen
                expected_digest = revision_store.body_digest(body)
                expected_pts = unpack(body).get("pts")
                # Exceed the 24-snapshot window with newer refreshes.
                latest_issued = None
                for offset in range(15):
                    stamp = (datetime(2026, 12, 18, tzinfo=timezone.utc)
                             + timedelta(hours=offset)).isoformat()
                    _insert_snapshot(db, league, roster, stamp)
                    latest_issued = stamp
                db.commit()
                service._apply_refresh_retention(
                    db, league, roster,
                    now=datetime(2026, 12, 19, tzinfo=timezone.utc),
                    retention_days=None)
                db.commit()
                retained = db.execute(
                    "SELECT COUNT(*) FROM snapshots WHERE league=? AND roster=?",
                    (league, roster)).fetchone()[0]
                self.assertEqual(retained, 24)
                self.assertEqual(
                    db.execute("SELECT MAX(issued) FROM snapshots WHERE league=? AND roster=?",
                               (league, roster)).fetchone()[0], latest_issued)
                self.assertEqual(
                    unpack(db.execute(
                        "SELECT body FROM snapshots WHERE league=? AND roster=? AND issued=?",
                        (league, roster, latest_issued)).fetchone()[0])["issuedAt"],
                    latest_issued)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions")
                    .fetchone()[0], total_revisions)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM source_revision_expirations")
                    .fetchone()[0], 0)
                resolver = revision_store.RevisionResolver(db)
                resolved_after = resolver.resolve(
                    revision_store.APPEARANCE, game, player, old_origin)
                self.assertEqual(resolved_after["status"], "available")
                self.assertEqual(resolved_after["bodySha256"], expected_digest)
                self.assertEqual(resolved_after["body"]["pts"], expected_pts)
                coverage = input_retention.compact_input_coverage(
                    db, as_of=old_origin, kind="appearance")
                self.assertTrue(coverage["strictPointInTime"])
                self.assertEqual(coverage["kinds"]["appearance"]["expiredCount"], 0)
                # Insert one synthetic old unprotected revision, then prove
                # opt-in expiry removes only that item after audit.
                synthetic_body = pack(app_row(
                    11, day="2020-01-01", game="__a13c_g__",
                    player="__a13c_p__"))
                db.execute(
                    """INSERT INTO appearance_revisions
                       (game,player,date,known_from,known_until,body)
                       VALUES (?,?,?,?,?,?)""",
                    ("__a13c_g__", "__a13c_p__", "2020-01-01",
                     "2020-01-01T00:00:00+00:00",
                     "2020-01-02T00:00:00+00:00", synthetic_body))
                db.commit()
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=0,
                    now="2026-12-19T00:00:00+00:00", dry_run=True)
                self.assertEqual(dry["wouldExpireRows"], 1)
                self.assertEqual(dry["kinds"]["appearance"]["wouldExpireRows"], 1)
                self.assertGreaterEqual(
                    dry["kinds"]["appearance"]["protectedRows"], total_revisions)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=0,
                    now="2026-12-19T00:00:00+00:00")
                db.commit()
                self.assertEqual(applied["expiredRows"], 1)
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM appearance_revisions")
                    .fetchone()[0], total_revisions)
                audit = input_retention.expiry_audit_trail(db)
                self.assertEqual(len(audit), 1)
                self.assertEqual(audit[0]["entityKey"], ["__a13c_g__", "__a13c_p__"])
                self.assertEqual(audit[0]["firstKnownFrom"],
                                 "2020-01-01T00:00:00+00:00")
                self.assertEqual(
                    audit[0]["bodySha256"],
                    revision_store.body_digest(
                        app_row(11, day="2020-01-01", game="__a13c_g__",
                                player="__a13c_p__")))
                still_row = db.execute(
                    """SELECT body FROM appearance_revisions
                       WHERE game=? AND player=? AND known_from=?""",
                    (game, player, known_from)).fetchone()
                self.assertIsNotNone(still_row)
                self.assertEqual(revision_store.body_digest(still_row[0]),
                                 expected_digest)
                self.assertEqual(unpack(still_row[0]).get("pts"), expected_pts)
                self.assertIsNone(db.execute(
                    """SELECT 1 FROM appearance_revisions
                       WHERE game='__a13c_g__' AND player='__a13c_p__'""").fetchone())
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots WHERE league=? AND roster=?",
                               (league, roster)).fetchone()[0], 24)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
