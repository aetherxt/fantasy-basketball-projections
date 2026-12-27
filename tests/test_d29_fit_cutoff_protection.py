"""D29 exact fit-cutoff and member-version protection regression tests."""
from __future__ import annotations

from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from . import input_retention, replay_origin, revision_store
from .service import _save_appearances, connect, pack
from .test_revision_store import app_row

FIT_NOON = "2026-12-04T12:00:00+00:00"


def _tmpdir():
    return TemporaryDirectory()


def _save_revisions(db, game, player, revisions, *, day="2026-12-03"):
    for stamp, pts in revisions:
        _save_appearances(
            db, [app_row(pts, day=day, game=game, player=player)], stamp)
    db.commit()


def _store_artifact(db, artifact):
    db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
               (replay_origin.artifact_key(artifact), pack(artifact)))
    db.commit()


def _appearance_versions(db, game, player):
    return [row[0] for row in db.execute(
        """SELECT known_from FROM appearance_revisions
           WHERE game=? AND player=? ORDER BY known_from""",
        (game, player))]


class D29FitCutoffProtectionTest(unittest.TestCase):
    def test_exact_fit_cutoff_protects_consumed_revision_and_reclaims_history(self):
        with _tmpdir() as tmp:
            path = Path(tmp) / "d29-exact.db"
            db = connect(path)
            try:
                _save_revisions(db, "g1", "p1", (
                    ("2026-12-02T00:00:00+00:00", 10),
                    ("2026-12-04T09:00:00+00:00", 20),
                    ("2026-12-04T16:00:00+00:00", 30),
                ))
                _save_revisions(db, "g0", "p0", (
                    ("2026-11-01T00:00:00+00:00", 5),
                    ("2026-11-02T00:00:00+00:00", 6),
                    ("2026-11-03T00:00:00+00:00", 7),
                ), day="2026-11-01")
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0}, fit_cutoff=FIT_NOON,
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1", version="v1")
                _store_artifact(db, artifact)
                before = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1", FIT_NOON)
                self.assertEqual(before["status"], "available")
                self.assertEqual(before["knownFrom"],
                                 "2026-12-04T09:00:00+00:00")
                self.assertEqual(before["body"]["pts"], 20)
                before_digest = before["bodySha256"]
                pins = input_retention.collect_protection_pins(db)
                fit_pins = [pin for pin in pins["asOf"]
                            if pin["reason"] == "artifact_fit_cutoff"]
                self.assertEqual([pin["atText"] for pin in fit_pins],
                                 [FIT_NOON])
                self.assertFalse(fit_pins[0]["dateOnly"])
                self.assertEqual(pins["summary"]["reasons"].get(
                    "artifact_fit_cutoff"), 1)
                self.assertEqual(pins["summary"]["reasons"].get(
                    "artifact_available_at"), 1)
                self.assertGreaterEqual(pins["summary"]["reasons"].get(
                    "artifact_max_input_availability", 0), 1)
                limits = {item["code"]: item for item in pins["limits"]}
                self.assertIn("artifact_without_member_source_identity", limits)
                self.assertFalse(limits[
                    "artifact_without_member_source_identity"]["legacy"])
                before_bytes = path.read_bytes()
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    dry_run=True)
                self.assertEqual(path.read_bytes(), before_bytes)
                appearance = dry["kinds"]["appearance"]
                protected = {entry["entityKey"][0] + "/" +
                                 entry["entityKey"][1] + "@" +
                                 entry["versionKey"]: entry
                             for entry in appearance["protectedSample"]}
                self.assertIn(
                    "g1/p1@2026-12-04T09:00:00+00:00", protected)
                self.assertEqual(
                    protected["g1/p1@2026-12-04T09:00:00+00:00"]
                    ["protectedReason"], "artifact_fit_cutoff")
                eligible = {(entry["entityKey"][0], entry["versionKey"])
                            for entry in appearance["candidateSample"]}
                self.assertIn(("g1", "2026-12-02T00:00:00+00:00"), eligible)
                self.assertIn(("g0", "2026-11-01T00:00:00+00:00"), eligible)
                self.assertNotIn(
                    ("g1", "2026-12-04T09:00:00+00:00"), eligible)
                self.assertGreaterEqual(dry["protectionLimitCount"], 1)
                # Public CLI maintenance dry-run reaches the same protection.
                cli_main = importlib.import_module("fantasy_projections.__main__")
                with mock.patch.dict(os.environ, {}, clear=True):
                    with mock.patch.object(sys, "argv", [
                            "fantasy_projections", "--db", str(path),
                            "maintenance", "--league", "1",
                            "--input-retention-days", "1", "--dry-run"]):
                        buffer = io.StringIO()
                        with redirect_stdout(buffer):
                            cli_main.cli()
                        cli_out = json.loads(buffer.getvalue())
                cli_protected = {
                    entry["versionKey"]
                    for entry in cli_out["inputRetention"]["kinds"]
                    ["appearance"]["protectedSample"]
                    if entry["entityKey"] == ["g1", "p1"]}
                self.assertEqual(
                    cli_protected, {"2026-12-04T09:00:00+00:00"})
                self.assertEqual(path.read_bytes(), before_bytes)
                # Explicit opt-in remains required; omission never writes.
                with self.assertRaises(ValueError):
                    input_retention.expire_compact_inputs(
                        db, now="2026-12-25T00:00:00+00:00")
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 3)
                self.assertEqual(applied["sourceRevisionAuditRowsWritten"], 3)
                self.assertEqual(
                    _appearance_versions(db, "g1", "p1"),
                    ["2026-12-04T09:00:00+00:00"])
                self.assertEqual(_appearance_versions(db, "g0", "p0"), [])
                self.assertEqual(
                    db.execute(
                        """SELECT known_from FROM appearances
                           WHERE game='g0' AND player='p0'""").fetchone()[0],
                    "2026-11-03T00:00:00+00:00")
                audit = input_retention.expiry_audit_trail(db)
                self.assertEqual(
                    sorted((tuple(row["entityKey"]), row["versionKey"])
                           for row in audit
                           if row["entityKey"][0] in ("g1", "g0")),
                    [(("g0", "p0"), "2026-11-01T00:00:00+00:00"),
                     (("g0", "p0"), "2026-11-02T00:00:00+00:00"),
                     (("g1", "p1"), "2026-12-02T00:00:00+00:00")])
                self.assertTrue(input_retention.retention_runs(db))
                for cutoff in (FIT_NOON, "2026-12-04T07:00:00-05:00"):
                    resolved = revision_store.resolve_at(
                        db, revision_store.APPEARANCE, "g1", "p1", cutoff)
                    self.assertEqual(resolved["status"], "available")
                    self.assertEqual(resolved["knownFrom"],
                                     "2026-12-04T09:00:00+00:00")
                    self.assertEqual(resolved["body"]["pts"], 20)
                    self.assertEqual(resolved["bodySha256"], before_digest)
                coverage = input_retention.compact_input_coverage(
                    db, as_of=FIT_NOON, kind="appearance")
                self.assertTrue(coverage["strictPointInTime"])
                self.assertFalse(coverage["kinds"]["appearance"]["expired"])
                lost = input_retention.expired_evidence_at(db, FIT_NOON)
                self.assertNotIn(
                    "APPEARANCE_HISTORICAL_REVISION_EXPIRED",
                    lost["approximations"])
            finally:
                db.close()

    def test_offset_fit_cutoff_and_date_only_subsecond_inclusive_policy(self):
        with _tmpdir() as tmp:
            offset_db = connect(Path(tmp) / "offset.db")
            try:
                _save_revisions(offset_db, "g1", "p1", (
                    ("2026-12-02T00:00:00+00:00", 10),
                    ("2026-12-04T04:00:00-05:00", 20),
                    ("2026-12-04T11:00:00-05:00", 30),
                ))
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0},
                    fit_cutoff="2026-12-04T07:00:00-05:00",
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1")
                _store_artifact(offset_db, artifact)
                pins = input_retention.collect_protection_pins(offset_db)
                fit_pin = next(pin for pin in pins["asOf"]
                               if pin["reason"] == "artifact_fit_cutoff")
                self.assertEqual(fit_pin["atText"], FIT_NOON)
                self.assertFalse(fit_pin["dateOnly"])
                before = revision_store.resolve_at(
                    offset_db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-04T07:00:00-05:00")
                self.assertEqual(before["body"]["pts"], 20)
                dry = input_retention.expire_compact_inputs(
                    offset_db, retention_days=1,
                    now="2026-12-25T00:00:00+00:00", dry_run=True)
                self.assertEqual(
                    [entry["versionKey"] for entry in
                     dry["kinds"]["appearance"]["protectedSample"]],
                    ["2026-12-04T09:00:00+00:00"])
                applied = input_retention.expire_compact_inputs(
                    offset_db, retention_days=1,
                    now="2026-12-25T00:00:00+00:00")
                offset_db.commit()
                self.assertEqual(
                    _appearance_versions(offset_db, "g1", "p1"),
                    ["2026-12-04T09:00:00+00:00"])
                after = revision_store.resolve_at(
                    offset_db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-04T07:00:00-05:00")
                self.assertEqual(after["status"], "available")
                self.assertEqual(after["body"]["pts"], 20)
                self.assertEqual(after["bodySha256"], before["bodySha256"])
            finally:
                offset_db.close()
        with _tmpdir() as tmp:
            date_db = connect(Path(tmp) / "date-only.db")
            try:
                _save_revisions(date_db, "g1", "p1", (
                    ("2026-12-04T16:00:00+00:00", 10),
                    ("2026-12-04T23:59:59.500000+00:00", 20),
                    ("2026-12-05T01:00:00+00:00", 30),
                ))
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0},
                    fit_cutoff="2026-12-04",
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1")
                _store_artifact(date_db, artifact)
                pins = input_retention.collect_protection_pins(date_db)
                fit_pin = next(pin for pin in pins["asOf"]
                               if pin["reason"] == "artifact_fit_cutoff")
                self.assertEqual(
                    fit_pin["atText"], "2026-12-04T23:59:59.999999+00:00")
                self.assertTrue(fit_pin["dateOnly"])
                dry = input_retention.expire_compact_inputs(
                    date_db, retention_days=1,
                    now="2026-12-25T00:00:00+00:00", dry_run=True)
                protected = {
                    entry["versionKey"]: entry["protectedReason"]
                    for entry in dry["kinds"]["appearance"]["protectedSample"]}
                self.assertEqual(
                    protected,
                    {"2026-12-04T23:59:59.500000+00:00":
                     "artifact_fit_cutoff"})
                applied = input_retention.expire_compact_inputs(
                    date_db, retention_days=1,
                    now="2026-12-25T00:00:00+00:00")
                date_db.commit()
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(
                    _appearance_versions(date_db, "g1", "p1"),
                    ["2026-12-04T23:59:59.500000+00:00"])
                resolved = revision_store.resolve_at(
                    date_db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-04T23:59:59.999999+00:00")
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["body"]["pts"], 20)
            finally:
                date_db.close()

    def test_later_calibration_and_component_cutoffs_stay_separate(self):
        with _tmpdir() as tmp:
            db = connect(Path(tmp) / "cutoffs.db")
            try:
                _save_revisions(db, "g1", "p1", (
                    ("2026-12-03T10:00:00+00:00", 10),
                    ("2026-12-04T09:00:00+00:00", 20),
                    ("2026-12-04T16:00:00+00:00", 30),
                    ("2026-12-04T20:00:00+00:00", 40),
                ), day="2026-12-03")
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0}, fit_cutoff=FIT_NOON,
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1",
                    calibration_information_cutoff=(
                        "2026-12-04T17:00:00+00:00"),
                    artifact_cutoffs={
                        "threshold_grid": "2026-12-03T12:00:00+00:00"})
                _store_artifact(db, artifact)
                pins = input_retention.collect_protection_pins(db)
                reasons = pins["summary"]["reasons"]
                for reason in ("artifact_fit_cutoff",
                               "artifact_calibration_cutoff",
                               "artifact_component_cutoff:threshold_grid",
                               "artifact_available_at"):
                    self.assertEqual(reasons.get(reason), 1, reason)
                by_reason = {pin["reason"]: pin for pin in pins["asOf"]}
                self.assertEqual(
                    by_reason["artifact_fit_cutoff"]["atText"], FIT_NOON)
                self.assertEqual(
                    by_reason["artifact_calibration_cutoff"]["atText"],
                    "2026-12-04T17:00:00+00:00")
                self.assertEqual(
                    by_reason["artifact_component_cutoff:threshold_grid"]
                    ["atText"], "2026-12-03T12:00:00+00:00")
                self.assertEqual(
                    by_reason["artifact_available_at"]["atText"],
                    "2026-12-06T00:00:00+00:00")
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    dry_run=True)
                protected = {
                    entry["versionKey"]: entry["protectedReason"]
                    for entry in dry["kinds"]["appearance"]["protectedSample"]}
                self.assertEqual(protected, {
                    "2026-12-03T10:00:00+00:00":
                        "artifact_component_cutoff:threshold_grid",
                    "2026-12-04T09:00:00+00:00":
                        "artifact_fit_cutoff",
                    "2026-12-04T16:00:00+00:00":
                        "artifact_calibration_cutoff",
                })
                self.assertEqual(
                    dry["kinds"]["appearance"]["candidateRows"], 0)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 0)
                self.assertEqual(len(_appearance_versions(db, "g1", "p1")), 3)
            finally:
                db.close()

    def test_precise_member_version_pins_protect_fitted_member(self):
        with _tmpdir() as tmp:
            db = connect(Path(tmp) / "member.db")
            try:
                _save_revisions(db, "g1", "p1", (
                    ("2026-12-02T00:00:00+00:00", 10),
                    ("2026-12-04T09:00:00+00:00", 20),
                    ("2026-12-04T16:00:00+00:00", 30),
                    ("2026-12-04T20:00:00+00:00", 40),
                ))
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0},
                    fit_cutoff="2026-12-04T18:00:00+00:00",
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1",
                    max_input_availability="2026-12-04T18:00:00+00:00",
                    inputs=[{
                        "source": "appearances",
                        "revisionId": "appearances:retained-member",
                        "availableAt": "2026-12-04T04:00:00-05:00",
                        "knownFrom": "2026-12-04T04:00:00-05:00",
                        "evidenceQuality": "recorded_observation",
                        "gameId": "g1", "playerId": "p1",
                        "role": "player_history",
                    }])
                _store_artifact(db, artifact)
                pins = input_retention.collect_protection_pins(db)
                member_pins = [
                    pin for pin in pins["exact"]
                    if pin["reason"] == "artifact_member_version_pin"]
                self.assertEqual(len(member_pins), 1)
                self.assertEqual(member_pins[0]["kind"], "appearance")
                self.assertEqual(member_pins[0]["entityKey"],
                                 ("g1", "p1"))
                self.assertEqual(member_pins[0]["versionKey"],
                                 "2026-12-04T09:00:00+00:00")
                self.assertEqual(pins["summary"]["memberVersionPins"], 1)
                self.assertEqual(pins["limits"], [])
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    dry_run=True)
                protected = {
                    entry["versionKey"]: entry["protectedReason"]
                    for entry in dry["kinds"]["appearance"]["protectedSample"]}
                self.assertEqual(protected, {
                    "2026-12-04T09:00:00+00:00":
                        "artifact_member_version_pin",
                    "2026-12-04T16:00:00+00:00":
                        "artifact_fit_cutoff",
                })
                self.assertEqual(
                    [entry["versionKey"] for entry in
                     dry["kinds"]["appearance"]["candidateSample"]],
                    ["2026-12-02T00:00:00+00:00"])
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(
                    _appearance_versions(db, "g1", "p1"),
                    ["2026-12-04T09:00:00+00:00",
                     "2026-12-04T16:00:00+00:00"])
                fitted = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-04T09:00:00+00:00")
                self.assertEqual(fitted["status"], "available")
                self.assertEqual(fitted["body"]["pts"], 20)
            finally:
                db.close()

    def test_old_artifacts_without_member_identity_report_limits(self):
        with _tmpdir() as tmp:
            db = connect(Path(tmp) / "old.db")
            try:
                _save_revisions(db, "g_legacy", "p_legacy", (
                    ("2026-12-03T00:00:00+00:00", 10),
                    ("2026-12-04T16:00:00+00:00", 20),
                    ("2026-12-05T00:00:00+00:00", 30),
                ), day="2026-12-04")
                _save_revisions(db, "g_exact", "p_exact", (
                    ("2026-12-02T00:00:00+00:00", 5),
                    ("2026-12-04T09:00:00+00:00", 15),
                    ("2026-12-04T16:00:00+00:00", 25),
                ))
                legacy = {
                    "modelVersion": "legacy-model", "through": "2026-12-04",
                    "scoreThresholds": [], "cdf": [], "trainCases": 1,
                }
                db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                           ("validation:s1:legacy-model", pack(legacy)))
                artifact = replay_origin.make_artifact(
                    "calibration", {"scale": 1.0}, fit_cutoff=FIT_NOON,
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version="m1", scoring_version_value="s1",
                    version="v1")
                _store_artifact(db, artifact)
                pins = input_retention.collect_protection_pins(db)
                limits = pins["limits"]
                self.assertEqual(
                    sorted(item["artifact"] for item in limits),
                    sorted([replay_origin.artifact_key(artifact),
                            "validation:s1:legacy-model"]))
                self.assertTrue(all(
                    item["code"] == "artifact_without_member_source_identity"
                    for item in limits))
                legacy_limit = next(item for item in limits
                                    if item["legacy"])
                self.assertEqual(legacy_limit["fitCutoff"], "2026-12-04")
                versioned_limit = next(item for item in limits
                                       if not item["legacy"])
                self.assertEqual(versioned_limit["fitCutoff"], FIT_NOON)
                self.assertEqual(
                    pins["summary"]["protectionLimits"], 2)
                self.assertTrue(any("protection limit" in warning
                                    for warning in pins["warnings"]))
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    dry_run=True)
                protected = {
                    (entry["entityKey"][0], entry["versionKey"]):
                        entry["protectedReason"]
                    for entry in dry["kinds"]["appearance"]["protectedSample"]}
                self.assertEqual(protected, {
                    ("g_legacy", "2026-12-03T00:00:00+00:00"):
                        "artifact_fit_cutoff",
                    ("g_legacy", "2026-12-04T16:00:00+00:00"):
                        "artifact_fit_cutoff",
                    ("g_exact", "2026-12-04T09:00:00+00:00"):
                        "artifact_fit_cutoff",
                })
                self.assertEqual(dry["protectionLimitCount"], 2)
                self.assertEqual(len(dry["protectionLimits"]), 2)
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00")
                db.commit()
                self.assertEqual(_appearance_versions(
                    db, "g_legacy", "p_legacy"),
                    ["2026-12-03T00:00:00+00:00",
                     "2026-12-04T16:00:00+00:00"])
                self.assertEqual(_appearance_versions(
                    db, "g_exact", "p_exact"),
                    ["2026-12-04T09:00:00+00:00"])
            finally:
                db.close()

    def test_external_predeclaration_exact_dateonly_refs_and_limits(self):
        with _tmpdir() as tmp:
            db = connect(Path(tmp) / "manifest.db")
            manifest = Path(tmp) / "predeclaration.json"
            try:
                _save_revisions(db, "g_fit", "p_fit", (
                    ("2026-12-04T09:00:00+00:00", 10),
                    ("2026-12-04T16:00:00+00:00", 20),
                    ("2026-12-05T00:00:00+00:00", 30),
                ))
                _save_revisions(db, "g_ref", "p_ref", (
                    ("2026-12-02T00:00:00+00:00", 11),
                    ("2026-12-03T00:00:00+00:00", 12),
                    ("2026-12-04T00:00:00+00:00", 13),
                ))
                _save_revisions(db, "g_sub", "p_sub", (
                    ("2026-12-04T16:00:00+00:00", 21),
                    ("2026-12-04T23:59:59.500000+00:00", 22),
                    ("2026-12-05T02:00:00+00:00", 23),
                ))
                db.execute("""CREATE TABLE opportunity_feature_revisions (
                    game TEXT NOT NULL, team TEXT NOT NULL,
                    feature_version TEXT NOT NULL, date TEXT NOT NULL,
                    known_from TEXT NOT NULL, known_until TEXT,
                    body BLOB NOT NULL,
                    PRIMARY KEY(game,team,feature_version,known_from)
                  ) WITHOUT ROWID""")
                for stamp, until, usage in (
                        ("2026-12-04T16:00:00+00:00",
                         "2026-12-05T00:00:00+00:00", 0.2),
                        ("2026-12-05T00:00:00+00:00", None, 0.4)):
                    db.execute(
                        """INSERT INTO opportunity_feature_revisions
                           (game,team,feature_version,date,known_from,
                            known_until,body) VALUES (?,?,?,?,?,?,?)""",
                        ("g1", "DEN", "v1", "2026-12-04", stamp, until,
                         pack({"usage": usage})))
                db.commit()
                manifest.write_text(json.dumps({
                    "fitInformationCutoff": "2026-12-04T12:00:00Z",
                    "calibrationInformationCutoff": "2026-12-04",
                    "artifactCutoffs": {
                        "component": "2026-12-04T18:00:00Z"},
                    "retainedVersionReferences": [
                        {"kind": "appearance",
                         "entityKey": ["g_ref", "p_ref"],
                         "versionKey": "2026-12-02T00:00:00Z"},
                        {"kind": "opportunity_features",
                         "entityKey": ["g1", "DEN", "v1"],
                         "versionKey": "2026-12-04T16:00:00Z"},
                    ],
                }), encoding="utf-8")
                pins = input_retention.collect_protection_pins(
                    db, extra_manifests=[manifest])
                reasons = pins["summary"]["reasons"]
                self.assertEqual(reasons.get("manifest:fitInformationCutoff"), 1)
                self.assertEqual(
                    reasons.get("manifest:calibrationInformationCutoff"), 1)
                self.assertEqual(
                    reasons.get("manifest:artifactCutoffs:component"), 1)
                self.assertGreaterEqual(reasons.get("manifest:memberVersionPin"), 1)
                date_pin = next(
                    pin for pin in pins["asOf"]
                    if pin["reason"] == "manifest:calibrationInformationCutoff")
                self.assertEqual(
                    date_pin["atText"], "2026-12-04T23:59:59.999999+00:00")
                self.assertTrue(date_pin["dateOnly"])
                exact_pairs = {
                    (pin["kind"], tuple(pin["entityKey"]), pin["versionKey"])
                    for pin in pins["exact"]
                    if pin["reason"] == "manifest:memberVersionPin"}
                self.assertIn(
                    ("appearance", ("g_ref", "p_ref"),
                     "2026-12-02T00:00:00+00:00"), exact_pairs)
                self.assertIn(
                    ("opportunity_features", ("g1", "DEN", "v1"),
                     "2026-12-04T16:00:00+00:00"), exact_pairs)
                self.assertEqual(pins["limits"], [])
                dry = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest], dry_run=True)
                protected = {
                    (entry["kind"], entry["entityKey"][0],
                     entry["versionKey"]): entry["protectedReason"]
                    for kind in ("appearance", "opportunity_feature_revision")
                    for entry in dry["kinds"][kind]["protectedSample"]}
                self.assertEqual(protected.get(
                    ("appearance", "g_ref",
                     "2026-12-02T00:00:00+00:00")),
                    "manifest:memberVersionPin")
                self.assertEqual(protected.get(
                    ("appearance", "g_sub",
                     "2026-12-04T23:59:59.500000+00:00")),
                    "manifest:calibrationInformationCutoff")
                self.assertEqual(protected.get(
                    ("appearance", "g_fit",
                     "2026-12-04T09:00:00+00:00")),
                    "manifest:fitInformationCutoff")
                self.assertEqual(protected.get(
                    ("appearance", "g_fit",
                     "2026-12-04T16:00:00+00:00")),
                    "manifest:artifactCutoffs:component")
                self.assertEqual(protected.get(
                    ("appearance", "g_sub",
                     "2026-12-04T16:00:00+00:00")),
                    "manifest:artifactCutoffs:component")
                self.assertEqual(protected.get(
                    ("opportunity_feature_revision", "g1",
                     "2026-12-04T16:00:00+00:00")),
                    "manifest:memberVersionPin")
                eligible_appearance = {
                    (entry["entityKey"][0], entry["versionKey"])
                    for entry in dry["kinds"]["appearance"]["candidateSample"]}
                self.assertEqual(
                    eligible_appearance,
                    {("g_ref", "2026-12-03T00:00:00+00:00")})
                applied = input_retention.expire_compact_inputs(
                    db, retention_days=1, now="2026-12-25T00:00:00+00:00",
                    extra_manifests=[manifest])
                db.commit()
                self.assertEqual(applied["kinds"]["appearance"]["expiredRows"], 1)
                self.assertEqual(
                    _appearance_versions(db, "g_ref", "p_ref"),
                    ["2026-12-02T00:00:00+00:00"])
                self.assertEqual(
                    _appearance_versions(db, "g_fit", "p_fit"),
                    ["2026-12-04T09:00:00+00:00",
                     "2026-12-04T16:00:00+00:00"])
                self.assertEqual(
                    _appearance_versions(db, "g_sub", "p_sub"),
                    ["2026-12-04T16:00:00+00:00",
                     "2026-12-04T23:59:59.500000+00:00"])
                # A predeclaration without retained member references reports
                # the protection limit explicitly.
                old_manifest = Path(tmp) / "old-manifest.json"
                old_manifest.write_text(json.dumps({
                    "fitCutoff": "2026-12-04"}), encoding="utf-8")
                old_pins = input_retention.collect_protection_pins(
                    db, extra_manifests=[old_manifest])
                limit = next(
                    item for item in old_pins["limits"]
                    if item["code"] ==
                    "manifest_without_member_version_references")
                self.assertEqual(limit["manifestCutoffPins"], 1)
                self.assertIn("old-manifest.json", limit["manifest"])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
