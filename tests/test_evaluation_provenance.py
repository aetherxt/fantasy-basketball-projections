"""Regression tests for evaluation provenance."""
from __future__ import annotations

from datetime import date
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

from . import backtest
from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_evidence_kind as mek
from . import ml_replay as mr
from . import replay_origin as replay
from . import service
from .model import VERSION
from .model import scoring_version
from .service import _save_appearances
from .service import _save_team_games
from .service import connect
from .service import pack


# Backtest provenance

STANDARD_WEIGHTS = {
    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
    "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8,
}

# Captured from the unmodified baseline for the 30-game/limit=3/lead_days=1
# fixture with snapshot issued 2026-03-10 (same fixture as test_replay_origin).
BASELINE_FIXTURE_CASE_IDS = [
    "2026-02-23T12:00:00+00:00|2026-02-24|p0|g27",
    "2026-02-25T12:00:00+00:00|2026-02-26|p0|g28",
    "2026-02-27T12:00:00+00:00|2026-02-28|p0|g29",
]
BASELINE_FIXTURE_MODELS_SHA256 = (
    "d6c6b366c25362f96745de2d5d6b828aff62700000d6de5ef804bb22bfa0debc")
BASELINE_FIXTURE_METRICS = {
    "empirical": {"crps": -0.0, "iqrCoverage": 1.0,
                  "iqrMeanWidth": 0.0, "medianMae": 0.0,
                  "thresholdBrier": 0.0},
    "ensemble": {"crps": 0.5135, "iqrCoverage": 1.0,
                 "iqrMeanWidth": 1.0417, "medianMae": 0.0,
                 "thresholdBrier": 0.001},
    "game_totals": {"crps": 1.9203, "iqrCoverage": 1.0,
                    "iqrMeanWidth": 10.0, "medianMae": 1.5833,
                    "thresholdBrier": 0.0021},
    "quarter": {"crps": 1.7512, "iqrCoverage": 1.0,
                "iqrMeanWidth": 9.5833, "medianMae": 0.6667,
                "thresholdBrier": 0.0022},
}


def make_row(day, *, game=None, player="p0", team="DEN", opponent="LAL",
             minutes=30.0, starter=True, fga=16, fgm=7, fg3a=5, fg3m=2,
             fta=4, ftm=3, oreb=1, dreb=5, ast=4, stl=1, blk=0, tov=2,
             pf=2):
    row = {
        "game": game or f"g-{player}-{day}", "date": day, "player": player,
        "team": team, "opponent": opponent, "min": minutes, "starter": starter,
        "status": "played", "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m,
        "fta": fta, "ftm": ftm, "oreb": oreb, "dreb": dreb, "ast": ast,
        "stl": stl, "blk": blk, "tov": tov, "pf": pf, "tf": 0, "ff": 0,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
    }
    cells = [{"seconds": minutes * 60 / 4, "attempts": [0, 0, 0],
              "makes": [0, 0, 0]} for _ in range(4)]
    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    row["quarter"] = cells
    cells[3]["attempts"] = [fga - fg3a, fg3a, fta]
    cells[3]["makes"] = [fgm - fg3m, fg3m, ftm]
    return row


def team_fixture_rows(game, day, *, pace=100.0, edge=0.0):
    rows = []
    for team, opp, off in (("DEN", "LAL", 114 + edge), ("LAL", "DEN", 114)):
        rows.append({
            "game": game, "date": day, "team": team, "opponent": opp,
            "pace": pace, "off_rating": off, "def_rating": 108.0,
            "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
            "opp_fta_per100": 20.0,
        })
    return rows


def build_history(db, *, count=30, start=date(2026, 1, 1), step=2,
                  player="p0"):
    save_time = f"{start.isoformat()}T00:00:00+00:00"
    rows = []
    for i in range(count):
        day = (start + timedelta(days=i * step)).isoformat()
        game = f"g{i}"
        rows.append(make_row(day, game=game, player=player))
        _save_team_games(db, team_fixture_rows(game, day), save_time)
    _save_appearances(db, rows, save_time)
    db.commit()


def insert_saved_snapshot(db, *, league="L", roster="R", season="2026",
                          issued="2026-01-01T00:00:00+00:00",
                          weights=None, player="p0", team="DEN"):
    weights = dict(weights or STANDARD_WEIGHTS)
    body = {
        "schemaVersion": 1, "modelVersion": VERSION,
        "scoringVersion": scoring_version(weights),
        "issuedAt": issued, "leagueId": league, "rosterId": roster,
        "season": season, "leagueName": "Test", "username": "tester",
        "scoringWeights": weights,
        "people": {player: {"id": player, "name": "Player 0",
                            "team": team, "nbaTeamId": team}},
        "roster": [{"playerId": player, "sleeperId": "s1",
                    "name": "Player 0"}],
        "forecasts": {}, "results": {}, "forms": {}, "sources": {},
        "state": "partial", "currentWeek": 8, "dataThrough": issued[:10],
        "validation": None, "scheduleWeeksByDate": {}, "rolePriors": None,
    }
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (league, roster, issued, pack(body)))
    db.commit()
    return body


class BacktestScoringProvenanceTest(unittest.TestCase):
    def test_snapshot_issued_after_every_origin_reports_excluded(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "d38-after.db")
            try:
                build_history(db)
                snapshot = {"issuedAt": "2026-03-10T12:00:00+00:00",
                            "scoringWeights": STANDARD_WEIGHTS}
                report = backtest.run(db, snapshot, ["p0"], limit=3,
                                      lead_days=1)
                origins = report["provenance"]["origins"]
                self.assertEqual(report["cases"], 3)
                self.assertEqual(len(origins), 3)
                self.assertTrue(all(item["origin"].startswith("2026-02-")
                                    for item in origins))
                for item in origins:
                    self.assertEqual(item["scoringSource"],
                                     "predeclared_default_fallback")
                    self.assertIs(item["snapshotScoringRequested"], True)
                    self.assertIs(item["snapshotScoringEligible"], False)
                    self.assertIs(item["scoringWeightsApplied"], False)
                    self.assertEqual(item["snapshotScoringStatus"],
                                     "excluded_later_than_origin")
                provenance = report["provenance"]
                self.assertIs(provenance["snapshotUsedAtOrigin"], False)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    True)
                self.assertIs(provenance["snapshotScoringRequested"], True)
                summary = provenance["snapshotScoringSummary"]
                self.assertEqual(summary["evaluatedOriginCount"], 3)
                self.assertEqual(summary["appliedOriginCount"], 0)
                self.assertEqual(summary["excludedLaterThanOriginCount"], 3)
                self.assertEqual(summary["otherFallbackOriginCount"], 0)
                self.assertEqual(summary["appliedOrigins"], [])
                self.assertEqual(
                    summary["excludedLaterThanOriginOrigins"],
                    [item["origin"] for item in origins])
                self.assertEqual(summary["otherFallbackOrigins"], [])
                self.assertEqual(
                    summary["reason"],
                    "EXCLUDED_LATER_THAN_ORIGIN_AT_ALL_ORIGINS")
                self.assertEqual(summary["snapshotIssuedAt"],
                                 "2026-03-10T12:00:00+00:00")
            finally:
                db.close()

    def test_snapshot_issued_before_every_origin_applies_all_origins(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "d38-before.db")
            try:
                # The preserved outcome cut excludes rows on/after the passed
                # snapshot's issued date.  Negative lead_days places every
                # evaluated origin on/after the issuance so the applied path
                # is exercised through the real entry point.
                build_history(db, count=45,
                              start=date(2025, 12, 1), step=2)
                snapshot = {"issuedAt": "2026-02-15T12:00:00+00:00",
                            "scoringWeights": STANDARD_WEIGHTS}
                report = backtest.run(db, snapshot, ["p0"], limit=3,
                                      lead_days=-7)
                origins = report["provenance"]["origins"]
                self.assertEqual(report["cases"], 3)
                self.assertEqual(len(origins), 3)
                for item in origins:
                    self.assertEqual(item["scoringSource"],
                                     "backtest_snapshot_known_at_origin")
                    self.assertIs(item["snapshotScoringRequested"], True)
                    self.assertIs(item["snapshotScoringEligible"], True)
                    self.assertIs(item["scoringWeightsApplied"], True)
                    self.assertEqual(item["snapshotScoringStatus"], "applied")
                provenance = report["provenance"]
                self.assertIs(provenance["snapshotUsedAtOrigin"], True)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    False)
                summary = provenance["snapshotScoringSummary"]
                self.assertEqual(summary["evaluatedOriginCount"], 3)
                self.assertEqual(summary["appliedOriginCount"], 3)
                self.assertEqual(summary["excludedLaterThanOriginCount"], 0)
                self.assertEqual(summary["otherFallbackOriginCount"], 0)
                self.assertEqual(summary["appliedOrigins"],
                                 [item["origin"] for item in origins])
                self.assertEqual(
                    summary["excludedLaterThanOriginOrigins"], [])
                self.assertEqual(summary["otherFallbackOrigins"], [])
                self.assertEqual(summary["reason"],
                                 "APPLIED_AT_ALL_ORIGINS")
            finally:
                db.close()

    def test_snapshot_issued_between_origins_reports_mixed_usage(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "d38-mixed.db")
            try:
                build_history(db, count=45,
                              start=date(2025, 12, 1), step=2)
                snapshot = {"issuedAt": "2026-02-17T12:00:00+00:00",
                            "scoringWeights": STANDARD_WEIGHTS}
                report = backtest.run(db, snapshot, ["p0"], limit=3,
                                      lead_days=-5)
                origins = report["provenance"]["origins"]
                self.assertEqual(report["cases"], 3)
                self.assertEqual(len(origins), 3)
                self.assertEqual(
                    [item["snapshotScoringStatus"] for item in origins],
                    ["excluded_later_than_origin", "applied", "applied"])
                self.assertEqual(
                    [item["scoringSource"] for item in origins],
                    ["predeclared_default_fallback",
                     "backtest_snapshot_known_at_origin",
                     "backtest_snapshot_known_at_origin"])
                self.assertEqual(
                    [item["snapshotScoringEligible"] for item in origins],
                    [False, True, True])
                self.assertEqual(
                    [item["scoringWeightsApplied"] for item in origins],
                    [False, True, True])
                provenance = report["provenance"]
                self.assertIs(provenance["snapshotUsedAtOrigin"], True)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    True)
                summary = provenance["snapshotScoringSummary"]
                origin_list = [item["origin"] for item in origins]
                self.assertEqual(summary["evaluatedOriginCount"], 3)
                self.assertEqual(summary["appliedOriginCount"], 2)
                self.assertEqual(summary["excludedLaterThanOriginCount"], 1)
                self.assertEqual(summary["otherFallbackOriginCount"], 0)
                self.assertEqual(summary["appliedOrigins"],
                                 origin_list[1:])
                self.assertEqual(
                    summary["excludedLaterThanOriginOrigins"],
                    origin_list[:1])
                self.assertEqual(summary["otherFallbackOrigins"], [])
                self.assertEqual(
                    summary["reason"],
                    "MIXED_APPLIED_AND_EXCLUDED_LATER_THAN_ORIGIN")
            finally:
                db.close()

    def test_snapshot_without_weights_and_missing_issued_at_are_fallback(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "d38-no-weights.db")
            try:
                build_history(db)
                snapshot = {"issuedAt": "2026-03-10T12:00:00+00:00"}
                report = backtest.run(db, snapshot, ["p0"], limit=3,
                                      lead_days=1)
                origins = report["provenance"]["origins"]
                self.assertEqual(report["cases"], 3)
                self.assertEqual(len(origins), 3)
                for item in origins:
                    self.assertEqual(item["scoringSource"],
                                     "predeclared_default_fallback")
                    self.assertIs(item["snapshotScoringRequested"], False)
                    self.assertIs(item["scoringWeightsApplied"], False)
                    self.assertEqual(item["snapshotScoringStatus"],
                                     "not_requested")
                provenance = report["provenance"]
                self.assertIs(provenance["snapshotUsedAtOrigin"], False)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    False)
                self.assertIs(provenance["snapshotScoringRequested"], False)
                summary = provenance["snapshotScoringSummary"]
                self.assertEqual(summary["evaluatedOriginCount"], 3)
                self.assertEqual(summary["appliedOriginCount"], 0)
                self.assertEqual(summary["excludedLaterThanOriginCount"], 0)
                self.assertEqual(summary["otherFallbackOriginCount"], 3)
                self.assertEqual(
                    summary["otherFallbackOrigins"],
                    [item["origin"] for item in origins])
                self.assertEqual(
                    summary["reason"],
                    "SNAPSHOT_SCORING_WEIGHTS_NOT_PROVIDED")

                # Requested weights without a parseable issued timestamp are
                # an other-fallback exclusion, not a later-than-origin one.
                for issued in (None, "not-a-timestamp"):
                    missing = {"scoringWeights": STANDARD_WEIGHTS}
                    if issued is not None:
                        missing["issuedAt"] = issued
                    report = backtest.run(db, missing, ["p0"], limit=3,
                                          lead_days=1)
                    provenance = report["provenance"]
                    self.assertEqual(report["cases"], 3)
                    self.assertTrue(provenance["origins"])
                    for item in provenance["origins"]:
                        self.assertIs(item["snapshotScoringRequested"], True)
                        self.assertIs(item["snapshotScoringEligible"], False)
                        self.assertIs(item["scoringWeightsApplied"], False)
                        self.assertEqual(
                            item["snapshotScoringStatus"],
                            "excluded_snapshot_issued_at_unavailable")
                    self.assertIs(provenance["snapshotUsedAtOrigin"], False)
                    self.assertIs(
                        provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                        False)
                    summary = provenance["snapshotScoringSummary"]
                    self.assertEqual(
                        summary["otherFallbackOriginCount"],
                        len(provenance["origins"]))
                    self.assertEqual(
                        summary["reason"],
                        "EXCLUDED_OTHER_FALLBACK_AT_ALL_ORIGINS")
            finally:
                db.close()

    def test_origin_known_league_scoring_keeps_snapshot_flags_separate(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "d38-origin-scoring.db"
            db = connect(path)
            try:
                build_history(db)
                origin_weights = {
                    "pts": 2.0, "reb": 1.0, "ast": 1.5, "stl": 2.0,
                    "blk": 2.0, "to": -1.0,
                }
                insert_saved_snapshot(
                    db, issued="2026-01-01T00:00:00+00:00",
                    weights=origin_weights)
                # A later pass-through snapshot requests weights that are
                # excluded at every origin; scoring still comes from the
                # origin-known saved league snapshot.
                snapshot = {"issuedAt": "2026-03-10T12:00:00+00:00",
                            "scoringWeights": STANDARD_WEIGHTS}
                report = backtest.run(
                    db, snapshot, ["p0"], limit=3, lead_days=1,
                    league="L", season="2026", roster="R")
                origins = report["provenance"]["origins"]
                self.assertEqual(report["cases"], 3)
                for item in origins:
                    self.assertEqual(item["scoringSource"],
                                     "origin_snapshot")
                    self.assertIs(item["scoringWeightsApplied"], False)
                    self.assertEqual(item["snapshotScoringStatus"],
                                     "excluded_later_than_origin")
                provenance = report["provenance"]
                self.assertIs(provenance["snapshotUsedAtOrigin"], False)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    True)
                self.assertEqual(
                    provenance["snapshotScoringSummary"]["appliedOriginCount"],
                    0)
                self.assertEqual(
                    provenance["snapshotScoringSummary"]
                    ["excludedLaterThanOriginCount"],
                    len(origins))

                # Without requested snapshot weights both flags are false
                # while origin-known scoring is still reported.
                no_weights = {"issuedAt": "2026-03-10T12:00:00+00:00"}
                report = backtest.run(
                    db, no_weights, ["p0"], limit=3, lead_days=1,
                    league="L", season="2026", roster="R")
                provenance = report["provenance"]
                self.assertEqual(report["cases"], 3)
                self.assertTrue(all(
                    item["scoringSource"] == "origin_snapshot"
                    for item in provenance["origins"]))
                self.assertIs(provenance["snapshotUsedAtOrigin"], False)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    False)
                self.assertIs(provenance["snapshotScoringRequested"], False)
                self.assertEqual(
                    provenance["snapshotScoringSummary"]["otherFallbackOrigins"],
                    [item["origin"] for item in provenance["origins"]])
            finally:
                db.close()

    def test_empty_evaluated_origins_report_reason_and_false_flags(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "d38-empty.db")
            try:
                build_history(db)
                snapshot = {"issuedAt": "2026-03-10T12:00:00+00:00",
                            "scoringWeights": STANDARD_WEIGHTS}
                report = backtest.run(db, snapshot, [], limit=3, lead_days=1)
                provenance = report["provenance"]
                self.assertEqual(report["cases"], 0)
                self.assertEqual(provenance["origins"], [])
                self.assertIs(provenance["snapshotUsedAtOrigin"], False)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    False)
                summary = provenance["snapshotScoringSummary"]
                self.assertEqual(summary["evaluatedOriginCount"], 0)
                self.assertEqual(summary["appliedOriginCount"], 0)
                self.assertEqual(summary["excludedLaterThanOriginCount"], 0)
                self.assertEqual(summary["otherFallbackOriginCount"], 0)
                self.assertEqual(summary["appliedOrigins"], [])
                self.assertEqual(
                    summary["excludedLaterThanOriginOrigins"], [])
                self.assertEqual(summary["otherFallbackOrigins"], [])
                self.assertEqual(summary["reason"], "NO_EVALUATED_ORIGINS")

                # A snapshot issued before every outcome row leaves no
                # evaluated origins once the existing outcome cut applies.
                early = {"issuedAt": "2025-01-01T00:00:00+00:00",
                         "scoringWeights": STANDARD_WEIGHTS}
                report = backtest.run(db, early, ["p0"], limit=3,
                                      lead_days=1)
                provenance = report["provenance"]
                self.assertEqual(report["cases"], 0)
                self.assertEqual(provenance["origins"], [])
                self.assertIs(provenance["snapshotUsedAtOrigin"], False)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    False)
                self.assertEqual(
                    provenance["snapshotScoringSummary"]["reason"],
                    "NO_EVALUATED_ORIGINS")
            finally:
                db.close()

    def test_existing_fixture_cases_metrics_and_ablation_unchanged(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "d38-golden.db")
            try:
                build_history(db)
                snapshot = {"issuedAt": "2026-03-10T12:00:00+00:00",
                            "scoringWeights": STANDARD_WEIGHTS}
                report = backtest.run(db, snapshot, ["p0"], limit=3,
                                      lead_days=1)
                self.assertEqual(report["cases"], 3)
                self.assertEqual(report["quarterEligibleCases"], 3)
                self.assertEqual(report["skippedChangedTeam"], 0)
                self.assertEqual(report["models"].keys(),
                                 BASELINE_FIXTURE_METRICS.keys())
                for mode, expected in BASELINE_FIXTURE_METRICS.items():
                    actual = {
                        key: value
                        for key, value in report["models"][mode].items()
                        if key != "attainment"}
                    self.assertEqual(actual, expected)
                digest = hashlib.sha256(json.dumps(
                    report["models"], sort_keys=True,
                    separators=(",", ":")).encode()).hexdigest()
                self.assertEqual(digest, BASELINE_FIXTURE_MODELS_SHA256)
                provenance = report["provenance"]
                self.assertEqual(provenance["caseIds"],
                                 BASELINE_FIXTURE_CASE_IDS)
                self.assertEqual(provenance["exclusions"], {})
                self.assertEqual(
                    provenance["approximations"],
                    ["UNCALIBRATED_FALLBACK_MISSING_ARTIFACT",
                     "ROSTER_AT_ORIGIN_UNAVAILABLE",
                     "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS",
                     "RETROSPECTIVE_PREFIX_FIT"])
            finally:
                db.close()

    def test_cli_backtest_reports_later_than_origin_provenance(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "d38-cli.db"
            db = connect(path)
            try:
                build_history(db)
                insert_saved_snapshot(
                    db, league="1411448359499075584",
                    issued="2026-03-10T12:00:00+00:00",
                    weights=STANDARD_WEIGHTS)
            finally:
                db.close()
            track_root = Path(__file__).resolve().parent.parent
            env = dict(os.environ)
            env["PYTHONPATH"] = str(track_root)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "--db",
                 str(path), "backtest", "--league", "1411448359499075584",
                 "--player", "p0", "--games", "3", "--lead-days", "1"],
                cwd=str(track_root), env=env, capture_output=True,
                text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["cases"], 3)
            provenance = report["provenance"]
            self.assertIs(provenance["snapshotUsedAtOrigin"], False)
            self.assertIs(
                provenance["snapshotScoringExcludedWhenLaterThanOrigin"], True)
            self.assertEqual(
                [item["snapshotScoringStatus"]
                 for item in provenance["origins"]],
                ["excluded_later_than_origin"] * 3)


# Metadata source identity

def _authoritative_fit_manifest(*, cutoff, outcome_ids=(), date_range=None,
                                execution_timestamp="2026-12-20T00:00:00Z"):
    """Build an independently retained, authoritative consumer fit manifest."""
    cutoff_res = me.replay.resolve_cutoff(
        cutoff, label="D06 fit information cutoff")
    available = cutoff_res["latestAllowedInputAvailability"]
    return mr.make_consumer_fit_manifest(
        model_version=me.ENSEMBLE_VERSION,
        training_cutoff=cutoff,
        training_outcome_ids=list(outcome_ids),
        training_outcome_date_range=date_range,
        feature_version=me.mf.FEATURE_VERSION,
        preprocessing_version="ensemble_metadata_preprocessing_1",
        calibration_version="none",
        calibration_information_cutoff=None,
        execution_timestamp=execution_timestamp,
        inputs=[{
            "source": "official_box_publication",
            "revisionId": "d06-retained-fit-input-1",
            "availableAt": available,
            "evidenceQuality": "verified_publication",
        }],
        context="D06 authoritative metadata fixture")


def _rewrite_payload(artifact_dir, payload):
    """Rewrite payload.json and re-hash the artifact manifest legitimately."""
    artifact_dir = Path(artifact_dir)
    payload_path = artifact_dir / "payload.json"
    payload_bytes = mr.canonical_json(me.to_json_safe(payload)).encode("utf-8")
    payload_path.write_bytes(payload_bytes)
    manifest_path = artifact_dir / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["payload.json"] = hashlib.sha256(
        payload_bytes).hexdigest()
    manifest["manifestSha256"] = mr.canonical_sha256({
        key: value for key, value in manifest.items()
        if key != "manifestSha256"})
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


def _raw_metadata_artifact(artifact_dir, payload, *, cutoff="2026-04-30T00:00:00+00:00"):
    """Write a hash-valid legacy/unbound metadata artifact without a binding."""
    fit_manifest = payload.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        fit_manifest = _authoritative_fit_manifest(
            cutoff=cutoff, outcome_ids=[],
            execution_timestamp="2026-12-20T00:00:00Z")
    payload = copy.deepcopy(payload)
    payload.setdefault("fitManifest", fit_manifest)
    payload.setdefault("weightMetadataVersion", me.WEIGHT_METADATA_VERSION)
    payload.setdefault(
        "calibrationMetadataVersion", me.CALIBRATION_METADATA_VERSION)
    payload.setdefault("gatePolicyVersion", me.GATE_POLICY_VERSION)
    payload.setdefault("gateCriteriaSha256", me.FROZEN_GATE_CRITERIA_SHA256)
    payload.setdefault("rawPredictiveDrawsRetained", False)
    payload.setdefault("defaultModelUnchanged", True)
    payload.setdefault("activationAllowed", False)
    payload.setdefault("activationStatus", "experimental_not_activated")
    payload.setdefault("componentIds", ["baseline"])
    payload.setdefault("scoringVersion", "league-scoring-1")
    payload.setdefault("scoringWeights", {"pts": 1.0})
    mr.save_artifact(
        artifact_dir, me.to_json_safe(payload),
        candidate_id=me.METADATA_CANDIDATE_ID,
        candidate_version=me.ENSEMBLE_VERSION,
        training_cutoff=cutoff, fit_manifest=fit_manifest,
        source_versions={
            "evidenceKind": str(payload.get("evidenceKind") or "real")},
        scoring_version=str(payload["scoringVersion"]), arrays=None)


class D06MetadataSourceIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .test_ml_ensemble_evidence import build_real_contract_package
        from .test_ml_ensemble_evidence import _scrub_fixture_markers

        def pipeline_verifier(binding, context=None):
            return {"verified": True, "sourceId": "d06-pipeline-source-1"}

        package = _scrub_fixture_markers(build_real_contract_package())
        result = a10b.run_package_pipeline(
            package, bootstrap_replicates=2000,
            source_verifier=pipeline_verifier,
            created_utc="2026-12-22T00:00:00Z")
        payload = copy.deepcopy(result["metadataPayload"])
        # Pending weekly Lock-In metadata is owned by D04b/D04c; strip its
        # diagnostic status blocks so this test isolates D06 source identity.
        payload.pop("weeklyLockIn", None)
        payload.pop("gateReport", None)
        if isinstance(payload.get("calibration"), dict):
            payload["calibration"].pop("weeklyLockIn", None)
        assert mek.collect_evidence_markers(payload) == [], (
            mek.collect_evidence_markers(payload))
        cls.base_payload = payload
        cls.pipeline_result = result
        cls.scoring_weights = copy.deepcopy(
            payload["validation"]["scoringWeights"])
        cls.scoring_version = payload["validation"]["scoringVersion"]
        cls.component_ids = list(payload["validation"]["componentIds"])
        cls.fit_cutoff = payload["weights"]["fitInformationCutoff"]
        final_fit = cls.base_payload["weights"].get("finalFit") or {}
        date_range = None
        if final_fit.get("fitTargetDateMin") and final_fit.get(
                "fitTargetDateMax"):
            date_range = {
                "from": final_fit["fitTargetDateMin"],
                "to": final_fit["fitTargetDateMax"],
            }
        cls.base_payload["fitManifest"] = _authoritative_fit_manifest(
            cutoff=cls.fit_cutoff,
            outcome_ids=cls.base_payload["weights"].get(
                "trainingOutcomeIds") or [],
            date_range=date_range)
        cls.created = "2026-12-22T00:00:00Z"
        cls.source_versions = {
            "ensemble": me.ENSEMBLE_VERSION,
            "weightMetadata": me.WEIGHT_METADATA_VERSION,
            "calibrationMetadata": me.CALIBRATION_METADATA_VERSION,
            "inputContract": me.ENSEMBLE_INPUT_CONTRACT_VERSION,
            "featureVersion": me.mf.FEATURE_VERSION,
            "replayVersion": mr.REPLAY_VERSION,
            "originVersion": me.replay.ORIGIN_VERSION,
            "evidenceKind": "real",
        }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(
            prefix="d06-test-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _expected_facts(self):
        payload = self.base_payload
        validation = payload["validation"]
        case_manifest = validation["caseManifest"]
        split_summary = validation["splitManifest"]
        identity = payload["identity"]
        weights = payload["weights"]
        calibration = payload["calibration"]
        normalized_weights = {
            str(key): float(value)
            for key, value in sorted(self.scoring_weights.items())}
        return {
            "scoringVersion": str(self.scoring_version),
            "scoringWeightsSha256": mr.canonical_sha256(normalized_weights),
            "componentIds": [str(cid) for cid in self.component_ids],
            "identitySha256": identity.get("identitySha256"),
            "caseManifestSha256": case_manifest.get("manifestSha256"),
            "splitManifestSha256": split_summary.get("manifestSha256"),
            "trainingCutoff": me.replay.resolve_cutoff(
                self.fit_cutoff)["value"],
            "weightsFitManifestSha256": mr.canonical_sha256(
                weights["fitManifest"]),
            "weightsFitLedgerSha256": weights["fitLedgerSha256"],
            "calibrationFitManifestSha256": mr.canonical_sha256(
                calibration["fitManifest"]),
            "calibrationFitLedgerSha256": calibration["fitLedgerSha256"],
            "source": payload["source"],
            "sourceVersions": copy.deepcopy(self.source_versions),
        }

    def _retained_verifier(self, expected=None, calls=None):
        expected = expected or self._expected_facts()
        calls = calls if calls is not None else []

        def verifier(binding, context=None):
            calls.append((copy.deepcopy(binding), context))
            if binding.get("scope") != me.METADATA_SOURCE_IDENTITY_SCOPE:
                return {"verified": False, "errors": ["wrong_scope"],
                        "reason": "verifier invoked for a non-metadata scope"}
            identity = binding.get("sourceIdentity") or {}
            schema = identity.get("schema") or {}
            cases = identity.get("cases") or {}
            fit = identity.get("fit") or {}
            export = identity.get("export") or {}
            weights = fit.get("weights") or {}
            calibration = fit.get("calibration") or {}
            checks = {
                "scoringVersion":
                    schema.get("scoringVersion")
                    == expected["scoringVersion"],
                "scoringWeightsSha256":
                    schema.get("scoringWeightsSha256")
                    == expected["scoringWeightsSha256"],
                "componentIds":
                    list(schema.get("componentIds") or [])
                    == expected["componentIds"],
                "identitySha256":
                    cases.get("identitySha256")
                    == expected["identitySha256"],
                "caseManifestSha256":
                    cases.get("caseManifestSha256")
                    == expected["caseManifestSha256"],
                "splitManifestSha256":
                    cases.get("splitManifestSha256")
                    == expected["splitManifestSha256"],
                "trainingCutoff":
                    fit.get("trainingCutoff")
                    == expected["trainingCutoff"],
                "weightsFitManifestSha256":
                    weights.get("fitManifestSha256")
                    == expected["weightsFitManifestSha256"],
                "weightsFitLedgerSha256":
                    weights.get("fitLedgerSha256")
                    == expected["weightsFitLedgerSha256"],
                "calibrationFitManifestSha256":
                    calibration.get("fitManifestSha256")
                    == expected["calibrationFitManifestSha256"],
                "calibrationFitLedgerSha256":
                    calibration.get("fitLedgerSha256")
                    == expected["calibrationFitLedgerSha256"],
                "source": export.get("source") == expected["source"],
                "sourceVersions":
                    export.get("sourceVersions")
                    == expected["sourceVersions"],
                "evidenceKind": export.get("evidenceKind") == "real",
            }
            failed = sorted(key for key, passed in checks.items() if not passed)
            if failed:
                return {
                    "verified": False,
                    "errors": ["retained_source_mismatch"],
                    "reason": "binding disagrees with retained package/fit "
                              f"source: {failed}",
                }
            return {
                "verified": True,
                "sourceId": "d06-retained-package-source-1",
                "scope": me.METADATA_SOURCE_IDENTITY_SCOPE,
                "bindingSha256": identity.get("bindingSha256"),
            }
        return verifier, calls

    def _save_positive(self, name="meta", *, verifier=None,
                       payload=None, expected_source_identity=None):
        path = self.tmp / name
        return me.save_ensemble_metadata(
            path, copy.deepcopy(payload or self.base_payload),
            scoring_version=self.scoring_version,
            scoring_weights=self.scoring_weights,
            component_ids=self.component_ids,
            training_cutoff=self.fit_cutoff,
            evidence_kind="real", created_utc=self.created,
            source_verifier=verifier or self._retained_verifier()[0],
            expected_source_identity=expected_source_identity), path

    def test_two_flag_self_assertion_rejected_on_save_and_old_load(self):
        weights = {"pts": 1.0}
        payload = {
            "evidenceKind": "real",
            "evidenceDisposition": {
                "authoritativeEligible": True,
                "sourceIdentityVerified": True,
            },
            "activationAllowed": False,
        }
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.save_ensemble_metadata(
                self.tmp / "self-asserted", payload,
                scoring_version="league-scoring-1",
                scoring_weights=weights, component_ids=["baseline"],
                training_cutoff="2026-04-30",
                evidence_kind="real", created_utc=self.created)
        # An old hash-valid artifact with the same two-flag self-assertion is
        # never promoted on load: authoritative access is rejected, and the
        # default load also rejects the persisted authority claim.
        legacy = self.tmp / "legacy-two-flag"
        _raw_metadata_artifact(legacy, payload)
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(
                legacy, require_authoritative=True)
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(legacy)

    def test_positive_fixture_save_load_requires_current_verifier(self):
        calls = []
        _manifest, path = self._save_positive(
            "positive", verifier=self._retained_verifier(calls=calls)[0])
        self.assertEqual(calls[0][1], "ensemble metadata save")
        saved = json.loads((path / "payload.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["evidenceKind"], "real")
        self.assertTrue(saved["authoritativeEligible"])
        self.assertTrue(saved["realEvidenceBound"])
        self.assertTrue(saved["sourceIdentityVerified"])
        self.assertEqual(saved["blockerCodes"], [])
        self.assertTrue(
            saved["evidenceDisposition"]["sourceVerification"]["verified"])
        self.assertEqual(
            saved["evidenceDisposition"]["sourceVerification"]["sourceId"],
            "d06-retained-package-source-1")
        record = saved["sourceIdentity"]
        self.assertEqual(
            record["contractVersion"], me.METADATA_SOURCE_IDENTITY_VERSION)
        self.assertEqual(record["scope"], me.METADATA_SOURCE_IDENTITY_SCOPE)
        for section in ("schema", "cases", "fit", "export"):
            self.assertIn(section, record)
        self.assertEqual(len(record["bindingSha256"]), 64)
        # Positive load with the independent verifier.
        load_calls = []
        loaded = me.load_ensemble_metadata(
            path, require_authoritative=True,
            source_verifier=self._retained_verifier(calls=load_calls)[0])
        self.assertEqual(load_calls[0][1], "ensemble metadata load")
        self.assertTrue(loaded["payload"]["authoritativeEligible"])
        self.assertTrue(loaded["payload"]["realEvidenceBound"])
        self.assertTrue(loaded["payload"]["sourceIdentityVerified"])
        self.assertEqual(loaded["payload"]["blockerCodes"], [])
        self.assertTrue(loaded["sourceIdentityVerified"])
        self.assertTrue(loaded["authoritativeEligible"])
        self.assertTrue(loaded["realEvidenceBound"])
        full = loaded["sourceIdentity"]
        for section in ("schema", "cases", "fit", "export"):
            self.assertEqual(full[section], record[section])
        self.assertEqual(full["bindingSha256"], record["bindingSha256"])
        # Reload without any verifier: saved verification flags are not proof.
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(path)
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(
                path, require_authoritative=True)
        # A refusing verifier and a raising verifier both fail closed.
        def refusing(binding, context=None):
            return {"verified": False, "errors": ["retained_source_refused"],
                    "reason": "retained source rejected"}

        with self.assertRaisesRegex(ValueError, "retained_source_refused"):
            me.load_ensemble_metadata(
                path, require_authoritative=True, source_verifier=refusing)
        with self.assertRaisesRegex(ValueError, "retained_source_refused"):
            me.load_ensemble_metadata(path, source_verifier=refusing)

        def raising(binding, context=None):
            raise RuntimeError("source store unavailable")

        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_ERROR_CODE):
            me.load_ensemble_metadata(
                path, require_authoritative=True, source_verifier=raising)

    def test_wrong_verifier_scope_and_expected_identity_rejected(self):
        # Verifier echoing a different scope cannot qualify metadata.
        def wrong_scope(binding, context=None):
            return {"verified": True, "scope": "other_candidate_metadata",
                    "sourceId": "d06-wrong-scope"}

        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            self._save_positive("wrong-returned-scope", verifier=wrong_scope)

        def wrong_binding(binding, context=None):
            return {"verified": True, "bindingSha256": "0" * 64,
                    "scope": me.METADATA_SOURCE_IDENTITY_SCOPE}

        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            self._save_positive("wrong-binding-digest",
                                verifier=wrong_binding)

        _, path = self._save_positive("scope-target")
        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            me.load_ensemble_metadata(
                path, require_authoritative=True,
                source_verifier=wrong_scope)
        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            me.load_ensemble_metadata(
                path, require_authoritative=True,
                source_verifier=self._retained_verifier()[0],
                expected_source_identity={
                    "candidateId": "different_candidate"})
        # Verifier that resolves a different candidate/scoring scope refuses.
        def wrong_candidate_verifier(binding, context=None):
            identity = binding.get("sourceIdentity") or {}
            if identity.get("candidateId") != "another_candidate":
                return {"verified": False,
                        "errors": ["wrong_candidate_scope"],
                        "reason": "verifier only accepts another candidate"}
            return {"verified": True}

        with self.assertRaisesRegex(ValueError, "wrong_candidate_scope"):
            self._save_positive(
                "wrong-candidate", verifier=wrong_candidate_verifier)
        with self.assertRaisesRegex(ValueError, "wrong_candidate_scope"):
            me.load_ensemble_metadata(
                path, require_authoritative=True,
                source_verifier=wrong_candidate_verifier)

    def test_tampered_case_fit_export_source_rejected(self):
        _, original = self._save_positive("tamper-base")
        verifier = self._retained_verifier()[0]

        def assert_tamper(name, mutate):
            artifact = self.tmp / f"tamper-{name}"
            import shutil
            shutil.copytree(original, artifact)
            payload = json.loads(
                (artifact / "payload.json").read_text(encoding="utf-8"))
            mutate(payload)
            _rewrite_payload(artifact, payload)
            with self.subTest(tamper=name):
                with self.assertRaisesRegex(
                        ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
                    me.load_ensemble_metadata(
                        artifact, require_authoritative=True,
                        source_verifier=verifier)
                # Diagnostic access without authority still rejects the
                # tampered source identity binding.
                with self.assertRaisesRegex(
                        ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
                    me.load_ensemble_metadata(artifact)

        assert_tamper(
            "case",
            lambda p: p["validation"]["caseManifest"].update(
                {"casesSha256": "0" * 64}))
        assert_tamper(
            "fit",
            lambda p: p["weights"]["fitLedger"].update(
                {"consumedInputDigest": "0" * 64}))
        assert_tamper(
            "fit-artifact-link",
            lambda p: p["weights"].update({"fitLedgerSha256": "0" * 64}))
        assert_tamper(
            "export",
            lambda p: p.update({
                "source": {
                    "packageSource": "tampered_package_source",
                    "packageSha256": "0" * 64}}))
        assert_tamper(
            "identity-record",
            lambda p: p["sourceIdentity"]["schema"].update(
                {"scoringVersion": "tampered-scoring"}))
        assert_tamper(
            "identity-binding",
            lambda p: p["sourceIdentity"].update(
                {"bindingSha256": "0" * 64}))

    def test_fixtures_marked_real_rejected_even_with_verifier(self):
        always_verified = lambda binding, context=None: {
            "verified": True, "sourceId": "d06-always-verified"}
        marked = copy.deepcopy(self.base_payload)
        marked["contractFixtureOnly"] = True
        with self.assertRaisesRegex(
                ValueError, "synthetic_real_evidence_conflict"):
            self._save_positive(
                "fixture-marked", payload=marked,
                verifier=always_verified)
        marked_source = copy.deepcopy(self.base_payload)
        marked_source["provenance"]["source"] = "synthetic_fixture_builder"
        with self.assertRaisesRegex(
                ValueError, "synthetic_real_evidence_conflict"):
            self._save_positive(
                "fixture-source", payload=marked_source,
                verifier=always_verified)
        legacy = self.tmp / "legacy-fixture-real"
        _raw_metadata_artifact(legacy, {
            "evidenceKind": "real",
            "contractFixtureOnly": True,
            "syntheticOnly": True,
            "activationAllowed": False,
            "evidenceDisposition": {"fixtureOnly": True},
        })
        with self.assertRaisesRegex(
                ValueError, "synthetic_real_evidence_conflict"):
            me.load_ensemble_metadata(
                legacy, require_authoritative=True,
                source_verifier=always_verified)
        with self.assertRaisesRegex(
                ValueError, "synthetic_real_evidence_conflict"):
            me.load_ensemble_metadata(
                legacy, source_verifier=always_verified)

    def test_diagnostic_readability_old_unbound_downgrade_and_resave(self):
        # Completed diagnostic fixture metadata remains readable without any
        # verification capability.
        diagnostic_path = self.tmp / "diagnostic"
        diagnostic_payload = {
            "weights": {"weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
                        "evidenceKind": "synthetic_fixture",
                        "weights": {"baseline": 1.0}},
            "calibration": {
                "calibrationMetadataVersion": me.CALIBRATION_METADATA_VERSION,
                "rawPredictiveDrawsRetained": False,
            },
            "activationStatus": "experimental_not_activated",
            "activationAllowed": False,
        }
        me.save_ensemble_metadata(
            diagnostic_path, diagnostic_payload,
            scoring_version="league-scoring-1",
            scoring_weights={"pts": 1.0}, component_ids=["baseline"],
            training_cutoff="2026-04-30",
            evidence_kind="synthetic_fixture", created_utc=self.created)
        diagnostic = me.load_ensemble_metadata(diagnostic_path)
        self.assertEqual(
            diagnostic["payload"]["evidenceKind"], "synthetic_fixture")
        self.assertFalse(diagnostic["payload"]["activationAllowed"])
        self.assertFalse(diagnostic["payload"]["authoritativeEligible"])
        self.assertFalse(diagnostic["payload"]["sourceIdentityVerified"])
        self.assertIn("sourceIdentity", diagnostic["payload"])
        cli = me.cli_command(SimpleNamespace(
            action="ml", ml_action="ensemble-validate-metadata",
            artifact=diagnostic_path))
        self.assertEqual(cli["evidenceKind"], "synthetic_fixture")
        self.assertFalse(cli["sourceIdentityVerified"])
        self.assertEqual(len(cli["sourceIdentityBindingSha256"]), 64)
        # Old unbound real metadata that makes no authority claim is readable
        # only as an explicit diagnostic downgrade.
        old_diagnostic = self.tmp / "old-unbound-diagnostic"
        _raw_metadata_artifact(old_diagnostic, {
            "evidenceKind": "real",
            "activationAllowed": False,
            "authoritativeEligible": False,
            "realEvidenceBound": False,
            "sourceIdentityVerified": False,
            "evidenceDisposition": {
                "authoritativeEligible": False,
                "sourceIdentityVerified": False,
            },
        })
        downgraded = me.load_ensemble_metadata(old_diagnostic)
        self.assertEqual(
            downgraded["payload"]["evidenceKind"], "unverified_real_claim")
        self.assertFalse(downgraded["payload"]["authoritativeEligible"])
        self.assertFalse(downgraded["payload"]["realEvidenceBound"])
        self.assertFalse(downgraded["payload"]["sourceIdentityVerified"])
        self.assertTrue(downgraded["payload"]["diagnosticOnly"])
        self.assertFalse(downgraded["payload"]["activationAllowed"])
        self.assertIn(
            mek.UNVERIFIED_SOURCE_IDENTITY_CODE,
            downgraded["payload"]["blockerCodes"])
        # Even a permissive verifier cannot promote an old unbound artifact.
        still_diagnostic = me.load_ensemble_metadata(
            old_diagnostic,
            source_verifier=lambda binding, context=None: {
                "verified": True, "sourceId": "d06-diagnostic-control"})
        self.assertEqual(
            still_diagnostic["payload"]["evidenceKind"],
            "unverified_real_claim")
        self.assertFalse(still_diagnostic["payload"]["activationAllowed"])
        self.assertFalse(still_diagnostic["sourceIdentityVerified"])
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.load_ensemble_metadata(
                old_diagnostic, require_authoritative=True)
        # Re-saving a previous verified artifact after clearing its authority
        # flags does not preserve the stored verdicts: no verifier still
        # rejects, and a current positive verifier recomputes them.
        _, positive = self._save_positive("resave-source")
        cleared = json.loads(
            (positive / "payload.json").read_text(encoding="utf-8"))
        cleared.pop("sourceIdentity", None)
        for key in ("authoritativeEligible", "realEvidenceBound",
                    "sourceIdentityVerified"):
            cleared[key] = False
            if isinstance(cleared.get("evidenceDisposition"), dict):
                cleared["evidenceDisposition"][key] = False
        if isinstance(cleared.get("evidenceDisposition"), dict):
            cleared["evidenceDisposition"]["sourceVerification"] = {
                "verified": True, "verifier": "stale_claim",
                "sourceId": "stale-source", "errors": [], "reason": None}
        with self.assertRaisesRegex(
                ValueError, mek.UNVERIFIED_SOURCE_IDENTITY_CODE):
            me.save_ensemble_metadata(
                self.tmp / "resave-no-verifier", cleared,
                scoring_version=self.scoring_version,
                scoring_weights=self.scoring_weights,
                component_ids=self.component_ids,
                training_cutoff=self.fit_cutoff, evidence_kind="real",
                created_utc=self.created)
        manifest, resaved = self._save_positive(
            "resave-verified", payload=cleared)
        self.assertTrue(manifest["files"]["payload.json"])
        resaved_payload = json.loads(
            (resaved / "payload.json").read_text(encoding="utf-8"))
        self.assertTrue(resaved_payload["authoritativeEligible"])
        self.assertTrue(resaved_payload["sourceIdentityVerified"])
        self.assertEqual(
            resaved_payload["evidenceDisposition"]["sourceVerification"]
            ["sourceId"], "d06-retained-package-source-1")

    def test_a10b_producer_handoff_carries_verifier_and_binding(self):
        from . import ml_ensemble_evidence as mee
        dummy_verifier = lambda binding, context=None: {
            "verified": True, "sourceId": "d06-handoff-verifier"}
        captured = {}
        original_save = me.save_ensemble_metadata

        def spy_save(*args, **kwargs):
            captured.update(kwargs)
            return original_save(*args, **kwargs)

        output = self.tmp / "handoff-meta"
        package = mee.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        with mock.patch.object(me, "save_ensemble_metadata",
                               side_effect=spy_save):
            result = a10b.run_package_pipeline(
                package, bootstrap_replicates=20,
                metadata_output=output,
                source_verifier=dummy_verifier,
                created_utc="2026-12-22T00:00:00Z")
        self.assertIs(captured.get("source_verifier"), dummy_verifier)
        self.assertEqual(captured.get("validation_mode"), "production")
        self.assertEqual(
            result["metadataManifest"]["manifestSha256"],
            json.loads((output / "artifact_manifest.json").read_text(
                encoding="utf-8"))["manifestSha256"])
        saved = json.loads(
            (output / "payload.json").read_text(encoding="utf-8"))
        record = saved["sourceIdentity"]
        self.assertEqual(
            record["contractVersion"], me.METADATA_SOURCE_IDENTITY_VERSION)
        for key in ("schemaSha256", "casesSha256", "fitSha256",
                    "exportSha256", "bindingSha256"):
            self.assertEqual(len(record[key]), 64)
        loaded = me.load_ensemble_metadata(output)
        self.assertFalse(loaded["payload"]["authoritativeEligible"])
        self.assertFalse(loaded["payload"]["sourceIdentityVerified"])
        full = loaded["sourceIdentity"]
        self.assertIn("cases", full)
        self.assertIn("fit", full)
        self.assertIn("export", full)
        self.assertEqual(
            mr.canonical_sha256(full["cases"]), record["casesSha256"])
        self.assertEqual(
            full["bindingSha256"], record["bindingSha256"])


# Strict artifact checks

def _authoritative_inputs():
    return [
        {"source": "appearance_revisions", "revisionId": "rev-100",
         "availableAt": "2026-10-27T22:00:00+00:00",
         "evidenceQuality": "recorded_observation"},
        {"source": "official_box_publication", "revisionId": "box-100",
         "availableAt": "2026-10-28T01:30:00+00:00",
         "evidenceQuality": "verified_publication"},
    ]


def _save_modern(directory, *, authoritative=True, cutoff="2026-10-28",
                 outcome_ids=("2026-10-27|g1|p1",),
                 available_at="2026-10-28T04:00:00+00:00",
                 **overrides):
    kwargs = dict(
        candidate_id="d17-candidate", candidate_version="d17-1",
        training_cutoff=cutoff,
        scoring_version=mr.PRIMARY_SCORING_VERSION,
        source_versions={"source": "synthetic_d17_unit_test"},
        training_outcome_ids=list(outcome_ids),
        training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
        model_version="d17-model-1", calibration_version="d17-cal-1",
        preprocessing_version="d17-prep-1",
        fit_type="retrospective_reconstruction",
        execution_timestamp="2026-12-20T12:00:00+00:00",
        inputs=_authoritative_inputs() if authoritative else None,
        available_at=available_at,
    )
    kwargs.update(overrides)
    return mr.save_artifact(directory, {"weights": [0.25, 0.75]}, **kwargs)


def _save_legacy_unbound(directory):
    """Create a v1 legacy diagnostic artifact (non-authoritative, no outcomes)."""
    mr.save_artifact(
        directory, {"weights": [0.5]}, candidate_id="legacy-candidate",
        candidate_version="legacy-1", training_cutoff="2026-10-28",
        model_version="legacy-model", preprocessing_version="legacy-prep",
        execution_timestamp="2026-12-20T12:00:00+00:00")
    manifest_path = directory / "artifact_manifest.json"
    body = json.loads(manifest_path.read_text(encoding="utf-8"))
    body["artifactContractVersion"] = mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
    body["manifestSha256"] = mr.canonical_sha256(
        {key: value for key, value in body.items()
         if key != "manifestSha256"})
    manifest_path.write_text(json.dumps(body), encoding="utf-8")
    return directory


class StrictArtifactWithoutOriginTest(unittest.TestCase):
    def test_placeholder_strict_loading_without_origin_vs_diagnostic(self):
        with tempfile.TemporaryDirectory(prefix="d17-placeholder-") as tmp:
            placeholder = Path(tmp) / "placeholder"
            mr.save_artifact(
                placeholder, {"fixture": True}, candidate_id="fixture-mock",
                candidate_version="fixture-mock-v1",
                training_cutoff="unspecified",
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                source_versions={"source": "synthetic_d17_unit_test"})
            # Intentional diagnostic/historical inspection remains readable.
            loaded = mr.load_artifact(placeholder, read_only=True)
            self.assertEqual(
                loaded["manifest"]["fitManifest"]["fitManifestStatus"],
                replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
            loaded_diag = mr.load_artifact(placeholder, strict=False)
            self.assertEqual(
                loaded_diag["manifest"]["fitManifest"]["fitManifestStatus"],
                replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
            # Strict requests reject placeholders even with origin omitted.
            for kwargs in (
                    {"require_authoritative": True},
                    {"strict": True},
                    {"origin": "2026-10-29T12:00:00+00:00"},
                    {"origin": "2026-10-29T12:00:00+00:00",
                     "require_authoritative": True}):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                        mr.load_artifact(placeholder, **kwargs)
                    self.assertEqual(ctx.exception.reason, "placeholder_artifact")
                    self.assertIn("not valid point-in-time", str(ctx.exception))
            # Strict cannot be disabled while strict requirements are supplied.
            with self.assertRaisesRegex(
                    ValueError, "diagnostic artifact loading"):
                mr.load_artifact(
                    placeholder, strict=False, require_authoritative=True)

    def test_authority_request_without_origin_validates_fit_and_authority(self):
        with tempfile.TemporaryDirectory(prefix="d17-authority-") as tmp:
            modern = Path(tmp) / "modern"
            saved = _save_modern(modern, authoritative=True)
            self.assertTrue(saved["fitManifest"]["authoritative"])
            # Matching modern authoritative evidence loads with no origin.
            loaded = mr.load_artifact(modern, require_authoritative=True)
            self.assertEqual(loaded["manifest"]["candidateId"], "d17-candidate")
            self.assertTrue(
                loaded["manifest"]["fitManifest"]["authoritative"])
            loaded_strict = mr.load_artifact(modern, strict=True)
            self.assertEqual(loaded_strict["manifest"]["manifestSha256"],
                             saved["manifestSha256"])
            # A non-authoritative modern fit is rejected by an omitted-origin
            # authority request and accepted only for diagnostic reading.
            weak = Path(tmp) / "weak"
            _save_modern(weak, authoritative=False)
            mr.load_artifact(weak, read_only=True)
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mr.load_artifact(weak, require_authoritative=True)
            self.assertEqual(ctx.exception.reason, "non_authoritative_fit")
            self.assertIn("non-authoritative fit evidence", str(ctx.exception))

    def test_explicit_origin_valid_invalid_and_exact_cutoff_equality(self):
        with tempfile.TemporaryDirectory(prefix="d17-origin-") as tmp:
            modern = Path(tmp) / "modern"
            _save_modern(modern, authoritative=True)
            accepted = mr.load_artifact(
                modern, origin="2026-10-29T08:00:00-04:00",
                target_date="2026-10-29", require_authoritative=True)
            self.assertEqual(
                accepted["manifest"]["fitManifest"]["fitInformationCutoff"],
                "2026-10-28")
            # Invalid origin timestamp fails closed.
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mr.load_artifact(modern, origin="not-a-timestamp")
            self.assertEqual(ctx.exception.reason, "invalid_origin")
            # Origin before fit cutoff boundary rejects.
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mr.load_artifact(
                    modern, origin="2026-10-24T12:00:00+00:00",
                    target_date="2026-10-29")
            # Exact timestamp cutoff equality (including UTC-offset spelling)
            # is ineligible.
            exact = Path(tmp) / "exact"
            _save_modern(
                exact, authoritative=True,
                cutoff="2026-10-28T17:00:00+00:00",
                outcome_ids=("2026-10-27|g1|p1",),
                available_at="2026-10-28T16:00:00+00:00")
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mr.load_artifact(
                    exact, origin="2026-10-28T13:00:00-04:00")
            mr.load_artifact(
                exact, origin="2026-10-28T17:00:01+00:00")
            # Artifact availability after origin rejects even without authority.
            late = Path(tmp) / "late"
            _save_modern(late, authoritative=True,
                         available_at="2026-10-29T12:00:01+00:00")
            with self.assertRaisesRegex(ValueError, "availableAt.*after origin"):
                mr.load_artifact(
                    late, origin="2026-10-29T12:00:00+00:00")

    def test_fold_and_evaluation_only_arguments_without_origin(self):
        with tempfile.TemporaryDirectory(prefix="d17-folds-") as tmp:
            modern = Path(tmp) / "modern"
            _save_modern(modern, authoritative=True)

            # Fold-only (no origin) still validates the fold window.
            loaded = mr.load_artifact(modern, fold=6)
            self.assertEqual(loaded["manifest"]["candidateId"], "d17-candidate")
            with self.assertRaisesRegex(ValueError, "exceeds fold 5 trainEnd"):
                mr.load_artifact(modern, fold=5)
            # Target date within/without the requested fold window.
            mr.load_artifact(modern, fold=6, target_date="2026-10-29")
            with self.assertRaisesRegex(ValueError, "outside fold 6"):
                mr.load_artifact(modern, fold=6, target_date="2026-12-15")
            # Evaluation-start-only acts as the earliest evaluation time.
            mr.load_artifact(modern, evaluation_start="2026-10-29")
            with self.assertRaisesRegex(
                    ValueError, "evaluation block start"):
                mr.load_artifact(modern, evaluation_start="2026-10-28")
            # A target-date-only case-time check has no time anchor and must
            # demand an explicit origin or earliest evaluation time.
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mr.load_artifact(
                    modern, require_authoritative=True,
                    target_date="2026-10-29")
            self.assertEqual(ctx.exception.reason, "missing_origin")
            self.assertRegex(
                str(ctx.exception),
                "explicit origin or evaluation_start \\(earliest evaluation time\\)")
            # Supplying evaluation_start satisfies the anchor requirement while
            # still validating the target date constraint.
            mr.load_artifact(
                modern, require_authoritative=True, target_date="2026-10-29",
                evaluation_start="2026-10-29")
            with self.assertRaisesRegex(
                    ValueError, "not strictly before targetDate"):
                mr.load_artifact(
                    modern, target_date="2026-10-28",
                    evaluation_start="2026-10-29")

    def test_outcome_membership_overlap_without_origin(self):
        with tempfile.TemporaryDirectory(prefix="d17-outcomes-") as tmp:
            modern = Path(tmp) / "modern"
            _save_modern(modern, authoritative=True)
            with self.assertRaisesRegex(ValueError, "evaluated outcome"):
                mr.load_artifact(
                    modern, evaluated_outcome_ids=["2026-10-27|g1|p1"])
            loaded = mr.load_artifact(
                modern, evaluated_outcome_ids=["2026-10-29|g9|p9"])
            self.assertEqual(loaded["manifest"]["candidateId"], "d17-candidate")
            # Authority plus membership validates both fit authority and
            # outcome disjointness without an origin.
            mr.load_artifact(
                modern, require_authoritative=True,
                evaluated_outcome_ids=["2026-10-29|g9|p9"])

    def test_old_metadata_rejected_in_strict_access_but_inspectable(self):
        with tempfile.TemporaryDirectory(prefix="d17-legacy-") as tmp:
            legacy = _save_legacy_unbound(Path(tmp) / "legacy")
            # Intentional historical diagnostics remain readable without strict
            # requirements.
            loaded = mr.load_artifact(legacy, read_only=True)
            self.assertEqual(
                loaded["manifest"]["artifactContractVersion"],
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0])
            for kwargs in (
                    {"require_authoritative": True},
                    {"strict": True},
                    {"origin": "2026-10-29T12:00:00+00:00"},
                    {"evaluated_outcome_ids": ["2026-10-29|g9|p9"]},
                    {"fold": 6}):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaisesRegex(
                            ValueError, "legacy artifact contract version"):
                        mr.load_artifact(legacy, **kwargs)

    def test_validate_artifact_origin_and_cutoff_helpers_without_origin(self):
        with tempfile.TemporaryDirectory(prefix="d17-direct-") as tmp:
            modern = Path(tmp) / "modern"
            manifest = _save_modern(modern, authoritative=True)
            validated = mr.validate_artifact_origin(
                manifest, require_authoritative=True)
            self.assertTrue(validated["authoritative"])
            with self.assertRaisesRegex(
                    ValueError, "explicit origin or evaluation_start"):
                mr.validate_artifact_origin(manifest, target_date="2026-10-29")
            with self.assertRaisesRegex(ValueError, "evaluation block start"):
                mr.validate_artifact_origin(
                    manifest, evaluation_start="2026-10-28")
            mr.validate_artifact_origin(
                manifest, fold=6, target_date="2026-10-29")
            weak = Path(tmp) / "weak"
            weak_manifest = _save_modern(weak, authoritative=False)
            with self.assertRaisesRegex(
                    ValueError, "non-authoritative fit evidence"):
                mr.validate_artifact_origin(
                    weak_manifest, require_authoritative=True)
            # Shared cutoff validator requires a time anchor when called
            # without an origin or evaluation_start/fold constraint.
            with self.assertRaisesRegex(
                    ValueError, "explicit origin or evaluation_start"):
                replay.validate_information_cutoff(
                    "2026-10-28", origin=None, target_date="2026-10-29")
            self.assertEqual(
                replay.validate_information_cutoff(
                    "2026-10-28", origin=None,
                    evaluation_start="2026-10-29"),
                "2026-10-28")

    def test_normal_candidate_class_rejects_weak_artifact_without_origin(self):
        from . import ml_counts as mc
        from . import test_ml_counts as tmc

        model = tmc.fit_small()
        with tempfile.TemporaryDirectory(prefix="d17-class-") as tmp:
            path = Path(tmp) / "counts"
            saved = model.save_artifact(path)
            self.assertFalse(saved["fitManifest"]["authoritative"])
            # Ordinary diagnostic load remains available.
            loaded, manifest = mc.CountHeadModel.load_artifact(path)
            self.assertEqual(manifest["manifestSha256"],
                             saved["manifestSha256"])
            # Omitted-origin strict load through a normal candidate class must
            # fail closed on the non-authoritative fit evidence.
            with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
                mc.CountHeadModel.load_artifact(
                    path, require_authoritative=True)
            self.assertEqual(ctx.exception.reason, "non_authoritative_fit")
            self.assertIn("non-authoritative fit evidence", str(ctx.exception))
            # Legacy contract metadata is rejected even without strict args by
            # prediction loaders, while remaining inspectable via the shared
            # diagnostic loader.
            legacy = Path(tmp) / "legacy_counts"
            legacy.mkdir()
            for name in saved["files"]:
                (legacy / name).write_bytes((path / name).read_bytes())
            manifest_path = legacy / "artifact_manifest.json"
            body = json.loads(
                (path / "artifact_manifest.json").read_text(encoding="utf-8"))
            body["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            body["manifestSha256"] = mr.canonical_sha256(
                {key: value for key, value in body.items()
                 if key != "manifestSha256"})
            manifest_path.write_text(json.dumps(body), encoding="utf-8")
            with self.assertRaisesRegex(
                    ValueError, "legacy artifact contract version"):
                mc.CountHeadModel.load_artifact(legacy)
            # The shared diagnostic loader still permits legacy manifests for
            # intentional historical inspection (covered by the minimal legacy
            # artifact in the previous test).
            loaded_legacy = mr.load_artifact(
                _save_legacy_unbound(Path(tmp) / "legacy_diag"),
                read_only=True)
            self.assertEqual(
                loaded_legacy["manifest"]["artifactContractVersion"],
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0])


if __name__ == "__main__":
    unittest.main()
