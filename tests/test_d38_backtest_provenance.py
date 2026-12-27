"""D38 backtest scoring-provenance regression tests.

Synthetic temporary-database fixtures only.  These tests exercise the public
``backtest.run`` entry point (plus one CLI invocation) and verify that the
report's snapshot-usage flags describe what happened at each evaluated origin
without changing scoring decisions, cases, seeds or model metrics.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from . import backtest, service
from .model import VERSION, scoring_version
from .service import (_save_appearances, _save_team_games, connect, pack)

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


if __name__ == "__main__":
    unittest.main()
