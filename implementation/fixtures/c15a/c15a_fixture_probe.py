"""Regenerate C15a shared synthetic contract fixture (never real evidence).

Run with the pinned venv and the project source on PYTHONPATH:
  PYTHONPATH=<project-or-track-root> python fixtures/c15a/c15a_fixture_probe.py \
      --output fixtures/c15a/c15a_audit_repro_fixture.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

WEIGHTS = {"pts": 1.0, "tf": -0.5}
DISCIPLINE_WEIGHTS = {"pts": 1.0, "tf": -0.5, "ff": -1.0}


def _row(game, day, *, player="p1", team="DEN", status="played",
         minutes=32.5, pts=24, discipline=True, tf=1, ff=1):
    return {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": "OPP", "min": minutes, "starter": True, "status": status,
        "pts": pts, "fgm": 8 if pts >= 24 else max(0, pts // 2),
        "fga": 17, "fg3m": 3, "fg3a": 8,
        "ftm": 5 if pts >= 24 else 0, "fta": 6, "oreb": 2, "dreb": 6,
        "ast": 7, "stl": 2, "blk": 1, "tov": 3, "pf": 2, "tf": tf, "ff": ff,
        "disciplineVerified": bool(discipline),
    }


def _zero_row(game, day, *, player="p1", team="DEN", minutes=20.0):
    row = _row(game, day, player=player, team=team, minutes=minutes, pts=0)
    for field in ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
                  "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff"):
        row[field] = 0
    return row


def _team_game(game, day, team="DEN"):
    return {"game": game, "date": day, "team": team, "pace": 99.0,
            "off_rating": 112.0, "def_rating": 110.0,
            "opp_tov_per100": 14.0, "opp_misses_per100": 44.0,
            "opp_fta_per100": 21.0}


def _snapshot(pid="p1", team="DEN", issued="2026-12-10T12:00:00+00:00",
              weights=None):
    from fantasy_projections import model
    weights = dict(weights or WEIGHTS)
    return {
        "schemaVersion": 1, "leagueId": "1", "rosterId": "7",
        "issuedAt": issued, "currentWeek": 9, "season": "2026",
        "scoringVersion": model.scoring_version(weights),
        "scoringWeights": weights,
        "scheduleWeeksByDate": {},
        "people": {pid: {"id": pid, "name": "Test Player", "team": team,
                         "nbaTeamId": team}},
        "forecasts": {pid: []}, "results": {pid: []},
        "roster": [{"playerId": pid}], "weekSchedule": {},
    }


def _tempdir():
    base = Path("/tmp/opencode")
    if base.is_dir():
        return tempfile.TemporaryDirectory(prefix="c15a-fixture-",
                                           dir=str(base))
    return tempfile.TemporaryDirectory(prefix="c15a-fixture-")


def _game_summary(row):
    keys = (
        "gameId", "date", "outcome", "status", "participationStatus",
        "scoreStatus", "scoreAvailable", "resultState", "scoringStatus",
        "scoringEvidenceStatus", "scoringEvidenceReason", "gradeAvailability",
        "played", "minutes", "starter", "fpts", "authoritativeFpts",
        "provisionalFpts", "fptsSource", "provisionalScore", "boxScore",
        "boxScoreStatus", "verifiedBoxFields", "boxMissingFields",
        "boxInvalidFields", "missingScoringInputs", "invalidScoringInputs",
        "reasons", "reason", "completionState", "completionBlockKind",
        "completionEligible", "completionReason",
    )
    return {key: row.get(key) for key in keys if key in row}


def _result_contract(result):
    stats = result["thresholdStats"]
    out = {
        "selectedGameIds": result["selectedGameIds"],
        "selectedGameIdsChronological": result[
            "selectedGameIdsChronological"],
        "selectedOutcomes": result["selectedOutcomes"],
        "games": [_game_summary(game) for game in result["games"]],
        "summary": result["summary"],
        "evidenceCounts": result["evidenceCounts"],
        "historyWindow": result.get("historyWindow"),
        "thresholdStats": {
            "selectedGameIds": stats.get("selectedGameIds"),
            "outcomes": stats.get("outcomes"),
            "sampleCounts": stats.get("sampleCounts"),
            "scoreCohorts": stats.get("scoreCohorts"),
            "evidenceCounts": stats.get("evidenceCounts"),
            "appearanceWindow": {
                key: (stats["appearanceWindow"].get(key)
                      if key not in {"fpts", "provisionalFpts",
                                     "combinedFpts", "minutes",
                                     "minutesByScoreCohort"}
                      else {
                          k: stats["appearanceWindow"][key].get(k)
                          for k in ("denominator", "sampleSize",
                                    "attendanceSampleSize", "coverage",
                                    "coverageReason", "p10", "p50", "p90",
                                    "thresholds", "authoritative",
                                    "diagnosticOnly", "excludedUnscorable",
                                    "excludedProvisional",
                                    "authoritativeSampleSize",
                                    "provisionalSampleSize",
                                    "unscorableSampleSize",
                                    "p10", "quantiles")
                      })
                for key in (
                    "sampleSize", "playedAppearances",
                    "authoritativeSampleSize", "provisionalSampleSize",
                    "unscorablePlayedAppearances", "scoredAppearances",
                    "minutesSampleSize", "totalMinutes",
                    "authoritativeMinutes", "provisionalMinutes",
                    "unscorableMinutes", "scoredMinutes", "scoreCoverage",
                    "scoreCoverageReason", "scoreEvidenceCoverage",
                    "scoreEvidenceCoverageReason", "coverage",
                    "coverageReason", "fpts", "provisionalFpts",
                    "combinedFpts", "minutes", "minutesByScoreCohort",
                    "evidenceCounts", "scoringEvidenceStatus")},
            "teamGameWindow": {
                key: (stats["teamGameWindow"].get(key)
                      if key not in {"fpts", "provisionalFpts",
                                     "combinedFpts", "minutes",
                                     "minutesByScoreCohort"}
                      else {
                          k: stats["teamGameWindow"][key].get(k)
                          for k in ("denominator", "sampleSize",
                                    "appearanceSampleSize",
                                    "attendanceSampleSize",
                                    "teamGameSampleSize", "coverage",
                                    "coverageReason", "p10", "p50", "p90",
                                    "thresholds", "authoritative",
                                    "diagnosticOnly", "excludedUnscorable",
                                    "excludedProvisional",
                                    "verifiedDnpSampleSize",
                                    "excludedVerifiedDnp",
                                    "authoritativeSampleSize",
                                    "provisionalSampleSize",
                                    "unscorableSampleSize")
                      })
                for key in (
                    "windowGames", "verifiedTeamGames", "sampleSize",
                    "appearanceSampleSize", "played", "playedZero",
                    "verifiedDnp", "missingFinal", "missingOutcome",
                    "unknownTeamMembership", "authoritativeSampleSize",
                    "provisionalSampleSize", "unscorablePlayedAppearances",
                    "scoredAppearances", "minutesSampleSize", "totalMinutes",
                    "authoritativeMinutes", "provisionalMinutes",
                    "unscorableMinutes", "scoredMinutes", "scoreCoverage",
                    "scoreCoverageReason", "scoreEvidenceCoverage",
                    "scoreEvidenceCoverageReason", "coverage",
                    "coverageReason", "fpts", "provisionalFpts",
                    "combinedFpts", "minutes", "minutesByScoreCohort",
                    "coverageGaps")},
            "authoritativeWindow": stats.get("authoritativeWindow"),
            "provisionalWindow": stats.get("provisionalWindow"),
        },
    }
    if "weeklyHighs" in result:
        out["weeklyHighsScoreEvidenceGaps"] = result["weeklyHighs"].get(
            "scoreEvidenceGaps")
    if "roleComparison" in result:
        out["roleComparisonScoreEvidenceGaps"] = result[
            "roleComparison"].get("scoreEvidenceGaps")
    return out


def build_fixture():
    from fantasy_projections import history_window, model, service, thresholds
    from fantasy_projections.service import _save_appearances, _save_team_games, connect
    fixture = {
        "assignment": "C15a",
        "fixtureVersion": "c15a-history-participation-fixture-1",
        "contractVersion": "c15a-history-participation-1",
        "classification": "synthetic_contract_fixture_only_not_real_evidence",
        "realEvidence": False,
        "notes": {
            "baseline": "See report for baseline hashes; all outputs below are "
                        "generated from synthetic temp SQLite databases.",
            "c15b": "Wider weekly/role evidence-aware aggregation is owned by "
                    "C15b; weeklyHighsScoreEvidenceGaps records the temporary "
                    "C15a partial-box raw-score guard only.",
            "c09": "finalCoverage/completion fields come from the shared C09 "
                   "completion adapter (prefers final_resolution.completion_"
                   "check_at, falls back to B02 final_coverage resolver).",
        },
        "baselineReproductionBefore": {
            "probe1MissingRequiredScore": {
                "selectedGameIds": ["g1"],
                "appearances": 1,
                "totalMinutes": 32.5,
                "fptsPer36": 26.03,
                "thresholdAppearanceFptsSampleSize": 1,
                "thresholdAppearanceMinutesSampleSize": 1,
                "g2ClassifiedOutcome": "missing_outcome",
                "g2ClassifiedMinutes": None,
                "g2ClassifiedFpts": None,
            },
            "probe3MissingFgm": {
                "servicePlayerHistory": "KeyError('fgm')",
                "modelHistory": "KeyError('fgm')",
            },
        },
    }
    # Probe 1: missing required score keeps verified appearance membership.
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "probe1.db")
        try:
            r1 = _row("g1", "2026-12-01")
            r2 = _row("g2", "2026-12-02")
            r2.pop("tf")
            _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                  _team_game("g2", "2026-12-02")],
                             "2026-12-03T12:00:00+00:00")
            _save_appearances(db, [r1, r2], "2026-12-03T12:00:00+00:00")
            db.commit()
            snap = _snapshot(weights=WEIGHTS,
                             issued="2026-12-04T12:00:00+00:00")
            result = service.player_history(
                db, snap, "p1", 2, "appearances",
                fpts_thresholds="20,25", minutes_thresholds="30,32.5")
            fixture["probe1MissingRequiredScore"] = {
                "weights": WEIGHTS,
                "secondRowMissingFields": ["tf"],
                "servicePlayerHistory": _result_contract(result),
                "directThresholds": thresholds.history_statistics(
                    [r1, r2], WEIGHTS, 2, "appearances",
                    cutoff_date="2026-12-04", score_fn=model.score,
                    scoring_version=model.scoring_version(WEIGHTS),
                    fpts_thresholds="20,25", minutes_thresholds="30,32.5",
                    team_game_rows=[_team_game("g1", "2026-12-01"),
                                    _team_game("g2", "2026-12-02")],
                    as_of="2026-12-04T12:00:00+00:00"),
                "directModelHistorySummary": model.history(
                    [r1, r2], WEIGHTS, 2, "appearances", date(2026, 12, 4),
                    {}, current_week=9,
                    as_of="2026-12-04T12:00:00+00:00")["summary"],
            }
        finally:
            db.close()
    # Probe 2: provisional discipline cohort separation.
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "probe2.db")
        try:
            r1 = _row("g1", "2026-11-30", pts=24)
            r2 = _row("g2", "2026-12-02", pts=40, discipline=False)
            r3 = _row("g3", "2026-12-04", pts=24)
            _save_team_games(db, [_team_game("g1", "2026-11-30"),
                                  _team_game("g2", "2026-12-02"),
                                  _team_game("g3", "2026-12-04")],
                             "2026-12-05T12:00:00+00:00")
            _save_appearances(db, [r1, r2, r3],
                              "2026-12-05T12:00:00+00:00")
            db.commit()
            snap = _snapshot(weights=DISCIPLINE_WEIGHTS,
                             issued="2026-12-06T12:00:00+00:00")
            result = service.player_history(
                db, snap, "p1", 3, "appearances",
                fpts_thresholds="20,24,38",
                minutes_thresholds="30,40")
            fixture["probe2ProvisionalDiscipline"] = {
                "weights": DISCIPLINE_WEIGHTS,
                "servicePlayerHistory": _result_contract(result),
                "note": "Baseline weeklyHighs high used provisional 38.5 and "
                        "unlabelled authoritative median; C15b owns wider "
                        "week-high semantics, while C15a reports per-game "
                        "labels and separated authoritative/provisional "
                        "cohorts.",
            }
        finally:
            db.close()
    # Probe 3: missing fgm partial box does not crash or zero-fill.
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "probe3.db")
        try:
            row = _row("g1", "2026-12-01")
            row.pop("fgm")
            _save_team_games(db, [_team_game("g1", "2026-12-01")],
                             "2026-12-02T12:00:00+00:00")
            _save_appearances(db, [row], "2026-12-02T12:00:00+00:00")
            db.commit()
            snap = _snapshot(weights=WEIGHTS,
                             issued="2026-12-03T12:00:00+00:00")
            result = service.player_history(
                db, snap, "p1", 2, "appearances",
                fpts_thresholds="20", minutes_thresholds="30")
            direct = model.history(
                [row], WEIGHTS, 2, "appearances", date(2026, 12, 3), {},
                current_week=9)
            fixture["probe3MissingFgm"] = {
                "weights": WEIGHTS,
                "missingFields": ["fgm"],
                "servicePlayerHistory": _result_contract(result),
                "directModelHistory": {
                    "games": [_game_summary(game) for game in direct["games"]],
                    "summary": direct["summary"],
                    "weeklyHighsScoreEvidenceGaps":
                        direct["weeklyHighs"].get("scoreEvidenceGaps"),
                    "roleComparisonScoreEvidenceGaps":
                        direct["roleComparison"].get("scoreEvidenceGaps"),
                },
            }
        finally:
            db.close()
    # Edge cases: invalid minutes, DNP, zero score, as-of, no schedule,
    # single-game, trade, pending stale/mismatch C09 handshake.
    invalid_samples = []
    for minutes in (-2, float("nan")):
        bad = _row("g_bad", "2026-12-02", minutes=minutes)
        classified = history_window.classify_history_row(bad, {"pts": 1.0})
        invalid_samples.append({
            "minutes": str(minutes),
            "outcome": classified["outcome"],
            "participationStatus": classified["participationStatus"],
            "scoreStatus": classified["scoreStatus"],
            "resultState": classified["resultState"],
            "reasons": classified["reasons"],
            "minutesResult": classified["minutes"],
            "fpts": classified["fpts"],
            "played": classified["played"],
        })
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "edgednp.db")
        try:
            _save_team_games(db, [_team_game("g2", "2026-12-02")],
                             "2026-12-03T12:00:00+00:00")
            _save_appearances(db, [{
                "game": "g2", "date": "2026-12-02", "player": "p1",
                "team": "DEN", "min": 0, "status": "dnp"}],
                "2026-12-03T12:00:00+00:00")
            db.commit()
            dnp = service.player_history(
                db, _snapshot(weights={"pts": 1.0},
                              issued="2026-12-04T12:00:00+00:00"),
                "p1", 10, "teamGames")
            fixture["edgeDocumentedDnpOnly"] = {
                "games": [_game_summary(game) for game in dnp["games"]],
                "summary": dnp["summary"],
                "appearanceWindowSampleSize":
                    dnp["thresholdStats"]["appearanceWindow"]["sampleSize"],
                "teamWindow": _result_contract(dnp)["thresholdStats"][
                    "teamGameWindow"],
            }
        finally:
            db.close()
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "edgezero.db")
        try:
            _save_team_games(db, [_team_game("g1", "2026-12-01")],
                             "2026-12-02T12:00:00+00:00")
            _save_appearances(db, [_zero_row("g1", "2026-12-01")],
                              "2026-12-02T12:00:00+00:00")
            db.commit()
            zero = service.player_history(
                db, _snapshot(weights={"pts": 1.0},
                              issued="2026-12-03T12:00:00+00:00"),
                "p1", 5, "appearances",
                fpts_thresholds="0,1", minutes_thresholds="20")
            fixture["edgeZeroScore"] = {
                "games": [_game_summary(game) for game in zero["games"]],
                "summary": zero["summary"],
                "thresholdStats": _result_contract(zero)["thresholdStats"],
            }
        finally:
            db.close()
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "edgeasof.db")
        try:
            r1 = _row("g1", "2026-12-01")
            r2 = _row("g2", "2026-12-02", discipline=False)
            r2.pop("tf")
            _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                  _team_game("g2", "2026-12-02")],
                             "2026-12-03T12:00:00+00:00")
            _save_appearances(db, [r1, r2],
                              "2026-12-03T12:00:00+00:00")
            db.commit()
            old_snap = _snapshot(weights=WEIGHTS,
                                 issued="2026-12-04T12:00:00+00:00")
            old = service.player_history(db, old_snap, "p1", 2,
                                         "appearances")
            old_json = json.dumps(old, sort_keys=True)
            _save_appearances(db, [_row("g2", "2026-12-02", pts=30)],
                              "2026-12-05T12:00:00+00:00")
            db.commit()
            old_again = service.player_history(db, old_snap, "p1", 2,
                                               "appearances")
            new = service.player_history(
                db, _snapshot(weights=WEIGHTS,
                              issued="2026-12-06T12:00:00+00:00"),
                "p1", 2, "appearances")
            fixture["edgeAsOfCorrection"] = {
                "oldSelected": old["selectedGameIds"],
                "oldG2ScoreStatus": old["games"][0]["scoreStatus"],
                "oldG2Fpts": old["games"][0]["fpts"],
                "oldUnchangedAfterCorrection":
                    json.dumps(old_again, sort_keys=True) == old_json,
                "newG2ScoreStatus": new["games"][0]["scoreStatus"],
                "newG2Fpts": new["games"][0]["fpts"],
                "newAuthoritativeSampleSize":
                    new["summary"]["authoritativeScoreSampleSize"],
                "newFptsPer36": new["summary"]["fptsPer36"],
            }
        finally:
            db.close()
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "edgenosched.db")
        try:
            r2 = _row("g2", "2026-12-02")
            r2.pop("tf")
            _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                  _team_game("g2", "2026-12-02")],
                             "2026-12-03T12:00:00+00:00")
            _save_appearances(db, [_row("g1", "2026-12-01"), r2],
                              "2026-12-03T12:00:00+00:00")
            db.commit()
            result = service.player_history(
                db, _snapshot(weights=WEIGHTS,
                              issued="2026-12-04T12:00:00+00:00"),
                "p1", 2, "appearances",
                fpts_thresholds="20", minutes_thresholds="30")
            fixture["edgeNoSchedule"] = {
                "selectedGameIds": result["selectedGameIds"],
                "scheduleAvailable":
                    result["historySource"]["schedule"]["available"],
                "weekScheduleCoverage": result["weekScheduleCoverage"],
                "teamCoverageGaps":
                    result["thresholdStats"]["teamGameWindow"][
                        "coverageGaps"],
                "weekCountsScheduled": [
                    {"week": item.get("week"),
                     "scheduled": item.get("scheduled")}
                    for item in result["weekCounts"]],
                "thresholdStats":
                    _result_contract(result)["thresholdStats"],
            }
        finally:
            db.close()
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "edgesingle.db")
        try:
            r2 = _row("g2", "2026-12-02")
            r2.pop("tf")
            _save_team_games(db, [_team_game("g1", "2026-12-01"),
                                  _team_game("g2", "2026-12-02"),
                                  _team_game("g3", "2026-12-03")],
                             "2026-12-04T12:00:00+00:00")
            _save_appearances(db, [_row("g1", "2026-12-01"), r2],
                              "2026-12-04T12:00:00+00:00")
            db.commit()
            snap = _snapshot(weights=WEIGHTS,
                             issued="2026-12-05T12:00:00+00:00")
            app_one = service.player_history(db, snap, "p1", 1,
                                             "appearances")
            team_one = service.player_history(db, snap, "p1", 1,
                                              "teamGames")
            fixture["edgeSingleGame"] = {
                "appearanceSelected": app_one["selectedGameIds"],
                "appearanceOutcome": app_one["games"][0]["outcome"],
                "appearanceScoreStatus":
                    app_one["games"][0]["scoreStatus"],
                "appearanceMinutes": app_one["games"][0]["minutes"],
                "appearanceFpts": app_one["games"][0]["fpts"],
                "teamSelected": team_one["selectedGameIds"],
                "teamOutcome": team_one["games"][0]["outcome"],
                "teamMinutes": team_one["games"][0]["minutes"],
                "teamFpts": team_one["games"][0]["fpts"],
            }
        finally:
            db.close()
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "edgetrade.db")
        try:
            team_games = [
                _team_game("d1", "2026-12-01", "DEN"),
                _team_game("d2", "2026-12-02", "DEN"),
                _team_game("l5", "2026-12-05", "LAL"),
                _team_game("l6", "2026-12-06", "LAL"),
            ]
            _save_team_games(db, team_games, "2026-12-09T12:00:00+00:00")
            d2 = _row("d2", "2026-12-02", player="1001", team="DEN")
            d2.pop("tf")
            l6 = _row("l6", "2026-12-06", player="1001", team="LAL")
            l6.pop("fgm")
            _save_appearances(db, [
                _row("d1", "2026-12-01", player="1001", team="DEN"),
                d2,
                _row("l5", "2026-12-05", player="1001", team="LAL"),
                l6,
            ], "2026-12-09T12:00:00+00:00")
            service.add_role_event(
                db, player="1001", event_type="trade",
                effective_date="2026-12-04",
                known_from="2026-12-03T12:00:00+00:00",
                team="LAL", note="trade DEN to LAL")
            db.commit()
            result = service.player_history(
                db, _snapshot(pid="1001", team="DEN", weights=WEIGHTS,
                              issued="2026-12-10T12:00:00+00:00"),
                "1001", 10, "teamGames",
                fpts_thresholds="20", minutes_thresholds="30")
            fixture["edgeTrade"] = {
                "selectedGameIdsChronological":
                    result["selectedGameIdsChronological"],
                "selectedOutcomes": result["selectedOutcomes"],
                "summary": result["summary"],
                "thresholdStats":
                    _result_contract(result)["thresholdStats"],
            }
        finally:
            db.close()
    stale_payload = {
        "contractVersion": "c09-final-completion-grading-1",
        "checked": True, "present": True, "verifiedFinal": True,
        "blocksScoring": False, "eligibleForGrading": False,
        "blockKind": "unavailable", "completionState": "stale",
        "reason": "verified_final_stale", "completionReason": None,
        "finalKnownFrom": "2026-12-02T12:00:00+00:00",
        "finalRevision": "fixture-final-rev",
        "stateRevision": "fixture-state-rev", "coverageStatus": "stale",
        "playerCoverage": {"available": True, "status": "played",
                           "statusCanonical": "played"},
        "legacy": False, "legacyAbsent": False, "knownAtCutoff": True,
        "futureKnown": False, "stale": True, "surfaceRevision": {},
    }
    mismatch_payload = {
        **stale_payload, "eligibleForGrading": True, "blockKind": "none",
        "completionState": "complete", "reason": None,
        "coverageStatus": "complete", "stale": False,
        "finalKnownFrom": "2026-12-01T12:00:00+00:00",
    }
    with _tempdir() as tmp:
        db = connect(Path(tmp) / "edgepending.db")
        try:
            _save_team_games(db, [_team_game("g1", "2026-12-01")],
                             "2026-12-02T10:00:00+00:00")
            _save_appearances(db, [_row("g1", "2026-12-01")],
                              "2026-12-02T10:00:00+00:00")
            db.commit()
            from fantasy_projections import final_resolution as fr
            snap = _snapshot(weights=WEIGHTS,
                             issued="2026-12-04T12:00:00+00:00")
            proc_stale = service.player_history(
                db, snap, "p1", 2, "teamGames")["games"][0]
            setattr(fr, "completion_check_at",
                    lambda *args, **kwargs: stale_payload)
            try:
                stale = service.player_history(
                    db, snap, "p1", 2, "teamGames")["games"][0]
            finally:
                delattr(fr, "completion_check_at")
            setattr(fr, "completion_check_at",
                    lambda *args, **kwargs: mismatch_payload)
            try:
                mismatch = service.player_history(
                    db, snap, "p1", 2, "teamGames")["games"][0]
            finally:
                delattr(fr, "completion_check_at")
            fixture["edgePendingCompletionHandshake"] = {
                "unblockedGame": _game_summary(proc_stale),
                "staleCompletionGame": _game_summary(stale),
                "staleCoverageGaps": stale.get("coverageGaps"),
                "staleCompletionSource":
                    (stale.get("finalCoverage") or {}).get(
                        "completionSource"),
                "mismatchCompletionGame": _game_summary(mismatch),
                "mismatchCoverageGaps": mismatch.get("coverageGaps"),
                "mismatch": mismatch.get("completionMismatch"),
            }
        finally:
            db.close()
    fixture["edgeInvalidMinutes"] = invalid_samples
    fixture["edgeFallbackNoTeamGames"] = {
        key: value for key, value in
        history_window.resolve_history_window(
            [_row("g1", "2026-12-01")], n=10, window="appearances",
            weights={"pts": 1.0}, cutoff_date="2026-12-04",
            as_of="2026-12-04T12:00:00+00:00",
            team_game_rows=None)["teamGameWindow"].items()
        if key in {"coverage", "coverageReason", "provisional", "sampleCounts"}
    }
    return fixture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(Path(__file__).with_name(
            "c15a_audit_repro_fixture.json")))
    args = parser.parse_args()
    fixture = build_fixture()
    output = Path(args.output)
    output.write_text(json.dumps(fixture, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"written": str(output),
                      "bytes": output.stat().st_size}))


if __name__ == "__main__":
    main()
