"""Generate C09 shared contract/fixture JSON from actual track behavior.

Synthetic temp SQLite only; writes only under the C09 unique shared paths.
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fantasy_projections import final_coverage as fc
from fantasy_projections import final_resolution as fr
from fantasy_projections import scorecard as sc
from fantasy_projections import evaluation as ev
from fantasy_projections import service
from fantasy_projections import test_final_coverage as tfc
from fantasy_projections import test_grading_consumers as tgc

SHARED = Path("/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348")
CONTRACT = SHARED / "contract"
FIXTURES = SHARED / "fixtures" / "c09"
CONTRACT.mkdir(parents=True, exist_ok=True)
FIXTURES.mkdir(parents=True, exist_ok=True)


def _dt(y, m, d, h=12):
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()
                if k not in {"bodyBytes", "rawBody", "draws", "wrapper"}}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    return value


def _completion_summary(value):
    keys = (
        "checked", "present", "verifiedFinal", "blocksScoring", "reason",
        "completionState", "completionReason", "blockKind",
        "eligibleForGrading", "legacy", "legacyAbsent", "legacyCoverage",
        "coverageTablePresent", "asOf", "gameId", "playerId",
        "finalKnownFrom", "finalObservedAt", "finalSource", "finalRevision",
        "stateRevision", "coverageRevision", "availabilityFrom",
        "availabilityKnown", "availabilityBasis", "knownAtCutoff",
        "futureKnown", "coverageStatus", "playerCoverage",
        "failedRefetchFallback", "surfaceRevision",
    )
    return {k: _json_safe(value.get(k)) for k in keys if k in value}


def _selection_summary(sel):
    keys = (
        "selectionVersion", "requestedGameId", "resolvedGameId", "gameIds",
        "matchedGameId", "playerId", "asOf", "gradingAllowed", "blockKind",
        "reason", "resultState", "gradeAvailability", "gradeStatus",
        "scoringEvidenceStatus", "scoringEvidenceReason",
        "authoritativeFpts", "provisionalFpts", "computedFpts",
        "completionState", "completionReason", "legacy", "legacyAbsent",
        "legacyCoverage", "failedRefetchFallback", "mismatch",
        "appearance", "surfaceRevision",
    )
    out = {k: _json_safe(sel.get(k)) for k in keys if k in sel}
    out["verifiedCompletion"] = _json_safe(sel.get("verifiedCompletion"))
    evidence = sel.get("evidence") or {}
    out["completionEvidence"] = _json_safe({
        k: evidence.get(k) for k in (
            "completionState", "completionReason", "completionBlocked",
            "completionBlockKind", "legacyCompletion", "finalRevision",
            "completionStateRevision", "appearanceResolutionStatus",
            "appearanceRevisionId", "mismatch")
        if k in evidence})
    return out


def _archive_row(game="g1", player="p1", team="teamA", opponent="teamB",
                 day="2026-12-01", pts=10):
    return {
        "game": game, "player": player, "date": day, "team": team,
        "opponent": opponent, "min": 30.0, "status": "played",
        "statusSource": "player_game_logs", "statusRaw": "played",
        "pts": pts, "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 3,
        "ftm": 1, "fta": 2, "oreb": 1, "dreb": 2, "ast": 2,
        "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
    }


def _played_p2(pts=12):
    return {
        "game": "g1", "player": "p2", "date": "2026-12-01",
        "team": "teamB", "opponent": "teamA", "min": 24.0,
        "starter": True, "status": "played", "pts": pts, "fgm": 5,
        "fga": 10, "fg3m": 2, "fg3a": 4, "ftm": 0, "fta": 0,
        "oreb": 1, "dreb": 3, "ast": 2, "stl": 1, "blk": 0,
        "tov": 1, "pf": 2, "tf": 0, "ff": 0, "disciplineVerified": True,
    }


def _update_summary(upd):
    keys = (
        "written", "recordsUpdated", "recordsUnchanged", "recordsRemoved",
        "recordsRemovedUnknownEvidence", "recordsInvalidated",
        "completionBlocked", "completionBlockedByReason",
        "pendingCompletion", "pendingCompletionByReason",
        "evaluationCutoff", "evaluationClock", "historicalView", "readOnly",
        "recordedAt", "evaluationExecutedAt", "pendingInputs",
        "pendingEvidence", "unavailableByReason",
    )
    out = {k: _json_safe(upd.get(k)) for k in keys if k in upd}
    out["completionBlockedRevisions"] = _json_safe(
        upd.get("completionBlockedRevisions"))
    out["pendingCompletionRevisions"] = _json_safe(
        upd.get("pendingCompletionRevisions"))
    return out


def _card_summary(card):
    keys = (
        "recordCount", "pendingFinalsExcluded", "pendingEvidenceExcluded",
        "nonAppearancesExcluded", "completionBlocked",
        "completionBlockedByReason", "pendingCompletionByReason",
        "unavailableByReason", "metricsStatus", "gradeAvailabilityCounts",
        "evaluationCutoff", "asOf", "evaluationClock",
        "evaluationExecutedAt", "historicalView", "readOnly",
    )
    out = {k: _json_safe(card.get(k)) for k in keys if k in card}
    out["models"] = _json_safe([
        {k: m.get(k) for k in (
            "scoringVersion", "modelVersion", "playedGames", "crps",
            "medianMae", "metricsStatus", "unavailableByReason")}
        for m in card.get("models", [])])
    out["completionBlockedRevisions"] = _json_safe(
        card.get("completionBlockedRevisions"))
    return out


def _eval_summary(evaluated):
    keys = (
        "models", "pendingFinalsExcluded", "pendingEvidenceExcluded",
        "nonAppearancesExcluded", "completionBlocked",
        "completionBlockedByReason", "pendingCompletionByReason",
        "unavailableByReason", "metricsStatus", "gradeAvailabilityCounts",
        "evaluationCutoff", "asOf", "evaluationClock",
        "evaluationExecutedAt", "historicalView", "readOnly",
    )
    out = {k: _json_safe(evaluated.get(k)) for k in keys if k in evaluated}
    out["completionBlockedRevisions"] = _json_safe(
        evaluated.get("completionBlockedRevisions"))
    return out


def build_audit_timeline():
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
        db = service.connect(Path(tmp) / "c09-timeline.db")
        try:
            tgc.setup_scorecard_forecast(
                db, game="g1", player="p2", weights={"pts": 1.0})
            tfc._seed_appearance(
                db, game="g1", player="p1", day="2026-12-01",
                team="teamA", opponent="teamB",
                known="2026-12-02T10:00:00+00:00", pts=10)
            service._save_appearances(db, [{
                "game": "g1", "player": "p2", "date": "2026-12-01",
                "team": "teamB", "opponent": "teamA", "min": 0,
                "status": "unknown", "statusSource": "player_game_logs",
            }], "2026-12-02T10:00:00+00:00")
            r1 = _archive_row(player="p1", team="teamA", opponent="teamB", pts=10)
            fc.validate_archive_rows([r1])
            fc.record_archive_success(
                db, season=2027, rows=[r1], team_rows=[], closing_evidence=[],
                now=_dt(2026, 12, 2),
                available_partitions=["player_game_logs", "team_game_logs"],
                required_partitions=["player_game_logs", "team_game_logs"],
                missing_partitions=[])
            service._save_appearances(db, [_played_p2(12)],
                                      "2026-12-03T10:00:00+00:00")
            db.commit()
            cutoff = "2026-12-03T12:00:00+00:00"
            raw_completion = fr.final_completion_at(db, "g1", "p2", cutoff)
            completion_check = fr.completion_check_at(
                db, "g1", "p2", cutoff)
            p2_selection = fr.resolve_grading_evidence_at(
                db, game_ids=["g1"], player_id="p2", as_of=cutoff,
                scoring_weights={"pts": 1.0})
            p1_selection = fr.resolve_grading_evidence_at(
                db, game_ids=["g1"], player_id="p1", as_of=cutoff,
                scoring_weights={"pts": 1.0})
            upd = sc.update_scorecard(db, "1", as_of=cutoff)
            card = sc.scorecard(db, "1", as_of=cutoff)
            evaluated = ev.evaluate(db, "1", threshold=22.0, as_of=cutoff)
            blocked_step = {
                "cutoff": cutoff,
                "rawFinalCompletionAt": _json_safe(raw_completion),
                "completionCheckAt": _completion_summary(completion_check),
                "resolveGradingEvidenceP2": _selection_summary(p2_selection),
                "resolveGradingEvidenceP1": _selection_summary(p1_selection),
                "updateScorecard": _update_summary(upd),
                "scorecard": _card_summary(card),
                "evaluate": _eval_summary(evaluated),
                "savedGradeCount": db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0],
                "gradeAudit": db.execute(
                    "SELECT grade_status, reason, actual_fpts "
                    "FROM scorecard_grade_audit ORDER BY audit_id").fetchall(),
            }
            # Apply verified completion at Dec 3 12.
            rows = [
                _archive_row(player="p1", team="teamA", opponent="teamB", pts=10),
                _archive_row(player="p2", team="teamB", opponent="teamA", pts=12),
            ]
            fc.record_archive_success(
                db, season=2027, rows=rows, team_rows=[], closing_evidence=[],
                now=_dt(2026, 12, 3),
                available_partitions=["player_game_logs", "team_game_logs"],
                required_partitions=["player_game_logs", "team_game_logs"],
                missing_partitions=[])
            db.commit()
            verified_cutoff = "2026-12-03T13:00:00+00:00"
            upd2 = sc.update_scorecard(db, "1", as_of=verified_cutoff)
            card2 = sc.scorecard(db, "1", as_of=verified_cutoff)
            evaluated2 = ev.evaluate(db, "1", threshold=22.0, as_of=verified_cutoff)
            applied_step = {
                "cutoff": verified_cutoff,
                "rawFinalCompletionAt": _json_safe(fr.final_completion_at(
                    db, "g1", "p2", verified_cutoff)),
                "completionCheckAt": _completion_summary(fr.completion_check_at(
                    db, "g1", "p2", verified_cutoff)),
                "updateScorecard": _update_summary(upd2),
                "scorecard": _card_summary(card2),
                "evaluate": _eval_summary(evaluated2),
                "savedGrades": db.execute(
                    "SELECT player, actual_fpts, result_known_from, result_hash "
                    "FROM scorecard_records ORDER BY player").fetchall(),
            }
            # New p2 appearance revision without completion update.
            service._save_appearances(db, [_played_p2(25)],
                                      "2026-12-04T10:00:00+00:00")
            db.commit()
            mismatch_cutoff = "2026-12-04T12:00:00+00:00"
            mismatch_selection = fr.resolve_grading_evidence_at(
                db, game_ids=["g1"], player_id="p2", as_of=mismatch_cutoff,
                scoring_weights={"pts": 1.0})
            upd3 = sc.update_scorecard(db, "1", as_of=mismatch_cutoff)
            card3 = sc.scorecard(db, "1", as_of=mismatch_cutoff)
            evaluated3 = ev.evaluate(db, "1", threshold=22.0,
                                     as_of=mismatch_cutoff)
            mismatch_step = {
                "cutoff": mismatch_cutoff,
                "completionCheckAt": _completion_summary(fr.completion_check_at(
                    db, "g1", "p2", mismatch_cutoff)),
                "resolveGradingEvidenceP2": _selection_summary(mismatch_selection),
                "updateScorecard": _update_summary(upd3),
                "scorecard": _card_summary(card3),
                "evaluate": _eval_summary(evaluated3),
                "savedGradeCount": db.execute(
                    "SELECT COUNT(*) FROM scorecard_records").fetchone()[0],
                "gradeAudit": db.execute(
                    "SELECT grade_status, reason, actual_fpts "
                    "FROM scorecard_grade_audit ORDER BY audit_id").fetchall(),
            }
            return {
                "fixture": "c09_audit_repro_and_timeline",
                "classification": "synthetic_contract_fixture_not_real_evidence",
                "baseline": {
                    "runStamp": "20261223-180348",
                    "baselineDbSha256": "0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987",
                    "mainDbRawSha256": "a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e",
                },
                "fixtureSetup": {
                    "forecast": {"league": "1", "game": "g1", "player": "p2",
                                 "scoringWeights": {"pts": 1.0},
                                 "issuedAt": "2026-11-30T12:00:00+00:00",
                                 "tipoff": "2026-12-01T12:00:00+00:00",
                                 "draws": [25.1, 26.0, 20.0]},
                    "partialArchive": {
                        "at": "2026-12-02T12:00:00+00:00",
                        "season": 2027,
                        "rows": ["p1 played"],
                        "coverageStatus": "incomplete",
                        "verifiedFinal": True,
                        "missingPlayer": "p2",
                    },
                    "p2Correction": {
                        "at": "2026-12-03T10:00:00+00:00",
                        "withoutCompletionUpdate": True,
                    },
                    "verifiedCompletionAppliedAt": "2026-12-03T12:00:00+00:00",
                    "mismatchCorrection": {
                        "at": "2026-12-04T10:00:00+00:00",
                        "points": 25,
                        "withoutCompletionUpdate": True,
                    },
                },
                "expectedTimeline": {
                    "dec3Blocked": _json_safe(blocked_step),
                    "dec3VerifiedApplied": _json_safe(applied_step),
                    "dec4CoverageAppearanceMismatch": _json_safe(mismatch_step),
                },
            }
        finally:
            db.close()


def build_edge_cases():
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
        db = service.connect(Path(tmp) / "c09-edges.db")
        try:
            tgc.setup_scorecard_forecast(
                db, game="g1", player="p1", weights={"pts": 1.0})
            tfc._seed_appearance(
                db, game="g1", player="p1", day="2026-12-01",
                known="2026-12-02T10:00:00+00:00", pts=10)
            games = [tfc._schedule_game("g1", "2026-12-01")]
            fc.catch_up_finals(
                db, games, _dt(2026, 12, 2),
                fetch=lambda game: tfc._payload("g1"))
            db.commit()
            # legacy absence in second DB
            legacy = service.connect(Path(tmp) / "c09-legacy.db")
            try:
                tgc.setup_scorecard_forecast(
                    legacy, game="g2", player="p1", weights={"pts": 1.0})
                tfc._seed_appearance(
                    legacy, game="g2", player="p1", day="2026-12-01",
                    known="2026-12-02T10:00:00+00:00", pts=10)
                legacy_sel = fr.resolve_grading_evidence_at(
                    legacy, game_ids=["g2"], player_id="p1",
                    as_of="2026-12-02T13:00:00+00:00",
                    scoring_weights={"pts": 1.0})
                legacy_check = fr.completion_check_at(
                    legacy, "g2", "p1", "2026-12-02T13:00:00+00:00")
            finally:
                legacy.close()
            # failed refetch fallback
            fc.record_game_failure(
                db, games[0], RuntimeError("network down"), _dt(2026, 12, 3),
                code="fetch_error")
            db.commit()
            failed_raw = fr.final_completion_at(
                db, "g1", "p1", "2026-12-03T12:00:00+00:00")
            failed_check = fr.completion_check_at(
                db, "g1", "p1", "2026-12-03T12:00:00+00:00")
            failed_sel = fr.resolve_grading_evidence_at(
                db, game_ids=["g1"], player_id="p1",
                as_of="2026-12-03T12:00:00+00:00",
                scoring_weights={"pts": 1.0})
            # explicit stale
            fc.mark_stale(db, ["g1"], reason="manual_recheck",
                          now=_dt(2026, 12, 4))
            db.commit()
            stale_check = fr.completion_check_at(
                db, "g1", "p1", "2026-12-04T12:00:00+00:00")
            stale_sel = fr.resolve_grading_evidence_at(
                db, game_ids=["g1"], player_id="p1",
                as_of="2026-12-04T12:00:00+00:00",
                scoring_weights={"pts": 1.0})
            unknown = service.connect(Path(tmp) / "c09-unknown.db")
            try:
                tgc.setup_scorecard_forecast(
                    unknown, game="g3", player="p1", weights={"pts": 1.0})
                tfc._seed_appearance(
                    unknown, game="g3", player="p1", day="2026-12-01",
                    known="2026-12-02T10:00:00+00:00", pts=10)
                fc.sync_schedule_coverage(
                    unknown,
                    [tfc._schedule_game("g3", "2026-12-01", status=0)],
                    _dt(2026, 12, 2))
                unknown.commit()
                unknown_check = fr.completion_check_at(
                    unknown, "g3", "p1", "2026-12-02T13:00:00+00:00")
                unknown_sel = fr.resolve_grading_evidence_at(
                    unknown, game_ids=["g3"], player_id="p1",
                    as_of="2026-12-02T13:00:00+00:00",
                    scoring_weights={"pts": 1.0})
            finally:
                unknown.close()
            # rescheduled canonical identity
            resched = service.connect(Path(tmp) / "c09-resched.db")
            try:
                from fantasy_projections import test_projections as tp
                tp.store_test_boundaries(resched)
                old_id, replacement = "0022600805", "0022600899"
                tp.store_schedule_test_revision(resched, [
                    tp.schedule_test_game(old_id, date="2026-12-11",
                                          tipoff="2026-12-11T22:00:00Z",
                                          week=8),
                ], "2026-12-01T00:00:00Z", source="nba_official_schedule")
                stamp = "2026-12-10T10:00:00+00:00"
                tp.lock_save_snapshot(resched, stamp, tp.lock_snapshot(stamp, {
                    "p1": [tp.lock_game(
                        old_id, week=8, day="2026-12-11",
                        tipoff="2026-12-11T22:00:00Z", draws=(10, 30),
                        issued_at=stamp)]}, weights={"pts": 1.0}))
                tp.store_schedule_test_revision(resched, [
                    tp.schedule_test_game(
                        replacement, date="2026-12-11",
                        tipoff="2026-12-11T22:00:00Z",
                        verified="2026-12-11T22:00:00Z", week=8,
                        replacesGameId=old_id),
                ], "2026-12-12T00:00:00Z", source="nba_official_record")
                tp._save_appearances(resched, [
                    tp.lock_appearance(replacement, "2026-12-11",
                                       player="p1", pts=25)
                ], "2026-12-12T06:00:00+00:00")
                row = _archive_row(
                    game=replacement, player="p1", team="teamA",
                    opponent="teamB", day="2026-12-11", pts=25)
                fc.record_archive_success(
                    resched, season=2027, rows=[row], team_rows=[],
                    closing_evidence=[], now=_dt(2026, 12, 12),
                    available_partitions=["player_game_logs",
                                          "team_game_logs"],
                    required_partitions=["player_game_logs",
                                         "team_game_logs"],
                    missing_partitions=[])
                resched.commit()
                resched_sel = fr.resolve_grading_evidence_at(
                    resched, requested_game_id=old_id,
                    resolved_game_id=replacement, player_id="p1",
                    as_of="2026-12-13T01:00:00+00:00",
                    scoring_weights={"pts": 1.0})
            finally:
                resched.close()
            return {
                "fixture": "c09_edge_cases",
                "classification": "synthetic_contract_fixture_not_real_evidence",
                "legacyAppearanceOnlyAbsence": {
                    "completionCheckAt": _completion_summary(legacy_check),
                    "resolveGradingEvidence": _selection_summary(legacy_sel),
                },
                "failedLaterRefetchWithEarlierVerified": {
                    "rawFinalCompletionAt": _json_safe(failed_raw),
                    "completionCheckAt": _completion_summary(failed_check),
                    "resolveGradingEvidence": _selection_summary(failed_sel),
                },
                "explicitStaleCompletion": {
                    "completionCheckAt": _completion_summary(stale_check),
                    "resolveGradingEvidence": _selection_summary(stale_sel),
                },
                "unknownOrIncompleteCompletion": {
                    "completionCheckAt": _completion_summary(unknown_check),
                    "resolveGradingEvidence": _selection_summary(unknown_sel),
                },
                "rescheduledCanonicalIdentity": {
                    "resolveGradingEvidence": _selection_summary(resched_sel),
                },
            }
        finally:
            db.close()


def build_contract():
    return {
        "assignment": "C09",
        "title": "Share verified final completion across scorecard, evaluation and Lock-In",
        "contractVersion": fr.GRADING_SELECTION_VERSION,
        "baseline": {
            "runStamp": "20261223-180348",
            "baselineDbSha256": "0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987",
            "mainDbRawSha256": "a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e",
            "planSha256": "4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8",
        },
        "entryPoints": {
            "resolve_completion_for_grading": "final_resolution.resolve_completion_for_grading(db, game_id, player_id, as_of, *, allow_failed_refetch_fallback=True) -> canonical completion state/reason/surfaceRevision/legacy/fallback labels",
            "completion_check_at": "final_resolution.completion_check_at(db, game_id, player_id, as_of, *, allow_failed_refetch_fallback=True) -> compact consumer hook (blocksScoring, eligibleForGrading, blockKind, completionState, reason, legacy, checked, verifiedFinal, finalKnownFrom/finalRevision/stateRevision, coverageStatus, playerCoverage, failedRefetchFallback)",
            "resolve_grading_evidence_at": "final_resolution.resolve_grading_evidence_at(db, *, game_ids=None, requested_game_id=None, resolved_game_id=None, player_id, as_of, scoring_weights=None, allow_failed_refetch_fallback=True, schedule_resolution=None) -> canonical requested/rescheduled game, as-of appearance revision, completion selection, coverage/appearance mismatch check, A17a classification and grade labels",
            "scorecard": "scorecard.update_scorecard(..., now=None, as_of=None) persists completion-gated grades; scorecard.scorecard(..., as_of=None) and evaluation.evaluate(..., as_of=None) are read-only historical views by default",
            "cliApi": "CLI evaluate/scorecard --as-of; HTTP GET evaluation/scorecard ?asOf= (timezone-qualified ISO)",
        },
        "times": {
            "asOf": "Evaluation/evidence cutoff binding appearance revisions, B02 completion state and actual schedule revisions (inclusive availability). Defaults to actual evaluation clock.",
            "executionTime": "True wall-clock recording time stored in record/audit recorded_at and returned evaluationExecutedAt/recordedAt; never backdated to asOf.",
            "readOnlyHistoricalView": "scorecard/evaluate reads never write; historicalView=true and readOnly=true are reported with evaluationCutoff/asOf/evaluationClock.",
        },
        "completionStates": {
            "complete": {"blockKind": "none", "reason": None, "eligibleForGrading": True, "scorecardStatus": "gradable", "resultState": "from_classifier", "gradeAvailability": "from_classifier"},
            "complete_failed_refetch_fallback": {"blockKind": "none", "reason": None, "eligibleForGrading": True, "scorecardStatus": "gradable", "failedRefetchFallback": {"applied": True, "failedAttemptStateRevision": "selected failed state revision", "effectiveStateRevision": "earlier still-valid verified state revision"}},
            "complete_legacy": {"blockKind": "none", "reason": None, "eligibleForGrading": True, "legacy": True, "scorecardStatus": "gradable"},
            "absent_legacy": {"blockKind": "none", "reason": None, "eligibleForGrading": True, "legacyAbsent": True, "legacyCoverage": True, "scorecardStatus": "gradable_legacy_appearance_only"},
            "pending_completion": {"blockKind": "pending", "reason": "verified_completion_not_yet_observed", "eligibleForGrading": False, "scorecardStatus": "pending", "resultState": "missing_final", "gradeAvailability": "pending_missing_final"},
            "pending_player_coverage": {"blockKind": "pending", "reason": "verified_final_missing_player_status", "eligibleForGrading": False, "scorecardStatus": "pending", "resultState": "missing_final", "gradeAvailability": "pending_missing_final"},
            "pending_other": {"blockKind": "pending", "reason": "resolver completion reason", "eligibleForGrading": False, "scorecardStatus": "pending"},
            "stale": {"blockKind": "unavailable", "reason": "verified_final_stale", "eligibleForGrading": False, "scorecardStatus": "unavailable", "gradeAvailability": "unavailable_final_coverage", "auditStatus": "invalidated_completion_evidence"},
            "incomplete": {"blockKind": "unavailable", "reason": "verified_final_incomplete", "eligibleForGrading": False, "scorecardStatus": "unavailable"},
            "failed": {"blockKind": "unavailable", "reason": "verified_final_failed", "eligibleForGrading": False, "scorecardStatus": "unavailable", "note": "only when no earlier verified state exists"},
            "not_final": {"blockKind": "unavailable", "reason": "verified_final_not_complete", "eligibleForGrading": False, "scorecardStatus": "unavailable"},
            "unverified": {"blockKind": "unavailable", "reason": "verified_final_unverified", "eligibleForGrading": False, "scorecardStatus": "unavailable"},
            "legacy_unverified": {"blockKind": "unavailable", "reason": "verified_final_legacy_unverified", "eligibleForGrading": False, "scorecardStatus": "unavailable"},
        },
        "mismatchReasons": {
            "coverage_appearance_revision_mismatch": "appearance revision knownFrom is later than verified completion finalKnownFrom at the cutoff; pending/unavailable with exact appearance/final/state revisions; retry after reconciled completion",
            "coverage_appearance_status_mismatch": "player coverage canonical status disagrees with appearance classification; pending with exact evidence",
            "coverage_appearance_missing": "verified player coverage says available but no appearance revision is observable at cutoff; pending with exact evidence",
        },
        "gradeLabelFields": [
            "selectionVersion", "requestedGameId", "resolvedGameId", "gameIds",
            "matchedGameId", "playerId", "asOf", "gradingAllowed", "blockKind",
            "reason", "resultState", "gradeAvailability", "gradeStatus",
            "scoringEvidenceStatus", "scoringEvidenceReason",
            "authoritativeFpts", "provisionalFpts", "computedFpts",
            "completionState", "completionReason", "legacy", "legacyAbsent",
            "legacyCoverage", "failedRefetchFallback", "mismatch",
            "verifiedCompletion", "surfaceRevision", "appearance",
        ],
        "scorecardReportFields": [
            "completionBlocked", "completionBlockedByReason",
            "completionBlockedRevisions", "pendingCompletion",
            "pendingCompletionByReason", "pendingCompletionRevisions",
            "evaluationCutoff", "asOf", "evaluationClock",
            "evaluationExecutedAt", "historicalView", "readOnly",
        ],
        "invariants": [
            "Never grade before completion when resolver blocksScoring=True; surface exact reason and state/final revision.",
            "Explicit stale/incomplete/failed/disputed/unverified final coverage never grades; prior current grade moves to append-only audit history (invalidated_completion_evidence/unavailable_completion_evidence).",
            "Failed later re-fetch keeps an earlier still-valid verified result via complete_failed_refetch_fallback.",
            "Legacy absence of coverage table/row (or unobserved future non-final placeholder) uses valid existing appearance evidence with explicit legacy state.",
            "No fabricated DNP or zero for pending/unknown/missing finals; DNP is excluded nonappearance only when verified.",
            "Identical final re-fetch preserves grade history, result_known_from, result_hash and audit counts; identical retry is idempotent.",
            "Coverage/appearance revision or status mismatch is pending with exact evidence, retried when reconciled.",
            "Historical cutoff binds appearance revision, completion state and actual schedule identity; later corrections do not leak; reads are read-only.",
            "Keep scoring weights, strict Lock-In FPTS > scoreToBeat, Sleeper bonuses, official Doubtful/Out zero, refresh-on-request, pruning off by default, raw PBP temp-only and inactive candidates unchanged.",
        ],
        "consumerHandoff": {
            "C04": "Consume final_resolution.resolve_grading_evidence_at/completion_check_at for weekly event final/grade eligibility; exclude blocked/stale/mismatch/pending as non-authoritative; preserve exact grade revisions in event provenance.",
            "C05": "Reuse the two-time contract (asOf evidence cutoff vs true execution recorded_at/evaluationExecutedAt), read-only historical view default, and completion_check_at for historical decision grading; do not rewrite lock_in result ordering or evidence attachments from C09.",
            "C10a": "Use completion_check_at/completion_check hook + resolve_grading_evidence_at for label pending/completion eligibility; authoritative labels require eligibleForGrading and verified played/scoring evidence; completion-blocked labels stay pending, never backdated.",
            "C13": "Bind lead-fit case final/completion eligibility through completion_check_at at exact fit cutoff; stale/incomplete/mismatch cases excluded with exact reason/revision; outcomeKnownAt and finalKnownFrom preserved.",
            "C15a/C15b": "Use shared completion eligibility/appearance resolution for participation vs score availability; blocked/mismatched rows stay missing_outcome/pending with null minutes/FPTS and explicit completion provenance, never DNP/zero.",
            "C16a/C16b/C16c": "Use resolve_grading_evidence_at / completion_check_at for replay label eligibility and score evidence; preserve pending/unavailable vs DNP vs provisional cohorts and exact cutoff state.",
        },
        "realEvidence": {
            "available": False,
            "classification": "synthetic_fixture_only_not_real_evidence",
            "note": "All C09 tests/fixtures are synthetic temp-DB contract checks; no real final coverage rows exist on main (0 final coverage rows) and no candidate/default/scoring change was made.",
        },
        "limitations": [
            "Main DB has 0 final coverage rows; real completion history behavior remains synthetic/fixture-proven until genuine official final/archive coverage is obtained through normal refresh.",
            "Lock-In module is owned by C05; C09 publishes the shared contract and notes C05/C04 integration to apply the same explicit stale/disputed/mismatch eligibility distinction.",
            "ML label ingestion modules (calibration/ml_replay/ml_features) are owned by C10a/C16/C25; C09 publishes completion_check_at/resolve_grading_evidence_at rather than duplicating source selection.",
        ],
    }


def main():
    timeline = build_audit_timeline()
    edges = build_edge_cases()
    contract = build_contract()
    files = {
        CONTRACT / "c09-final-completion-grading-contract.json": contract,
        FIXTURES / "c09_completion_grade_contract_fixture.json": contract,
        FIXTURES / "c09_audit_repro_and_timeline_fixture.json": timeline,
        FIXTURES / "c09_edge_cases_fixture.json": edges,
    }
    for path, payload in files.items():
        path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True,
                                   ensure_ascii=False) + "\n")
        print("wrote", path)


if __name__ == "__main__":
    main()
