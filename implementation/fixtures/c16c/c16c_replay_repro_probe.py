"""C16c synthetic reproduction probe for absence/advanced/opportunity paths.

Runs against either the frozen baseline or the C16c track via PYTHONPATH so the
same input fixtures record baseline raw-score behavior and corrected canonical
label-evidence behavior.  Synthetic temporary SQLite only; never real evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from fantasy_projections import (absence_pilot, advanced_validation,
                                 closing_validation, grading_evidence,
                                 joint_validation, opportunity_validation,
                                 opportunities, scorecard, service)
from fantasy_projections.model import score

try:
    from fantasy_projections import replay_labels
except ImportError:  # baseline before C16c shared label adapter
    replay_labels = None

WEIGHTS = {
    "pts": 0.5, "ast": 0.75, "blk": 1.5, "stl": 1.5, "to": -0.5,
    "fg3m": 0.4, "fga": 0.15, "fgmi": -0.2, "oreb": 0.7, "dreb": 0.5,
    "pf": -0.5, "tf": -0.5, "ff": -1.0, "dd": 1.25, "td": 2.5,
    "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0, "bonus_ast_15p": 3.0,
    "bonus_reb_20p": 3.0,
}


def _row(day, game, player, *, team="T1", opponent="T2", minutes=30.0,
         status="played", discipline=None, known_from=None):
    row = {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": opponent, "min": minutes, "starter": True, "status": status,
        "fga": 16, "fgm": 7, "fg3a": 5, "fg3m": 2, "fta": 4, "ftm": 3,
        "oreb": 1, "dreb": 5, "ast": 4, "stl": 1, "blk": 0, "tov": 2,
        "pf": 2, "tf": 0, "ff": 0, "pts": 19,
    }
    if discipline is not None:
        row["disciplineVerified"] = discipline
    if known_from is not None:
        row["known_from"] = known_from
    return row


def _line():
    return {
        "min": 30.0, "fgm": 7, "fga": 16, "fg3m": 2, "fg3a": 5,
        "ftm": 3, "fta": 4, "oreb": 1, "dreb": 5, "reb": 6,
        "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
        "pts": 19,
    }


def _sanitize(value):
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()
                if k not in {"row", "classification", "evidence"}}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, float):
        return round(value, 6)
    return value


def probe():
    out = {"adapterAvailable": replay_labels is not None,
           "adapterVersion": (replay_labels.ADAPTER_VERSION
                              if replay_labels is not None else None)}
    # 1. Provisional row under actual discipline scoring.
    provisional = _row(
        "2026-12-08", "g1", "p1", discipline=False,
        known_from="2026-12-09T05:00:00+00:00")
    classification = grading_evidence.classify(provisional, WEIGHTS)
    out["provisionalClassification"] = {
        "rawComputedFpts": score(provisional, WEIGHTS),
        "resultState": classification.get("resultState"),
        "scoringStatus": (classification.get("scoring") or {}).get("status"),
        "gradeAvailability": (classification.get("grade") or {}).get("availability"),
        "authoritativeFpts": (classification.get("scoring") or {}).get("authoritativeFpts"),
        "provisionalFpts": (classification.get("scoring") or {}).get("provisionalFpts"),
    }
    lines = [_line() for _ in range(8)]
    if replay_labels is not None:
        label = replay_labels.resolve_target_label(
            row=provisional, game_id="g1", player_id="p1",
            as_of="2026-12-09T12:00:00+00:00", scoring_weights=WEIGHTS,
            date="2026-12-08", known_from="2026-12-09T05:00:00+00:00")
        stat_targets = {
            stat: replay_labels.stat_target(
                label, provisional, stat,
                cutoff="2026-12-09T12:00:00+00:00")
            for stat in ("min", "usage", "assistRate")}
        metrics = absence_pilot._line_metrics(
            lines, provisional, WEIGHTS, [22.0], 22.0,
            target_label=label, stat_targets=stat_targets)
    else:
        metrics = absence_pilot._line_metrics(
            lines, provisional, WEIGHTS, [22.0], 22.0)
    out["absenceProvisionalLineMetrics"] = {
        k: metrics.get(k) for k in (
            "fptsCrps", "fptsMedianMae", "meanStrictBeatBrier",
            "minutesMedianMae", "usageRateMae", "assistRateMae",
            "fptsAuthoritative", "fptsUnavailableReason", "targetLabelStatus")
    }
    out["absenceProvisionalLineMetrics"]["rawActualFpts"] = score(provisional, WEIGHTS)

    # 2. Absence threshold grid with provisional/blank/future/expired rows.
    start = "2026-12-01"
    histories = {"p_auth": [
        _row(f"2026-11-0{i}", f"a{i}", "p_auth", discipline=True,
             known_from=(date(2026, 11, i) + timedelta(days=1)).isoformat()
             + "T12:00:00+00:00")
        for i in range(1, 5)]}
    histories["p_prov"] = [_row(
        "2026-11-05", "prov", "p_prov", discipline=False,
        known_from="2026-11-06T12:00:00+00:00")]
    histories["p_blank"] = [_row("2026-11-06", "blank", "p_blank",
                                 discipline=True)]
    histories["p_future"] = [_row(
        "2026-11-07", "future", "p_future", discipline=True,
        known_from="2026-12-05T12:00:00+00:00")]
    histories["p_expired"] = [_row(
        "2026-11-08", "expired", "p_expired", discipline=True,
        known_from="2026-11-09T12:00:00+00:00")]
    histories["p_expired"][0]["known_until"] = "2026-11-20T00:00:00+00:00"
    thresholds, meta = absence_pilot.frozen_thresholds(
        histories, WEIGHTS, start, 22.0)
    out["absenceThresholds"] = {
        "values": thresholds,
        "trainingGames": meta.get("trainingGames"),
        "eligibleTrainingGames": meta.get("eligibleTrainingGames"),
        "excludedTrainingRows": meta.get("excludedTrainingRows"),
        "labelCounts": meta.get("labelCounts"),
        "exclusionReasons": meta.get("exclusionReasons"),
        "authority": meta.get("authority"),
        "coverageBlocker": meta.get("coverageBlocker"),
        "diagnosticSample": meta.get("diagnosticSample"),
    }

    # 3. Absence grade target path on a provisional outcome row.
    store = {
        "histories": {}, "appearanceIndex": {("g1", "r1"): provisional},
        "appearancesKnownFrom": {("g1", "r1"): "2026-12-09T05:00:00+00:00"},
        "appearanceVersions": {},
        "games": [{"id": "g1", "date": "2026-12-08",
                   "tipoff": "2026-12-08T23:00:00+00:00"}],
        "teamRows": [{"game": "g1", "team": "T1"},
                     {"game": "g1", "team": "T2"}],
        "pace": {}, "scoring": dict(WEIGHTS), "completedThrough": "2026-12-15",
        "snapshotIssued": None,
    }
    artifact = {
        "contextKey": ("g1", "T1"), "game": "g1", "team": "T1",
        "date": "2026-12-08", "playerId": "r1",
        "origin": "2026-12-08T00:00:00+00:00",
        "target": {"game": "g1", "date": "2026-12-08", "team": "T1"},
        "features": {
            "baselineMinutes": 30.0, "baselineUsage": 0.35,
            "baselineAssist": 0.1, "lastStarter": 1.0,
            "lastStarterKnown": True, "otherReportedOutCount": 0.0,
            "highUsageAbsentCount": 1.0, "reportedOutCount": 1.0},
        "featureVector": [30.0, 0.35, 1.0, 0.0, 1.0],
        "lines": lines, "baselineSeed": 7, "priorRowsBefore": [],
        "priorPlayedCount": 5, "lastStarterKnown": True, "priorTeam": "T1",
    }
    graded = absence_pilot.grade_absence_outcomes(
        store, {"contexts": {("g1", "T1"): {
            "highUsageAbsentCount": 1, "otherReportedOutCount": 0,
            "reportedOutCount": 1, "gameDate": "2026-12-08"}}},
        {"artifacts": [artifact]},
        {"contexts": {("g1", "T1"): {
            "verifiedDnpConfirmedAny": True,
            "verifiedDnpConfirmedAll": False,
            "reportedOutAppeared": False,
            "highUsageReportedOutAppeared": False}}})
    grade_row = graded["rows"][0] if graded["rows"] else {}
    out["absenceGradeProvisional"] = {
        "gradeableRows": graded["summary"]["gradeablePlayedTeammateRows"],
        "authoritativeFptsRows": graded["summary"].get(
            "authoritativeFptsRows"),
        "diagnosticNonAuthoritativeRows": graded["summary"].get(
            "diagnosticNonAuthoritativeRows"),
        "rowAuthoritativeFptsEligible": grade_row.get(
            "authoritativeFptsEligible"),
        "rowTargetLabelStatus": (grade_row.get("targetLabel") or {}).get(
            "labelStatus"),
        "rowActualFpts": (grade_row.get("targetLabel") or {}).get(
            "authoritativeFpts"),
        "rowProvisionalFpts": (grade_row.get("targetLabel") or {}).get(
            "provisionalFpts"),
    }

    # 4. Advanced threshold grid (raw vs canonical adapter).
    joint_thresholds, joint_meta = joint_validation._frozen_thresholds(
        histories, WEIGHTS, start, 22.0, (0.50, 0.75, 0.85, 0.90))
    if replay_labels is not None:
        advanced_thresholds, advanced_meta = (
            replay_labels.frozen_threshold_labels(
                histories, WEIGHTS, f"{start}T00:00:00+00:00", reference=22.0,
                quantiles=(0.50, 0.75, 0.85, 0.90),
                case_id_prefix="advanced-threshold"))
    else:
        advanced_thresholds, advanced_meta = None, {}
    out["advancedThresholds"] = {
        "rawJointThresholds": joint_thresholds,
        "rawJointTrainingGames": joint_meta.get("trainingGames"),
        "canonicalThresholds": advanced_thresholds,
        "canonicalTrainingGames": advanced_meta.get("trainingGames"),
        "canonicalExcludedRows": advanced_meta.get("excludedTrainingRows"),
        "canonicalLabelCounts": advanced_meta.get("labelCounts"),
        "canonicalExclusionReasons": advanced_meta.get("exclusionReasons"),
    }
    # Verified counts with missing unrelated full-score field.
    partial = _row("2026-12-08", "g2", "p2", discipline=True,
                   known_from="2026-12-09T05:00:00+00:00")
    del partial["tov"]
    raw_component_ast = advanced_validation._component_actual(partial, "ast")
    if replay_labels is not None:
        label = replay_labels.resolve_target_label(
            row=partial, game_id="g2", player_id="p2",
            as_of="2026-12-09T12:00:00+00:00", scoring_weights=WEIGHTS,
            date="2026-12-08", known_from="2026-12-09T05:00:00+00:00")
        stat_ast = replay_labels.stat_target(
            label, partial, "ast", cutoff="2026-12-09T12:00:00+00:00")
    else:
        label, stat_ast = {}, {}
    out["missingFullScoreStatTarget"] = {
        "rawComponentActualAst": raw_component_ast,
        "labelStatus": label.get("labelStatus"),
        "authoritativeFpts": label.get("authoritativeFpts"),
        "statTargetAstValid": stat_ast.get("valid"),
        "statTargetAstAuthority": stat_ast.get("authority"),
        "statTargetAstValue": stat_ast.get("value"),
        "promotesFullFantasyScore": stat_ast.get("promotesFullFantasyScore"),
    }

    # 5. After-cutoff correction and expired revision resolution.
    with TemporaryDirectory(prefix="c16c-probe-", dir="/tmp/opencode") as tmp:
        db = service.connect(Path(tmp) / "revisions.sqlite3")
        try:
            initial = _row("2026-12-08", "g3", "p3", discipline=True)
            initial["stl"] = 1
            service._save_appearances(
                db, [initial], "2026-12-09T00:00:00+00:00")
            corrected = dict(initial, stl=5, pts=24)
            service._save_appearances(
                db, [corrected], "2026-12-11T00:00:00+00:00")
            db.commit()
            if replay_labels is not None:
                before = replay_labels.resolve_target_label(
                    db=db, game_id="g3", player_id="p3",
                    as_of="2026-12-10T00:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2026-12-08")
                after = replay_labels.resolve_target_label(
                    db=db, game_id="g3", player_id="p3",
                    as_of="2026-12-12T00:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2026-12-08")
            else:
                before, after = {}, {}
            out["afterCutoffCorrection"] = {
                "initialRawFpts": score(initial, WEIGHTS),
                "correctedRawFpts": score(corrected, WEIGHTS),
                "beforeCutoffStatus": before.get("labelStatus"),
                "beforeCutoffAuthoritativeFpts": before.get("authoritativeFpts"),
                "beforeCutoffRevisionId": before.get("labelRevisionId"),
                "afterCutoffStatus": after.get("labelStatus"),
                "afterCutoffAuthoritativeFpts": after.get("authoritativeFpts"),
                "afterCutoffRevisionId": after.get("labelRevisionId"),
            }
            if replay_labels is not None:
                stale = _row("2026-12-05", "g4", "p4", discipline=True)
                service._save_appearances(
                    db, [stale], "2026-12-06T00:00:00+00:00")
                service._save_appearances(
                    db, [dict(stale, pts=24)], "2026-12-12T00:00:00+00:00")
                stamp = "2026-12-12T00:00:00+00:00"
                db.execute(
                    "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                    ("L", "7", stamp, service.pack({
                        "issuedAt": stamp, "leagueId": "L", "rosterId": "7",
                        "scoringWeights": WEIGHTS})))
                db.commit()
                scorecard.prune_appearance_revisions(db)
                expired = replay_labels.resolve_target_label(
                    db=db, game_id="g4", player_id="p4",
                    as_of="2026-12-10T00:00:00+00:00",
                    scoring_weights=WEIGHTS, date="2026-12-05")
                out["expiredEvidence"] = {
                    "labelStatus": expired.get("labelStatus"),
                    "labelEligibility": expired.get("labelEligibility"),
                    "reason": expired.get("reason"),
                }
            else:
                out["expiredEvidence"] = {
                    "labelStatus": "UNCHECKED_BASELINE_NO_ADAPTER"}
        finally:
            db.close()

    # 6. Opportunity validation: postgame-known target availability vs origin.
    features = []
    histories_op = {}
    base_day = date(2026, 11, 20)
    for index in range(6):
        day = (base_day + timedelta(days=index * 2)).isoformat()
        game = f"og{index}"
        for team, opponent in (("DEN", "LAL"), ("LAL", "DEN")):
            features.append({
                "featureVersion": opportunities.FEATURE_VERSION,
                "source": opportunities.SOURCE, "game": game, "team": team,
                "opponent": opponent, "date": day, "observedDate": day,
                "availableFrom": opportunities.availability_timestamp(day),
                "computedAt": "2026-12-20T00:00:00+00:00",
                "liveBallTurnoversCommittedPer100": 10.0,
                "nearRimFgaPer100": 25.0,
                "opponentLiveBallTurnoversPer100": 10.0,
                "opponentNearRimFgaPer100": 25.0,
                "liveBallTurnoversCommitted": 8, "nearRimFga": 20,
                "season": 2027,
            })
        for p in range(2):
            known = (date.fromisoformat(day) + timedelta(days=1)).isoformat() \
                + "T12:00:00+00:00"
            histories_op.setdefault(f"p{p}", []).append({
                "game": game, "date": day, "player": f"p{p}",
                "team": "DEN" if p % 2 == 0 else "LAL",
                "opponent": "LAL" if p % 2 == 0 else "DEN",
                "min": 30.0, "starter": True, "status": "played",
                "known_from": known,
                "stl": (index + p) % 3, "blk": (index + 2 * p) % 2,
                "tov": 1,
            })
    op_report = opportunity_validation.evaluate_rare_events(
        histories_op, features, start="2026-11-24", end="2026-12-02",
        max_cases=10, draws=20, min_prior_games=4, min_opponent_games=2,
        lookback_days=180)
    out["opportunityAvailability"] = {
        "casesByStat": op_report["sample"]["casesByStat"],
        "eligibleCandidatePlayerGames": op_report["context"][
            "eligibleCandidatePlayerGames"],
        "candidatePlayerGamesWithOpponentRollingHistory": op_report["context"][
            "candidatePlayerGamesWithOpponentRollingHistory"],
        "targetEvidenceFields": sorted(
            set(op_report.get("labelEvidence", {}).keys())),
        "exclusionReasons": op_report.get("labelEvidence", {}).get(
            "targetExclusionReasons"),
    }
    # Missing opportunity feature source: baseline ignores source identity,
    # corrected path labels invalid source and unavailable rather than using it.
    bad_features = [dict(f) for f in features]
    for feature in bad_features:
        if feature["game"] == "og4":
            feature.pop("source", None)
    try:
        bad_report = opportunity_validation.evaluate_rare_events(
            histories_op, bad_features, start="2026-11-24", end="2026-12-02",
            max_cases=10, draws=20, min_prior_games=4, min_opponent_games=2,
            lookback_days=180)
        out["missingOpportunitySource"] = {
            "casesByStat": bad_report["sample"]["casesByStat"],
            "featureRowsValidSource": bad_report["context"].get(
                "featureRowsValidSource"),
            "coverageBlockers": bad_report.get("provenance", {}).get(
                "coverageBlockers"),
        }
    except Exception as error:
        out["missingOpportunitySource"] = {
            "error": f"{type(error).__name__}: {error}"}

    # 7. Closing validation quantitative reconciliation behavior (unchanged).
    fixture = closing_validation.load_official_examples()
    example = fixture["examples"][0]
    official_q4 = (example.get("q4Box") or [None])[0]
    out["closingValidation"] = {
        "fixtureAllOk": closing_validation.reconcile_fixture_examples(
            fixture)["allOk"],
        "missingQuarterMismatches": closing_validation._q4_closing_checks(
            {"min": 30.0, "quarter": []}, official_q4),
        "hasFptsScoringConsumer": hasattr(closing_validation, "frozen_thresholds")
        or hasattr(closing_validation, "score_target"),
    }
    return _sanitize(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    payload = probe()
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
