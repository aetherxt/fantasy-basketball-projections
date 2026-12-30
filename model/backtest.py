"""Small chronological ablation using the shared origin-evidence path.

Sampling modes remain a deliberate ablation.  Appearance/team revisions,
role-HMM state, role priors, closing probability, matchup context and league
scoring are all resolved at each target's chronological origin, and outcomes
are loaded separately for grading.
"""
from collections import defaultdict
from datetime import date, timedelta
import hashlib

import numpy as np

from . import replay_origin
from . import thresholds as threshold_stats

from .model import make_profile, samples, score
from .service import unpack


DEFAULT_WEIGHTS = {
    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
    "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8,
}


def _attainment_summary(records):
    fpts = threshold_stats.attainment_family_summary(
        records, threshold_stats.DEFAULT_FPTS_THRESHOLDS, family="fpts",
        actual_key="actualFpts", probability_key="fptsAttainmentProbabilities")
    minutes = threshold_stats.attainment_family_summary(
        records, threshold_stats.DEFAULT_MINUTES_THRESHOLDS, family="minutes",
        actual_key="actualMinutes", probability_key="minutesAttainmentProbabilities")
    if fpts["coverage"] == "available" and minutes["coverage"] == "available":
        coverage, reasons = "available", []
    elif fpts["coverage"] in {"available", "partial"} or minutes["coverage"] in {"available", "partial"}:
        coverage = "partial"
        reasons = [reason for reason in (fpts.get("coverageReason"),
                                         minutes.get("coverageReason")) if reason]
    else:
        coverage = "unavailable"
        reasons = [reason for reason in (fpts.get("coverageReason"),
                                         minutes.get("coverageReason")) if reason]
    return {"operator": threshold_stats.OPERATOR, "fpts": fpts, "minutes": minutes,
            "coverage": coverage, "coverageReasons": reasons}



def run(db, snapshot, players, limit=16, threshold=22.0, lead_days=0,
        league=None, season=None, roster=None):
    modes = ("empirical", "game_totals", "quarter", "ensemble")
    snapshot = snapshot or {}
    scope_league = (league if league is not None
                    else (snapshot.get("leagueId")
                          or snapshot.get("league") or None))
    scope_season = (season if season is not None
                    else snapshot.get("season"))
    scope_roster = (roster if roster is not None
                    else snapshot.get("rosterId") or snapshot.get("roster"))
    snapshot_issued = replay_origin._optional_timestamp(
        snapshot.get("issuedAt"))
    snapshot_weights = snapshot.get("scoringWeights")
    snapshot_weights_requested = bool(snapshot_weights)
    totals = defaultdict(list)
    attainment_records = defaultdict(list)
    cut = str(snapshot.get("issuedAt", "9999"))[:10]
    if snapshot_issued is not None:
        cut = snapshot_issued.date().isoformat()
    index = replay_origin.EvidenceIndex(db)
    outcomes = replay_origin.load_outcomes(db)

    cases = quarter_cases = skipped_changed_team = 0
    case_ids = []
    evidence_cache = {}
    (
        origins_used,
        calibrations_used,
        approximations_used,
        skipped_team_changes,
    ) = [], {}, [], defaultdict(int)

    def context_for(origin_day, target_day):
        key = (origin_day.isoformat(), target_day.isoformat())
        if key not in evidence_cache:
            origin = replay_origin.origin_for_day(origin_day)
            # Snapshot weights are accepted only when the snapshot itself was
            # available at the origin; otherwise origin-known scoring (or the
            # explicitly labelled default fallback) is used.
            origin_timestamp = replay_origin.parse_timestamp(origin)
            snapshot_eligible = bool(
                snapshot_issued is not None
                and snapshot_issued <= origin_timestamp)
            explicit_weights = None
            explicit_source = None
            if snapshot_eligible and snapshot_weights_requested:
                explicit_weights = snapshot_weights
                explicit_source = "backtest_snapshot_known_at_origin"
            scoring_weights_applied = explicit_weights is not None
            if scoring_weights_applied:
                snapshot_scoring_status = "applied"
            elif (snapshot_weights_requested and snapshot_issued is not None
                    and snapshot_issued > origin_timestamp):
                snapshot_scoring_status = "excluded_later_than_origin"
            elif snapshot_weights_requested:
                snapshot_scoring_status = (
                    "excluded_snapshot_issued_at_unavailable")
            else:
                snapshot_scoring_status = "not_requested"
            evidence = index.evidence(
                origin, target_date=target_day, policy="strict",
                scoring_weights=explicit_weights,
                scoring_provenance=explicit_source,
                fallback_weights=DEFAULT_WEIGHTS,
                fallback_scoring_provenance="predeclared_default_fallback",
                calibration_mode="artifact_then_uncalibrated",
                include_team=True, include_role_events=True,
                include_injuries=True, include_schedule=True,
                league=scope_league, season=scope_season, roster=scope_roster)
            try:
                replay_origin.attach_production_models(
                    index, evidence, fit_models=True,
                    fit_mode="retrospective_prefix_fit")
            except Exception as error:
                evidence["unavailable"].append({
                    "evidence": "model_artifacts",
                    "reason": f"MODEL_FIT_FAILED:{type(error).__name__}"})
            evidence_cache[key] = evidence
            origins_used.append({
                "origin": origin, "targetDate": target_day.isoformat(), "originDay": origin_day.isoformat(),
                "knownDateBound": evidence.get("knownDateBound"),
                "scoringVersion": evidence.get("scoringVersion"),
                "scoringSource": (evidence.get("scoringProvenance") or {}).get("source")
                if isinstance(evidence.get("scoringProvenance"), dict) else None,
                "snapshotScoringRequested": snapshot_weights_requested,
                "snapshotScoringEligible": snapshot_eligible,
                "scoringWeightsApplied": scoring_weights_applied,
                "snapshotScoringStatus": snapshot_scoring_status,
                "scoringProvenance": evidence.get("scoringProvenance"),
                "evidenceScope": evidence.get("evidenceScope"),
                "requestedLeague": scope_league,
                "requestedSeason": scope_season,
                "requestedRoster": scope_roster,
                "calibrationStatus": ((evidence.get("calibration") or {}).get("source")
                                      if isinstance(evidence.get("calibration"), dict)
                                      else "unavailable"),
                "calibrationSelection": evidence.get("calibrationSelection"),
                "approximations": list(evidence.get("approximations") or []),
                "unavailable": list(evidence.get("unavailable") or []),
            })
            calibrations_used[origin] = evidence.get("calibrationSelection")
            for label in evidence.get("approximations") or []:
                if label not in approximations_used:
                    approximations_used.append(label)
        return evidence_cache[key]

    for pid in players:
        all_rows = outcomes["byPlayer"].get(str(pid), [])
        rows = [row for row in all_rows
                if str(row.get("date", ""))[:10] < cut]
        rows.sort(key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
        played = [row for row in rows if float(row.get("min", 0) or 0) > 0]
        for i in range(max(15, len(played) - limit), len(played)):
            target = played[i]
            target_day = date.fromisoformat(str(target["date"])[:10])
            origin_day = target_day - timedelta(days=lead_days)
            evidence = context_for(origin_day, target_day)
            origin = replay_origin.origin_for_day(origin_day)
            # Forecast identity is resolved exclusively from origin evidence.
            # The target outcome row is used only for grading eligibility and
            # actual labels after the forecast is produced.
            identity = replay_origin.resolve_origin_identity(
                evidence, player_id=str(pid), game_id=str(target.get("game")),
                target_date=target_day.isoformat())
            team = identity.get("team")
            if team is None:
                skipped_changed_team += 1
                if "ORIGIN_ROSTER_AMBIGUOUS" in (identity.get("reasons") or ()):
                    skipped_team_changes["ORIGIN_ROSTER_AMBIGUOUS"] += 1
                skipped_team_changes["TEAM_UNAVAILABLE"] += 1
                continue
            opponent = identity.get("opponent")
            game = replay_origin.forecast_game_from_identity(
                identity, game_id=str(target["game"]),
                target_date=target_day.isoformat())
            player = replay_origin.forecast_player_from_identity(identity, pid)
            trace = {}
            internal = {}
            seed = int(hashlib.sha256(str(target["game"]).encode()).hexdigest()[:16], 16)
            case_identifier = replay_origin.case_id(
                origin, target_day, pid, target.get("game"))
            result = replay_origin.production_forecast(
                evidence, player_id=str(pid), game=game, team=team,
                opponent=opponent, player=player, target_date=target_day,
                injury=None, n=160, seed=seed,
                profile_cache={}, trace=trace, internal=internal)
            profile = internal.get("profile")
            if profile is None:
                continue
            grading = replay_origin.resolve_grading_target(
                evidence, target, player_id=str(pid))
            if not grading.get("usable"):
                skipped_changed_team += 1
                for reason in grading.get("exclusionReasons") or ["TEAM_RESOLUTION_EXCLUDED"]:
                    skipped_team_changes[reason] += 1
                continue
            scoring = {str(key): float(value)
                       for key, value in (evidence.get("scoring") or {}).items()}
            observed = score(target, scoring)
            cases += 1
            quarter_cases += int("rates" in profile)
            case_ids.append(case_identifier)
            matchup = internal.get("matchup")
            closing_probability = internal.get("closingProbability")
            for mode in modes:
                # Paired sampling-mode ablation on the same origin-known role
                # profile, matchup context and closing probability.
                lines = samples(
                    profile, seed, 160, mode,
                    matchup=matchup if mode != "empirical" else None,
                    closing_probability=closing_probability)
                fpts_draws = np.array(
                    [score(draw, scoring) for draw in lines], dtype=float)
                minutes_draws = np.array(
                    [float(draw.get("min", 0) or 0) for draw in lines],
                    dtype=float)
                x = np.sort(fpts_draws)

                n = len(x)
                crps = np.abs(x - observed).mean() - np.dot(2 * np.arange(n) - n + 1, x) / n**2
                lo, med, hi = np.quantile(x, [.25, .50, .75])
                # Lock-In beat grading is strictly greater; ties fail.
                brier = (float((x > threshold).mean()) - (observed > threshold)) ** 2
                totals[mode].append((crps, abs(med - observed), float(lo <= observed <= hi), hi - lo, brier))
                attainment_records[mode].append({
                    "actualFpts": float(observed),
                    "actualMinutes": float(target.get("min", 0) or 0),
                    "fptsAttainmentProbabilities": {
                        float(value): round(float((fpts_draws >= value).mean()), 6)
                        for value in threshold_stats.DEFAULT_FPTS_THRESHOLDS},
                    "minutesAttainmentProbabilities": {
                        float(value): round(float((minutes_draws >= value).mean()), 6)
                        for value in threshold_stats.DEFAULT_MINUTES_THRESHOLDS},
                })
    models = {}
    for mode in modes:
        if not totals[mode]:
            continue
        metrics = dict(zip(
            ("crps", "medianMae", "iqrCoverage", "iqrMeanWidth", "thresholdBrier"),
            (round(float(v), 4) for v in np.mean(totals[mode], axis=0))))
        metrics["attainment"] = _attainment_summary(attainment_records[mode])
        models[mode] = metrics
    applied_origins = [
        item["origin"] for item in origins_used
        if item.get("scoringWeightsApplied")]
    later_than_origin_origins = [
        item["origin"] for item in origins_used
        if item.get("snapshotScoringStatus") == "excluded_later_than_origin"]
    other_fallback_origins = [
        item["origin"] for item in origins_used
        if item.get("snapshotScoringStatus")
        not in {"applied", "excluded_later_than_origin"}]
    if not origins_used:
        snapshot_scoring_reason = "NO_EVALUATED_ORIGINS"
    elif applied_origins and later_than_origin_origins:
        snapshot_scoring_reason = (
            "MIXED_APPLIED_AND_EXCLUDED_LATER_THAN_ORIGIN")
    elif applied_origins:
        snapshot_scoring_reason = "APPLIED_AT_ALL_ORIGINS"
    elif later_than_origin_origins:
        snapshot_scoring_reason = "EXCLUDED_LATER_THAN_ORIGIN_AT_ALL_ORIGINS"
    elif snapshot_weights_requested:
        snapshot_scoring_reason = "EXCLUDED_OTHER_FALLBACK_AT_ALL_ORIGINS"
    else:
        snapshot_scoring_reason = "SNAPSHOT_SCORING_WEIGHTS_NOT_PROVIDED"
    return {
        "target": "played FPTS, origin-known league weights, rolling forecast dates",
        "cases": cases, "quarterEligibleCases": quarter_cases,
        "playerCount": len(players), "threshold": threshold,
        "rule": "FPTS > scoreToBeat", "tieRule": "strictly greater; ties do not count as a beat",
        "attainmentRule": "FPTS/minutes >= threshold",
        "attainmentThresholds": {
            "fpts": [float(value) for value in threshold_stats.DEFAULT_FPTS_THRESHOLDS],
            "minutes": [float(value) for value in threshold_stats.DEFAULT_MINUTES_THRESHOLDS],
            "operator": threshold_stats.OPERATOR,
            "minimumReliableSample": threshold_stats.MIN_RELIABILITY_SAMPLE,
        },
        "leadDays": lead_days, "skippedChangedTeam": skipped_changed_team,
        "models": models,
        "provenance": {
            "builderVersion": replay_origin.ORIGIN_VERSION,
            "originRule": "target date minus leadDays at 12:00 UTC; prior rows date < origin day",
            "snapshotUsedAtOrigin": bool(applied_origins),
            "snapshotScoringExcludedWhenLaterThanOrigin": bool(
                later_than_origin_origins),
            "snapshotScoringRequested": snapshot_weights_requested,
            "snapshotScoringSummary": {
                "requested": snapshot_weights_requested,
                "snapshotIssuedAt": (
                    snapshot_issued.isoformat()
                    if snapshot_issued is not None else None),
                "snapshotIssuedAtRaw": snapshot.get("issuedAt"),
                "evaluatedOriginCount": len(origins_used),
                "appliedOriginCount": len(applied_origins),
                "excludedLaterThanOriginCount": len(
                    later_than_origin_origins),
                "otherFallbackOriginCount": len(other_fallback_origins),
                "appliedOrigins": applied_origins,
                "excludedLaterThanOriginOrigins": later_than_origin_origins,
                "otherFallbackOrigins": other_fallback_origins,
                "reason": snapshot_scoring_reason,
            },
            "scoringIndependence": "origin-known snapshot scoring else predeclared default fallback",
            "roleAndClosing": "origin-known role-HMM, priors and closing model via shared builder; "
                              "retrospective prefix fits labelled when no archived artifact exists",
            "ablation": "sampling modes empirical/game_totals/quarter/ensemble on identical "
                        "origin profile, role state, context, closing probability, seed and outcomes",
            "origins": origins_used,
            "caseIds": case_ids,
            "caseIdRule": "origin|targetDate|playerId|gameId",
            "seedRule": "sha256(target game id) shared across sampling modes",
            "approximations": approximations_used,
            "exclusions": dict(sorted(skipped_team_changes.items())),
        },
    }

