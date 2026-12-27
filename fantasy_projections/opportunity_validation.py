"""Point-in-time rare-event validation for opportunity-based steal/block rates.

Run on a temporary database copy after extracting compact archive features::

    python3 -m fantasy_projections.opportunity_validation --db "$scratch"/task3-.../db.sqlite3

The baseline is a per-minute Gamma-Poisson posterior (minutes/48 exposure).
The candidate uses role-pooled empirical-Bayes posteriors with opponent
live-ball turnover exposure for steals and opponent near-rim shot exposure for
blocks. P(1+) and P(2+) are graded separately with Brier and log scores on the
same player-games. Only compact derived features are read; no raw events are
stored or fetched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from . import opportunities, replay_labels as replay_labels_adapter, replay_origin, service

OPPORTUNITY_VALIDATION = {
    "evaluationStart": "2026-12-01",
    "evaluationEnd": "2026-12-15",
    "maxCases": 300,
    "drawsPerForecast": 200,
    "stats": ["stl", "blk"],
    "eventThresholds": [1, 2],
    "metrics": ["brier", "logScore"],
    "originRule": (
        "target date T00:00:00+00:00; training observations must have date "
        "strictly before target date and feature available_from <= origin; "
        "target exposure uses opponent rolling own rates from features with "
        "available_from <= origin within a 60-day lookback and >=5 prior games"
    ),
    "comparisonRule": (
        "paired per-minute Gamma-Poisson baseline vs role-pooled opportunity "
        "Gamma-Poisson on identical player-games; lower Brier and log score "
        "are better for each of P(1+) and P(2+) separately"
    ),
    "defaultModelAction": "evaluation only; published default count model is retained",
    "tieRule": "FPTS > scoreToBeat convention is unrelated here; event outcomes are counts >=1 and >=2",
}
METRIC_FIELDS = (
    "pAtLeastOne", "pAtLeastTwo", "brierAtLeastOne", "brierAtLeastTwo",
    "logScoreAtLeastOne", "logScoreAtLeastTwo", "crps",
)


def _seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _load_histories(db, *, origin=None, league=None, season=None,
                    roster=None):
    """Load compact appearance rows with their known-from timestamps.

    The returned rows retain ``known_from`` metadata so replay can exclude
    appearances/corrections not yet known at a target's origin.  When an
    explicit origin is supplied, appearance/team revisions known by that
    origin are resolved through the shared ``EvidenceIndex`` builder with
    explicit league/season/roster scope.
    """
    if origin is not None:
        index = replay_origin.EvidenceIndex(db)
        evidence = index.evidence(
            origin, target_date=None, policy="strict",
            scoring_weights={"pts": 1.0},
            scoring_provenance={
                "source": "not_applicable_rare_event_validation",
                "configurationClass": "explicit_alternate_scoring",
                "strictPointInTime": False,
            },
            model_version=opportunities.MODEL_VERSION,
            calibration_mode="none", include_team=False,
            include_role_events=False, include_injuries=False,
            include_opportunity=False, include_schedule=False,
            league=league, season=season, roster=roster)
        return {str(player): list(rows)
                for player, rows in (evidence.get("histories") or {}).items()}
    histories = defaultdict(list)
    try:
        rows = db.execute(
            "SELECT game,player,date,body,known_from FROM appearances").fetchall()
    except Exception:
        try:
            rows = [(None, None, None, body, None)
                    for (body,) in db.execute("SELECT body FROM appearances")]
        except Exception:
            return {}
    for game, player, date_text, body, known_from in rows:
        row = service.unpack(body)
        row["player"] = str(row.get("player", player))
        if known_from:
            row["known_from"] = str(known_from)
        histories[row["player"]].append(row)
    for values in histories.values():
        values.sort(key=lambda row: (str(row["date"]), str(row["game"])))
    return dict(histories)


def _select_cases(candidates, max_cases):
    """Spread capped cases across dates deterministically."""
    if max_cases <= 0 or not candidates:
        return []
    by_day = defaultdict(list)
    for item in candidates:
        by_day[item[2]["date"]].append(item)
    for items in by_day.values():
        items.sort(key=lambda item: item[0])
    days = sorted(by_day)
    selected = []
    cursors = {day: 0 for day in days}
    while len(selected) < max_cases and any(cursors[d] < len(by_day[d]) for d in days):
        for day in days:
            if len(selected) >= max_cases:
                break
            if cursors[day] < len(by_day[day]):
                selected.append(by_day[day][cursors[day]])
                cursors[day] += 1
    selected.sort(key=lambda item: (item[2]["date"], item[2]["game"], item[1]))
    return selected


def _aggregate_rare(cases, stat):
    if not cases:
        return {"n": 0, "stat": stat}
    result = {
        "n": len(cases),
        "stat": stat,
        "players": len({row["playerId"] for row in cases}),
        "dates": len({row["date"] for row in cases}),
        "actualAtLeastOne": sum(row["y1"] for row in cases),
        "actualAtLeastTwo": sum(row["y2"] for row in cases),
        "observedRateAtLeastOne": round(float(np.mean([row["y1"] for row in cases])), 5),
        "observedRateAtLeastTwo": round(float(np.mean([row["y2"] for row in cases])), 5),
    }
    for arm in ("baseline", "opportunity"):
        result[arm] = {
            field: round(float(np.mean([row[arm][field] for row in cases])), 5)
            for field in METRIC_FIELDS
        }
        result[arm]["calibrationAtLeastOne"] = opportunities.calibration_table(
            [row[arm]["pAtLeastOne"] for row in cases],
            [row["y1"] for row in cases])
        result[arm]["calibrationAtLeastTwo"] = opportunities.calibration_table(
            [row[arm]["pAtLeastTwo"] for row in cases],
            [row["y2"] for row in cases])
    result["pairedDifferenceOpportunityMinusBaseline"] = {
        field: round(float(np.mean([row["opportunity"][field] - row["baseline"][field]
                                    for row in cases])), 5)
        for field in METRIC_FIELDS
    }
    result["casesWhereOpportunityLowerBrier"] = {
        "atLeastOne": sum(row["opportunity"]["brierAtLeastOne"]
                           < row["baseline"]["brierAtLeastOne"] for row in cases),
        "atLeastTwo": sum(row["opportunity"]["brierAtLeastTwo"]
                           < row["baseline"]["brierAtLeastTwo"] for row in cases),
    }
    return result


def _feature_source_valid(feature):
    if not isinstance(feature, dict):
        return False, "FEATURE_NOT_A_MAPPING"
    if str(feature.get("featureVersion") or "") != opportunities.FEATURE_VERSION:
        return False, "FEATURE_VERSION_MISMATCH"
    if str(feature.get("source") or "") != opportunities.SOURCE:
        return False, "FEATURE_SOURCE_IDENTITY_MISSING_OR_MISMATCH"
    if not feature.get("availableFrom"):
        return False, "FEATURE_AVAILABILITY_MISSING"
    try:
        replay_origin.parse_timestamp(feature.get("availableFrom"))
    except Exception:
        return False, "FEATURE_AVAILABILITY_INVALID"
    if not all(feature.get(field) for field in ("game", "team", "opponent", "date")):
        return False, "FEATURE_IDENTITY_MISSING"
    return True, None


def _feature_provenance_valid(feature):
    return _feature_source_valid(feature)[0]


def evaluate_rare_events(histories, features, *, start=None, end=None,
                         max_cases=None, draws=None, stats=None,
                         min_prior_games=8, min_opponent_games=opportunities.MIN_OPPONENT_GAMES,
                         lookback_days=opportunities.ROLLING_LOOKBACK_DAYS,
                         db=None, label_cutoff=None, source=None,
                         sample_limit=30):
    start = start or OPPORTUNITY_VALIDATION["evaluationStart"]
    end = end or OPPORTUNITY_VALIDATION["evaluationEnd"]
    max_cases = int(max_cases or OPPORTUNITY_VALIDATION["maxCases"])
    draws = int(draws or OPPORTUNITY_VALIDATION["drawsPerForecast"])
    stats = tuple(stats or OPPORTUNITY_VALIDATION["stats"])
    if draws <= 0 or max_cases <= 0:
        raise ValueError("draws and max-cases must be positive")
    label_cutoff = label_cutoff or replay_labels_adapter.day_end(end).isoformat()
    label_cutoff_info = replay_labels_adapter.parse_cutoff(label_cutoff)
    source_obj = db if db is not None and hasattr(db, "execute") and not isinstance(db, dict) else None
    features = list(features)
    feature_provenance = {
        "loadedRows": len(features),
        "validSourceRows": 0,
        "invalidSourceRows": 0,
        "invalidReasons": defaultdict(int),
        "missingSourceBlockers": [],
    }
    valid_features = []
    for feature in features:
        ok, reason = _feature_source_valid(feature)
        if ok:
            valid_features.append(feature)
            feature_provenance["validSourceRows"] += 1
        else:
            feature_provenance["invalidSourceRows"] += 1
            feature_provenance["invalidReasons"][reason] += 1
    if feature_provenance["invalidSourceRows"]:
        feature_provenance["missingSourceBlockers"].append(
            "Missing/invalid opportunity feature source identity, version, "
            "identity keys or availableFrom timestamps; invalid rows were "
            "excluded and target cases fall back to labelled unavailable.")
    observations = opportunities.build_observations(histories, valid_features, stats=stats)
    appearance_known = {}
    legacy_prior_rows = 0
    for pid, rows in histories.items():
        for row in rows:
            known = replay_origin._optional_timestamp(
                row.get("known_from", row.get("knownFrom")))
            if known is None:
                legacy_prior_rows += 1
            appearance_known[(str(pid), str(row.get("game")))] = known

    def known_by(pid, row, origin_text):
        known = appearance_known.get((str(pid), str(row.get("game"))))
        if known is None:
            return True
        return known <= replay_origin.parse_timestamp(origin_text)

    nonplayed_target_rows = []
    for pid, rows in histories.items():
        for row in rows:
            day = str(row.get("date", ""))[:10]
            if not (start <= day <= end):
                continue
            if float(row.get("min", 0) or 0) <= 0:
                nonplayed_target_rows.append({
                    "playerId": str(pid), "gameId": str(row.get("game")),
                    "date": day, "status": row.get("status"),
                    "reason": "DOCUMENTED_NONAPPEARANCE_STATUS",
                })
    candidates = []
    eligible_count = 0
    rolling_availability = defaultdict(lambda: {"available": 0, "unavailable": 0})
    for pid, rows in histories.items():
        played = [row for row in rows if float(row.get("min", 0) or 0) > 0]
        for index, row in enumerate(played):
            day = str(row.get("date", ""))[:10]
            if not (start <= day <= end):
                continue
            origin = day + "T00:00:00+00:00"
            # Target outcome availability is checked at the declared label
            # cutoff, never against the prediction origin.  Only prior
            # appearance rows enter the origin-known feature/history set.
            prior = [r for r in played[:index] if known_by(pid, r, origin)]
            if len(prior) < min_prior_games:
                continue
            eligible_count += 1
            opponent = str(row.get("opponent") or "")
            if not opponent:
                for stat in stats:
                    rolling_availability[stat]["unavailable"] += 1
                continue
            available = True
            for stat in stats:
                try:
                    roll = opportunities.rolling_opportunity(
                        valid_features, opponent, stat, as_of=origin,
                        min_games=min_opponent_games, lookback_days=lookback_days)
                except Exception:
                    roll = None
                if roll is None:
                    available = False
                    rolling_availability[stat]["unavailable"] += 1
                else:
                    rolling_availability[stat]["available"] += 1
            if available:
                candidates.append((_seed_for(pid + ":" + row["game"]), pid, row, played, index))
    selected = _select_cases(candidates, max_cases)
    per_stat_cases = {stat: [] for stat in stats}
    training_cache = {}
    unavailable_cases = {stat: 0 for stat in stats}
    target_label_counts = defaultdict(int)
    target_exclusion_reasons = defaultdict(int)
    excluded_target_sample = []
    target_stat_counts = defaultdict(int)
    target_stat_authorities = defaultdict(int)
    for _, pid, target, played, index in selected:
        day = str(target["date"])[:10]
        origin = day + "T00:00:00+00:00"
        opponent = str(target.get("opponent") or "")
        team = str(target.get("team") or "")
        prior = [r for r in played[:index] if known_by(pid, r, origin)]
        role = opportunities.role_bucket(prior[-8:])
        recent_minutes = [float(row.get("min", 0) or 0) for row in prior[-20:]]
        if not recent_minutes:
            continue
        minutes = np.random.default_rng(
            _seed_for(pid + ":" + target["game"] + ":minutes")).choice(
                recent_minutes, size=draws)
        label = replay_labels_adapter.resolve_target_label(
            db=source_obj, store=None, game_id=target["game"], player_id=pid,
            as_of=label_cutoff_info["value"], scoring_weights=None,
            date=day, origin=origin,
            case_id=f"{origin}|{day}|{pid}|{target['game']}",
            row=target if source_obj is None else None,
            source=source)
        target_label_counts[label.get("labelStatus")] += 1
        resolved = replay_labels_adapter.resolve_record_at(
            db=source_obj, store=None, game_id=target["game"],
            player_id=pid, as_of=label_cutoff_info["value"])
        target_record = (resolved.get("record")
                         if resolved.get("record") is not None
                         else target)
        for stat in stats:
            stat_target = replay_labels_adapter.stat_target(
                label, target_record, stat, cutoff=label_cutoff_info["value"])
            target_stat_authorities[(stat, stat_target.get("authority"))] += 1
            if not (stat_target.get("valid") and stat_target.get("eligible")):
                target_stat_counts[stat + "_excluded"] += 1
                reason = stat_target.get("reason") or label.get("reason") or "TARGET_STAT_INVALID"
                target_exclusion_reasons[reason] += 1
                if len(excluded_target_sample) < sample_limit:
                    excluded_target_sample.append({
                        "caseId": label.get("caseId"),
                        "gameId": target["game"], "playerId": pid,
                        "date": day, "stat": stat,
                        "labelStatus": label.get("labelStatus"),
                        "labelReason": label.get("reason"),
                        "statTargetAuthority": stat_target.get("authority"),
                        "statTargetReason": stat_target.get("reason"),
                        "labelAvailableAt": label.get("labelAvailableAt"),
                        "labelRevisionId": label.get("labelRevisionId"),
                    })
                continue
            target_stat_counts[stat + "_eligible"] += 1
            cache_key = (day, stat)
            if cache_key not in training_cache:
                filtered = opportunities.filter_observations(
                    observations[stat], as_of=origin, before_date=day)
                # Exact appearance known-from filtering is applied in addition
                # to feature available_from; legacy rows without known_from
                # remain governed by the strict date cutoff.
                training_cache[cache_key] = [
                    obs for obs in filtered
                    if (lambda known: known is None or known <= replay_origin.parse_timestamp(origin))(
                        appearance_known.get((str(obs.get("player")), str(obs.get("game")))))]
            forecast = opportunities.forecast_rare_event(
                observations[stat], valid_features, player=pid, opponent=opponent, stat=stat,
                role=role, minutes_draws=minutes, origin=origin, before_date=day,
                seed=_seed_for(pid + ":" + target["game"] + ":" + stat),
                min_opponent_games=min_opponent_games, lookback_days=lookback_days,
                training_observations=training_cache[cache_key])
            if forecast.get("opportunity") is None:
                unavailable_cases[stat] += 1
                if len(excluded_target_sample) < sample_limit:
                    excluded_target_sample.append({
                        "caseId": label.get("caseId"),
                        "gameId": target["game"], "playerId": pid,
                        "date": day, "stat": stat,
                        "reason": forecast.get("reason") or "OPPORTUNITY_SOURCE_UNAVAILABLE",
                    })
                continue
            actual = int(round(float(stat_target["value"])))
            baseline_metrics = opportunities.rare_event_metrics(
                forecast["baseline"]["draws"], actual)
            opportunity_metrics = opportunities.rare_event_metrics(
                forecast["opportunity"]["draws"], actual)
            baseline_metrics["crps"] = opportunities.count_crps(
                forecast["baseline"]["draws"], actual)
            opportunity_metrics["crps"] = opportunities.count_crps(
                forecast["opportunity"]["draws"], actual)
            per_stat_cases[stat].append({
                "caseId": label.get("caseId"),
                "playerId": pid, "gameId": target["game"], "date": day,
                "team": team, "opponent": opponent, "roleBucket": role,
                "minutes": float(target_record.get("min", 0) or 0),
                "actual": actual,
                "statTargetAuthority": stat_target.get("authority"),
                "statTargetUnits": stat_target.get("units"),
                "labelStatus": label.get("labelStatus"),
                "labelAvailableAt": label.get("labelAvailableAt"),
                "sourceRevisionId": stat_target.get("sourceRevisionId"),
                "sourceRevisionHash": stat_target.get("sourceRevisionHash"),
                "y1": int(actual >= 1), "y2": int(actual >= 2),
                "baseline": baseline_metrics, "opportunity": opportunity_metrics,
            })
    evidence_classification = (
        "contract_fixture_in_memory_not_real_evidence"
        if source_obj is None else
        "historical_retrospective_rare_event_replay_not_real_evidence")
    coverage_blockers = []
    if not features:
        coverage_blockers.append("No opportunity_features rows loaded.")
    if feature_provenance["invalidSourceRows"]:
        coverage_blockers.append(
            f"{feature_provenance['invalidSourceRows']} opportunity feature "
            "rows had missing/invalid source/version/availability identity; "
            "unavailable paths were labelled and no zero-fill was invented.")
    if legacy_prior_rows:
        coverage_blockers.append(
            f"{legacy_prior_rows} historical appearance rows had blank legacy "
            "known_from availability; prior filtering uses the strict date "
            "cutoff approximation and target availability is never backdated.")
    if sum(len(v) for v in per_stat_cases.values()) == 0:
        coverage_blockers.append(
            "No authoritative separately valid rare-event stat targets met "
            "all label/opportunity requirements on the selected setting; "
            "metrics are unavailable rather than computed from zero-filled "
            "or provisional rows.")
    if nonplayed_target_rows:
        target_exclusion_reasons["DOCUMENTED_NONAPPEARANCE_STATUS"] = (
            target_exclusion_reasons.get("DOCUMENTED_NONAPPEARANCE_STATUS", 0)
            + len(nonplayed_target_rows))
        for row in nonplayed_target_rows:
            if len(excluded_target_sample) >= sample_limit:
                break
            excluded_target_sample.append({
                **row, "stat": None, "labelStatus": "excluded_nonappearance",
                "labelReason": "DOCUMENTED_NONAPPEARANCE_STATUS",
            })
    report = {
        "featureVersion": opportunities.FEATURE_VERSION,
        "modelVersion": opportunities.MODEL_VERSION,
        "source": opportunities.SOURCE,
        "definitions": opportunities.definitions(),
        "predeclaration": OPPORTUNITY_VALIDATION,
        "block": {"start": start, "end": end},
        "labelEvidence": {
            "adapterVersion": replay_labels_adapter.ADAPTER_VERSION,
            "labelContractVersion": replay_labels_adapter.LABEL_CONTRACT_VERSION,
            "labelCutoff": label_cutoff_info,
            "targetLabelStatusCounts": dict(sorted(
                (str(k), v) for k, v in target_label_counts.items())),
            "targetStatAuthorityCounts": {
                f"{stat}:{authority}": count
                for (stat, authority), count in sorted(
                    target_stat_authorities.items(), key=lambda item: (str(item[0][0]), str(item[0][1])))},
            "targetStatCounts": dict(sorted(target_stat_counts.items())),
            "targetExclusionReasons": dict(sorted(target_exclusion_reasons.items())),
            "excludedTargetSample": excluded_target_sample,
            "targetUnits": {stat: "count" for stat in stats},
            "fullFantasyScorePromotedFromStatTargets": False,
            "evidenceClassification": evidence_classification,
            "realEvidenceBound": False,
            "candidateActivationAllowed": False,
            "coverageBlockers": coverage_blockers,
            "outcomesGradingOnly": (
                "Target box-score stat counts are resolved from the as-of "
                "target revision at the label cutoff through the shared "
                "canonical adapter and never enter pregame features."),
        },
        "context": {
            "featureRowsLoaded": len(features),
            "featureRowsValidSource": feature_provenance["validSourceRows"],
            "featureRowsInvalidSource": feature_provenance["invalidSourceRows"],
            "featureInvalidSourceReasons": dict(sorted(
                feature_provenance["invalidReasons"].items())),
            "featureDates": {
                "min": min((f.get("date") for f in valid_features), default=None),
                "max": max((f.get("date") for f in valid_features), default=None),
            },
            "observationsBuilt": {stat: len(observations[stat]) for stat in stats},
            "eligibleCandidatePlayerGames": eligible_count,
            "candidatePlayerGamesWithOpponentRollingHistory": len(candidates),
            "selectedCases": len(selected),
            "rollingAvailability": {stat: dict(rolling_availability[stat]) for stat in stats},
            "unavailableDuringEvaluation": unavailable_cases,
            "nonplayedTargetRowsInBlock": len(nonplayed_target_rows),
            "nonplayedTargetRows": nonplayed_target_rows[:sample_limit],
            "missingOpportunitySource": {
                "invalidFeatureRows": feature_provenance["invalidSourceRows"],
                "unavailableDuringEvaluation": sum(unavailable_cases.values()),
                "sourceBlockers": list(feature_provenance["missingSourceBlockers"]),
            },
        },
        "sample": {
            "casesByStat": {stat: len(per_stat_cases[stat]) for stat in stats},
            "drawsPerForecast": draws,
            "minPriorGames": min_prior_games,
            "minOpponentGames": min_opponent_games,
            "rollingWindow": opportunities.ROLLING_WINDOW,
            "lookbackDays": lookback_days,
            "targetStatCounts": dict(sorted(target_stat_counts.items())),
            "nonplayedTargetRowsInBlock": len(nonplayed_target_rows),
            "authoritativeTargetStatCases": {
                stat: sum(1 for row in per_stat_cases[stat]
                          if row["statTargetAuthority"] == replay_labels_adapter.STAT_TARGET_AUTHORITATIVE)
                for stat in stats},
            "diagnosticExcludedTargetCases": len(excluded_target_sample),
        },
        "stats": {stat: _aggregate_rare(per_stat_cases[stat], stat) for stat in stats},
        "supportInspection": opportunities.support_inspection(valid_features),
        "provenance": {
            "originRule": OPPORTUNITY_VALIDATION["originRule"],
            "targetDateOrigin": "date T00:00:00+00:00",
            "appearanceKnownFromFilter": True,
            "appearanceKnownFromApproximation": (
                "legacy rows without known_from use the strict date cutoff"),
            "targetAvailabilityCheckedAgainstLabelCutoff": True,
            "featureAvailableFromCutoff": True,
            "featureSourceIdentityValidated": True,
            "trainingObservationsBeforeTargetDate": True,
            "outcomesGradingOnly": "target box-score stat counts are loaded for grading "
                                   "only and never enter prior role/training features",
            "seedRule": "deterministic player:game seed per arm",
            "labelAdapterVersion": replay_labels_adapter.ADAPTER_VERSION,
            "labelCutoff": label_cutoff_info["value"],
            "evidenceClassification": evidence_classification,
            "realEvidenceBound": False,
            "candidateActivationAllowed": False,
            "coverageBlockers": coverage_blockers,
            "roleSource": "prior same-player appearance rows known before origin",
            "injuryProvenance": {
                "consumed": False,
                "reason": "Opportunity rare-event replay does not consume injury evidence.",
            },
            "closingProvenance": {
                "consumed": False,
                "reason": "Opportunity rare-event replay does not consume closing evidence.",
            },
            "scheduleProvenance": {
                "consumed": "legacy_recorded_target_team_opponent_origin",
                "originScheduleRevisionConsumed": False,
                "originIdentityAuthoritative": False,
            },
        },
    }
    return report


def _feature_metadata(db):
    output = {}
    try:
        rows = db.execute(
            "SELECT name, body FROM inputs WHERE name LIKE 'opportunity_features:%' ORDER BY name")
    except Exception:
        return output
    for name, body in rows:
        try:
            output[name] = service.unpack(body)
        except Exception:
            continue
    return output


def connect_readonly(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--start", default=OPPORTUNITY_VALIDATION["evaluationStart"])
    parser.add_argument("--end", default=OPPORTUNITY_VALIDATION["evaluationEnd"])
    parser.add_argument("--max-cases", type=int, default=OPPORTUNITY_VALIDATION["maxCases"])
    parser.add_argument("--draws", type=int, default=OPPORTUNITY_VALIDATION["drawsPerForecast"])
    parser.add_argument("--label-cutoff", default=None,
                        help="exact UTC grade/label cutoff (default end of evaluation end UTC day)")
    args = parser.parse_args(argv)
    db = connect_readonly(args.db)
    try:
        histories = _load_histories(db)
        features = opportunities.load_features(db)
        metadata = _feature_metadata(db)
        if not features:
            report = {
                "featureVersion": opportunities.FEATURE_VERSION,
                "modelVersion": opportunities.MODEL_VERSION,
                "source": opportunities.SOURCE,
                "status": "unavailable",
                "reason": "No opportunity_features rows found. Extract archive features into a temporary database first.",
                "provenance": {
                    "labelAdapterVersion": replay_labels_adapter.ADAPTER_VERSION,
                    "evidenceClassification": "unavailable_no_opportunity_source_rows",
                    "realEvidenceBound": False,
                    "candidateActivationAllowed": False,
                    "coverageBlockers": [
                        "No opportunity_features rows exist in this database; "
                        "the opportunity-source unavailable path is retained."],
                },
            }
        else:
            report = evaluate_rare_events(
                histories, features, start=args.start, end=args.end,
                max_cases=args.max_cases, draws=args.draws,
                db=db, label_cutoff=args.label_cutoff)
            report["storedFeatureMetadata"] = metadata
    finally:
        db.close()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
