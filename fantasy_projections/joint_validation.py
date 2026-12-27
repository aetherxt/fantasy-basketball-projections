"""Chronological replay for the joint rank-reordering simulator candidate.

Run on a temporary copy of the production database; this module only reads the
database passed with ``--db`` and never imports archives or writes features.

    python3 -m fantasy_projections.joint_validation --db "$scratch"/task3-.../db.sqlite3

The predeclared gate and metrics are constants below. All arms use the exact
same point-in-time cases, profiles, matchup cutoff, scoring weights and frozen
threshold grid. ``current`` is the published configuration (including a stored
pre-holdout empirical rank map when one exists). ``countOnly`` changes fantasy
scoring to use the verified single-stat Gamma-Poisson quarter count marginals.
``joint`` applies historical rank reordering to those marginal draws.
``blend`` mixes half of the reordered draws with the current model's draws.
A candidate is promoted only when it strictly improves both mean CRPS and mean
strict beat Brier over the current model on the same cases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import calibration, replay_origin, service
from .context import TeamHistory
from .model import BONUSES, VERSION, forecast, make_profile, score, scoring_version

DEFAULT_WEIGHTS = {
    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
    "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8,
}
DEFAULT_BOX_COUNT_STATS = ("oreb", "dreb", "ast", "stl", "blk")

JOINT_GATE = {
    "evaluationStart": "2026-12-02",
    "evaluationEnd": "2026-12-15",
    "selectionWindowDays": 155,
    "maxSelectionCases": 720,
    "drawsPerForecast": 96,
    "thresholdQuantiles": [0.50, 0.75, 0.85, 0.90],
    "referenceScoreToBeat": 22.0,
    "primaryMetrics": ["crps", "meanStrictBeatBrier"],
    "reportedMetrics": [
        "crps", "medianMae", "coverage50", "width50", "coverage80", "width80",
        "meanStrictBeatBrier", "referenceStrictBeatBrier",
    ],
    "gateRule": (
        "Promote a candidate only when its mean CRPS is strictly lower and its "
        "mean strict beat Brier (FPTS > scoreToBeat, averaged over the frozen "
        "league-scaled grid plus the reference threshold) is strictly lower "
        "than the current model on the identical chronological cases. Ties or "
        "mixed results keep the default model."
    ),
}


def _seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _crps(draws, actual):
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    if not n:
        return None
    return float(np.abs(x - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, x) / (n * n))


def _load(db, *, origin=None, target_date=None, league=None, season=None,
          roster=None):
    """Load raw replay inputs and origin-known scoped scoring/configuration.

    Legacy callers without an origin receive default league weights and no
    calibration artifact: a stored calibration or snapshot issued later must
    never be treated as known at an unspecified earlier origin.
    """
    histories = defaultdict(list)
    for (body,) in db.execute("SELECT body FROM appearances"):
        row = service.unpack(body)
        row["player"] = str(row["player"])
        histories[row["player"]].append(row)
    for rows in histories.values():
        rows.sort(key=lambda row: (str(row["date"]), str(row["game"])))
    team_rows = [service.unpack(row[0]) for row in db.execute("SELECT body FROM team_games")]
    weights = dict(DEFAULT_WEIGHTS)
    validation = None
    validation_key = None
    if origin is not None:
        index = replay_origin.EvidenceIndex(db)
        weights, scoring_meta = index.scoring_at(
            origin, fallback_weights=DEFAULT_WEIGHTS,
            provenance="predeclared_default_fallback",
            league=league, season=season, roster=roster)
        scoring = {str(key): float(value) for key, value in weights.items()}
        score_version = scoring_version(scoring)
        bound = replay_origin.known_date_bound(
            origin, target_date, policy="strict")
        selection = replay_origin.select_artifact_from_records(
            index.artifact_records, kind="calibration", origin=origin,
            target_date=target_date, policy="strict", model_version=VERSION,
            scoring_version_value=score_version, version=VERSION,
            allow_legacy=True, known_bound=bound,
            scope={"league": league, "season": season, "roster": roster,
                   "scoring_weights_sha256": replay_origin._scope_digest(
                       {key: scoring[key] for key in sorted(scoring)})})
        if selection.get("available"):
            validation = dict(selection.get("payload") or {})
            validation["_artifact"] = {
                "key": selection.get("key"),
                "fitCutoff": selection.get("fitCutoff"),
                "availableAt": selection.get("availableAt"),
                "legacy": selection.get("legacy"),
                "strictProspective": selection.get("strictProspective"),
                "approximationLabels": selection.get("approximationLabels") or [],
            }
            validation_key = selection.get("key")
        else:
            validation = replay_origin.uncalibrated_config(
                model_version=VERSION, scoring_version_value=score_version,
                selection=selection, reason=selection.get("reason"))
            validation_key = "uncalibrated_fallback:" + str(selection.get("reason"))
    else:
        scoring = {str(key): float(value) for key, value in weights.items()}
    return (dict(histories), team_rows, scoring, validation, validation_key)


def _select_cases(histories, through, start, end, max_cases=720, window_days=155):
    """Mirror calibration.replay_cases selection, then keep the date block."""
    cutoff = date.fromisoformat(through)
    oldest = (cutoff - timedelta(days=window_days)).isoformat()
    possible = defaultdict(list)
    for pid, history in histories.items():
        played = [row for row in history if float(row.get("min", 0) or 0) > 0
                  and str(row.get("date", "")) <= through]
        for index in range(14, len(played)):
            row = played[index]
            if str(row["date"]) >= oldest:
                possible[row["date"]].append(
                    (_seed_for(pid + ":" + row["game"]), pid, row, played, index))
    if not possible:
        return []
    per_day = max(2, int(max_cases) // len(possible))
    selected = [entry for day in sorted(possible)
                for entry in sorted(possible[day], key=lambda item: item[0])[:per_day]]
    selected = [entry for entry in selected if start <= entry[2]["date"] <= end]
    selected.sort(key=lambda entry: (entry[2]["date"], entry[2]["game"], entry[1]))
    return selected


def _frozen_thresholds(histories, scoring, start, reference, quantiles):
    values = [score(row, scoring) for rows in histories.values() for row in rows
              if float(row.get("min", 0) or 0) > 0 and str(row.get("date", "")) < start]
    grid = calibration.score_thresholds(values, tuple(quantiles))
    thresholds = list(dict.fromkeys([*grid, float(reference)]))
    return thresholds, {
        "grid": grid,
        "reference": float(reference),
        "source": "all played-game actual FPTS strictly before evaluation start; "
                  "quantiles .50/.75/.85/.90 plus requested reference",
        "trainingGames": len(values),
    }


def _arm_configurations(validation):
    base = dict(validation or {})
    box_stats = tuple(base.get("boxScoreCountStats") or DEFAULT_BOX_COUNT_STATS)
    published_counts = list(base.get("countStats") or [])
    current = {**base, "boxScoreCountStats": list(box_stats), "countStats": list(published_counts)}
    count_cal = {**current, "countStats": list(box_stats)}
    joint_cal = {**current, "jointSimulator": {
        "enabled": True, "mode": "joint", "countStats": list(box_stats)}}
    blend_cal = {**current, "jointSimulator": {
        "enabled": True, "mode": "blend", "blendWeight": 0.5,
        "countStats": list(box_stats)}}
    return {
        "current": current,
        "countOnly": count_cal,
        "joint": joint_cal,
        "blend": blend_cal,
    }


def _case_metrics(draws, actual, thresholds, reference):
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    q10, q25, q50, q75, q90 = np.quantile(x, [.10, .25, .50, .75, .90])
    beat = {}
    for threshold in thresholds:
        beat[threshold] = float(
            (float((x > threshold).mean()) - float(actual > threshold)) ** 2)
    return {
        "crps": _crps(x, actual),
        "medianMae": float(abs(q50 - actual)),
        "coverage50": float(q25 <= actual <= q75),
        "width50": float(q75 - q25),
        "coverage80": float(q10 <= actual <= q90),
        "width80": float(q90 - q10),
        "meanStrictBeatBrier": float(np.mean(list(beat.values()))),
        "referenceStrictBeatBrier": beat[float(reference)],
        "beatBrier": beat,
    }


def _aggregate(case_rows, thresholds, reference):
    if not case_rows:
        return {"n": 0}
    fields = ("crps", "medianMae", "coverage50", "width50",
              "coverage80", "width80", "meanStrictBeatBrier")
    result = {"n": len(case_rows)}
    for field in fields:
        result[field] = round(float(np.mean([row[field] for row in case_rows])), 5)
    result["referenceStrictBeatBrier"] = round(float(np.mean(
        [row["referenceStrictBeatBrier"] for row in case_rows])), 5)
    result["beatOdds"] = [
        {"scoreToBeat": float(threshold),
         "brier": round(float(np.mean([row["beatBrier"][threshold] for row in case_rows])), 5),
         "n": len(case_rows)}
        for threshold in thresholds
    ]
    return result


def replay(db, *, start=None, end=None, draws=None, max_cases=None, reference=None,
           league=None, season=None, roster=None):
    start = start or JOINT_GATE["evaluationStart"]
    end = end or JOINT_GATE["evaluationEnd"]
    draws = int(draws or JOINT_GATE["drawsPerForecast"])
    max_cases = int(max_cases or JOINT_GATE["maxSelectionCases"])
    reference = float(JOINT_GATE["referenceScoreToBeat"] if reference is None else reference)
    index = replay_origin.EvidenceIndex(db)
    outcomes = replay_origin.load_outcomes(db, start=start, end=end)
    start_origin = replay_origin.origin_for_day(start)
    start_weights, start_scoring_meta = index.scoring_at(
        start_origin, fallback_weights=DEFAULT_WEIGHTS,
        provenance="predeclared_default_fallback",
        league=league, season=season, roster=roster)
    start_scoring = {str(k): float(v) for k, v in start_weights.items()}
    thresholds, threshold_meta = _frozen_thresholds(
        index.evidence(
            start_origin, target_date=start, policy="strict",
            fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=VERSION, calibration_mode="none",
            include_team=True, include_role_events=True,
            include_injuries=True, include_schedule=False,
            league=league, season=season, roster=roster)["histories"],
        start_scoring, start, reference, JOINT_GATE["thresholdQuantiles"])

    # Deterministic evaluation cohort from grading outcomes, stratified across
    # dates.  Forecast evidence for each target date is rebuilt strictly at
    # that date's chronological origin below.
    possible = defaultdict(list)
    for (game, pid), row in sorted(outcomes["rows"].items()):
        day = str(row.get("date", ""))[:10]
        if not (start <= day <= end):
            continue
        if float(row.get("min", 0) or 0) <= 0:
            continue
        possible[day].append((_seed_for(str(pid) + ":" + str(game)), str(pid), row))
    per_day = max(2, max_cases // max(len(possible), 1)) if possible else 0
    selected = [entry for day in sorted(possible)
                for entry in sorted(possible[day], key=lambda item: item[0])[:per_day]]
    selected.sort(key=lambda entry: (str(entry[2].get("date", "")),
                                     str(entry[2].get("game", "")), entry[1]))

    evidence_by_date = {}
    configs_by_date = {}
    origin_provenance = {}
    profile_caches = {}
    rows = []
    excluded = defaultdict(int)

    def context_for(day):
        if day in evidence_by_date:
            return (evidence_by_date[day], configs_by_date[day],
                    origin_provenance[day], profile_caches[day])
        origin = replay_origin.origin_for_day(day)
        weights, scoring_meta = index.scoring_at(
            origin, fallback_weights=DEFAULT_WEIGHTS,
            provenance="predeclared_default_fallback",
            league=league, season=season, roster=roster)
        scoring = {str(k): float(v) for k, v in weights.items()}
        score_version = scoring_version(scoring)
        if scoring_meta.get("strictPointInTime") is True \
                and scoring_meta.get("source") == "origin_snapshot":
            evidence = index.evidence(
                origin, target_date=day, policy="strict",
                fallback_weights=DEFAULT_WEIGHTS,
                fallback_scoring_provenance="predeclared_default_fallback",
                model_version=VERSION,
                calibration_mode="artifact_then_uncalibrated",
                include_team=True, include_role_events=True,
                include_injuries=True, include_schedule=True,
                league=league, season=season, roster=roster)
        else:
            evidence = index.evidence(
                origin, target_date=day, policy="strict",
                scoring_weights=scoring,
                scoring_provenance=scoring_meta.get("source"),
                model_version=VERSION, scoring_version_value=score_version,
                calibration_mode="artifact_then_uncalibrated",
                include_team=True, include_role_events=True,
                include_injuries=True, include_schedule=True,
                league=league, season=season, roster=roster)
        try:
            replay_origin.attach_production_models(
                index, evidence, fit_models=True,
                fit_mode="retrospective_prefix_fit")
        except Exception as error:
            evidence["unavailable"].append({
                "evidence": "model_artifacts",
                "reason": f"MODEL_FIT_FAILED:{type(error).__name__}"})
        configs = _arm_configurations(evidence.get("calibration"))
        provenance = {
            "origin": origin,
            "targetDate": day,
            "knownDateBound": evidence.get("knownDateBound"),
            "scoringVersion": score_version,
            "scoringSource": scoring_meta.get("source"),
            "scoringProvenance": evidence.get("scoringProvenance") or scoring_meta,
            "evidenceScope": evidence.get("evidenceScope"),
            "calibrationStatus": ((evidence.get("calibration") or {}).get("source")
                                  if isinstance(evidence.get("calibration"), dict)
                                  else "unavailable"),
            "calibrationSelection": evidence.get("calibrationSelection"),
            "approximations": list(evidence.get("approximations") or []),
            "unavailable": list(evidence.get("unavailable") or []),
            "modelProvenance": {
                kind: {key: value for key, value in item.items() if key != "selection"}
                for kind, item in (evidence.get("modelProvenance") or {}).items()
                if isinstance(item, dict)
            },
            "schedule": {
                "available": bool((evidence.get("schedule") or {}).get("available")),
                "source": (evidence.get("schedule") or {}).get("source"),
                "strictProspective": (evidence.get("schedule") or {}).get(
                    "strictProspective"),
                "approximations": list(
                    (evidence.get("schedule") or {}).get("approximations") or []),
            },
        }
        evidence_by_date[day] = evidence
        configs_by_date[day] = configs
        origin_provenance[day] = provenance
        profile_caches[day] = {}
        return evidence, configs, provenance, profile_caches[day]

    for _, pid, target in selected:
        target_day = date.fromisoformat(str(target["date"])[:10])
        day = target_day.isoformat()
        evidence, configs, provenance, profile_cache = context_for(day)
        origin = provenance["origin"]
        scoring = {str(k): float(v) for k, v in (evidence.get("scoring") or {}).items()}
        origin_rows = evidence.get("histories", {}).get(pid, [])
        prior_played = [row for row in origin_rows
                        if str(row.get("date", ""))[:10] < day
                        and float(row.get("min", 0) or 0) > 0]
        case_identifier = replay_origin.case_id(
            origin, day, pid, target.get("game"))
        if len(prior_played) < 14:
            excluded["INSUFFICIENT_ORIGIN_HISTORY"] += 1
            continue
        # Origin identity drives the forecast; target outcome team/opponent
        # only affect grading eligibility after the forecast is emitted.
        identity = replay_origin.resolve_origin_identity(
            evidence, player_id=pid, game_id=str(target.get("game")),
            target_date=day)
        team = identity.get("team")
        if team is None:
            if "ORIGIN_ROSTER_AMBIGUOUS" in (identity.get("reasons") or ()):
                excluded["ORIGIN_ROSTER_AMBIGUOUS"] += 1
            excluded["TEAM_UNAVAILABLE"] += 1
            continue
        opponent_val = identity.get("opponent")
        outcome_row = {**target, "player": pid}
        actual = score(outcome_row, scoring)
        player = replay_origin.forecast_player_from_identity(identity, pid)
        game_obj = replay_origin.forecast_game_from_identity(
            identity, game_id=str(target["game"]), target_date=day)
        trace = {}
        internal = {}
        arm_results = {}
        for name, calibration_config in configs.items():
            result = replay_origin.production_forecast(
                evidence, player_id=pid, game=game_obj, team=team,
                opponent=opponent_val, player=player, target_date=day,
                injury=None, n=draws,
                seed=replay_origin.deployment_seed(pid),
                arm_config=calibration_config,
                profile_cache=profile_cache, trace=trace, internal=internal)
            if not result.get("_draws"):
                continue
            metrics = _case_metrics(result["_draws"], actual, thresholds, reference)
            metrics["jointApplied"] = bool(
                result.get("jointSimulator", {}).get("appliedToProjection"))
            metrics["jointReason"] = result.get("jointSimulator", {}).get("reason")
            arm_results[name] = metrics
        target_grading = replay_origin.resolve_grading_target(
            evidence, target, player_id=pid)
        if not target_grading.get("usable"):
            for reason in target_grading.get("exclusionReasons") or ["TEAM_UNAVAILABLE"]:
                excluded[reason] += 1
            continue
        if not all(name in arm_results for name in configs):
            excluded["FORECAST_UNAVAILABLE"] += 1
            continue
        ctx = internal.get("matchup")
        row = {
            "playerId": pid, "gameId": str(target["game"]), "date": day,
            "caseId": case_identifier, "origin": origin,
            "minutes": float(target.get("min", 0) or 0), "actualFpts": actual,
            "matchupApplied": bool(ctx is not None and configs["current"].get("matchupEnabled")),
            "arms": arm_results,
            "provenance": {
                "caseId": case_identifier, "origin": origin,
                "knownDateBound": provenance["knownDateBound"],
                "scoringVersion": provenance["scoringVersion"],
                "calibration": trace.get("calibration"),
                "role": trace.get("role"), "closing": trace.get("closing"),
                "context": trace.get("context"),
                "seed": trace.get("seed"), "seedRule": trace.get("seedRule"),
                "approximations": provenance["approximations"],
                "unavailable": provenance["unavailable"],
                "schedule": provenance["schedule"],
            },
        }
        rows.append(row)

    models = {}
    paired = {}
    for name in configs_by_date.get(start, _arm_configurations(None)):
        models[name] = _aggregate([row["arms"][name] for row in rows], thresholds, reference)
        if name != "current":
            paired[name] = {}
            for field in ("crps", "meanStrictBeatBrier", "referenceStrictBeatBrier",
                          "coverage50", "width50", "coverage80", "width80"):
                paired[name][field] = round(float(np.mean(
                    [row["arms"][name][field] - row["arms"]["current"][field]
                     for row in rows])), 5) if rows else None
    # Ensure all arm names exist even when the date context was empty.
    for name in ("current", "countOnly", "joint", "blend"):
        models.setdefault(name, _aggregate([], thresholds, reference))
        if name != "current":
            paired.setdefault(name, {field: None for field in (
                "crps", "meanStrictBeatBrier", "referenceStrictBeatBrier",
                "coverage50", "width50", "coverage80", "width80")})
    gates = {}
    for name in ("joint", "blend", "countOnly"):
        if not rows:
            gates[name] = {"passed": False, "reason": "NO_CASES"}
            continue
        crps_delta = models[name]["crps"] - models["current"]["crps"]
        beat_delta = models[name]["meanStrictBeatBrier"] - models["current"]["meanStrictBeatBrier"]
        gates[name] = {
            "passed": bool(crps_delta < 0 and beat_delta < 0),
            "crpsDeltaVsCurrent": round(crps_delta, 5),
            "meanStrictBeatBrierDeltaVsCurrent": round(beat_delta, 5),
            "reason": ("IMPROVES_BOTH_PRIMARY_METRICS"
                       if crps_delta < 0 and beat_delta < 0
                       else "DOES_NOT_STRICTLY_IMPROVE_BOTH_PRIMARY_METRICS"),
        }
    passing = [name for name in ("joint", "blend") if gates.get(name, {}).get("passed")]
    promoted = (min(passing, key=lambda name: (models[name]["crps"], name != "joint"))
                if passing else None)
    first_ctx = evidence_by_date.get(start) or {}
    validation = first_ctx.get("calibration")
    first_cal_key = (origin_provenance.get(start) or {}).get("calibrationSelection")
    if isinstance(first_cal_key, dict):
        first_cal_key = first_cal_key.get("key")
    return {
        "modelVersion": VERSION,
        "jointVersion": __import__("fantasy_projections.joint", fromlist=["JOINT_VERSION"]).JOINT_VERSION,
        "evaluationBlock": {"start": start, "end": end},
        "gatePredeclaration": JOINT_GATE,
        "gateDecision": {
            "promotedCandidate": promoted,
            "defaultModelChangedByReplay": False,
            "reason": ("CANDIDATE_PASSED_PREDECLARED_GATE" if promoted
                       else "DEFAULT_KEPT_NO_CANDIDATE_PASSED_BOTH_PRIMARY_METRICS"),
        },
        "thresholds": {"values": thresholds, **threshold_meta},
        "calibrationConfigSource": first_cal_key or "uncalibrated_fallback",
        "configuration": {
            "scoringWeights": start_scoring,
            "bonuses": list(BONUSES),
            "publishedCountStats": list((validation or {}).get("countStats") or []),
            "boxScoreCountStats": list((validation or {}).get("boxScoreCountStats")
                                       or DEFAULT_BOX_COUNT_STATS),
            "matchupEnabled": bool((validation or {}).get("matchupEnabled")),
            "historicalWeight": (validation or {}).get("historicalWeight"),
            "sharedFrozenRankCdf": bool((validation or {}).get("cdf") is not None),
            "roleAndClosingInputs": "shared origin-evidence production path: origin-known "
                                    "role-HMM, role priors, closing probability, matchup "
                                    "context, league scoring and forecast configuration",
        },
        "originProvenance": {
            "startOrigin": start_origin,
            "startScoringSource": start_scoring_meta.get("source"),
            "byDate": origin_provenance,
        },
        "sample": {
            "cases": len(rows),
            "drawsPerForecast": draws,
            "selectedBeforeMinimumHistory": len(selected),
            "dates": len({row["date"] for row in rows}),
            "players": len({row["playerId"] for row in rows}),
            "matchupCases": sum(row["matchupApplied"] for row in rows),
            "jointAppliedCases": sum(row["arms"]["joint"]["jointApplied"] for row in rows) if rows else 0,
            "blendAppliedCases": sum(row["arms"]["blend"]["jointApplied"] for row in rows) if rows else 0,
            "excluded": dict(sorted(excluded.items())),
        },
        "models": models,
        "pairedChangeVsCurrent": paired,
        "gates": gates,
        "tieRule": "FPTS > scoreToBeat (strictly greater; ties do not count as a beat)",
        "limitations": [
            "Each target date is replayed at its chronological pool time through the "
            "shared origin builder; a calibration artifact is eligible only when its "
            "fit cutoff is strictly before the origin known-date bound and its "
            "availability is not after the origin. If none exists, an explicitly "
            "labelled uncalibrated fallback is used.",
            "When archived role-HMM/closing/role-prior artifacts are absent, models are "
            "fitted on the origin-known earlier data block and labelled retrospective "
            "prefix fits.",
        ],
    }


def connect_readonly(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--start", default=JOINT_GATE["evaluationStart"])
    parser.add_argument("--end", default=JOINT_GATE["evaluationEnd"])
    parser.add_argument("--draws", type=int, default=JOINT_GATE["drawsPerForecast"])
    parser.add_argument("--max-cases", type=int, default=JOINT_GATE["maxSelectionCases"])
    parser.add_argument("--reference", type=float, default=JOINT_GATE["referenceScoreToBeat"])
    parser.add_argument("--league", help="Scoped league ID")
    parser.add_argument("--season", help="Scoped season label")
    parser.add_argument("--roster", help="Optional scoped roster id")
    args = parser.parse_args(argv)
    if not math.isfinite(args.reference):
        raise ValueError("reference must be finite")
    if args.draws <= 0 or args.max_cases <= 0:
        raise ValueError("draws and max-cases must be positive")
    db = connect_readonly(args.db)
    try:
        report = replay(db, start=args.start, end=args.end, draws=args.draws,
                        max_cases=args.max_cases, reference=args.reference,
                        league=args.league, season=args.season, roster=args.roster)
    finally:
        db.close()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
