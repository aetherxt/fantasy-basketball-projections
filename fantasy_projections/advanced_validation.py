"""Chronological ablation of advanced basketball features against the default model.

Run on a temporary database copy after importing compact advanced features::

    python3 -m fantasy_projections.advanced_validation --db "$scratch"/p1-t11-.../db.sqlite3

The evaluation block, cutoff/origin rules, feature groups, ridge grid and
promotion gate are predeclared constants below. Feature values for a target
date T are built at origin ``T00:00:00+00:00`` from finalized games strictly
before T whose ``availableFrom`` is at or before the origin. Role priors are
pooled from pre-evaluation feature rows only and passed explicitly to the
rolling builder. All arms share identical baseline forecast draws, cases,
scoring weights and frozen thresholds. The default model and odds are never
modified by this module; a passing candidate only triggers an integration
handoff. If the joint candidate fails the gate, features remain explanatory
only with provenance.

Legacy diagnostic note (A12a): this historical advanced-feature ablation still
constructs its direct ``model.forecast`` context from recorded target
team/opponent strings because its synthetic fixture has no origin schedule
revision. It does not use the origin-only identity resolver and therefore must
not be cited as an authoritative origin team/matchup forecast or used for an
activation claim; production and production-equivalent callers use
``replay_origin.resolve_origin_identity`` (or the grading wrapper
``resolve_target_team`` with its ``originIdentity`` field).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import (advanced_stats, joint_validation, replay_labels as replay_labels_adapter,
               revision_store, service)
from .context import TeamHistory
from .model import forecast, make_profile, score

ADVANCED_VALIDATION = {
    "evaluationStart": "2026-12-01",
    "evaluationEnd": "2026-12-15",
    "trainingStart": "2025-11-01",
    "trainingEnd": "2026-11-30",
    "minPriorGames": 8,
    "minOpponentGames": 5,
    "maxEvaluationCases": 300,
    "maxTrainingCases": 600,
    "drawsPerForecast": 200,
    "rollingWindow": advanced_stats.ROLLING_WINDOW,
    "lookbackDays": advanced_stats.ROLLING_LOOKBACK_DAYS,
    "featureGroups": [*advanced_stats.FEATURE_GROUPS, "joint"],
    "featureFamilies": list(advanced_stats.FEATURE_GROUPS),
    "componentStats": ["pts", "fg3m", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov"],
    "rareEventStats": ["stl", "blk"],
    "ridgeAlphaGrid": [1.0, 10.0, 100.0, 500.0, 2000.0],
    "innerValidationFraction": 0.2,
    "standardizedFeatureClip": 6.0,
    "thresholdQuantiles": [0.50, 0.75, 0.85, 0.90],
    "referenceScoreToBeat": 22.0,
    "minEvaluationCases": 100,
    "coverageTolerance": 0.03,
    "primaryMetrics": ["crps", "meanStrictBeatBrier"],
    "secondaryMetrics": [
        "medianMae", "coverage50", "width50", "coverage80", "width80",
        "referenceStrictBeatBrier",
    ],
    "originRule": (
        "origin = target date T00:00:00+00:00; observations use date strictly "
        "before T and available_from <= origin; observation availability is "
        "observation date + 1 day 12:00 UTC, so the immediately preceding day's "
        "game is conservatively excluded at a T00:00 origin"
    ),
    "trainingRule": (
        "fit only on played games with dates in trainingStart..trainingEnd "
        "(strictly before evaluationStart), at least minPriorGames earlier "
        "played games, observed window features, and opponent context with at "
        "least minOpponentGames prior games; cohort role priors use only "
        "feature rows with observationDate <= trainingEnd"
    ),
    "gateRule": (
        "Promote the joint arm only when, on identical chronological cases with "
        "at least minEvaluationCases paired cases, mean joint FPTS CRPS is "
        "strictly lower and mean strict beat Brier over the frozen threshold "
        "grid plus reference threshold is strictly lower than the default "
        "model, and coverage50 and coverage80 are each no more than "
        "coverageTolerance below the default. Ties or mixed results keep the "
        "default model and features stay explanatory only."
    ),
    "comparisonRule": (
        "Each group arm adjusts the identical default model draws with a ridge "
        "residual fitted on the pre-evaluation block; component metrics are "
        "baseline-vs-arm MAE/RMSE/bias/correlation on the same evaluation rows; "
        "rare event metrics are default-model P(count>=k) vs Poisson P(count>=k) "
        "from feature-adjusted count mean for stl/blk at k=1,2"
    ),
    "defaultModelAction": "evaluation only; published default model and odds are retained unless gate passes",
}

ARM_COMPONENT_STATS = {
    "exposure_usage": ["pts", "tov"],
    "playmaking": ["ast"],
    "rebounding": ["reb", "oreb", "dreb"],
    "shot_selection": ["fg3m", "pts"],
    "defensive_matchup": ["stl", "blk", "tov"],
    "joint": list(ADVANCED_VALIDATION["componentStats"]),
}


def _seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _num(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _select_cases(histories, start, end, max_cases, min_prior_games, seed_namespace):
    """Deterministically cap cases while spreading them across dates."""
    if max_cases <= 0:
        return []
    by_day = defaultdict(list)
    for pid, history in histories.items():
        played = [row for row in history if _num(row.get("min")) and float(row.get("min", 0)) > 0]
        for index in range(max(1, min_prior_games), len(played)):
            row = played[index]
            day = str(row.get("date", ""))
            if start <= day <= end:
                by_day[day].append((_seed_for(f"{seed_namespace}:{pid}:{row['game']}"),
                                    pid, row, played, index))
    if not by_day:
        return []
    for items in by_day.values():
        items.sort(key=lambda item: item[0])
    days = sorted(by_day)
    selected, cursors = [], {day: 0 for day in days}
    while len(selected) < max_cases and any(cursors[d] < len(by_day[d]) for d in days):
        for day in days:
            if len(selected) >= max_cases:
                break
            if cursors[day] < len(by_day[day]):
                selected.append(by_day[day][cursors[day]])
                cursors[day] += 1
    selected.sort(key=lambda item: (item[2]["date"], item[2]["game"], item[1]))
    return selected


def _component_actual(target, stat):
    if stat == "reb":
        return float(target.get("oreb", 0) or 0) + float(target.get("dreb", 0) or 0)
    return float(target.get(stat, 0) or 0)


def _load_origin_version_store(db):
    """Load compact appearance revisions for origin-known prior rows."""
    versions = defaultdict(list)
    appearance_index = {}
    try:
        current_rows = list(db.execute(
            "SELECT body, game, player, known_from FROM appearances"))
    except sqlite3.Error:
        current_rows = []
    for body, game, player, known_from in current_rows:
        try:
            row = service.unpack(body)
        except Exception:
            continue
        pid = str(row.get("player", player))
        row["player"] = pid
        if known_from:
            row.setdefault("known_from", known_from)
        appearance_index[(str(game), pid)] = row
        versions[pid].append({
            "game": str(game), "date": str(row.get("date", ""))[:10],
            "row": row, "knownFrom": known_from or None, "knownUntil": None,
            "source": "current", "revisionId": None, "revisionHash": None,
        })
    try:
        revision_rows = list(db.execute(
            "SELECT body, game, player, known_until, known_from "
            "FROM appearance_revisions"))
    except sqlite3.Error:
        revision_rows = []
    for body, game, player, known_until, known_from in revision_rows:
        try:
            row = service.unpack(body)
        except Exception:
            continue
        pid = str(row.get("player", player))
        row["player"] = pid
        if known_from:
            row.setdefault("known_from", known_from)
        if known_until:
            row.setdefault("known_until", known_until)
        versions[pid].append({
            "game": str(game), "date": str(row.get("date", ""))[:10],
            "row": row, "knownFrom": known_from or None,
            "knownUntil": known_until or None, "source": "revision",
            "revisionId": None, "revisionHash": None,
        })
    return {
        "appearanceVersions": dict(versions),
        "appearanceIndex": appearance_index,
    }


def _origin_known_rows(version_store, player_id, origin_iso, target_date,
                       target_game):
    """Return prior played rows observable at the target's fixed origin."""
    if not version_store:
        return None
    cutoff_dt = replay_labels_adapter._utc(origin_iso)
    entries = (version_store.get("appearanceVersions") or {}).get(str(player_id), [])
    by_game = defaultdict(list)
    for entry in entries:
        by_game[str(entry.get("game"))].append(entry)
    rows = []
    for game_id, game_entries in by_game.items():
        resolved = replay_labels_adapter._resolve_entries_at(
            game_entries, cutoff_dt, game_id=game_id, player_id=player_id)
        if resolved.get("resolutionStatus") != "available":
            continue
        row = resolved.get("row")
        if not isinstance(row, dict):
            continue
        day = str(row.get("date", ""))[:10]
        if not day or day >= str(target_date)[:10]:
            continue
        if (day, str(game_id)) >= (str(target_date)[:10], str(target_game)):
            continue
        if float(row.get("min", 0) or 0) <= 0:
            continue
        item = dict(row)
        if resolved.get("knownFrom") is not None:
            item["known_from"] = resolved.get("knownFrom")
        if resolved.get("knownUntil") is not None:
            item["known_until"] = resolved.get("knownUntil")
        rows.append(item)
    rows.sort(key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
    return rows


def _source_provenance_check(rolling, origin_iso):
    provenance = (rolling or {}).get("provenance") or {}
    revision = provenance.get("sourceRevision")
    source = provenance.get("source")
    provider = provenance.get("provider")
    version = provenance.get("featureVersion")
    available_max = provenance.get("availableFromMax")
    parsed_origin = replay_labels_adapter._utc(origin_iso)
    verified = bool(revision and source and provider and version)
    reason = None
    if not (revision or "").strip():
        verified = False
        reason = "MISSING_SOURCE_REVISION"
    elif not (source and provider and version):
        verified = False
        reason = "MISSING_SOURCE_IDENTITY"
    if available_max:
        try:
            if replay_labels_adapter._utc(available_max) > parsed_origin:
                verified = False
                reason = "FEATURE_AVAILABLE_AFTER_ORIGIN"
        except (TypeError, ValueError):
            verified = False
            reason = "INVALID_FEATURE_AVAILABILITY"
    elif verified:
        verified = False
        reason = "MISSING_FEATURE_AVAILABILITY_BOUND"
    return {
        "verified": bool(verified),
        "reason": reason,
        "source": source,
        "provider": provider,
        "featureVersion": version,
        "sourceRevision": revision,
        "availableFromMax": available_max,
        "origin": origin_iso,
    }


def _target_label_for_case(db, version_store, *, game_id, player_id, date_str,
                           origin_iso, cutoff, scoring, source,
                           revision_resolver=None):
    label = replay_labels_adapter.resolve_target_label(
        db=db, store=version_store if db is None else None,
        game_id=game_id, player_id=player_id, as_of=cutoff,
        scoring_weights=scoring, date=date_str, origin=origin_iso,
        case_id=f"{origin_iso}|{date_str}|{player_id}|{game_id}",
        source=source, revision_resolver=revision_resolver)
    resolved = replay_labels_adapter.resolve_record_at(
        db=db, store=version_store if db is None else None,
        game_id=game_id, player_id=player_id, as_of=cutoff,
        revision_resolver=revision_resolver)
    record = resolved.get("record")
    stats = {}
    for stat in ADVANCED_VALIDATION["componentStats"]:
        stats[stat] = replay_labels_adapter.stat_target(
            label, record, stat, cutoff=cutoff)
    return label, record, stats


def _design_fit_transform(rows, fields, clip):
    """Fit train-only imputation/standardization, returning design + stats."""
    active = []
    means, stds = [], []
    n = len(rows)
    for field in fields:
        values = [_num(row.get(field)) for row in rows]
        observed = [value for value in values if value is not None]
        if len(observed) < max(2, int(0.2 * max(1, n))):
            continue
        mean = float(np.mean(observed))
        std = float(np.std(observed))
        if not math.isfinite(std) or std < 1e-9:
            continue
        active.append(field)
        means.append(mean)
        stds.append(std)
    matrix = np.zeros((n, len(active)), dtype=float)
    for i, row in enumerate(rows):
        for j, (field, mean, std) in enumerate(zip(active, means, stds)):
            value = _num(row.get(field))
            if value is None:
                continue
            matrix[i, j] = float(np.clip((value - mean) / std, -clip, clip))

    def transform(other_rows):
        output = np.zeros((len(other_rows), len(active)), dtype=float)
        for i, row in enumerate(other_rows):
            for j, (field, mean, std) in enumerate(zip(active, means, stds)):
                value = _num(row.get(field))
                if value is None:
                    continue
                output[i, j] = float(np.clip((value - mean) / std, -clip, clip))
        return output

    return matrix, transform, active, {
        "fieldsProvided": len(fields), "fieldsUsed": len(active),
        "fieldsDropped": sorted(set(fields) - set(active)),
        "imputedCells": int(sum(
            1 for row in rows for field in active if _num(row.get(field)) is None)),
        "totalCells": int(n * len(active)),
    }


def _ridge_solve(X, y, alpha):
    if X.shape[1] == 0:
        return np.zeros(0, dtype=float), float(np.mean(y)) if len(y) else 0.0
    y_mean = float(np.mean(y))
    centered = y - y_mean
    gram = X.T @ X + float(alpha) * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, X.T @ centered)
    return weights, y_mean


def fit_ridge_predict(train_rows, target, eval_rows, fields, *, alphas=None,
                      inner_fraction=ADVANCED_VALIDATION["innerValidationFraction"],
                      clip=ADVANCED_VALIDATION["standardizedFeatureClip"]):
    """Fit standardized ridge on residual target and predict evaluation residuals.

    ``target`` is a list of residual labels aligned with ``train_rows``. Rows
    must already be ordered chronologically. Alpha is selected on the latest
    ``inner_fraction`` of the training block; the model is then refit on all
    training rows with the selected alpha.
    """
    alphas = list(alphas or ADVANCED_VALIDATION["ridgeAlphaGrid"])
    if not train_rows:
        return np.zeros(len(eval_rows)), {
            "selectedAlpha": None, "featuresUsed": [], "trainCases": 0,
            "reason": "NO_TRAINING_CASES",
        }
    y = np.asarray(target, dtype=float)
    if len(y) != len(train_rows):
        raise ValueError("target length must match train_rows")
    split = int(round(len(train_rows) * (1.0 - float(inner_fraction))))
    alpha_payload = []
    if len(train_rows) >= 40 and 0 < split < len(train_rows) and (len(train_rows) - split) >= 10:
        inner_rows, inner_y = train_rows[:split], y[:split]
        valid_rows, valid_y = train_rows[split:], y[split:]
        for alpha in alphas:
            X_fit, transform_fit, _, _ = _design_fit_transform(inner_rows, fields, clip)
            weights_fit, mean_fit = _ridge_solve(X_fit, inner_y, alpha)
            if X_fit.shape[1]:
                pred = mean_fit + transform_fit(valid_rows) @ weights_fit
            else:
                pred = np.full(len(valid_y), mean_fit)
            mse = float(np.mean((pred - valid_y) ** 2))
            alpha_payload.append({"alpha": float(alpha), "innerValidationMse": round(mse, 6)})
        best = min(alpha_payload, key=lambda item: (item["innerValidationMse"], -item["alpha"]))
        selected = best["alpha"]
    else:
        selected = float(alphas[len(alphas) // 2] if len(alphas) > 1 else alphas[0])
        alpha_payload = [{"alpha": float(alpha), "innerValidationMse": None} for alpha in alphas]
    X, transform, active, design_stats = _design_fit_transform(train_rows, fields, clip)
    weights, y_mean = _ridge_solve(X, y, selected)
    if X.shape[1]:
        prediction = y_mean + transform(eval_rows) @ weights
    else:
        prediction = np.full(len(eval_rows), y_mean)
    return prediction, {
        "selectedAlpha": float(selected),
        "alphaGrid": [float(alpha) for alpha in alphas],
        "alphaValidation": alpha_payload,
        "trainCases": len(train_rows),
        "innerSplitTrainCases": split if alpha_payload and alpha_payload[0]["innerValidationMse"] is not None else None,
        "rhoTrainMeanResidual": round(y_mean, 6),
        "weights": [round(float(value), 6) for value in weights],
        **design_stats,
    }


def _pearson(left, right):
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if len(a) < 2 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _component_metrics(prediction, actual):
    pred = np.asarray(prediction, dtype=float)
    act = np.asarray(actual, dtype=float)
    if not len(pred):
        return {"n": 0}
    error = pred - act
    return {
        "n": len(pred),
        "mae": round(float(np.mean(np.abs(error))), 5),
        "rmse": round(float(np.sqrt(np.mean(error ** 2))), 5),
        "bias": round(float(np.mean(error)), 5),
        "correlation": round(_pearson(pred, act), 5) if _pearson(pred, act) is not None else None,
    }


def _rare_scores(probability, outcome):
    p = float(np.clip(probability, 1e-6, 1.0 - 1e-6))
    y = int(outcome)
    return (p - y) ** 2, -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


def poisson_rare_probabilities(mean):
    mu = max(0.0, float(mean))
    return 1.0 - math.exp(-mu), 1.0 - (1.0 + mu) * math.exp(-mu)


def _aggregate_component(arm_cases, stat, baseline_key, candidate_key):
    base = _component_metrics([row["component"][baseline_key][stat] for row in arm_cases],
                              [row["actualStats"][stat] for row in arm_cases])
    cand = _component_metrics([row["component"][candidate_key][stat] for row in arm_cases],
                              [row["actualStats"][stat] for row in arm_cases])
    return {
        "n": len(arm_cases),
        "stat": stat,
        "baseline": base,
        "candidate": cand,
        "pairedChangeCandidateMinusBaseline": {
            "mae": round(cand.get("mae", 0) - base.get("mae", 0), 5) if base.get("n") else None,
            "rmse": round(cand.get("rmse", 0) - base.get("rmse", 0), 5) if base.get("n") else None,
            "bias": round(cand.get("bias", 0) - base.get("bias", 0), 5) if base.get("n") else None,
        },
    }


def _aggregate_rare(rows, stat):
    if not rows:
        return {"n": 0, "stat": stat}
    baseline = rows
    result = {
        "n": len(rows),
        "stat": stat,
        "actualAtLeastOne": int(sum(row["y1"] for row in baseline)),
        "actualAtLeastTwo": int(sum(row["y2"] for row in baseline)),
        "observedRateAtLeastOne": round(float(np.mean([row["y1"] for row in baseline])), 5),
        "observedRateAtLeastTwo": round(float(np.mean([row["y2"] for row in baseline])), 5),
        "baseline": {}, "candidate": {},
    }
    for key in ("baseline", "candidate"):
        result[key] = {
            "brierAtLeastOne": round(float(np.mean([row[key]["brier1"] for row in baseline])), 5),
            "brierAtLeastTwo": round(float(np.mean([row[key]["brier2"] for row in baseline])), 5),
            "logScoreAtLeastOne": round(float(np.mean([row[key]["log1"] for row in baseline])), 5),
            "logScoreAtLeastTwo": round(float(np.mean([row[key]["log2"] for row in baseline])), 5),
        }
    result["pairedChangeCandidateMinusBaseline"] = {
        field: round(result["candidate"][field] - result["baseline"][field], 5)
        for field in ("brierAtLeastOne", "brierAtLeastTwo",
                      "logScoreAtLeastOne", "logScoreAtLeastTwo")
    }
    result["casesWhereCandidateLowerBrierAtLeastOne"] = int(sum(
        row["candidate"]["brier1"] < row["baseline"]["brier1"] for row in rows))
    result["casesWhereCandidateLowerBrierAtLeastTwo"] = int(sum(
        row["candidate"]["brier2"] < row["baseline"]["brier2"] for row in rows))
    return result


def _collect_cases(db, selected, team_history, scoring, calibration, draws,
                   role_priors, *, min_opponent_games, exclusion_counts,
                   cutoff, version_store=None, source=None,
                   revision_resolver=None, use_origin_history=True):
    cases = []
    for _, pid, target, played, index in selected:
        day = str(target.get("date", ""))[:10]
        origin = day + "T00:00:00+00:00"
        rows_before = None
        if use_origin_history and version_store is not None:
            rows_before = _origin_known_rows(
                version_store, pid, origin, day, target.get("game"))
        if rows_before is None:
            rows_before = played[:index]
        if len(rows_before) < 1:
            exclusion_counts["insufficientPrior"] += 1
            continue
        profile = make_profile(rows_before, target.get("team"), date.fromisoformat(day))
        if profile is None:
            exclusion_counts["profileUnavailable"] += 1
            continue
        ctx = team_history.context(target.get("team"), target.get("opponent"), day)
        if ctx is None:
            exclusion_counts["opponentContextUnavailable"] += 1
            continue
        rolling = advanced_stats.rolling_player_features(
            db, pid, as_of=origin, target_date=day, team=target.get("team"),
            opponent=target.get("opponent"), game=target.get("game"),
            window=ADVANCED_VALIDATION["rollingWindow"],
            lookback_days=ADVANCED_VALIDATION["lookbackDays"],
            role_priors=role_priors)
        if not rolling.get("advancedAvailable"):
            exclusion_counts["playerAdvancedUnavailable"] += 1
            continue
        opponent_context = rolling.get("opponentContext") or {}
        opponent_games = int((opponent_context.get("window") or {}).get("gamesInWindow") or 0)
        if not opponent_context.get("advancedAvailable") or opponent_games < min_opponent_games:
            exclusion_counts["opponentAdvancedUnavailable"] += 1
            continue
        player_prov = _source_provenance_check(rolling, origin)
        opponent_prov = _source_provenance_check(opponent_context, origin)
        feature_source_verified = bool(
            player_prov.get("verified") and opponent_prov.get("verified"))
        if not feature_source_verified:
            exclusion_counts["featureSourceProvenanceUnverified"] += 1
        game = {
            "id": target["game"], "gameId": target["game"],
            "week": int(target.get("week") or 0), "date": day,
            "home": target.get("team"), "away": target.get("opponent"),
            "tipoff": day + "T00:00:00Z",
        }
        player = {"id": pid, "team": target.get("team"), "nbaTeamId": target.get("team")}
        result = forecast(player, game, rows_before, scoring, None, n=draws,
                          profile=profile, matchup=ctx, calibration=calibration)
        draw_values = result.get("_draws")
        if not draw_values:
            exclusion_counts["forecastUnavailable"] += 1
            continue
        stats_if_plays = result.get("statsIfPlays") or {}
        baseline_p50 = {stat: _num((stats_if_plays.get(stat) or {}).get("p50"))
                        for stat in ADVANCED_VALIDATION["componentStats"]}
        if any(baseline_p50.get(stat) is None for stat in ("ast", "stl", "blk", "pts")):
            exclusion_counts["baselineStatForecastUnavailable"] += 1
            continue
        for stat in ADVANCED_VALIDATION["componentStats"]:
            if baseline_p50.get(stat) is None:
                baseline_p50[stat] = 0.0
        label, target_record, stat_targets = _target_label_for_case(
            db, version_store, game_id=target["game"], player_id=pid,
            date_str=day, origin_iso=origin, cutoff=cutoff, scoring=scoring,
            source=source, revision_resolver=revision_resolver)
        exclusion_counts["label_" + str(label.get("labelStatus"))] += 1
        actual_fpts = (float(label["authoritativeFpts"])
                       if label.get("authoritative")
                       and label.get("authoritativeFpts") is not None else None)
        actual_stats = {}
        for stat in ADVANCED_VALIDATION["componentStats"]:
            item = stat_targets.get(stat) or {}
            actual_stats[stat] = (float(item["value"])
                                  if item.get("valid") and item.get("eligible")
                                  else None)
        target_minutes = None
        min_item = stat_targets.get("min")
        if min_item is None:
            min_item = replay_labels_adapter.stat_target(
                label, target_record, "min", cutoff=cutoff)
        if min_item.get("valid") and min_item.get("eligible"):
            target_minutes = float(min_item["value"])
        values = rolling.get("values") or {}
        states = rolling.get("fieldStates") or {}
        feature_rows = {}
        missing_cells = 0
        cell_count = 0
        for group, fields in advanced_stats.FEATURE_GROUPS.items():
            vector = {}
            for field in fields:
                value = _num(values.get(field))
                vector[field] = value
                cell_count += 1
                if value is None:
                    missing_cells += 1
            feature_rows[group] = vector
        feature_rows["joint"] = {}
        for group in advanced_stats.FEATURE_GROUPS:
            feature_rows["joint"].update(feature_rows[group])
        rare_baseline = {}
        for stat in ADVANCED_VALIDATION["rareEventStats"]:
            odds = (result.get("rareEventOddsIfPlays") or {}).get(stat) or {}
            rare_baseline[stat] = {
                "pAtLeastOne": _num(odds.get("pAtLeastOne")),
                "pAtLeastTwo": _num(odds.get("pAtLeastTwo")),
            }
        cases.append({
            "playerId": pid, "gameId": target["game"], "date": day,
            "team": str(target.get("team")), "opponent": str(target.get("opponent")),
            "minutes": target_minutes,
            "actualFpts": actual_fpts,
            "authoritativeFptsEligible": actual_fpts is not None,
            "targetLabel": label,
            "statTargets": stat_targets,
            "targetRecordPresent": target_record is not None,
            "diagnosticFpts": (label.get("diagnosticFpts")
                               if label.get("diagnosticFpts") is not None
                               else label.get("computedFpts")),
            "featureSourceVerified": feature_source_verified,
            "featureSourceProvenance": {
                "player": player_prov,
                "opponent": opponent_prov,
            },
            "baselineDraws": np.asarray(draw_values, dtype=float),
            "baselineMean": float(np.mean(draw_values)),
            "baselineP50": baseline_p50, "actualStats": actual_stats,
            "rareBaseline": rare_baseline, "featureRows": feature_rows,
            "featureMissingCells": missing_cells, "featureCellCount": cell_count,
            "featureStates": states,
            "roleTier": rolling.get("roleTier"),
            "rolePriorSource": rolling.get("rolePriorSource"),
            "windowGames": rolling.get("window", {}).get("gamesInWindow"),
            "opponentWindowGames": opponent_games,
            "provenance": rolling.get("provenance"),
            "teamChangedInWindow": rolling.get("teamChangedInWindow"),
            "matchupApplied": bool(ctx is not None and calibration.get("matchupEnabled")),
        })
    return cases


def _case_baseline_metrics(case, thresholds, reference):
    return joint_validation._case_metrics(case["baselineDraws"], case["actualFpts"],
                                          thresholds, reference)


def _state_summary(cases):
    counts = defaultdict(lambda: defaultdict(int))
    for case in cases:
        for field, state in (case.get("featureStates") or {}).items():
            counts[state][field] += 1
    total = {
        "cases": len(cases),
        "featureVersion": advanced_stats.FEATURE_VERSION,
        "rowsWithTeamChange": sum(1 for case in cases if case.get("teamChangedInWindow")),
        "featureCells": sum(case["featureCellCount"] for case in cases),
        "featureCellsMissing": sum(case["featureMissingCells"] for case in cases),
        "roleTierCounts": dict(sorted(
            (tier, sum(1 for case in cases if case.get("roleTier") == tier))
            for tier in {case.get("roleTier") for case in cases})),
        "teamChangedPlayers": len({case["playerId"] for case in cases if case.get("teamChangedInWindow")}),
    }
    return {"featureMissingCellShare": (round(total["featureCellsMissing"] / total["featureCells"], 5)
                                        if total["featureCells"] else None),
            **total,
            "stateCaseCounts": {
                state: sum(1 for case in cases
                           if any(value == state for value in (case.get("featureStates") or {}).values()))
                for state in ("observed", "observed_zero", "missing", "imputed",
                              "unavailable_from_provider", "unavailable_at_origin")
            }}


def replay(db, *, start=None, end=None, train_start=None, train_end=None,
           max_cases=None, max_train_cases=None, draws=None,
           min_prior_games=None, min_opponent_games=None, reference=None,
           league=None, season=None, roster=None,
           label_cutoff=None, fit_cutoff=None, source=None,
           evidence_classification=None):
    start = start or ADVANCED_VALIDATION["evaluationStart"]
    end = end or ADVANCED_VALIDATION["evaluationEnd"]
    train_start = train_start or ADVANCED_VALIDATION["trainingStart"]
    train_end = train_end or ADVANCED_VALIDATION["trainingEnd"]
    max_cases = int(max_cases or ADVANCED_VALIDATION["maxEvaluationCases"])
    max_train_cases = int(max_train_cases or ADVANCED_VALIDATION["maxTrainingCases"])
    draws = int(draws or ADVANCED_VALIDATION["drawsPerForecast"])
    min_prior_games = int(min_prior_games or ADVANCED_VALIDATION["minPriorGames"])
    min_opponent_games = int(min_opponent_games or ADVANCED_VALIDATION["minOpponentGames"])
    reference = float(ADVANCED_VALIDATION["referenceScoreToBeat"] if reference is None else reference)
    if draws <= 0 or max_cases <= 0 or max_train_cases <= 0:
        raise ValueError("draws and case limits must be positive")
    if not (train_end < start):
        raise ValueError("trainingEnd must be strictly before evaluationStart")
    if min_prior_games < 1 or min_opponent_games < 1:
        raise ValueError("minimum history requirements must be positive")
    if not math.isfinite(reference):
        raise ValueError("reference must be finite")
    label_cutoff = label_cutoff or replay_labels_adapter.day_end(end).isoformat()
    fit_cutoff = fit_cutoff or replay_labels_adapter.day_start(start).isoformat()
    threshold_cutoff = replay_labels_adapter.day_start(start).isoformat()
    label_cutoff_info = replay_labels_adapter.parse_cutoff(label_cutoff)
    fit_cutoff_info = replay_labels_adapter.parse_cutoff(fit_cutoff)
    threshold_cutoff_info = replay_labels_adapter.parse_cutoff(threshold_cutoff)

    histories, team_rows, scoring, validation, validation_key = joint_validation._load(
        db, origin=threshold_cutoff, target_date=start,
        league=league, season=season, roster=roster)
    team_history = TeamHistory(team_rows)
    configs = joint_validation._arm_configurations(validation)
    current_config = configs["current"]
    version_store = _load_origin_version_store(db)
    try:
        appearance_resolver = revision_store.RevisionResolver(
            db, kinds=(revision_store.APPEARANCE,))
    except Exception:
        appearance_resolver = None
    thresholds, threshold_meta = replay_labels_adapter.frozen_threshold_labels(
        histories, scoring, threshold_cutoff, reference=reference,
        quantiles=tuple(ADVANCED_VALIDATION["thresholdQuantiles"]),
        db=db, source=source, sample_limit=50,
        case_id_prefix="advanced-threshold",
        revision_resolver=appearance_resolver)

    # Pre-evaluation cohort priors only (no evaluation-block observations).
    all_records = advanced_stats.load_player_features(db)
    training_prior_records = [
        row for row in all_records
        if str(row.get("observationDate", "")) <= train_end
    ]
    role_priors = advanced_stats.compute_cohort_rates(training_prior_records)
    metadata = advanced_stats.load_feature_metadata(db)

    train_selected = _select_cases(histories, train_start, train_end, max_train_cases,
                                   min_prior_games, "advanced-train")
    eval_selected = _select_cases(histories, start, end, max_cases,
                                  min_prior_games, "advanced-eval")
    nonplayed_eval_rows = [
        {"playerId": str(pid), "gameId": str(row.get("game")),
         "date": str(row.get("date", ""))[:10],
         "status": row.get("status"),
         "reason": "DOCUMENTED_NONAPPEARANCE_STATUS"}
        for pid, rows in histories.items() for row in rows
        if start <= str(row.get("date", ""))[:10] <= end
        and float(row.get("min", 0) or 0) <= 0
    ]
    train_exclusions = defaultdict(int)
    eval_exclusions = defaultdict(int)
    train_cases = _collect_cases(
        db, train_selected, team_history, scoring, current_config, draws,
        role_priors, min_opponent_games=min_opponent_games,
        exclusion_counts=train_exclusions, cutoff=fit_cutoff,
        version_store=version_store, source=source,
        revision_resolver=appearance_resolver)
    eval_cases = _collect_cases(
        db, eval_selected, team_history, scoring, current_config, draws,
        role_priors, min_opponent_games=min_opponent_games,
        exclusion_counts=eval_exclusions, cutoff=label_cutoff,
        version_store=version_store, source=source,
        revision_resolver=appearance_resolver)
    train_cases.sort(key=lambda case: (case["date"], case["gameId"], case["playerId"]))
    eval_cases.sort(key=lambda case: (case["date"], case["gameId"], case["playerId"]))

    def authoritative_case(case):
        return bool(case.get("featureSourceVerified", True)
                    and case.get("authoritativeFptsEligible"))

    fpts_eval_indices = [index for index, case in enumerate(eval_cases)
                         if authoritative_case(case)]
    fpts_train_indices = [index for index, case in enumerate(train_cases)
                          if authoritative_case(case)]
    baseline_case_metrics = [
        _case_baseline_metrics(eval_cases[index], thresholds, reference)
        for index in fpts_eval_indices]
    baseline_model = (joint_validation._aggregate(
        baseline_case_metrics, thresholds, reference)
        if baseline_case_metrics else {"n": 0})
    train_label_counts = defaultdict(int)
    eval_label_counts = defaultdict(int)
    eval_label_reasons = defaultdict(int)
    for case in train_cases:
        train_label_counts[(case.get("targetLabel") or {}).get("labelStatus")] += 1
    diagnostic_case_sample = []
    for case in eval_cases:
        label = case.get("targetLabel") or {}
        eval_label_counts[label.get("labelStatus")] += 1
        if not authoritative_case(case):
            eval_label_reasons[label.get("reason") or str(label.get("labelStatus"))] += 1
            if len(diagnostic_case_sample) < 30:
                diagnostic_case_sample.append({
                    "caseId": label.get("caseId"),
                    "gameId": case["gameId"], "playerId": case["playerId"],
                    "date": case["date"],
                    "labelStatus": label.get("labelStatus"),
                    "labelEligibility": label.get("labelEligibility"),
                    "reason": label.get("reason"),
                    "featureSourceVerified": bool(case.get("featureSourceVerified")),
                    "diagnosticFpts": case.get("diagnosticFpts"),
                    "provisionalFpts": label.get("provisionalFpts"),
                    "computedFpts": label.get("computedFpts"),
                    "labelAvailableAt": label.get("labelAvailableAt"),
                    "labelRevisionId": label.get("labelRevisionId"),
                })
    stat_eval_case_counts = {
        stat: sum(1 for case in eval_cases
                  if case.get("featureSourceVerified", True)
                  and case["actualStats"].get(stat) is not None)
        for stat in ADVANCED_VALIDATION["componentStats"]
    }
    stat_train_case_counts = {
        stat: sum(1 for case in train_cases
                  if case.get("featureSourceVerified", True)
                  and case["actualStats"].get(stat) is not None)
        for stat in ADVANCED_VALIDATION["componentStats"]
    }

    arms_report = {}
    for arm in ADVANCED_VALIDATION["featureGroups"]:
        if arm == "joint":
            fields = sorted({field for group in advanced_stats.FEATURE_GROUPS
                             for field in advanced_stats.FEATURE_GROUPS[group]})
        else:
            fields = list(advanced_stats.FEATURE_GROUPS[arm])
        train_rows_all = [case["featureRows"][arm] for case in train_cases]
        eval_rows_all = [case["featureRows"][arm] for case in eval_cases]
        # Component residual models: each separately valid stat target uses
        # only stat-valid training rows (even if full fantasy score is
        # unavailable), while every model is evaluated on the same eval rows.
        component_predictions, component_fits, component_report = {}, {}, {}
        component_case_counts = {}
        for stat in ARM_COMPONENT_STATS[arm]:
            stat_train_indices = [
                index for index, case in enumerate(train_cases)
                if case.get("featureSourceVerified", True)
                and case["actualStats"].get(stat) is not None]
            stat_eval_indices = [
                index for index, case in enumerate(eval_cases)
                if case.get("featureSourceVerified", True)
                and case["actualStats"].get(stat) is not None]
            component_case_counts[stat] = {
                "trainingCases": len(stat_train_indices),
                "evaluationCases": len(stat_eval_indices),
            }
            train_stat_rows = [train_rows_all[index] for index in stat_train_indices]
            residual = [train_cases[index]["actualStats"][stat]
                        - train_cases[index]["baselineP50"][stat]
                        for index in stat_train_indices]
            prediction, fit = fit_ridge_predict(
                train_stat_rows, residual, eval_rows_all, fields)
            component_predictions[stat] = prediction
            component_fits[stat] = fit
        arm_eval = []
        for index, case in enumerate(eval_cases):
            component = {
                "baselineP50": dict(case["baselineP50"]),
                "candidateP50": {stat: case["baselineP50"][stat] + float(component_predictions[stat][index])
                                 for stat in ARM_COMPONENT_STATS[arm]},
            }
            arm_eval.append({"actualStats": case["actualStats"], "component": component})
        for stat in ARM_COMPONENT_STATS[arm]:
            stat_eval_indices = {
                index for index, case in enumerate(eval_cases)
                if case.get("featureSourceVerified", True)
                and case["actualStats"].get(stat) is not None}
            rows_for_stat = [arm_eval[index] for index in sorted(stat_eval_indices)]
            if not rows_for_stat:
                component_report[stat] = {
                    "n": 0, "stat": stat,
                    "baseline": {"n": 0}, "candidate": {"n": 0},
                    "pairedChangeCandidateMinusBaseline": {
                        "mae": None, "rmse": None, "bias": None},
                }
            else:
                component_report[stat] = _aggregate_component(
                    rows_for_stat, stat, "baselineP50", "candidateP50")
        # Joint FPTS residual model: authoritative FPTS labels only.
        train_fpts_rows = [train_rows_all[index] for index in fpts_train_indices]
        fpts_residual = [
            train_cases[index]["actualFpts"] - train_cases[index]["baselineMean"]
            for index in fpts_train_indices]
        fpts_prediction, fpts_fit = fit_ridge_predict(
            train_fpts_rows, fpts_residual, eval_rows_all, fields)
        arm_draws = {index: eval_cases[index]["baselineDraws"]
                     + float(fpts_prediction[index])
                     for index in range(len(eval_cases))}
        arm_metrics = []
        for index in fpts_eval_indices:
            case = eval_cases[index]
            arm_metrics.append(joint_validation._case_metrics(
                arm_draws[index], case["actualFpts"], thresholds, reference))
        arm_aggregate = (joint_validation._aggregate(
            arm_metrics, thresholds, reference) if arm_metrics else {"n": 0})
        paired = {}
        for field in ("crps", "meanStrictBeatBrier", "referenceStrictBeatBrier",
                      "medianMae", "coverage50", "width50", "coverage80", "width80"):
            if arm_metrics and baseline_case_metrics:
                paired[field] = round(float(np.mean([
                    arm_metrics[i][field] - baseline_case_metrics[i][field]
                    for i in range(len(arm_metrics))])), 5)
            else:
                paired[field] = None
        # Rare event metrics for stats covered by the arm, using separately
        # verified stat targets only.
        rare_report = {}
        for stat in sorted(set(ARM_COMPONENT_STATS[arm]) & set(ADVANCED_VALIDATION["rareEventStats"])):
            rows = []
            for index, case in enumerate(eval_cases):
                actual_count = case["actualStats"].get(stat)
                if actual_count is None or not case.get("featureSourceVerified", True):
                    continue
                y1, y2 = int(actual_count >= 1), int(actual_count >= 2)
                base_odds = case["rareBaseline"].get(stat) or {}
                base_p1 = _num(base_odds.get("pAtLeastOne"))
                base_p2 = _num(base_odds.get("pAtLeastTwo"))
                if base_p1 is None or base_p2 is None:
                    continue
                candidate_mean = max(0.0, case["baselineP50"][stat] +
                                     float(component_predictions[stat][index]))
                cand_p1, cand_p2 = poisson_rare_probabilities(candidate_mean)
                b1, l1 = _rare_scores(base_p1, y1)
                b2, l2 = _rare_scores(base_p2, y2)
                c1, cl1 = _rare_scores(cand_p1, y1)
                c2, cl2 = _rare_scores(cand_p2, y2)
                rows.append({
                    "y1": y1, "y2": y2,
                    "baseline": {"brier1": b1, "brier2": b2, "log1": l1, "log2": l2},
                    "candidate": {"brier1": c1, "brier2": c2, "log1": cl1, "log2": cl2},
                })
            rare_report[stat] = _aggregate_rare(rows, stat)
        n_cases = len(fpts_eval_indices)
        min_cases = int(ADVANCED_VALIDATION["minEvaluationCases"])
        tolerance = float(ADVANCED_VALIDATION["coverageTolerance"])
        base = baseline_model
        crps_delta = None
        brier_delta = None
        coverage50_delta = None
        coverage80_delta = None
        if n_cases and arm_aggregate.get("n", 0) > 0 and base.get("n", 0) > 0:
            if "crps" in arm_aggregate and "crps" in base:
                crps_delta = arm_aggregate["crps"] - base["crps"]
            if "meanStrictBeatBrier" in arm_aggregate and "meanStrictBeatBrier" in base:
                brier_delta = (arm_aggregate["meanStrictBeatBrier"]
                               - base["meanStrictBeatBrier"])
            if "coverage50" in arm_aggregate and "coverage50" in base:
                coverage50_delta = arm_aggregate["coverage50"] - base["coverage50"]
            if "coverage80" in arm_aggregate and "coverage80" in base:
                coverage80_delta = arm_aggregate["coverage80"] - base["coverage80"]
        passed = bool(
            n_cases >= min_cases and crps_delta is not None and brier_delta is not None
            and coverage50_delta is not None and coverage80_delta is not None
            and crps_delta < 0 and brier_delta < 0
            and coverage50_delta >= -tolerance and coverage80_delta >= -tolerance)
        arms_report[arm] = {
            "fields": list(fields),
            "sample": {
                "fittingCases": len(train_cases),
                "featureEvaluationCases": len(eval_cases),
                "evaluationCases": n_cases,
                "authoritativeFptsCases": n_cases,
                "diagnosticCases": len(eval_cases) - n_cases,
                "componentCaseCounts": component_case_counts,
            },
            "componentMetrics": component_report,
            "componentFit": component_fits,
            "jointFpts": {
                "metrics": arm_aggregate,
                "pairedChangeCandidateMinusBaseline": paired,
                "fit": fpts_fit,
            },
            "rareEvents": rare_report,
            "gate": {
                "passed": passed,
                "pairedCases": n_cases,
                "minEvaluationCases": min_cases,
                "crpsDeltaVsBaseline": round(crps_delta, 5) if crps_delta is not None else None,
                "meanStrictBeatBrierDeltaVsBaseline": (round(brier_delta, 5)
                                                       if brier_delta is not None else None),
                "coverage50DeltaVsBaseline": (round(coverage50_delta, 5)
                                              if coverage50_delta is not None else None),
                "coverage80DeltaVsBaseline": (round(coverage80_delta, 5)
                                              if coverage80_delta is not None else None),
                "coverageTolerance": tolerance,
                "reason": ("IMPROVES_BOTH_PRIMARY_METRICS_AND_COVERAGE_OK" if passed
                           else ("INSUFFICIENT_AUTHORITATIVE_EVALUATION_CASES"
                                 if n_cases < min_cases
                                 else "DOES_NOT_PASS_PREDECLARED_GATE")),
                "authoritativeEvidenceRequired": True,
                "diagnosticCasesExcluded": len(eval_cases) - n_cases,
                "gateCohortDefinition": (
                    "authoritative FPTS target labels with verified "
                    "origin-known feature source provenance only"),
            },
        }

    passing_groups = [arm for arm in ADVANCED_VALIDATION["featureGroups"]
                      if arms_report[arm]["gate"]["passed"]]
    joint_passed = bool(arms_report["joint"]["gate"]["passed"])
    evidence_classification = evidence_classification or (
        "historical_retrospective_ablation_not_real_evidence")
    coverage_blockers = []
    if not all_records:
        coverage_blockers.append(
            "No player_advanced_features/team_advanced_features rows exist "
            "in this database; replay has no evaluable advanced cases. "
            "Import compatible verified coverage before relying on metrics.")
    if threshold_meta.get("coverageBlocker"):
        coverage_blockers.append(threshold_meta["coverageBlocker"])
    if len(fpts_eval_indices) < int(ADVANCED_VALIDATION["minEvaluationCases"]):
        coverage_blockers.append(
            "Authoritative FPTS evaluation cohort has only "
            f"{len(fpts_eval_indices)} cases (predeclared minimum "
            f"{ADVANCED_VALIDATION['minEvaluationCases']}); gate remains "
            "insufficient and candidates stay inactive.")
    coverage_blockers.append(
        "Advanced ablation uses legacy recorded target team/opponent context "
        "without origin schedule revision; it is not an authoritative origin "
        "identity forecast and cannot activate a candidate.")
    return {
        "featureVersion": advanced_stats.FEATURE_VERSION,
        "modelVersion": __import__("fantasy_projections.model", fromlist=["VERSION"]).VERSION,
        "validationVersion": "advanced-ablation-1",
        "source": advanced_stats.SOURCE,
        "predeclaration": ADVANCED_VALIDATION,
        "featureDefinitions": advanced_stats.definitions(),
        "evaluationBlock": {"start": start, "end": end},
        "trainingBlock": {"start": train_start, "end": train_end},
        "gateDecision": {
            "promotedCandidate": "joint" if joint_passed else None,
            "passingGroups": passing_groups,
            "defaultModelChangedByReplay": False,
            "decision": ("CANDIDATE_PASSED_PREDECLARED_GATE_HANDOFF_REQUIRED"
                         if joint_passed else "EXPLANATORY_ONLY_DEFAULT_KEPT"),
            "reason": ("JOINT_ARM_PASSED_PREDECLARED_GATE" if joint_passed
                       else "JOINT_ARM_FAILED_PREDECLARED_GATE"),
            "authoritativeEvidenceRequired": True,
            "evidenceClassification": evidence_classification,
            "realEvidenceBound": False,
            "candidateActivationAllowed": False,
            "handoff": (
                "If a future release promotes the candidate, fit the ridge residual "
                "models on a frozen pre-evaluation block and apply a per-case FPTS draw "
                "shift (same additive shift to every baseline draw) only when feature "
                "provenance is available at origin; otherwise reproduce default draws. "
                "No default model, odds, or snapshot output is changed by this task."
            ),
        },
        "thresholds": {"values": thresholds, **threshold_meta},
        "calibrationConfigSource": validation_key,
        "configuration": {
            "scoringWeights": scoring,
            "scoringWeightsSha256": (
                __import__("fantasy_projections.replay_origin",
                           fromlist=["_scope_digest"])._scope_digest(
                    {str(k): float(scoring[k]) for k in sorted(scoring)})
                if scoring else None),
            "evidenceScope": {
                "contractVersion": getattr(
                    __import__("fantasy_projections.replay_origin",
                               fromlist=["SNAPSHOT_SCOPE_CONTRACT_VERSION"]),
                    "SNAPSHOT_SCOPE_CONTRACT_VERSION",
                    "c24-league-season-scope-1"),
                "requestedLeague": league,
                "requestedSeason": season,
                "requestedRoster": roster,
                "configurationClass": "explicit_default_fixed_scoring_input",
            },
            "scoringWeightsSource": validation_key,
            "scoringWeightsOrigin": threshold_cutoff_info["value"],
            "defaultMatchupEnabled": bool((validation or {}).get("matchupEnabled")),
            "defaultHistoricalWeight": (validation or {}).get("historicalWeight"),
            "publishedCountStats": list((validation or {}).get("countStats") or []),
            "boxScoreCountStats": list((validation or {}).get("boxScoreCountStats") or []),
            "sharedFrozenRankCdf": bool((validation or {}).get("cdf") is not None),
            "roleAndClosingInputs": "held at replay baseline (no role state or closing probability)",
        },
        "labelEvidence": {
            "adapterVersion": replay_labels_adapter.ADAPTER_VERSION,
            "labelContractVersion": replay_labels_adapter.LABEL_CONTRACT_VERSION,
            "labelCutoff": label_cutoff_info,
            "fitCutoff": fit_cutoff_info,
            "thresholdCutoff": threshold_cutoff_info,
            "trainingLabelStatusCounts": dict(sorted(
                (str(k), v) for k, v in train_label_counts.items())),
            "evaluationLabelStatusCounts": dict(sorted(
                (str(k), v) for k, v in eval_label_counts.items())),
            "evaluationExclusionReasons": dict(sorted(eval_label_reasons.items())),
            "diagnosticSample": diagnostic_case_sample,
            "thresholds": {
                "trainingGames": threshold_meta.get("trainingGames"),
                "excludedTrainingRows": threshold_meta.get("excludedTrainingRows"),
                "labelCounts": threshold_meta.get("labelCounts"),
                "exclusionReasons": threshold_meta.get("exclusionReasons"),
                "diagnosticSample": threshold_meta.get("diagnosticSample"),
                "authority": threshold_meta.get("authority"),
                "coverageBlocker": threshold_meta.get("coverageBlocker"),
            },
            "statTargetCaseCounts": {
                "training": stat_train_case_counts,
                "evaluation": stat_eval_case_counts,
            },
            "nonplayedTargetRowsInEvaluationBlock": len(nonplayed_eval_rows),
            "nonplayedTargetRowSample": nonplayed_eval_rows[:30],
            "statTargetUnits": dict(replay_labels_adapter.STAT_TARGET_UNITS),
            "fullFantasyScorePromotedFromStatTargets": False,
            "evidenceClassification": evidence_classification,
            "realEvidenceBound": False,
            "candidateActivationAllowed": False,
            "coverageBlockers": coverage_blockers,
            "originInputProvenance": {
                "schedule": {
                    "source": "legacy_recorded_target_team_opponent",
                    "originScheduleRevisionConsumed": False,
                    "originIdentityAuthoritative": False,
                    "reason": ("Advanced validation constructs legacy direct "
                               "context from recorded target team/opponent "
                               "strings; origin schedule identity is not "
                               "verified in this diagnostic replay."),
                },
                "role": {
                    "source": "compute_cohort_rates(pre-evaluation feature rows only)",
                    "trainingPriorFeatureRows": len(training_prior_records),
                    "rolePriorTiers": sorted(role_priors.keys()),
                },
                "injury": {
                    "consumed": False,
                    "c08DurableRequired": True,
                    "reason": ("Advanced feature ablation does not consume "
                               "injury evidence; C08 injury validation is on "
                               "the absence replay path."),
                },
                "closing": {
                    "consumed": False,
                    "reason": ("Advanced validation uses box/PBP advanced "
                               "features only; closing evidence is separately "
                               "reconciled by closing_validation."),
                },
                "opportunity": {
                    "consumed": False,
                    "reason": ("Advanced validation does not consume "
                               "opportunity features; opportunity validation "
                               "labels its own missing-source fallback."),
                },
                "advancedFeatures": {
                    "featureVersion": advanced_stats.FEATURE_VERSION,
                    "source": advanced_stats.SOURCE,
                    "playerSourceRevisionRequired": True,
                    "availabilityBoundRequired": True,
                    "evaluationSourceVerifiedCases": sum(
                        1 for case in eval_cases if case.get("featureSourceVerified")),
                    "evaluationSourceUnverifiedCases": sum(
                        1 for case in eval_cases if not case.get("featureSourceVerified")),
                    "trainingSourceVerifiedCases": sum(
                        1 for case in train_cases if case.get("featureSourceVerified")),
                },
            },
        },
        "featureProvenance": {
            "storedMetadataKeys": sorted(metadata.keys()),
            "storedFeatureRows": len(all_records),
            "storedFeatureDateMin": min((row.get("observationDate") for row in all_records), default=None),
            "storedFeatureDateMax": max((row.get("observationDate") for row in all_records), default=None),
            "trainingPriorFeatureRows": len(training_prior_records),
            "trainingPriorDateMax": max((row.get("observationDate") for row in training_prior_records), default=None),
            "trainingRolePriorTiers": sorted(role_priors.keys()),
            "rolePriorSource": "compute_cohort_rates(pre-evaluation feature rows only)",
            "trackingUnavailable": sorted(advanced_stats.TRACKING_UNAVAILABLE.keys()),
            "trainingFeatureStates": _state_summary(train_cases),
            "evaluationFeatureStates": _state_summary(eval_cases),
            "labelAdapterVersion": replay_labels_adapter.ADAPTER_VERSION,
            "labelCutoff": label_cutoff_info["value"],
            "fitCutoff": fit_cutoff_info["value"],
            "thresholdCutoff": threshold_cutoff_info["value"],
            "authoritativeFptsEvaluationCases": len(fpts_eval_indices),
            "diagnosticEvaluationCases": len(eval_cases) - len(fpts_eval_indices),
            "evaluationSourceVerifiedCases": sum(
                1 for case in eval_cases if case.get("featureSourceVerified")),
            "dataCoverageBlocker": (
                "No stored advanced feature rows" if not all_records else None),
        },
        "sample": {
            "trainingSelectedBeforeMinimumHistory": len(train_selected),
            "trainingCasesUsed": len(train_cases),
            "trainingAuthoritativeFptsCases": len(fpts_train_indices),
            "trainingExclusions": dict(train_exclusions),
            "evaluationSelected": len(eval_selected),
            "featureEvaluationCasesCollected": len(eval_cases),
            "evaluationCasesUsed": len(fpts_eval_indices),
            "authoritativeFptsEvaluationCases": len(fpts_eval_indices),
            "diagnosticNonAuthoritativeEvaluationCases": len(eval_cases) - len(fpts_eval_indices),
            "evaluationExclusions": dict(eval_exclusions),
            "drawsPerForecast": draws,
            "minPriorGames": min_prior_games,
            "minOpponentGames": min_opponent_games,
            "trainingDates": len({case["date"] for case in train_cases}),
            "trainingPlayers": len({case["playerId"] for case in train_cases}),
            "evaluationDates": len({case["date"] for case in eval_cases
                                    if case.get("authoritativeFptsEligible")}),
            "evaluationPlayers": len({case["playerId"] for case in eval_cases
                                      if case.get("authoritativeFptsEligible")}),
            "matchupAppliedCases": sum(case["matchupApplied"] for case in eval_cases),
            "evaluationTeamChangedCases": sum(case["teamChangedInWindow"] for case in eval_cases),
            "statTargetEvaluationCases": stat_eval_case_counts,
            "statTargetTrainingCases": stat_train_case_counts,
            "nonplayedTargetRowsInEvaluationBlock": len(nonplayed_eval_rows),
            "labelStatusCounts": dict(sorted(
                (str(k), v) for k, v in eval_label_counts.items())),
            "diagnosticExclusionReasons": dict(sorted(eval_label_reasons.items())),
        },
        "baseline": {
            "metrics": baseline_model,
            "cases": baseline_case_metrics,
            "diagnosticSample": diagnostic_case_sample,
            "configuration": "current published calibration config with identical baseline draws",
            "authoritativeFptsCohort": len(fpts_eval_indices),
        },
        "arms": arms_report,
        "gateRule": ADVANCED_VALIDATION["gateRule"],
        "defaultModelAction": ADVANCED_VALIDATION["defaultModelAction"],
        "coverageBlockers": coverage_blockers,
    }


def connect_readonly(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--start", default=ADVANCED_VALIDATION["evaluationStart"])
    parser.add_argument("--end", default=ADVANCED_VALIDATION["evaluationEnd"])
    parser.add_argument("--train-start", default=ADVANCED_VALIDATION["trainingStart"])
    parser.add_argument("--train-end", default=ADVANCED_VALIDATION["trainingEnd"])
    parser.add_argument("--max-cases", type=int, default=ADVANCED_VALIDATION["maxEvaluationCases"])
    parser.add_argument("--max-train-cases", type=int,
                        default=ADVANCED_VALIDATION["maxTrainingCases"])
    parser.add_argument("--draws", type=int, default=ADVANCED_VALIDATION["drawsPerForecast"])
    parser.add_argument("--reference", type=float,
                        default=ADVANCED_VALIDATION["referenceScoreToBeat"])
    parser.add_argument("--league", help="Scoped league ID")
    parser.add_argument("--season", help="Scoped season label")
    parser.add_argument("--roster", help="Optional scoped roster id")
    parser.add_argument("--label-cutoff", default=None,
                        help="exact UTC grade/label cutoff (default end of evaluation end UTC day)")
    parser.add_argument("--fit-cutoff", default=None,
                        help="exact UTC threshold/training fit cutoff (default evaluation start origin)")
    args = parser.parse_args(argv)
    db = connect_readonly(args.db)
    try:
        report = replay(
            db, start=args.start, end=args.end, train_start=args.train_start,
            train_end=args.train_end, max_cases=args.max_cases,
            max_train_cases=args.max_train_cases, draws=args.draws,
            reference=args.reference, league=args.league, season=args.season,
            roster=args.roster, label_cutoff=args.label_cutoff,
            fit_cutoff=args.fit_cutoff)
    finally:
        db.close()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
