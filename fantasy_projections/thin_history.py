"""Experimental thin-history replay using Role and Form priors.

This module is evaluation-only. It does not alter the default forecast or any
saved table. Run on a temporary database copy (read-only):

    python3 -m fantasy_projections.thin_history --db "$scratch"/task-8-.../db.sqlite3

The predeclared candidate and gate constants are defined below and mirrored in
``implementation/task-8-predeclaration-20261219-113903.md``. Role priors and
cohort donor pools are fitted strictly before each evaluation block; personal
rows remain strictly before each target game.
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

from . import form, replay_labels, replay_origin, service
from .model import forecast, make_profile, quantiles, score

DEFAULT_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
                   "to": -1.0, "fg3m": 0.5}
MODEL_NAMES = ("currentFallback", "roleAverageBaseline", "rolePriorCandidate")


def MODEL_VERSION_FOR_ORIGIN():
    from .model import VERSION
    return VERSION

THIN_HISTORY = {
    "version": "thin-history-prior-replay-1",
    "confirmationBlock": {"start": "2026-10-20", "end": "2026-11-30"},
    "holdoutBlock": {"start": "2026-12-01", "end": "2026-12-15"},
    "drawsPerForecast": 120,
    "priorStrengthGames": 8.0,
    "usagePriorMinutes": 120.0,
    "shootingPriorAttempts": 50.0,
    "maxPoolRowsPerCohort": 1200,
    "newTeamMinPriorNbaAppearances": 14,
    "newTeamMaxPriorTeamAppearances": 8,
    "cohorts": ["zeroHistory", "oneToSeven", "newTeam"],
    "primaryGateBlock": "holdout",
    "metrics": ["fptsCrps", "fptsMedianMae", "minutesMedianMae", "coverage50",
                "coverage80", "width80", "meanStrictBeatBrier",
                "referenceStrictBeatBrier"],
    "gateRule": (
        "On holdout: candidate strictly lowers FPTS CRPS vs currentFallback on matched "
        "current-available cases and does not worsen meanStrictBeatBrier or minutesMedianMae; "
        "candidate strictly lowers FPTS CRPS vs roleAverageBaseline in each of zeroHistory, "
        "oneToSeven, and newTeam; every cohort has at least one holdout case. Ties or mixed "
        "results keep the default unchanged."
    ),
}


def _seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _crps(draws, actual):
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    if not n:
        return None
    return float(np.abs(x - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, x) / (n * n))


def load_data(db, *, origin=None, league=None, season=None, roster=None):
    """Read compact histories, pace, origin-known weights and team-game rows.

    Without an explicit origin, current appearances/team rows are returned as a
    grading/outcome store with predeclared default weights; without origin no
    saved snapshot weights are trusted.  With an origin, appearance and team
    revisions, pace/context, scoped scoring and provenance come from the shared
    :class:`replay_origin.EvidenceIndex` builder.
    """
    if origin is not None:
        index = replay_origin.EvidenceIndex(db)
        evidence = index.evidence(
            origin, target_date=None, policy="strict",
            fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=MODEL_VERSION_FOR_ORIGIN(),
            calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True, include_injuries=True,
            include_schedule=True, league=league, season=season, roster=roster)
        histories = {str(player): list(rows)
                     for player, rows in (evidence.get("histories") or {}).items()}
        scoring = {str(key): float(value) for key, value in
                   (evidence.get("scoring") or DEFAULT_WEIGHTS).items()}
        return histories, dict(evidence.get("paceByGame") or {}), scoring, list(
            evidence.get("teamRows") or [])
    histories = defaultdict(list)
    try:
        rows = db.execute(
            "SELECT game,player,date,body,known_from FROM appearances").fetchall()
    except Exception:
        rows = [(None, None, None, body, None)
                for (body,) in db.execute("SELECT body FROM appearances")]
    for game, player, date_text, body, known_from in rows:
        row = service.unpack(body)
        row["player"] = str(row.get("player", player))
        if known_from:
            row["known_from"] = str(known_from)
        histories[row["player"]].append(row)
    for values in histories.values():
        values.sort(key=lambda r: (str(r["date"]), str(r["game"])))
    pace = {}
    team_rows = []
    try:
        team_source = db.execute("SELECT body FROM team_games").fetchall()
    except Exception:
        team_source = []
    for (body,) in team_source:
        row = service.unpack(body)
        team_rows.append(row)
        if row.get("pace"):
            pace[(row["game"], str(row["team"]))] = float(row["pace"])
    weights = dict(DEFAULT_WEIGHTS)
    scoring = {str(key): float(value) for key, value in weights.items()}
    return dict(histories), pace, scoring, team_rows


def frozen_thresholds(histories, scoring, start, reference=22.0,
                      quantiles_tuple=(.50, .75, .85, .90), *,
                      grading_cutoff=None, require_recorded_availability=False):
    """Build the frozen FPTS threshold grid from authoritative earlier labels.

    Legacy/provisional/pending/DNP/unavailable and after-cutoff rows never
    contribute values; their counts are reported separately.
    """
    start_text = str(_date(start))
    cutoff_meta = replay_labels.normalize_grading_cutoff(
        grading_cutoff, source_mode="histories_row")
    adapter = replay_labels.ReplayLabelAdapter(
        None, grading_cutoff=cutoff_meta, source_mode="histories_row")
    values = []
    labels = []
    for rows in histories.values():
        for row in rows:
            day = str(row.get("date", ""))[:10]
            if not day or day >= start_text:
                continue
            label = adapter.label_for_row(
                row, game_id=row.get("game"),
                player_id=row.get("player"),
                target_date=day, scoring_weights=scoring,
                source_mode="histories_row",
                require_recorded_availability=require_recorded_availability)
            labels.append(label)
            if replay_labels.is_authoritative_label(label):
                value = replay_labels.authoritative_fpts(label)
                if value is not None:
                    values.append(value)
    if not values:
        grid = []
    else:
        grid = []
        for q in quantiles_tuple:
            value = round(float(np.quantile(values, q)), 2)
            if not grid or value != grid[-1]:
                grid.append(value)
    thresholds = list(dict.fromkeys([*grid, float(reference)]))
    counts = replay_labels.label_counts(labels)
    meta = {
        "grid": grid, "reference": float(reference), "trainingGames": len(values),
        "source": "authoritative verified played-game FPTS strictly before block start; "
                  "quantiles .50/.75/.85/.90 plus reference 22.0",
        "labelContractVersion": replay_labels.CONTRACT_VERSION,
        "gradingCutoff": cutoff_meta,
        "requireRecordedAvailability": bool(require_recorded_availability),
        "labelCounts": counts,
        "excludedProvisional": counts.get("provisional", 0),
        "excludedLegacyDiagnostic": counts.get("legacyDiagnostic", 0),
        "excludedPending": counts.get("pending", 0),
        "excludedDnp": counts.get("excludedNonappearance", 0),
        "excludedUnavailable": counts.get("unavailable", 0),
    }
    return thresholds, meta


def _recency_weights(rows, target_day, half_life=45.0):
    ages = [(target_day - _date(row["date"])).days for row in rows]
    weights = np.asarray([2.0 ** (-max(0, age) / half_life) for age in ages], dtype=float)
    total = float(weights.sum())
    return weights / total if total > 0 else np.full(len(rows), 1.0 / max(len(rows), 1))


def _assign_cohort_any(played_obs, priors):
    """Nearest role cohort on any available personal profile (>=1 game)."""
    feature = form._profile_features(played_obs)
    if feature is None or not priors or not priors.get("cohorts"):
        return None
    x = ((np.asarray(feature, dtype=float) - np.asarray(priors["featureMean"]))
         / np.maximum(np.asarray(priors["featureScale"]), .10))
    centres = np.asarray([c["centroid"] for c in priors["cohorts"]])
    return int(np.argmin(((centres - x[None, :]) ** 2).sum(axis=1)))


def _cap_pool(rows, weights, max_rows, key):
    if len(rows) <= max_rows:
        return rows, weights
    rng = np.random.default_rng(_seed_for(f"thin-pool:{key}:{len(rows)}"))
    probs = np.asarray(weights, dtype=float)
    probs = probs / probs.sum()
    # Weighted systematic selection without replacement keeps the pool
    # distribution while bounding per-case profile construction.
    order = np.argsort(probs, kind="stable")[::-1]
    # Draw with replacement would duplicate rows; use weighted choice without
    # replacement (all weights positive in practice).
    positive = probs > 0
    candidates = np.flatnonzero(positive)
    if len(candidates) <= max_rows:
        return [rows[i] for i in candidates], probs[candidates] / probs[candidates].sum()
    idx = rng.choice(candidates, size=max_rows, replace=False, p=probs[candidates] / probs[candidates].sum())
    idx = np.sort(idx)
    selected = [rows[i] for i in idx]
    selected_w = probs[idx]
    selected_w = selected_w / selected_w.sum()
    return selected, selected_w


def fit_prior_pool(histories, cutoff, pace, *, max_pool_rows=None,
                   scoring=None, label_filter=False, grading_cutoff=None,
                   require_recorded_availability=False,
                   source_mode="histories_row"):
    """Fit role priors and bounded role/league donor pools before cutoff.

    With ``label_filter=True`` only verified played rows with observed labels
    (and, when ``require_recorded_availability=True``, recorded availability)
    contribute to count/minute priors; invalid/corrupt/after-cutoff rows are
    excluded and counted in the returned filter provenance.
    """
    max_pool_rows = int(max_pool_rows or THIN_HISTORY["maxPoolRowsPerCohort"])
    cutoff_day = _date(cutoff)
    # Filter out rows whose known_from is later than the block-start origin;
    # legacy rows without known_from are handled by the exclusive date cutoff.
    origin = replay_origin.origin_for_day(cutoff_day)
    origin_dt = replay_origin.parse_timestamp(origin)
    filtered_input = {}
    filter_labels = []
    filter_kept = 0
    adapter = None
    if label_filter:
        cutoff_meta = replay_labels.normalize_grading_cutoff(
            grading_cutoff, source_mode=source_mode)
        adapter = replay_labels.ReplayLabelAdapter(
            None, grading_cutoff=cutoff_meta,
            default_scoring=scoring, source_mode=source_mode)
    for pid, rows in histories.items():
        kept = []
        for row in rows:
            if str(row.get("date", ""))[:10] >= cutoff_day.isoformat():
                continue
            known_value = (row.get("_known_from") or row.get("known_from")
                           or row.get("knownFrom"))
            known = replay_origin._optional_timestamp(known_value)
            if known is not None and known > origin_dt:
                continue
            if adapter is not None:
                label = adapter.label_for_row(
                    row, game_id=row.get("game"), player_id=str(pid),
                    target_date=str(row.get("date", ""))[:10],
                    scoring_weights=scoring, source_mode=source_mode,
                    require_recorded_availability=require_recorded_availability)
                filter_labels.append(label)
                if not label.get("playedVerified"):
                    continue
                if (require_recorded_availability
                        and label.get("availabilityQuality") == "legacy_blank"):
                    continue
                if label.get("labelStatus") == replay_labels.LABEL_UNAVAILABLE:
                    continue
                filter_kept += 1
            kept.append(row)
        filtered_input[str(pid)] = kept
    histories = filtered_input
    priors = form.fit_role_priors(histories, cutoff_day, pace)
    n_cohorts = len(priors.get("cohorts") or [])
    cohort_rows = {j: [] for j in range(n_cohorts)}
    cohort_weights = {j: [] for j in range(n_cohorts)}
    league_rows = []
    league_weights = []
    minute_values = {j: [] for j in range(n_cohorts)}
    league_minutes = []
    for pid in sorted(histories):
        rows = histories[pid]
        obs = [o for o in form.prepare_observations(rows, pace, strict_before=cutoff_day)
               if o["played"]]
        if not obs:
            continue
        played_rows = [o["raw"] for o in obs if o["raw"].get("min", 0) > 0]
        league_minutes.extend(float(o["minutes"]) for o in obs)
        cohort = form.assign_cohort(obs, priors) if len(obs) >= 8 else None
        if cohort is not None and cohort < n_cohorts:
            minute_values[cohort].extend(float(o["minutes"]) for o in obs)
        qrows = [r for r in played_rows if r.get("quarter") and len(r["quarter"]) >= 5][-10:]
        if not qrows:
            continue
        w = _recency_weights(qrows, cutoff_day)
        if cohort is not None and cohort < n_cohorts:
            cohort_rows[cohort].extend(qrows)
            cohort_weights[cohort].extend(w.tolist())
        league_rows.extend(qrows)
        league_weights.extend(w.tolist())
    pools = {}
    for j in range(n_cohorts):
        if cohort_rows[j]:
            rows, weights = _cap_pool(cohort_rows[j], cohort_weights[j], max_pool_rows, f"cohort:{j}")
        else:
            rows, weights = [], []
        mins = np.asarray(minute_values[j], dtype=float)
        pools[j] = {
            "rows": rows, "weights": np.asarray(weights, dtype=float),
            "minutesMean": float(mins.mean()) if len(mins) else 28.0,
            "minutesStd": float(mins.std()) if len(mins) else 8.0,
            "trainingPlayers": len({r["player"] for r in rows}) if rows else 0,
        }
    if league_rows:
        lrows, lweights = _cap_pool(league_rows, league_weights, max_pool_rows, "league")
    else:
        lrows, lweights = [], []
    lmins = np.asarray(league_minutes, dtype=float)
    pools[None] = {
        "rows": lrows, "weights": np.asarray(lweights, dtype=float),
        "minutesMean": float(lmins.mean()) if len(lmins) else 28.0,
        "minutesStd": float(lmins.std()) if len(lmins) else 8.0,
        "trainingPlayers": len({r["player"] for r in lrows}) if lrows else 0,
    }
    result = {
        "through": cutoff_day.isoformat(),
        "priors": priors,
        "pools": pools,
        "version": THIN_HISTORY["version"],
    }
    if adapter is not None:
        counts = replay_labels.label_counts(filter_labels)
        counts["keptRows"] = filter_kept
        counts["inputRows"] = len(filter_labels)
        result["labelFilter"] = {
            "contractVersion": replay_labels.CONTRACT_VERSION,
            "requireRecordedAvailability": bool(require_recorded_availability),
            "sourceMode": source_mode,
            "labelCounts": counts,
        }
    return result


def _played_rows_before(rows, target_day):
    return [row for row in rows
            if float(row.get("min", 0) or 0) > 0 and _date(row["date"]) < target_day]


def build_candidate_profile(rows_before, target, prior_pool, pace, *,
                            personal_prior_games=None, usage_prior_minutes=None,
                            shooting_prior_attempts=None):
    """Build a role-prior-starting profile for the experimental main forecast."""
    personal_prior_games = float(THIN_HISTORY["priorStrengthGames"]
                                 if personal_prior_games is None else personal_prior_games)
    usage_prior_minutes = float(THIN_HISTORY["usagePriorMinutes"]
                                if usage_prior_minutes is None else usage_prior_minutes)
    shooting_prior_attempts = float(THIN_HISTORY["shootingPriorAttempts"]
                                    if shooting_prior_attempts is None else shooting_prior_attempts)
    target_day = _date(target["date"])
    team = str(target.get("team") or "")
    priors = prior_pool["priors"]
    pools = prior_pool["pools"]
    obs = [o for o in form.prepare_observations(rows_before, pace, strict_before=target_day)
           if o["played"]]
    played = [o["raw"] for o in obs if o["raw"].get("min", 0) > 0 and _date(o["raw"]["date"]) < target_day]
    cohort = _assign_cohort_any(obs, priors)
    prior_rates = form._prior_for(priors, cohort, "rates")
    prior_conversion = form._prior_for(priors, cohort, "conversion")

    team_rows = [r for r in played if str(r.get("team")) == team]
    any_other_team = any(str(r.get("team")) != team for r in played)
    relearn_after_change = bool(played and any_other_team and len(team_rows) < 8)
    # Shooting conversion keeps all personal evidence, including prior-team
    # attempts. Minutes and usage relearn from target-team rows only when the
    # player changed teams within the current-team history window.
    usage_rows = team_rows if relearn_after_change else played
    personal_donors = [r for r in usage_rows if r.get("quarter") and len(r["quarter"]) >= 5]
    alpha = (len(usage_rows) / (len(usage_rows) + personal_prior_games)
             if usage_rows and personal_donors else 0.0)

    pool_key = cohort if cohort in pools and pools[cohort]["rows"] else None
    pool = pools.get(pool_key)
    if pool is None or not pool["rows"]:
        return None
    pool_rows = pool["rows"]
    pool_weights = np.asarray(pool["weights"], dtype=float)
    if pool_weights.sum() <= 0:
        return None
    if personal_donors and alpha > 0:
        personal_weights = _recency_weights(personal_donors, target_day)
        weights = np.concatenate([alpha * personal_weights, (1.0 - alpha) * pool_weights])
    else:
        alpha = 0.0
        weights = pool_weights.copy()
    weights = weights / weights.sum()
    combined_rows = list(personal_donors) + list(pool_rows) if (personal_donors and alpha > 0) else list(pool_rows)
    if not combined_rows:
        return None
    quarter_indices = [i for i, r in enumerate(combined_rows)
                       if r.get("quarter") and len(r["quarter"]) >= 5]
    if not quarter_indices:
        return None
    all_weights = weights
    quarter_weights = weights[quarter_indices]
    quarter_weights = quarter_weights / quarter_weights.sum()

    # Usage rates: Gamma-Poisson posterior toward role/league prior.
    total_minutes = float(sum(float(r.get("min", 0) or 0) for r in usage_rows))
    attempts = [
        sum(max(0, int(r.get("fga", 0) or 0) - int(r.get("fg3a", 0) or 0)) for r in usage_rows),
        sum(int(r.get("fg3a", 0) or 0) for r in usage_rows),
        sum(int(r.get("fta", 0) or 0) for r in usage_rows),
    ]
    prior_rate_vec = np.asarray([prior_rates["fga2"], prior_rates["fga3"], prior_rates["fta"]], dtype=float)
    if total_minutes > 0:
        posterior_rates = ((np.asarray(attempts, dtype=float) + usage_prior_minutes * prior_rate_vec)
                           / (total_minutes + usage_prior_minutes))
    else:
        posterior_rates = prior_rate_vec

    # Shooting conversion: retain all prior-team personal attempts/makes.
    attempts2 = sum(max(0, int(r.get("fga", 0) or 0) - int(r.get("fg3a", 0) or 0)) for r in played)
    makes2 = sum(max(0, int(r.get("fgm", 0) or 0) - int(r.get("fg3m", 0) or 0)) for r in played)
    attempts3 = sum(int(r.get("fg3a", 0) or 0) for r in played)
    makes3 = sum(int(r.get("fg3m", 0) or 0) for r in played)
    attempts_ft = sum(int(r.get("fta", 0) or 0) for r in played)
    makes_ft = sum(int(r.get("ftm", 0) or 0) for r in played)
    prior_conv_vec = np.asarray([prior_conversion["fg2"], prior_conversion["fg3"],
                                 prior_conversion["ft"]], dtype=float)
    conv_counts = np.asarray([attempts2, attempts3, attempts_ft], dtype=float)
    conv_makes = np.asarray([makes2, makes3, makes_ft], dtype=float)
    posterior_conv = ((conv_makes + shooting_prior_attempts * prior_conv_vec)
                      / (conv_counts + shooting_prior_attempts))

    recent = team_rows[-8:] or played[-8:]
    usual = float(np.median([float(r.get("min", 0) or 0) for r in recent])) if recent else 28.0
    recent_roles = [r.get("starter") for r in recent if isinstance(r.get("starter"), bool)]
    complete = [combined_rows[i] for i in quarter_indices]
    profile = {
        "rows": combined_rows,
        "weights": all_weights,
        "usual": usual,
        "recentStarts": sum(recent_roles) if recent_roles else None,
        "roleGames": len(recent_roles),
        "quarterGames": len(complete),
        "quarterMinutes": round(sum(r["quarter"][3].get("seconds", 0) / 60.0 for r in complete), 1),
        "quarterRows": complete,
        "quarterWeights": quarter_weights,
        "rates": np.tile(posterior_rates, (5, 1)),
        "conversion": np.tile(posterior_conv, (5, 1)),
        "countParameters": {},
        "countGames": {},
        "rolePriorMetadata": {
            "version": THIN_HISTORY["version"],
            "cohort": cohort if cohort is not None else "league",
            "personalExposureWeight": round(float(alpha), 5),
            "relearnedAfterTeamChange": bool(relearn_after_change),
            "personalUsageGames": len(usage_rows),
            "priorTeamConversionAttempts": int(conv_counts.sum()),
            "sourcePriorThrough": prior_pool.get("through"),
        },
    }
    return profile


def role_average_draws(prior_pool, cohort, seed, n, scoring):
    """Simple parametric role-average baseline draws (no personal evidence)."""
    priors = prior_pool["priors"]
    pools = prior_pool["pools"]
    key = cohort if cohort in pools and cohort is not None else None
    info = pools.get(key) or pools.get(None)
    rates = form._prior_for(priors, cohort if cohort is not None else None, "rates")
    conv = form._prior_for(priors, cohort if cohort is not None else None, "conversion")
    rng = np.random.default_rng(seed)
    mean = float(info.get("minutesMean", 28.0)) if info else 28.0
    std = float(info.get("minutesStd", 8.0)) if info else 8.0
    minutes = np.clip(rng.normal(mean, max(std, 1.0), n), 0.5, 48.0)
    attempts = {}
    for key_name in ("fga2", "fga3", "fta"):
        attempts[key_name] = rng.poisson(np.clip(minutes * float(rates.get(key_name, 0.0)), 0, 80))
    makes = {
        "fg2": np.minimum(attempts["fga2"], rng.binomial(
            attempts["fga2"], np.clip(conv.get("fg2", .45), .01, .99))),
        "fg3": np.minimum(attempts["fga3"], rng.binomial(
            attempts["fga3"], np.clip(conv.get("fg3", .35), .01, .99))),
        "ft": np.minimum(attempts["fta"], rng.binomial(
            attempts["fta"], np.clip(conv.get("ft", .75), .01, .99))),
    }
    counts = {}
    for stat in ("ast", "oreb", "dreb", "stl", "blk", "tov", "pf", "tf", "ff"):
        counts[stat] = rng.poisson(np.clip(minutes * float(rates.get(stat, 0.0)), 0, 40))
    lines = []
    for i in range(n):
        fgm = int(makes["fg2"][i] + makes["fg3"][i])
        fga = int(attempts["fga2"][i] + attempts["fga3"][i])
        fg3m = int(makes["fg3"][i])
        fg3a = int(attempts["fga3"][i])
        ftm = int(makes["ft"][i])
        fta = int(attempts["fta"][i])
        lines.append({
            "min": round(float(minutes[i]), 2),
            "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
            "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
            "ftm": ftm, "fta": fta,
            "oreb": int(counts["oreb"][i]), "dreb": int(counts["dreb"][i]),
            "ast": int(counts["ast"][i]), "stl": int(counts["stl"][i]),
            "blk": int(counts["blk"][i]), "tov": int(counts["tov"][i]),
            "pf": int(counts["pf"][i]), "tf": int(counts["tf"][i]),
            "ff": int(counts["ff"][i]),
        })
    return lines


def _case_metrics(draws_fpts, minutes_p50, actual_fpts, actual_minutes, thresholds, reference):
    x = np.sort(np.asarray(draws_fpts, dtype=float))
    n = len(x)
    q10, q25, q50, q75, q90 = np.quantile(x, [.10, .25, .50, .75, .90])
    beat = None
    if actual_fpts is not None and math.isfinite(float(actual_fpts)):
        beat = {float(th): float(
            (float((x > th).mean()) - float(actual_fpts > th)) ** 2)
            for th in thresholds}
    result = {
        "fptsCrps": None,
        "fptsMedianMae": None,
        "minutesMedianMae": None,
        "coverage50": None,
        "coverage80": None,
        "width80": None,
        "meanStrictBeatBrier": None,
        "referenceStrictBeatBrier": None,
        "beatBrier": beat,
        "nDraws": n,
    }
    if actual_fpts is not None and math.isfinite(float(actual_fpts)):
        result.update({
            "fptsCrps": _crps(x, actual_fpts),
            "fptsMedianMae": float(abs(q50 - actual_fpts)),
            "coverage50": float(q25 <= actual_fpts <= q75),
            "coverage80": float(q10 <= actual_fpts <= q90),
            "width80": float(q90 - q10),
            "meanStrictBeatBrier": float(np.mean(list(beat.values()))),
            "referenceStrictBeatBrier": beat[float(reference)],
        })
    if actual_minutes is not None and math.isfinite(float(actual_minutes)):
        result["minutesMedianMae"] = float(
            abs(float(minutes_p50) - float(actual_minutes)))
    return result


def _aggregate(rows, field_names):
    field_counts = {}
    result = {"n": 0, "nCases": len(rows), "nMinutes": 0,
              "fieldCounts": field_counts}
    for field in field_names:
        values = [float(r[field]) for r in rows
                  if isinstance(r, dict) and r.get(field) is not None
                  and math.isfinite(float(r[field]))]
        field_counts[field] = len(values)
        result[field] = (round(float(np.mean(values)), 5) if values else None)
    result["n"] = field_counts.get("fptsCrps", 0)
    result["nMinutes"] = field_counts.get("minutesMedianMae", 0)
    return result


def _paired(rows, left, right, field_names):
    subset = [r for r in rows if r.get(left) and r.get(right)]
    if not subset:
        return {"n": 0, "nCases": 0, "fieldCounts": {}}
    field_counts = {}
    out = {"n": 0, "nCases": len(subset), "fieldCounts": field_counts}
    for field in field_names:
        values = [float(r[right][field] - r[left][field]) for r in subset
                  if r[right].get(field) is not None
                  and r[left].get(field) is not None
                  and math.isfinite(float(r[right][field]))
                  and math.isfinite(float(r[left][field]))]
        field_counts[field] = len(values)
        out[field] = round(float(np.mean(values)), 5) if values else None
    out["n"] = field_counts.get("fptsCrps", 0)
    out["nMinutes"] = field_counts.get("minutesMedianMae", 0)
    return out


def _cohorts_for(prior_played, target, history_rows):
    n_prior = len(prior_played)
    target_team = str(target.get("team"))
    n_team = sum(1 for r in prior_played if str(r.get("team")) == target_team)
    cohorts = []
    if n_prior == 0:
        cohorts.append("zeroHistory")
    elif 1 <= n_prior <= 7:
        cohorts.append("oneToSeven")
    if (n_prior >= THIN_HISTORY["newTeamMinPriorNbaAppearances"]
            and n_team < THIN_HISTORY["newTeamMaxPriorTeamAppearances"]):
        cohorts.append("newTeam")
    transition = bool(
        "newTeam" in cohorts and prior_played
        and str(prior_played[-1].get("team")) != target_team)
    return cohorts, transition


def _select_cases(histories, start, end, max_cases=0, evidence_for=None,
                  identity_exclusions=None):
    """Select target cases while deriving all pre-target features at origin.

    ``histories`` supplies the target outcome universe (played rows for
    grading).  When ``evidence_for`` is provided, cohort membership, prior
    appearances and team identity come exclusively from the origin-known
    evidence snapshot, so later box-score corrections or roster updates cannot
    change how an earlier target is classified.
    """
    candidates = []
    for pid in sorted(histories):
        rows = histories[pid]
        played = sorted((r for r in rows if float(r.get("min", 0) or 0) > 0),
                        key=lambda r: (str(r["date"]), str(r["game"])))
        for target in played:
            day = str(target["date"])
            if not (start <= day <= end):
                continue
            case_rows = rows
            if evidence_for is not None:
                evidence = evidence_for(day)
                identity = replay_origin.resolve_origin_identity(
                    evidence, player_id=str(pid),
                    game_id=str(target.get("game")),
                    target_date=str(target.get("date"))[:10])
                if identity.get("team") is None:
                    if identity_exclusions is not None:
                        reasons = list(identity.get("reasons") or [])
                        if "ORIGIN_ROSTER_AMBIGUOUS" in reasons:
                            identity_exclusions["ORIGIN_ROSTER_AMBIGUOUS"] += 1
                        identity_exclusions["TEAM_UNAVAILABLE"] += 1
                        identity_exclusions["MISSING_ORIGIN_IDENTITY"] += 1
                    continue
                team = str(identity.get("team"))
                target_info = {"date": target["date"], "game": target["game"],
                               "team": team}
                case_rows = list(
                    (evidence.get("histories") or {}).get(str(pid), []))
                prior = sorted(
                    (r for r in case_rows
                     if float(r.get("min", 0) or 0) > 0
                     and (str(r["date"]), str(r["game"]))
                     < (str(target["date"]), str(target["game"]))
                     and _date(r["date"]) < _date(target["date"])),
                    key=lambda r: (str(r["date"]), str(r["game"])))
            else:
                target_info = target
                prior = sorted(
                    (r for r in rows
                     if float(r.get("min", 0) or 0) > 0
                     and (str(r["date"]), str(r["game"]))
                     < (str(target["date"]), str(target["game"]))
                     and _date(r["date"]) < _date(target["date"])),
                    key=lambda r: (str(r["date"]), str(r["game"])))
            cohorts, transition = _cohorts_for(prior, target_info, case_rows)
            if not cohorts:
                continue
            candidates.append({
                "pid": str(pid), "target": target, "priorPlayed": prior,
                "rowsBefore": [r for r in case_rows
                               if (str(r["date"]), str(r["game"])) < (str(target["date"]), str(target["game"]))
                               and _date(r["date"]) < _date(target["date"])],
                "cohorts": cohorts, "observedTransition": transition,
            })
    candidates.sort(key=lambda c: (c["target"]["date"], c["target"]["game"], c["pid"]))
    if max_cases and len(candidates) > max_cases:
        # Deterministic spread across dates while preserving date order.
        by_day = defaultdict(list)
        for item in candidates:
            by_day[item["target"]["date"]].append(item)
        days = sorted(by_day)
        selected = []
        cursor = {day: 0 for day in days}
        while len(selected) < max_cases and any(cursor[d] < len(by_day[d]) for d in days):
            for day in days:
                if len(selected) >= max_cases:
                    break
                if cursor[day] < len(by_day[day]):
                    selected.append(by_day[day][cursor[day]])
                    cursor[day] += 1
        candidates = sorted(selected, key=lambda c: (c["target"]["date"], c["target"]["game"], c["pid"]))
    return candidates


def _earlier_cutoff(left, right):
    try:
        left_dt = replay_origin.parse_timestamp(left)
        right_dt = replay_origin.parse_timestamp(right)
        return left if left_dt <= right_dt else right
    except Exception:
        return left


def _label_status_counts(rows):
    values = defaultdict(int)
    for row in rows:
        values[str(row.get("labelStatus") or "unknown")] += 1
    return dict(sorted(values.items()))


def replay_block(db_or_data, start, end, *, draws=None, max_cases=0,
                 reference=22.0, include_thresholds=True, league=None,
                 season=None, roster=None, grading_cutoff=None, label_adapter=None):
    """Replay one chronological block; returns metrics and gate helper data."""
    draws = int(draws or THIN_HISTORY["drawsPerForecast"])
    start_day, end_day = _date(start), _date(end)
    if end_day < start_day:
        raise ValueError("end must be on or after start")
    start_origin = replay_origin.origin_for_day(start_day)
    is_db = isinstance(db_or_data, sqlite3.Connection)
    mode = "database" if is_db else "in_memory_explicit_rows"
    if is_db:
        index = replay_origin.EvidenceIndex(db_or_data)
        raw_pace = {}
        raw_team_rows = []
        block_evidence = index.evidence(
            start_origin, target_date=start_day, policy="strict",
            fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=MODEL_VERSION_FOR_ORIGIN(),
            calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True,
            include_injuries=True, include_schedule=True,
            league=league, season=season, roster=roster)
        scoring = {str(k): float(v) for k, v in
                   (block_evidence.get("scoring") or DEFAULT_WEIGHTS).items()}
    else:
        histories_tuple, pace, scoring, team_rows = db_or_data
        raw_histories = histories_tuple
        raw_pace = pace
        raw_team_rows = team_rows
        index = replay_origin.EvidenceIndex.from_data(
            raw_histories, raw_team_rows, snapshots=[])
        block_evidence = index.evidence(
            start_origin, target_date=start_day, policy="strict",
            scoring_weights=scoring,
            scoring_provenance="explicit_legacy_ablation_scoring",
            model_version=MODEL_VERSION_FOR_ORIGIN(),
            calibration_mode="none", include_team=bool(raw_team_rows),
            include_role_events=False, include_injuries=False,
            include_schedule=False)
    cutoff_meta = replay_labels.normalize_grading_cutoff(
        grading_cutoff, source_mode=mode)
    adapter = label_adapter or replay_labels.ReplayLabelAdapter(
        db_or_data if is_db else None, grading_cutoff=cutoff_meta,
        source_mode=mode, model_version=MODEL_VERSION_FOR_ORIGIN(),
        default_scoring=scoring)
    histories = block_evidence["histories"]
    pace = block_evidence.get("paceByGame") or raw_pace
    origin_cache = {str(start_day): block_evidence}

    def evidence_for(day_text):
        if day_text in origin_cache:
            return origin_cache[day_text]
        origin = replay_origin.origin_for_day(day_text)
        if is_db:
            evidence = index.evidence(
                origin, target_date=day_text, policy="strict",
                fallback_weights=DEFAULT_WEIGHTS,
                fallback_scoring_provenance="predeclared_default_fallback",
                model_version=MODEL_VERSION_FOR_ORIGIN(),
                calibration_mode="artifact_then_uncalibrated",
                include_team=True, include_role_events=True,
                include_injuries=True, include_schedule=True,
                league=league, season=season, roster=roster)
        else:
            evidence = index.evidence(
                origin, target_date=day_text, policy="strict",
                scoring_weights=scoring,
                scoring_provenance="explicit_legacy_ablation_scoring",
                model_version=MODEL_VERSION_FOR_ORIGIN(),
                calibration_mode="none", include_team=bool(raw_team_rows),
                include_role_events=False, include_injuries=False,
                include_schedule=False)
        origin_cache[day_text] = evidence
        return evidence

    training_cutoff = _earlier_cutoff(start_origin, cutoff_meta["value"])
    prior_fit_unavailable = None
    try:
        prior_pool = fit_prior_pool(
            histories, start_day, pace, scoring=scoring, label_filter=True,
            grading_cutoff=training_cutoff,
            require_recorded_availability=is_db,
            source_mode="evidence_history_rows" if is_db else mode)
    except ValueError as error:
        prior_fit_unavailable = str(error) or "NO_ELIGIBLE_PRIOR_LABELS"
        prior_pool = {
            "through": start_day.isoformat(), "priors": {}, "pools": {},
            "version": THIN_HISTORY["version"],
            "labelFilter": {
                "contractVersion": replay_labels.CONTRACT_VERSION,
                "requireRecordedAvailability": bool(is_db),
                "sourceMode": ("evidence_history_rows" if is_db else mode),
                "status": "UNAVAILABLE_NO_AUTHORITATIVE_PRIOR_LABELS",
                "reason": prior_fit_unavailable,
            },
        }
    thresholds, threshold_meta = frozen_thresholds(
        histories, scoring, start, reference,
        grading_cutoff=training_cutoff,
        require_recorded_availability=is_db)
    identity_exclusions = defaultdict(int)
    if is_db:
        resolution = replay_labels.resolve_target_labels(
            db_or_data, start=start_day, end=end_day,
            evidence_for=evidence_for, adapter=adapter,
            require_recorded_availability=True)
        target_histories = resolution["byPlayer"]
        labels_by_key = resolution["labelsByKey"]
        outcome_label_counts = resolution["counts"]
    else:
        target_histories = defaultdict(list)
        labels_by_key = {}
        target_labels = []
        outcome_exclusions = defaultdict(int)
        for pid, rows in raw_histories.items():
            for row in rows:
                day = str(row.get("date", ""))[:10]
                if not day or not (str(start_day) <= day <= str(end_day)):
                    continue
                label = adapter.label_for_row(
                    row, game_id=row.get("game"), player_id=str(pid),
                    target_date=day, scoring_weights=scoring,
                    source_mode=mode,
                    require_recorded_availability=False)
                key = (day, str(row.get("game")), str(pid))
                label["caseId"] = replay_origin.case_id(
                    replay_origin.origin_for_day(day), day, str(pid),
                    str(row.get("game")))
                labels_by_key[key] = label
                target_labels.append(label)
                if label.get("playedVerified"):
                    target_histories[str(pid)].append({
                        "date": day, "game": str(row.get("game")),
                        "player": str(pid),
                        "min": label.get("verifiedMinutes")})
                else:
                    reason = label.get("labelEligibility") or label.get("labelStatus")
                    outcome_exclusions[str(reason)] += 1
        for rows in target_histories.values():
            rows.sort(key=lambda r: (str(r["date"]), str(r["game"])))
        outcome_label_counts = replay_labels.label_counts(target_labels)
        outcome_label_counts["outcomeExclusions"] = dict(
            sorted(outcome_exclusions.items()))
        outcome_label_counts["appearanceKeys"] = len(labels_by_key)
        outcome_label_counts["playedTargetKeys"] = sum(
            len(items) for items in target_histories.values())

    if prior_fit_unavailable:
        cases = []
    else:
        cases = _select_cases(target_histories, start, end,
                              max_cases=max_cases,
                              evidence_for=evidence_for,
                              identity_exclusions=identity_exclusions)

    field_names = ("fptsCrps", "fptsMedianMae", "minutesMedianMae",
                   "coverage50", "coverage80", "width80",
                   "meanStrictBeatBrier", "referenceStrictBeatBrier")
    rows = []
    diagnostic_rows = {"provisional": [], "legacy_diagnostic": []}
    cohort_counts = {name: 0 for name in THIN_HISTORY["cohorts"]}
    transition_count = 0
    for case in cases:
        pid = case["pid"]
        target = case["target"]
        target_day = _date(target["date"])
        day_text = target_day.isoformat()
        game_id = str(target["game"])
        evidence = evidence_for(day_text)
        origin = replay_origin.origin_for_day(target_day)
        evidence_histories = {
            str(key): values for key, values in (evidence.get("histories") or {}).items()}
        player_origin_rows = evidence_histories.get(str(pid), [])
        rows_before = [r for r in player_origin_rows
                       if (str(r.get("date", "")), str(r.get("game", "")))
                       < (str(target["date"]), game_id)
                       and _date(r["date"]) < target_day]
        prior_played = [r for r in rows_before
                        if float(r.get("min", 0) or 0) > 0]
        identity = replay_origin.resolve_origin_identity(
            evidence, player_id=str(pid), game_id=game_id,
            target_date=str(target.get("date"))[:10])
        if identity.get("team") is None:
            reasons = list(identity.get("reasons") or [])
            if "ORIGIN_ROSTER_AMBIGUOUS" in reasons:
                identity_exclusions["ORIGIN_ROSTER_AMBIGUOUS"] += 1
            identity_exclusions["TEAM_UNAVAILABLE"] += 1
            identity_exclusions["MISSING_ORIGIN_IDENTITY"] += 1
            continue
        team = str(identity.get("team"))
        target_for_profile = {"date": target["date"], "game": target["game"],
                              "team": team}
        cohorts, observed_transition = _cohorts_for(
            prior_played, target_for_profile, player_origin_rows)
        if not cohorts:
            continue
        case_pace = dict(evidence.get("paceByGame") or pace)
        case_scoring = {str(k): float(v) for k, v in
                        (evidence.get("scoring") or scoring).items()}
        opponent = identity.get("opponent")
        obs = [o for o in form.prepare_observations(
            rows_before, case_pace, strict_before=target_day) if o["played"]]
        cohort = _assign_cohort_any(obs, prior_pool["priors"])
        key = (day_text, game_id, str(pid))
        label = labels_by_key.get(key)
        if label is None:
            label = adapter.label_for_row(
                {**target, "date": day_text, "game": game_id,
                 "player": str(pid)},
                scoring_weights=case_scoring, source_mode=mode,
                require_recorded_availability=is_db)
            labels_by_key[key] = label
        actual_fpts = replay_labels.authoritative_fpts(label)
        diagnostic_fpts = replay_labels.diagnostic_fpts(label)
        actual_minutes = replay_labels.verified_minutes(label)
        game = replay_origin.forecast_game_from_identity(
            identity, game_id=target["game"], target_date=target["date"])
        player = replay_origin.forecast_player_from_identity(identity, pid)
        case_row = {
            "playerId": pid, "gameId": target["game"], "date": target["date"],
            "team": team, "actualMinutes": actual_minutes, "actualFpts": actual_fpts,
            "diagnosticFpts": diagnostic_fpts,
            "labelStatus": label.get("labelStatus"),
            "labelEligibility": label.get("labelEligibility"),
            "labelReasons": replay_labels.missing_label_reasons(label),
            "labelRevisionId": label.get("labelRevisionId"),
            "labelRevisionHash": label.get("labelRevisionHash"),
            "labelAvailableAt": label.get("labelAvailableAt"),
            "minutesAvailable": actual_minutes is not None,
            "fptsAvailable": actual_fpts is not None,
            "forecastDrawSha256": {},
            "cohorts": cohorts, "observedTransition": observed_transition,
            "priorPlayed": len(prior_played), "assignedCohort": cohort,
            "caseId": replay_origin.case_id(origin, target_day, pid, target["game"]),
            "origin": origin,
        }
        for name in cohorts:
            cohort_counts[name] += 1
        if observed_transition:
            transition_count += 1
        diag_metrics = {}

        def _arm_metrics(draws_values, minutes_p50):
            metric = _case_metrics(draws_values, minutes_p50, actual_fpts,
                                   actual_minutes, thresholds, reference)
            if (diagnostic_fpts is not None
                    and label.get("labelStatus") in diagnostic_rows):
                diag = _case_metrics(draws_values, minutes_p50,
                                     diagnostic_fpts, actual_minutes,
                                     thresholds, reference)
                diag["diagnosticOnly"] = True
                diag["authoritative"] = False
                return metric, diag
            return metric, None

        # Current sparse-history fallback.
        current = None
        if len(prior_played) >= 1:
            base_profile = make_profile(rows_before, team, target_day)
            if base_profile is not None:
                result = forecast(player, game, rows_before, case_scoring, None, n=draws,
                                  profile=base_profile)
                if result.get("_draws"):
                    minutes_p50 = (result.get("minutesIfPlays") or {}).get("p50")
                    if minutes_p50 is not None:
                        current, diag = _arm_metrics(result["_draws"], minutes_p50)
                        current["reason"] = "THIN_HISTORY_FALLBACK"
                        case_row["forecastDrawSha256"]["currentFallback"] = (
                            hashlib.sha256(np.asarray(
                                result["_draws"], dtype=float).tobytes()).hexdigest())
                        if diag is not None:
                            diag_metrics["currentFallback"] = diag
        case_row["currentFallback"] = current

        # Role-average baseline.
        ra_seed = _seed_for(f"{pid}:{target['game']}:role-average:{start}:{end}")
        ra_lines = role_average_draws(prior_pool, cohort, ra_seed, draws, case_scoring)
        ra_fpts = [score(line, case_scoring) for line in ra_lines]
        ra_minutes_p50 = quantiles([line["min"] for line in ra_lines])["p50"]
        ra_metric, diag = _arm_metrics(ra_fpts, ra_minutes_p50)
        case_row["roleAverageBaseline"] = ra_metric
        case_row["forecastDrawSha256"]["roleAverageBaseline"] = hashlib.sha256(
            json.dumps(ra_lines, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if diag is not None:
            diag_metrics["roleAverageBaseline"] = diag

        # Role-prior candidate.
        profile = build_candidate_profile(rows_before, target_for_profile, prior_pool, case_pace)
        if profile is not None:
            result = forecast(player, game, rows_before, case_scoring, None, n=draws, profile=profile)
            if result.get("_draws"):
                minutes_p50 = (result.get("minutesIfPlays") or {}).get("p50")
                if minutes_p50 is not None:
                    metric, diag = _arm_metrics(result["_draws"], minutes_p50)
                    metric["rolePriorCohort"] = profile["rolePriorMetadata"]["cohort"]
                    metric["personalExposureWeight"] = profile["rolePriorMetadata"]["personalExposureWeight"]
                    metric["relearnedAfterTeamChange"] = profile["rolePriorMetadata"]["relearnedAfterTeamChange"]
                    case_row["rolePriorCandidate"] = metric
                    case_row["forecastDrawSha256"]["rolePriorCandidate"] = (
                        hashlib.sha256(np.asarray(
                            result["_draws"], dtype=float).tobytes()).hexdigest())
                    if diag is not None:
                        diag_metrics["rolePriorCandidate"] = diag
                else:
                    case_row["rolePriorCandidate"] = None
            else:
                case_row["rolePriorCandidate"] = None
        else:
            case_row["rolePriorCandidate"] = None
        if diag_metrics:
            status_key = ("provisional" if label.get("labelStatus")
                          == replay_labels.LABEL_PROVISIONAL
                          else "legacy_diagnostic")
            diagnostic_rows[status_key].append({
                "playerId": pid, "gameId": target["game"],
                "date": target["date"], "labelStatus": label.get("labelStatus"),
                **diag_metrics})
        rows.append(case_row)

    def summary(subset):
        models = {}
        for name in MODEL_NAMES:
            model_rows = [r[name] for r in subset if r.get(name)]
            models[name] = _aggregate(model_rows, field_names)
        paired = {
            "candidateMinusCurrentMatched": _paired(
                subset, "currentFallback", "rolePriorCandidate", field_names),
            "candidateMinusRoleAverage": _paired(
                subset, "roleAverageBaseline", "rolePriorCandidate", field_names),
        }
        beat_odds = {}
        for name in MODEL_NAMES:
            model_rows = [r[name] for r in subset
                          if r.get(name) and r[name].get("beatBrier")]
            if model_rows:
                beat_odds[name] = [
                    {"scoreToBeat": float(th),
                     "brier": round(float(np.mean([
                         r["beatBrier"][float(th)] for r in model_rows])), 5),
                     "n": len(model_rows)}
                    for th in thresholds
                ]
        return {"models": models, "paired": paired, "beatOdds": beat_odds}

    def _subset_readiness(subset):
        statuses = _label_status_counts(subset)
        return {
            "cases": len(subset),
            "authoritativeCases": sum(
                1 for r in subset
                if r.get("labelStatus") == replay_labels.LABEL_AUTHORITATIVE
                and r.get("actualFpts") is not None),
            "provisionalCases": statuses.get(
                replay_labels.LABEL_PROVISIONAL, 0),
            "legacyDiagnosticCases": statuses.get(
                replay_labels.LABEL_LEGACY_DIAGNOSTIC, 0),
            "pendingScoreCases": statuses.get(replay_labels.LABEL_PENDING, 0),
            "minutesCases": sum(1 for r in subset if r.get("minutesAvailable")),
            "fptsUnavailableCases": sum(
                1 for r in subset if not r.get("fptsAvailable")),
            "labelStatusCounts": statuses,
            "players": len({r["playerId"] for r in subset}),
            "dates": len({r["date"] for r in subset}),
            "currentAvailable": sum(1 for r in subset if r.get("currentFallback")),
            "candidateAvailable": sum(
                1 for r in subset if r.get("rolePriorCandidate")),
        }

    overall = summary(rows)
    cohorts = {}
    for cohort_name in THIN_HISTORY["cohorts"]:
        subset = [r for r in rows if cohort_name in r["cohorts"]]
        cohorts[cohort_name] = summary(subset)
        cohorts[cohort_name]["sample"] = _subset_readiness(subset)
    transition_rows = [r for r in rows if r["observedTransition"]]
    transitions = summary(transition_rows)
    transitions["sample"] = _subset_readiness(transition_rows)
    diagnostic_cohorts = {}
    for status_key, diag_subset in diagnostic_rows.items():
        diag_summary = summary(diag_subset)
        diagnostic_cohorts[status_key] = {
            "diagnosticOnly": True,
            "authoritative": False,
            "labelStatus": status_key,
            "n": len(diag_subset),
            "models": diag_summary["models"],
            "paired": diag_summary["paired"],
            "note": ("Separately reported diagnostic cohort; never enters "
                     "authoritative FPTS metrics, thresholds or release gates."),
        }
    readiness = _subset_readiness(rows)
    readiness["authoritativeFptsReady"] = bool(
        readiness["authoritativeCases"] > 0)
    readiness["priorFitAvailable"] = not bool(prior_fit_unavailable)
    readiness["reason"] = (
        "UNAVAILABLE_NO_AUTHORITATIVE_PRIOR_LABELS" if prior_fit_unavailable
        else None if readiness["authoritativeFptsReady"]
        else "NO_AUTHORITATIVE_FPTS_LABELS"
        if readiness["cases"] > 0 else "NO_ELIGIBLE_PLAYED_CASES")
    merged_labels = replay_labels.merge_label_counts({}, outcome_label_counts)
    case_ledger = [{
        "caseId": row.get("caseId"), "playerId": row.get("playerId"),
        "date": row.get("date"), "gameId": row.get("gameId"),
        "labelStatus": row.get("labelStatus"),
        "labelEligibility": row.get("labelEligibility"),
        "labelRevisionId": row.get("labelRevisionId"),
        "labelRevisionHash": row.get("labelRevisionHash"),
        "actualFpts": row.get("actualFpts"),
        "actualMinutes": row.get("actualMinutes"),
        "diagnosticFpts": row.get("diagnosticFpts"),
        "forecastDrawSha256": row.get("forecastDrawSha256"),
        "cohorts": row.get("cohorts"),
    } for row in rows]
    return {
        "version": THIN_HISTORY["version"],
        "labelContractVersion": replay_labels.CONTRACT_VERSION,
        "gradingCutoff": cutoff_meta,
        "sourceMode": mode,
        "diagnosticOnly": bool(mode != "database"),
        "block": {"start": start_day.isoformat(), "end": end_day.isoformat()},
        "priorFit": {
            "through": prior_pool["through"],
            "cohorts": len(prior_pool["priors"].get("cohorts") or []),
            "poolRows": {
                ("league" if k is None else f"cohort{k}"): len(v["rows"])
                for k, v in prior_pool["pools"].items()
            },
            "labelFilter": prior_pool.get("labelFilter"),
            "available": not bool(prior_fit_unavailable),
            "reason": prior_fit_unavailable,
        },
        "thresholds": {"values": thresholds, **threshold_meta},
        "sample": {
            **_subset_readiness(rows),
            "cohortCounts": cohort_counts,
            "observedTransitionCases": transition_count,
            "drawsPerForecast": draws,
            "identityExclusions": dict(sorted(identity_exclusions.items())),
            "outcomeExclusions": outcome_label_counts.get("outcomeExclusions", {}),
        },
        "readiness": readiness,
        "labels": merged_labels,
        "diagnosticCohorts": diagnostic_cohorts,
        "caseLedger": case_ledger,
        "outcomeSelection": {
            "condition": "conditional_on_verified_played_outcome_at_grading_cutoff",
            "authoritativeFptsRequires": "authoritative label status",
            "diagnosticProvisionalSeparate": True,
            "note": ("Retrospective diagnostic subset conditional on actual "
                     "verified played outcomes; does not certify a pregame "
                     "opportunity cohort or prospective release coverage."),
        },
        "overall": overall,
        "cohorts": cohorts,
        "newTeamObservedTransition": transitions,
        "cohortRule": {
            "zeroHistory": "zero prior played appearances in local history",
            "oneToSeven": "1 through 7 prior played appearances in local history",
            "newTeam": ">=14 prior played NBA appearances and <8 prior target-team played appearances",
            "observedTransition": "newTeam subset whose immediately prior played team differs from target team",
            "labelWarning": "History and team-change proxies only; official rookie/call-up/trade labels not verified",
        },
        "provenance": {
            "builderVersion": replay_origin.ORIGIN_VERSION,
            "originRule": "target date 12:00 UTC; prior rows date < target date",
            "blockOrigin": start_origin,
            "blockKnownDateBound": block_evidence.get("knownDateBound"),
            "knownFromFiltered": True,
            "knownFromApproximation": "legacy rows without known_from use strict date cutoff",
            "outcomes": "target rows are grading outcomes only; prior features come from "
                        "origin evidence",
            "labelContractVersion": replay_labels.CONTRACT_VERSION,
            "gradingCutoff": cutoff_meta,
            "sourceMode": mode,
            "diagnosticOnly": bool(mode != "database"),
            "outcomeSelection": "conditional retrospective cohort; verified played "
                                "outcome labels at declared grading cutoff",
            "scoringSource": (block_evidence.get("scoringProvenance")
                              if isinstance(block_evidence.get("scoringProvenance"), dict)
                              else None),
            "approximations": sorted({
                label for evidence in origin_cache.values()
                for label in (evidence.get("approximations") or [])
            }),
            "unavailable": sorted({
                str(item.get("reason") if isinstance(item, dict) else item)
                for evidence in origin_cache.values()
                for item in (evidence.get("unavailable") or [])
            }),
            "legacyArmStatus": "thin-history arms remain an experimental ablation of "
                               "profile priors; shared origin evidence supplies rows, "
                               "team context, scoring and provenance",
        },
        "_rows": rows,
    }


def _cohort_gate(result, cohort_name, metric="fptsCrps"):
    data = result["cohorts"][cohort_name]
    sample = data["sample"]
    cand = data["models"]["rolePriorCandidate"]
    base = data["models"]["roleAverageBaseline"]
    authoritative_cases = sample.get("authoritativeCases", sample["cases"])
    if sample["cases"] == 0:
        return {"passed": False, "reason": "COHORT_EMPTY", "n": 0,
                "authoritativeCases": 0}
    if authoritative_cases == 0:
        return {"passed": False,
                "reason": "INSUFFICIENT_AUTHORITATIVE_FPTS_SAMPLE", "n": 0,
                "authoritativeCases": 0}
    if (cand.get("n", 0) == 0 or base.get("n", 0) == 0
            or cand.get(metric) is None or base.get(metric) is None):
        return {"passed": False, "reason": "FORECAST_UNAVAILABLE",
                "n": cand.get("n", 0), "authoritativeCases": authoritative_cases}
    delta = cand[metric] - base[metric]
    return {"passed": bool(delta < 0), "n": cand.get("n", 0),
            "authoritativeCases": authoritative_cases,
            "candidateMinusRoleAverage": round(float(delta), 5),
            "reason": "LOWER_CRPS_THAN_ROLE_AVERAGE" if delta < 0
                      else "DOES_NOT_STRICTLY_LOWER_CRPS_VS_ROLE_AVERAGE"}


def gate_decision(holdout_result):
    cohorts = {}
    for name in THIN_HISTORY["cohorts"]:
        cohorts[name] = _cohort_gate(holdout_result, name)
    # Matched current-available subset (oneToSeven + newTeam; disjoint).
    matched = [r for r in (holdout_result.get("_rows") or [])
               if r.get("currentFallback") and r.get("rolePriorCandidate")
               and r["rolePriorCandidate"].get("fptsCrps") is not None
               and r["currentFallback"].get("fptsCrps") is not None
               and ("oneToSeven" in r["cohorts"] or "newTeam" in r["cohorts"])]
    fields = ("fptsCrps", "meanStrictBeatBrier", "minutesMedianMae")
    if not matched:
        current_gate = {"passed": False, "reason": "NO_MATCHED_CURRENT_CASES", "n": 0}
    else:
        deltas = {}
        for field in fields:
            vals = [r["rolePriorCandidate"][field] - r["currentFallback"][field]
                    for r in matched
                    if r["rolePriorCandidate"].get(field) is not None
                    and r["currentFallback"].get(field) is not None]
            deltas[field] = (float(np.mean(vals)) if vals else None)
        passed = (all(deltas[field] is not None for field in fields)
                  and deltas["fptsCrps"] < 0
                  and deltas["meanStrictBeatBrier"] <= 0
                  and deltas["minutesMedianMae"] <= 0)
        current_gate = {
            "passed": bool(passed), "n": len(matched),
            "candidateMinusCurrent": {
                k: (round(v, 5) if v is not None else None)
                for k, v in deltas.items()},
            "reason": ("CANDIDATE_IMPROVES_CURRENT_FALLBACK"
                       if passed else "CANDIDATE_DOES_NOT_IMPROVE_CURRENT_FALLBACK"),
        }
    diagnostic_only = bool(
        holdout_result.get("diagnosticOnly")
        or holdout_result.get("sourceMode") not in (None, "database"))
    passed = (not diagnostic_only and current_gate["passed"]
              and all(v["passed"] for v in cohorts.values()))
    return {
        "promotedCandidate": "rolePriorCandidate" if passed else None,
        "defaultModelChangedByReplay": False,
        "passed": bool(passed),
        "diagnosticOnly": diagnostic_only,
        "authoritativeFptsReady": bool(
            (holdout_result.get("readiness") or {}).get(
                "authoritativeFptsReady", not diagnostic_only)),
        "currentFallbackComparison": current_gate,
        "cohortComparisonsVsRoleAverage": cohorts,
        "reason": (
            "DIAGNOSTIC_ONLY_INPUT_NOT_RELEASE_EVIDENCE" if diagnostic_only
            else "CANDIDATE_PASSED_PREDECLARED_THIN_HISTORY_GATE" if passed
            else "DEFAULT_KEPT_NO_THIN_HISTORY_CANDIDATE_PASSED_GATE"),
    }


def replay(db, *, draws=None, max_cases=0, reference=22.0, league=None,
           season=None, roster=None, grading_cutoff=None):
    confirmation = replay_block(db, THIN_HISTORY["confirmationBlock"]["start"],
                                THIN_HISTORY["confirmationBlock"]["end"],
                                draws=draws, max_cases=max_cases, reference=reference,
                                league=league, season=season, roster=roster, grading_cutoff=grading_cutoff)
    holdout = replay_block(db, THIN_HISTORY["holdoutBlock"]["start"],
                           THIN_HISTORY["holdoutBlock"]["end"],
                           draws=draws, max_cases=max_cases, reference=reference,
                           league=league, season=season, roster=roster, grading_cutoff=grading_cutoff)
    gate = gate_decision(holdout)
    # Remove large per-case detail from returned report; keep counts in sample.
    confirmation.pop("_rows", None)
    holdout.pop("_rows", None)
    return {
        "version": THIN_HISTORY["version"],
        "labelContractVersion": replay_labels.CONTRACT_VERSION,
        "gradingCutoff": holdout.get("gradingCutoff"),
        "outcomeSelection": holdout.get("outcomeSelection"),
        "predeclaration": THIN_HISTORY,
        "blocks": {"confirmation": confirmation, "holdout": holdout},
        "gateDecision": gate,
    }


def connect_readonly(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=THIN_HISTORY["drawsPerForecast"])
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--reference", type=float, default=22.0)
    parser.add_argument("--league", help="Scoped league ID")
    parser.add_argument("--season", help="Scoped season label")
    parser.add_argument("--roster", help="Optional scoped roster id")
    parser.add_argument(
        "--grading-cutoff", default=None,
        help="Declared UTC grading cutoff for actual outcome labels "
             "(default: evaluation wall clock recorded in report)")
    args = parser.parse_args(argv)
    if args.draws <= 0:
        raise ValueError("draws must be positive")
    if not math.isfinite(args.reference):
        raise ValueError("reference must be finite")
    db = connect_readonly(args.db)
    try:
        report = replay(db, draws=args.draws, max_cases=args.max_cases,
                        reference=args.reference, league=args.league,
                        season=args.season, roster=args.roster,
                        grading_cutoff=args.grading_cutoff)
    finally:
        db.close()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
