"""Historical tuning and validation for the role-and-form lookup model.

Run with:

    python3 -m fantasy_projections.form_validation --db data/player-projections.sqlite3

The default split uses the 2025-26 season for burn-in and half-life tuning,
October-November 2026 for confirmation, and December 2026 as the later
holdout block. Half-lives are selected only on rolling predictive scores from
the development block; all evaluation blocks then use the frozen values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import form, replay_origin, service
from .model import VERSION as MODEL_VERSION, forecast, make_profile, score, scoring_version

SPLITS = {
    "burnInStart": "2025-10-21",
    "burnInEnd": "2025-12-31",
    "tuneStart": "2026-01-01",
    "tuneEnd": "2026-04-30",
    "confirmationStart": "2026-10-01",
    "confirmationEnd": "2026-11-30",
    "holdoutStart": "2026-12-01",
    "holdoutEnd": "2026-12-15",
}

# Speed grids are deliberately bounded. Rolling log scores are very flat for
# long-lived rates and shooting skill, so extrapolating without a cap would
# select essentially no decay; the caps keep the online updates well-defined.
FAST_GRID = (5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180, 270, 400, 600)
SHOT_GRID = (30, 45, 60, 90, 120, 150, 200, 300, 400, 600, 800, 1000,
             1200, 1500, 2000, 3000)
SLOW_GRID = (60, 90, 120, 180, 240, 360, 480, 600, 900, 1200)
DEFAULT_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
                   "to": -1.0, "fg3m": 0.5}
NORM_80 = 1.2815515655446004
ROLE_PERSISTENCE_MULTIPLIER = 1.08
USAGE_PERSISTENCE_MULTIPLIER = 1.08


def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def load_data(db, *, origin=None, league=None, season=None, roster=None):
    """Load histories, pace, scoring weights and week map.

    Without an explicit origin, predeclared default weights and an empty week
    map are returned: a later snapshot must never be treated as known earlier.
    With an origin, appearance/team revisions, scoring weights and the week map
    are all resolved from origin-known scoped evidence.
    """
    if origin is not None:
        index = replay_origin.EvidenceIndex(db)
        evidence = index.evidence(
            origin, target_date=None, policy="strict",
            fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=MODEL_VERSION,
            calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=False, include_injuries=False,
            include_schedule=True, league=league, season=season, roster=roster)
        histories = evidence.get("histories") or {}
        pace = dict(evidence.get("paceByGame") or {})
        weights = {str(k): float(v) for k, v in
                   (evidence.get("scoring") or DEFAULT_WEIGHTS).items()}
        weeks = index.resolve_weeks_at(
            origin, league=league, season=season, roster=roster)
        week_map = dict(weeks.get("weekByDate") or {})
        return {str(k): list(v) for k, v in histories.items()}, pace, weights, week_map
    histories = defaultdict(list)
    try:
        rows = db.execute(
            "SELECT game,player,date,body,known_from FROM appearances").fetchall()
    except Exception:
        rows = [(None, None, None, body, None)
                for (body,) in db.execute("SELECT body FROM appearances")]
    for game, player, date_text, body, known_from in rows:
        row = service.unpack(body)
        if row.get("player") is None:
            row["player"] = player
        if known_from:
            row["known_from"] = str(known_from)
        histories[str(row["player"])].append(row)
    for values in histories.values():
        values.sort(key=lambda r: (str(r["date"]), str(r["game"])))
    pace = {}
    try:
        team_rows = db.execute("SELECT body FROM team_games")
    except Exception:
        team_rows = []
    for (body,) in team_rows:
        row = service.unpack(body)
        if row.get("pace"):
            pace[(row["game"], str(row["team"]))] = float(row["pace"])
            pace[(row["game"], row["team"])] = float(row["pace"])
    weights = dict(DEFAULT_WEIGHTS)
    week_map = {}
    return dict(histories), pace, {k: float(v) for k, v in weights.items()}, week_map


def prepare_played(histories, pace):
    prepared = {}
    for pid, rows in histories.items():
        flag = "played"
        for row in rows:
            if row.get("player") is not None:
                row["player"] = str(row["player"])
        obs = form.prepare_observations(rows, pace)
        prepared[str(pid)] = [o for o in obs if o["played"]]
    return prepared


def cohort_map(prepared, cutoff, priors):
    result = {}
    cutoff = _date(cutoff)
    for pid, played in prepared.items():
        prefix = [o for o in played if o["date"] < cutoff]
        cohort = form.assign_cohort(prefix, priors)
        result[pid] = (form._prior_for(priors, cohort, "rates"),
                       form._prior_for(priors, cohort, "conversion"))
    return result


# ---------------------------------------------------------------------------
# Origin-known helpers used by every replay diagnostic below.
#
# ``evidence_for(day)`` returns the shared EvidenceIndex payload for the
# target date origin (12:00 UTC).  Its ``histories`` contain only appearance
# /revision rows known at that origin and strictly before the target date.
# Outcomes for grading are read separately from the raw target row supplied by
# the caller.  All helpers below therefore never use a target-day or
# future-known row as a pregame feature.


def _origin_pace(evidence):
    return evidence.get("paceByGame") or {}


def _origin_rows_for(evidence, pid):
    return list((evidence.get("histories") or {}).get(str(pid), []))


def _origin_played(evidence, pid, day_text):
    """Played observations for ``pid`` known before ``day_text`` at the origin."""
    cache = evidence.setdefault("_formValidationPrepared", {})
    key = (str(pid), str(day_text)[:10])
    if key not in cache:
        day = str(day_text)[:10]
        rows = [row for row in _origin_rows_for(evidence, pid)
                if str(row.get("date", ""))[:10] < day]
        cache[key] = [o for o in form.prepare_observations(rows, _origin_pace(evidence))
                      if o["played"]]
    return cache[key]


def _target_observation(evidence, row):
    """Prepare a target outcome row without target-game pace/context features."""
    if not row or float(row.get("min", 0) or 0) <= 0:
        return None
    obs = form.prepare_observations([row], _origin_pace(evidence))
    return next((o for o in obs if o["played"]), None)


def _target_valid_rows(evidence, pid, day_text, *, require_regulation=False):
    played = _origin_played(evidence, pid, day_text)
    if require_regulation:
        return [o for o in played if o.get("regulationMinutes") is not None]
    return played


def _origin_case_row(evidence, pid, day_text, row, *, block=None):
    """Common case metadata for paired replay rows."""
    day = str(day_text)[:10]
    origin = evidence.get("origin") or replay_origin.origin_for_day(day)
    return {
        "caseId": replay_origin.case_id(origin, day, str(pid), row.get("game")),
        "origin": origin,
        "targetDate": day,
    }


def _fixture_evidence(as_of, rows, pace, weights, hmm=None, priors=None):
    """Evidence-shaped payload for direct callers that did not pass a DB origin.

    Role/prior models supplied by the caller are used, while calibration,
    closing, matchup context and team identity remain explicitly unavailable
    because no origin-known store was supplied.  This keeps the direct API
    usable without silently reintroducing retrospective inputs.
    """
    day = str(as_of)[:10]
    origin = replay_origin.origin_for_day(day)
    origin_dt = replay_origin.parse_timestamp(origin)
    histories = defaultdict(list)
    for row in rows:
        known = replay_origin._optional_timestamp(
            row.get("known_from", row.get("knownFrom")))
        if known is not None and known > origin_dt:
            continue
        if str(row.get("date", ""))[:10] >= day:
            continue
        histories[str(row.get("player"))].append(dict(row))
    for values in histories.values():
        values.sort(key=lambda r: (str(r["date"]), str(r["game"])))
    scoring = {str(k): float(v) for k, v in (weights or DEFAULT_WEIGHTS).items()}
    return {
        "builderVersion": replay_origin.ORIGIN_VERSION,
        "origin": origin,
        "informationCutoff": origin,
        "knownDateBound": day,
        "policy": "strict",
        "histories": dict(histories),
        "paceByGame": dict(pace or {}),
        "scoring": scoring,
        "scoringVersion": scoring_version(scoring),
        "scoringProvenance": {"source": "supplied_call_arguments",
                              "snapshotIssuedAt": None},
        "calibration": None,
        "calibrationMode": "none",
        "calibrationSelection": {"available": False,
                                 "reason": "NO_ORIGIN_DB_SUPPLIED"},
        "hmm": hmm, "rolePriors": priors, "closing": None,
        "teamHistory": None,
        "historiesAtOriginAvailable": True,
        "roleEvents": {},
        "injuries": {},
        "injuriesProvenance": {"status": "unavailable_no_database",
                               "strictPointInTime": False},
        "schedule": {"available": False, "reason": "NO_ORIGIN_DB_SUPPLIED"},
        "teamDomain": [], "teamAbbrById": {}, "teamIdByAbbr": {},
        "teamsByGame": {}, "opponentByGameTeam": {},
        "modelVersion": MODEL_VERSION,
        "modelProvenance": {"form_hmm": {
            "fitMode": "supplied_call_arguments" if hmm is not None else "unavailable",
            "strictProspective": False,
            "approximationLabels": ["DIRECT_CALL_NO_ORIGIN_DB"]},
            "role_priors": {
                "fitMode": "supplied_call_arguments" if priors is not None else "unavailable",
                "strictProspective": False,
                "approximationLabels": ["DIRECT_CALL_NO_ORIGIN_DB"]},
            "closing_model": {"fitMode": "unavailable",
                              "strictProspective": False,
                              "approximationLabels": ["DIRECT_CALL_NO_ORIGIN_DB"]}},
        "ablations": [],
        "approximations": ["DIRECT_CALL_NO_ORIGIN_DB_NO_CALIBRATION_CLOSING_CONTEXT"],
        "unavailable": [{"evidence": "calibration_artifact",
                         "reason": "NO_ORIGIN_DB_SUPPLIED"},
                        {"evidence": "closing_model",
                         "reason": "NO_ORIGIN_DB_SUPPLIED"},
                        {"evidence": "matchup_context",
                         "reason": "NO_ORIGIN_DB_SUPPLIED"}],
        "strictProspective": False,
        "sources": {"originDatabase": {"status": "not_supplied"}},
    }


# ---------------------------------------------------------------------------
# Half-life tuning on rolling next-appearance scores


def _nb_logpmf(count, exposure, shape, rate):
    p = rate / (rate + exposure)
    return (math.lgamma(count + shape) - math.lgamma(shape) - math.lgamma(count + 1)
            + shape * math.log(max(p, 1e-300)) + count * math.log(max(1 - p, 1e-300)))


def _bb_logpmf(makes, attempts, a, b):
    return (math.lgamma(attempts + 1) - math.lgamma(makes + 1)
            - math.lgamma(attempts - makes + 1)
            + math.lgamma(makes + a) + math.lgamma(attempts - makes + b)
            - math.lgamma(attempts + a + b)
            - math.lgamma(a) - math.lgamma(b) + math.lgamma(a + b))


def tune_stat(prepared, start, end, priors_map, stat, kind, prior_strength, candidates):
    """Rolling next-played-game log score for each candidate half-life."""
    start, end = _date(start), _date(end)
    totals = {c: 0.0 for c in candidates}
    target_count = 0
    for pid, played in prepared.items():
        if not played:
            continue
        rates, conversion = priors_map[pid]
        if kind == "shot":
            attempt_key = "fga2" if stat == "fg2" else "fga3" if stat == "fg3" else "fta"
            make_key = stat + "m"
            a0, b0 = form._beta_prior(conversion[stat], prior_strength)
            target_indices = [i for i, o in enumerate(played)
                              if start <= o["date"] <= end
                              and o["counts"].get(attempt_key, 0) > 0]
            target_count += len(target_indices)
        else:
            a0, b0 = form._gamma_prior(rates[stat], prior_strength)
            target_indices = [i for i, o in enumerate(played)
                              if start <= o["date"] <= end and o["exposure"] > 0]
            target_count += len(target_indices)
        if not target_indices:
            continue
        target_set = set(target_indices)
        for half_life in candidates:
            a, b = a0, b0
            last = None
            total = 0.0
            for i, row in enumerate(played):
                day = row["date"]
                if day > end:
                    break
                if last is not None:
                    decay = .5 ** (max(0, (day - last).days) / half_life)
                    a = a0 + decay * (a - a0)
                    b = b0 + decay * (b - b0)
                if i in target_set:
                    if kind == "shot":
                        attempts = row["counts"].get(attempt_key, 0)
                        makes = row["counts"].get(make_key, 0)
                        total += _bb_logpmf(makes, attempts, a, b)
                    else:
                        total += _nb_logpmf(row["counts"][stat], row["exposure"], a, b)
                if kind == "shot":
                    a += row["counts"].get(make_key, 0)
                    b += row["counts"].get(attempt_key, 0) - row["counts"].get(make_key, 0)
                else:
                    a += row["counts"][stat]
                    b += row["exposure"]
                last = day
            totals[half_life] += total
    best = max(candidates, key=lambda c: totals[c])
    return {
        "halfLifeDays": best,
        "targets": target_count,
        "meanLogScore": round(totals[best] / max(target_count, 1), 6),
        "scores": {str(c): round(v / max(target_count, 1), 6) for c, v in totals.items()},
    }


def tune_half_lives(prepared, splits, histories, pace, *,
                    prior_histories=None, prior_pace=None, provenance=None,
                    cohort_prepared=None):
    cutoff = _date(splits["tuneStart"])
    hmm_priors = form.fit_role_priors(
        prior_histories if prior_histories is not None else histories,
        cutoff, prior_pace if prior_pace is not None else pace)
    priors_map = cohort_map(
        cohort_prepared if cohort_prepared is not None else prepared,
        cutoff, hmm_priors)
    # Players whose first origin-known appearance occurs after the cohort
    # cutoff are absent from the cutoff snapshot but present in the tune-block
    # rows.  Give them the explicit league prior (same fallback as a cohort
    # with too few prior games) instead of KeyError.
    fallback_rates = form._prior_for(hmm_priors, None, "rates")
    fallback_conversion = form._prior_for(hmm_priors, None, "conversion")
    for pid in prepared:
        priors_map.setdefault(pid, (fallback_rates, fallback_conversion))
    fast = {}
    for stat in form.RATE_STATS:
        fast[stat] = tune_stat(prepared, splits["tuneStart"], splits["tuneEnd"], priors_map,
                               stat, "rate", form.RATE_PRIOR_EXPOSURE[stat], FAST_GRID)
    slow = {}
    for stat in form.COUNT_EFF_STATS:
        slow[stat] = tune_stat(prepared, splits["tuneStart"], splits["tuneEnd"], priors_map,
                               stat, "rate", form.SLOW_COUNT_PRIOR_EXPOSURE[stat], SLOW_GRID)
    shots = {}
    for stat in form.SHOT_STATS:
        shots[stat] = tune_stat(prepared, splits["tuneStart"], splits["tuneEnd"], priors_map,
                                stat, "shot", form.SHOT_PRIOR_ATTEMPTS[stat], SHOT_GRID)
    rate_lives = {k: v["halfLifeDays"] for k, v in fast.items()}
    eff_lives = {k: v["halfLifeDays"] for k, v in shots.items()}
    slow_lives = {k: v["halfLifeDays"] for k, v in slow.items()}
    boundaries = {
        "fastRate": [k for k, v in fast.items()
                     if v["halfLifeDays"] in (FAST_GRID[0], FAST_GRID[-1])],
        "efficiency": [k for k, v in shots.items()
                       if v["halfLifeDays"] in (SHOT_GRID[0], SHOT_GRID[-1])],
        "slowCount": [k for k, v in slow.items()
                      if v["halfLifeDays"] in (SLOW_GRID[0], SLOW_GRID[-1])],
    }
    return {
        "split": {"start": splits["tuneStart"], "end": splits["tuneEnd"]},
        "method": ("rolling next-played-game log score; priors fitted strictly before "
                   "the development block from the tune-block start origin"),
        "provenance": dict(provenance or {
            "originRule": "development block frozen at tuneEnd origin",
            "approximation": "TUNING_DEVELOPMENT_BLOCK_FROZEN_AT_TUNE_END_APPROXIMATION",
        }),
        "gridCapsDays": {"fastRate": [FAST_GRID[0], FAST_GRID[-1]],
                         "efficiency": [SHOT_GRID[0], SHOT_GRID[-1]],
                         "slowCount": [SLOW_GRID[0], SLOW_GRID[-1]]},
        "rateHalfLivesDays": rate_lives,
        "efficiencyHalfLivesDays": eff_lives,
        "slowCountHalfLivesDays": slow_lives,
        "boundarySelections": boundaries,
        "details": {"fast": fast, "shots": shots, "slow": slow},
    }


# ---------------------------------------------------------------------------
# Comparing update speeds against simple recency baselines


def _discounted_posterior(prefix, stat, kind, a0, b0, half_life, target_day):
    """Posterior at ``target_day`` using only prefix observations."""
    a, b = a0, b0
    last = None
    for row in prefix:
        day = row["date"]
        if last is not None:
            decay = .5 ** (max(0, (day - last).days) / half_life)
            a = a0 + decay * (a - a0)
            b = b0 + decay * (b - b0)
        if kind == "shot":
            attempt_key = "fga2" if stat == "fg2" else "fga3" if stat == "fg3" else "fta"
            make_key = stat + "m"
            a += row["counts"].get(make_key, 0)
            b += row["counts"].get(attempt_key, 0) - row["counts"].get(make_key, 0)
        else:
            a += row["counts"][stat]
            b += row["exposure"]
        last = day
    if last is not None:
        decay = .5 ** (max(0, (target_day - last).days) / half_life)
        a = a0 + decay * (a - a0)
        b = b0 + decay * (b - b0)
    return a, b


def _block_priors_map(handles, prepared, histories, start, priors, evidence_for, pace):
    """Cohort priors at the block-start origin for every evaluated player."""
    if priors is None:
        return None
    if evidence_for is not None:
        start_day = start.isoformat()
        start_evidence = evidence_for(start_day)
        start_pace = _origin_pace(start_evidence)
        block_prepared = {}
        for pid in histories:
            played = _origin_played(start_evidence, pid, start_day)
            block_prepared[str(pid)] = played
        source = block_prepared
        del start_pace
    else:
        source = prepared
    result = {}
    for pid in histories:
        played = source.get(str(pid)) or []
        cohort = form.assign_cohort(played, priors)
        result[str(pid)] = (form._prior_for(priors, cohort, "rates"),
                            form._prior_for(priors, cohort, "conversion"))
    return result


def evaluate_rate_models(prepared, blocks, histories, pace, priors_by_block, *,
                         evidence_for=None, prepared_by_block=None):
    """Rolling next-game log scores, form vs last-five/prior-20/45-day recency.

    With ``evidence_for`` each target is predicted from origin-known rows
    strictly before its date; the raw target row is used only to score the
    realized outcome.  ``prepared_by_block`` optionally supplies block-start
    origin-known histories/observations for cohort assignment.
    """
    results = {}
    for block_name, (start, end) in blocks.items():
        start, end = _date(start), _date(end)
        priors = priors_by_block.get(block_name)
        if priors is None:
            results[block_name] = {
                stat: {"targets": 0, "matchedCases": 0, "coldStartFallbacks": 0,
                       "unavailable": "BLOCK_START_ROLE_PRIORS_UNAVAILABLE"}
                for stat in (*form.RATE_STATS, *form.SHOT_STATS)
            }
            continue
        if prepared_by_block is not None:
            source_prepared = prepared_by_block.get(block_name, prepared)
        else:
            source_prepared = prepared
        if evidence_for is not None:
            priors_map = {}
            if prepared_by_block is not None:
                for pid in histories:
                    played = source_prepared.get(str(pid)) or []
                    cohort = form.assign_cohort(played, priors)
                    priors_map[str(pid)] = (
                        form._prior_for(priors, cohort, "rates"),
                        form._prior_for(priors, cohort, "conversion"))
            else:
                priors_map = _block_priors_map(None, source_prepared, histories,
                                               start, priors, evidence_for, pace)
        else:
            priors_map = cohort_map(source_prepared, start, priors)

        def targets_for(pid):
            rows = sorted(
                (r for r in histories.get(pid, [])
                 if float(r.get("min", 0) or 0) > 0
                 and start <= _date(r["date"]) <= end),
                key=lambda r: (str(r["date"]), str(r["game"])))
            if evidence_for is None:
                played = source_prepared.get(pid) or []
                return [(o["date"], o, o) for o in played
                        if start <= o["date"] <= end]
            out = []
            for raw in rows:
                day = _date(raw["date"])
                evidence = evidence_for(day.isoformat())
                target = _target_observation(evidence, raw)
                if target is not None:
                    out.append((day, raw, target))
            return out

        targets_by_pid = {}
        for pid in histories:
            targets = targets_for(pid)
            if targets:
                targets_by_pid[pid] = targets

        block_result = {}
        for stat in form.RATE_STATS:
            prior_strength = form.RATE_PRIOR_EXPOSURE[stat]
            half_life = form.RATE_HALF_LIVES[stat]
            totals = defaultdict(float)
            n = 0
            cold_starts = 0
            for pid, targets in targets_by_pid.items():
                rates, _ = priors_map[pid]
                a0, b0 = form._gamma_prior(rates[stat], prior_strength)
                for day, raw, target in targets:
                    if target["exposure"] <= 0:
                        continue
                    if evidence_for is None:
                        prefix = [o for o in (source_prepared.get(pid) or [])
                                  if o["date"] < day]
                    else:
                        evidence = evidence_for(day.isoformat())
                        prefix = _origin_played(evidence, pid, day.isoformat())
                    n += 1
                    cold_starts += int(not prefix)
                    a, b = _discounted_posterior(
                        prefix, stat, "rate", a0, b0, half_life, day)
                    totals["form"] += _nb_logpmf(
                        target["counts"][stat], target["exposure"], a, b)
                    for name, window in (("last5", prefix[-5:]), ("prior20", prefix[-20:])):
                        count = sum(o["counts"][stat] for o in window)
                        exposure = sum(o["exposure"] for o in window)
                        totals[name] += _nb_logpmf(
                            target["counts"][stat], target["exposure"],
                            a0 + count, b0 + exposure)
                    recent = prefix[-45:]
                    if recent:
                        weights = np.array([2 ** (-max(0, (day - o["date"]).days) / 45.0)
                                            for o in recent])
                        count = sum(float(w) * o["counts"][stat]
                                    for w, o in zip(weights, recent))
                        exposure = sum(float(w) * o["exposure"]
                                       for w, o in zip(weights, recent))
                    else:
                        count = exposure = 0.0
                    totals["recency45"] += _nb_logpmf(
                        target["counts"][stat], target["exposure"],
                        a0 + count, b0 + exposure)
            block_result[stat] = {
                name: round(totals[name] / max(n, 1), 6)
                for name in ("form", "last5", "prior20", "recency45")
            } | {"targets": n, "matchedCases": n, "coldStartFallbacks": cold_starts}
        for stat in form.SHOT_STATS:
            attempt_key = "fga2" if stat == "fg2" else "fga3" if stat == "fg3" else "fta"
            make_key = stat + "m"
            prior_strength = form.SHOT_PRIOR_ATTEMPTS[stat]
            half_life = form.EFFICIENCY_HALF_LIVES[stat]
            totals = defaultdict(float)
            n = 0
            cold_starts = 0
            for pid, targets in targets_by_pid.items():
                _, conversion = priors_map[pid]
                a0, b0 = form._beta_prior(conversion[stat], prior_strength)
                for day, raw, target in targets:
                    attempts = target["counts"].get(attempt_key, 0)
                    if attempts <= 0:
                        continue
                    if evidence_for is None:
                        prefix = [o for o in (source_prepared.get(pid) or [])
                                  if o["date"] < day]
                    else:
                        evidence = evidence_for(day.isoformat())
                        prefix = _origin_played(evidence, pid, day.isoformat())
                    makes = target["counts"].get(make_key, 0)
                    n += 1
                    cold_starts += int(not prefix)
                    a, b = _discounted_posterior(
                        prefix, stat, "shot", a0, b0, half_life, day)
                    totals["form"] += _bb_logpmf(makes, attempts, a, b)
                    for name, window in (("last5", prefix[-5:]), ("prior20", prefix[-20:])):
                        wa = sum(o["counts"].get(attempt_key, 0) for o in window)
                        wm = sum(o["counts"].get(make_key, 0) for o in window)
                        totals[name] += _bb_logpmf(makes, attempts, a0 + wm,
                                                   b0 + wa - wm)
                    recent = prefix[-45:]
                    if recent:
                        weights = np.array([2 ** (-max(0, (day - o["date"]).days) / 45.0)
                                            for o in recent])
                        wa = sum(float(w) * o["counts"].get(attempt_key, 0)
                                 for w, o in zip(weights, recent))
                        wm = sum(float(w) * o["counts"].get(make_key, 0)
                                 for w, o in zip(weights, recent))
                    else:
                        wa = wm = 0.0
                    totals["recency45"] += _bb_logpmf(makes, attempts, a0 + wm,
                                                      b0 + wa - wm)
            block_result[stat] = {
                name: round(totals[name] / max(n, 1), 6)
                for name in ("form", "last5", "prior20", "recency45")
            } | {"targets": n, "matchedCases": n, "coldStartFallbacks": cold_starts}
        results[block_name] = block_result
    return results


# ---------------------------------------------------------------------------
# Role replay, baselines, persistence calibration and alerts


def _emission_minutes(row, hmm, center):
    mu = np.asarray(hmm["mu"])
    sigma = np.asarray(hmm["sigma"])
    x = math.log(max(row["regulationMinutes"], .5)) - center
    return -.5 * ((x - mu) / sigma) ** 2 - np.log(sigma) - .5 * math.log(2 * math.pi)


def _role_persistence_probs(records, hmm, n_sim=150, seed=20261217):
    if not records:
        return np.array([])
    trans = np.asarray(hmm["transition"], dtype=float)
    cum_trans = np.cumsum(trans, axis=1)
    mu = np.asarray(hmm["mu"], dtype=float)
    sigma = np.asarray(hmm["sigma"], dtype=float)
    probs = np.asarray([r["currentProbs"] for r in records], dtype=float)
    probs = probs / probs.sum(axis=1, keepdims=True)
    centers = np.asarray([r["center"] for r in records], dtype=float)
    thresholds = np.asarray([r["baseline20Mean"] * ROLE_PERSISTENCE_MULTIPLIER
                             if r.get("baseline20Mean") is not None else np.nan
                             for r in records], dtype=float)
    result = np.full(len(records), np.nan)
    rng = np.random.default_rng(seed)
    for begin in range(0, len(records), 200):
        end = min(len(records), begin + 200)
        m = end - begin
        u = rng.random((m, n_sim))
        cum = np.cumsum(probs[begin:end], axis=1)
        cum = cum / cum[:, -1][:, None]
        states = np.clip((u[:, :, None] > cum[:, None, :]).sum(axis=2), 0, 2)
        total = np.zeros((m, n_sim))
        for step in range(5):
            if step > 0:
                u2 = rng.random((m, n_sim))
                states = np.clip((u2[:, :, None] > cum_trans[states]).sum(axis=2), 0, 2)
            draw_mu = mu[states] + centers[begin:end, None]
            draw_sigma = sigma[states]
            total += np.clip(np.exp(rng.normal(draw_mu, draw_sigma)), .5, 48.0)
        avg = total / 5.0
        p = (avg > thresholds[begin:end, None]).mean(axis=1)
        finite = np.isfinite(thresholds[begin:end])
        result[begin:end][finite] = p[finite]
    return result


def replay_role(prepared, start, end, hmm, priors, sample_n_sim=150, *,
                evidence_for=None, histories=None):
    """Block role replay with fixed block-start pooled parameters.

    With ``evidence_for`` every target's role state and baselines are computed
    from origin-known rows strictly before that target date; the outcome row
    is used only for grading and for the future-five-game persistence label.
    """
    start, end = _date(start), _date(end)
    if hmm is None:
        return []
    trans = np.asarray(hmm["transition"], dtype=float)
    init = np.asarray(hmm["initial"], dtype=float)
    records = []
    if evidence_for is not None:
        start_day = start.isoformat()
        start_evidence = evidence_for(start_day)
        raw_histories = histories if histories is not None else {}
        for pid in sorted(raw_histories):
            raw_played = sorted(
                (row for row in raw_histories.get(pid, [])
                 if float(row.get("min", 0) or 0) > 0
                 and form.regulation_minutes(row) is not None),
                key=lambda r: (str(r["date"]), str(r["game"])))
            if not raw_played:
                continue
            pre_valid = [o for o in _origin_played(start_evidence, pid, start_day)
                         if o.get("regulationMinutes") is not None]
            if len(pre_valid) < 5:
                continue
            raw_index = {(str(row["date"])[:10], str(row["game"])): i
                         for i, row in enumerate(raw_played)}
            for row in raw_played:
                day = _date(row["date"])
                if not (start <= day <= end):
                    continue
                day_text = day.isoformat()
                evidence = evidence_for(day_text)
                prefix_valid = [o for o in _origin_played(evidence, pid, day_text)
                                if o.get("regulationMinutes") is not None]
                if len(prefix_valid) < 5:
                    continue
                center = form._player_center(prefix_valid[-form.BASELINE_GAMES:], hmm)
                state_means = form._state_mean_minutes(hmm, center)
                alpha_pre = form.filter_hmm(prefix_valid, hmm, center=center)
                states_after = [np.asarray(a, dtype=float) for a in alpha_pre]
                if not states_after:
                    states_after = [init.copy()]
                previous_day = prefix_valid[-1]["date"]
                step = form._transition_for_gap(hmm, previous_day, day)
                current_probs = states_after[-1] @ step
                prior_regs = [o["regulationMinutes"] for o in prefix_valid]
                start_ev = max(0, len(prior_regs) - 8)
                baseline_probs = (states_after[start_ev - 1]
                                  if start_ev > 0 and start_ev - 1 < len(states_after)
                                  else init.copy())
                baseline_slice = prior_regs[max(0, start_ev - form.BASELINE_GAMES):start_ev]
                baseline20 = float(np.mean(baseline_slice)) if baseline_slice else None
                idx = raw_index.get((day_text, str(row["game"])))
                followup = None
                if idx is not None and idx + 4 < len(raw_played):
                    followup = float(np.mean([
                        form.regulation_minutes(raw_played[j])
                        for j in range(idx, idx + 5)]))
                last5 = float(np.mean(prior_regs[-5:]))
                prior20 = float(np.mean(prior_regs[-20:]))
                recent = prefix_valid[-45:]
                weights = np.array([2 ** (-max(0, (day - o["date"]).days) / 45.0)
                                    for o in recent])
                recency45 = float(np.dot(weights, [o["regulationMinutes"] for o in recent])
                                  / max(weights.sum(), 1e-9))
                rec_expected = float(np.dot(current_probs, state_means))
                base_expected = float(np.dot(baseline_probs, state_means))
                records.append({
                    "pid": pid, "date": day_text,
                    "actual": float(form.regulation_minutes(row)),
                    "expected": rec_expected, "baselineExpected": base_expected,
                    "last5": last5, "prior20": prior20, "recency45": recency45,
                    "baseline20Mean": baseline20, "followup5Mean": followup,
                    "currentProbs": current_probs.tolist(),
                    "baselineProbs": baseline_probs.tolist(),
                    "center": center,
                    **_origin_case_row(evidence, pid, day_text, row),
                })
        if records:
            probs = _role_persistence_probs(records, hmm, sample_n_sim)
            for record, p in zip(records, probs):
                record["pPersist"] = None if not np.isfinite(p) else round(float(p), 5)
        return records
    for pid, played in prepared.items():
        valid = [o for o in played if o.get("regulationMinutes") is not None]
        if len(valid) < 6:
            continue
        pre = [o for o in valid if o["date"] < start]
        if len(pre) < 5:
            continue
        center = form._player_center(pre[-form.BASELINE_GAMES:], hmm)
        state_means = form._state_mean_minutes(hmm, center)
        alpha_pre = form.filter_hmm(pre, hmm, center=center)
        states_after = [np.asarray(a, dtype=float) for a in alpha_pre]
        if not states_after:
            states_after = [init.copy()]
        history = list(pre)
        for idx in range(len(pre), len(valid)):
            row = valid[idx]
            if row["date"] > end:
                break
            previous_day = history[-1]["date"] if history else None
            step = (form._transition_for_gap(hmm, previous_day, row["date"])
                    if previous_day is not None else np.eye(3))
            current_probs = states_after[-1] @ step
            in_block = row["date"] >= start
            if in_block:
                prior_regs = [o["regulationMinutes"] for o in history]
                start_ev = max(0, len(prior_regs) - 8)
                baseline_probs = states_after[start_ev - 1] if start_ev > 0 else init.copy()
                baseline_slice = prior_regs[max(0, start_ev - form.BASELINE_GAMES):start_ev]
                baseline20 = float(np.mean(baseline_slice)) if baseline_slice else None
                followup = None
                if idx + 4 < len(valid):
                    followup = float(np.mean([valid[j]["regulationMinutes"]
                                              for j in range(idx, idx + 5)]))
                if len(history) >= 1:
                    last5 = float(np.mean(prior_regs[-5:]))
                    prior20 = float(np.mean(prior_regs[-20:]))
                    recent = history[-45:]
                    weights = np.array([2 ** (-max(0, (row["date"] - o["date"]).days) / 45.0)
                                        for o in recent])
                    recency45 = float(np.dot(weights, [o["regulationMinutes"] for o in recent])
                                      / max(weights.sum(), 1e-9))
                    rec_expected = float(np.dot(current_probs, state_means))
                    base_expected = float(np.dot(baseline_probs, state_means))
                    records.append({
                        "pid": pid, "date": row["date"].isoformat(),
                        "actual": row["regulationMinutes"],
                        "expected": rec_expected, "baselineExpected": base_expected,
                        "last5": last5, "prior20": prior20, "recency45": recency45,
                        "baseline20Mean": baseline20, "followup5Mean": followup,
                        "currentProbs": current_probs.tolist(),
                        "baselineProbs": baseline_probs.tolist(),
                        "center": center,
                    })
            log_emit = form._weighted_log_emissions([row], hmm, center)[0]
            emit = np.exp(log_emit - log_emit.max())
            post = current_probs * emit
            total = post.sum()
            states_after.append(post / total if total > 0 else current_probs)
            history.append(row)
    if records:
        probs = _role_persistence_probs(records, hmm, sample_n_sim)
        for record, p in zip(records, probs):
            record["pPersist"] = None if not np.isfinite(p) else round(float(p), 5)
    return records


def role_metrics(records):
    def mae(key):
        values = [abs(r[key] - r["actual"]) for r in records if r.get(key) is not None]
        return round(float(np.mean(values)), 4) if values else None
    methods = {
        "formHmm": mae("expected"),
        "last5": mae("last5"),
        "prior20": mae("prior20"),
        "recency45": mae("recency45"),
    }
    persistence = [r for r in records if r.get("followup5Mean") is not None
                   and r.get("baseline20Mean") is not None and r.get("pPersist") is not None]
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]
    reliability = []
    for low, high in bins:
        subset = [r for r in persistence if low <= r["pPersist"] < high]
        if subset:
            realized = np.mean([r["followup5Mean"] >= r["baseline20Mean"] * ROLE_PERSISTENCE_MULTIPLIER
                                for r in subset])
            reliability.append({
                "predictedBin": [low, min(high, 1.0)],
                "n": len(subset),
                "meanPredicted": round(float(np.mean([r["pPersist"] for r in subset])), 4),
                "realizedPersistence": round(float(realized), 4),
            })
    brier = (round(float(np.mean([
        (r["pPersist"] - float(r["followup5Mean"] >= r["baseline20Mean"] * ROLE_PERSISTENCE_MULTIPLIER)) ** 2
        for r in persistence])), 5) if persistence else None)
    return {
        "targets": len(records),
        "minutesMae": methods,
        "changeTargets": sum(1 for r in records
                             if abs(r["expected"] - r["baselineExpected"]) >= 1.0),
        "persistenceTargets": len(persistence),
        "persistenceBrier": brier,
        "persistenceReliability": reliability,
    }


def collect_alert_records(prepared, start, end, *, histories=None, pace=None,
                          evidence_for=None):
    """Prior-20 vs last-8 role/usage records with next-five-game outcomes.

    Origin-aware mode builds every covariate from rows known strictly before the
    target date; target/follow-up rows are used only as grading labels.
    """
    start, end = _date(start), _date(end)
    records = []
    if evidence_for is not None:
        raw_histories = histories if histories is not None else {}
        raw_pace = pace or {}
        for pid in sorted(raw_histories):
            raw_obs = form.prepare_observations(raw_histories.get(pid, []), raw_pace)
            raw_valid = [o for o in raw_obs
                         if o["played"] and o.get("regulationMinutes") is not None]
            if len(raw_valid) < 34:
                continue
            for idx in range(28, len(raw_valid) - 4):
                target = raw_valid[idx]
                if not (start <= target["date"] <= end):
                    continue
                day_text = target["date"].isoformat()
                evidence_row = evidence_for(day_text)
                prefix_valid = [o for o in _origin_played(evidence_row, pid, day_text)
                                if o.get("regulationMinutes") is not None]
                if len(prefix_valid) < 28:
                    continue
                evidence = prefix_valid[-8:]
                baseline = prefix_valid[-28:-8]
                followup = raw_valid[idx:idx + 5]
                base_reg = float(np.mean([o["regulationMinutes"] for o in baseline]))
                ev_reg = float(np.mean([o["regulationMinutes"] for o in evidence]))
                base_exp = sum(o["exposure"] for o in baseline)
                ev_exp = sum(o["exposure"] for o in evidence)
                base_att = sum(o["counts"]["fga2"] + o["counts"]["fga3"] + .44 * o["counts"]["fta"]
                               for o in baseline)
                ev_att = sum(o["counts"]["fga2"] + o["counts"]["fga3"] + .44 * o["counts"]["fta"]
                             for o in evidence)
                base_usage = base_att / max(base_exp, 1e-9)
                ev_usage = ev_att / max(ev_exp, 1e-9)
                follow_reg = float(np.mean([o["regulationMinutes"] for o in followup]))
                follow_exp = sum(o["exposure"] for o in followup)
                follow_att = sum(o["counts"]["fga2"] + o["counts"]["fga3"] + .44 * o["counts"]["fta"]
                                 for o in followup)
                follow_usage = follow_att / max(follow_exp, 1e-9)
                latest = evidence[-1]
                prefix_all = _origin_played(evidence_row, pid, day_text)
                trade_dates = []
                for before, after in zip(prefix_all, prefix_all[1:]):
                    if before.get("team") != after.get("team"):
                        trade_dates.append(after["date"].isoformat())
                records.append({
                    "pid": pid, "originDate": latest["date"].isoformat(),
                    "targetDate": target["date"].isoformat(),
                    "roleRatio": round(ev_reg / max(base_reg, 1e-9), 5),
                    "usageRatio": round(ev_usage / max(base_usage, 1e-9), 5),
                    "rolePersistent": follow_reg >= base_reg * ROLE_PERSISTENCE_MULTIPLIER,
                    "usagePersistent": follow_usage >= base_usage * USAGE_PERSISTENCE_MULTIPLIER,
                    "followupGames": 5,
                    "latestGame": latest["game"],
                    "latestFg3m": latest["counts"]["fg3m"],
                    "latestOvertime": latest["overtime"],
                    "recentTrade": len({o["team"] for o in evidence}) > 1,
                    "latestTeam": latest["team"],
                    "tradeDatesBefore": trade_dates,
                    **_origin_case_row(evidence_row, pid, day_text, target["raw"]),
                })
        return records
    for pid, played in prepared.items():
        valid = [o for o in played if o.get("regulationMinutes") is not None]
        if len(valid) < 34:
            continue
        for idx in range(28, len(valid) - 4):
            target = valid[idx]
            if not (start <= target["date"] <= end):
                continue
            evidence = valid[idx - 8:idx]
            baseline = valid[idx - 28:idx - 8]
            followup = valid[idx:idx + 5]
            base_reg = float(np.mean([o["regulationMinutes"] for o in baseline]))
            ev_reg = float(np.mean([o["regulationMinutes"] for o in evidence]))
            base_exp = sum(o["exposure"] for o in baseline)
            ev_exp = sum(o["exposure"] for o in evidence)
            base_att = sum(o["counts"]["fga2"] + o["counts"]["fga3"] + .44 * o["counts"]["fta"]
                           for o in baseline)
            ev_att = sum(o["counts"]["fga2"] + o["counts"]["fga3"] + .44 * o["counts"]["fta"]
                         for o in evidence)
            base_usage = base_att / max(base_exp, 1e-9)
            ev_usage = ev_att / max(ev_exp, 1e-9)
            follow_reg = float(np.mean([o["regulationMinutes"] for o in followup]))
            follow_exp = sum(o["exposure"] for o in followup)
            follow_att = sum(o["counts"]["fga2"] + o["counts"]["fga3"] + .44 * o["counts"]["fta"]
                             for o in followup)
            follow_usage = follow_att / max(follow_exp, 1e-9)
            latest = evidence[-1]
            records.append({
                "pid": pid, "originDate": latest["date"].isoformat(),
                "targetDate": target["date"].isoformat(),
                "roleRatio": round(ev_reg / max(base_reg, 1e-9), 5),
                "usageRatio": round(ev_usage / max(base_usage, 1e-9), 5),
                "rolePersistent": follow_reg >= base_reg * ROLE_PERSISTENCE_MULTIPLIER,
                "usagePersistent": follow_usage >= base_usage * USAGE_PERSISTENCE_MULTIPLIER,
                "followupGames": 5,
                "latestGame": latest["game"],
                "latestFg3m": latest["counts"]["fg3m"],
                "latestOvertime": latest["overtime"],
                "recentTrade": len({o["team"] for o in evidence}) > 1,
                "latestTeam": latest["team"],
            })
    return records


def _alert_summary(records, metric, threshold, persistent_key):
    if not records:
        return {}
    alerts = [r for r in records if r[metric] >= threshold]
    persistent_total = sum(r[persistent_key] for r in records)
    correct = sum(r[persistent_key] for r in alerts)
    precision = correct / len(alerts) if alerts else None
    recall = correct / persistent_total if persistent_total else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall > 0 else None)
    return {
        "threshold": threshold,
        "targets": len(records),
        "alerts": len(alerts),
        "persistentAlerts": correct,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "baseRatePersistent": round(persistent_total / len(records), 4),
    }


def tune_alert_threshold(records, metric, persistent_key, candidates):
    best = None
    for threshold in candidates:
        summary = _alert_summary(records, metric, threshold, persistent_key)
        if summary["alerts"] < 25:
            continue
        score = (summary["f1"] or 0, summary["precision"] or 0, summary["alerts"])
        if best is None or score > best[0]:
            best = (score, threshold, summary)
    if best is None:
        threshold = candidates[0]
        return threshold, _alert_summary(records, metric, threshold, persistent_key)
    return best[1], best[2]


def _evidence_team_game_index(evidence):
    cache = evidence.setdefault("_formTeamGameCache", {})
    if not cache:
        team_games = defaultdict(list)
        for rows in (evidence.get("histories") or {}).values():
            for row in rows:
                if row.get("team") is None or row.get("game") is None:
                    continue
                team_games[(str(row.get("team")), str(row["game"]))].append(row)
        team_schedule = defaultdict(list)
        for (team, game), rows in team_games.items():
            team_schedule[team].append(
                (str(rows[0].get("date", "")), game, rows))
        for team in team_schedule:
            team_schedule[team].sort(key=lambda item: (item[0], item[1]))
        cache["teamGames"] = team_games
        cache["teamSchedule"] = team_schedule
    return cache


def _teammate_absence(records, histories, pace, *, evidence_for=None):
    """Flag alert origins where a rotation teammate was a DNP in the latest game."""
    if evidence_for is not None:
        for record in records:
            evidence = evidence_for(record["targetDate"])
            cache = _evidence_team_game_index(evidence)
            team = str(record["latestTeam"])
            latest = str(record["latestGame"])
            rows = cache["teamGames"].get((team, latest))
            if not rows:
                record["teammateAbsence"] = False
                continue
            dnp_teammates = {str(r.get("player")) for r in rows
                             if float(r.get("min", 0) or 0) <= 0}
            if not dnp_teammates:
                record["teammateAbsence"] = False
                continue
            earliest = (date.fromisoformat(record["originDate"])
                        - timedelta(days=21)).isoformat()
            candidates = set()
            for day_text, _game, team_rows in cache["teamSchedule"].get(team, []):
                if record["originDate"] > day_text >= earliest:
                    for r in team_rows:
                        if float(r.get("min", 0) or 0) >= 15:
                            candidates.add(str(r.get("player")))
            record["teammateAbsence"] = bool(candidates & dnp_teammates)
        return
    team_games = defaultdict(list)
    for pid, rows in histories.items():
        for row in rows:
            team_games[(row.get("team"), row["game"])].append(row)
    team_schedule = defaultdict(list)
    for (team, game), rows in team_games.items():
        team_schedule[team].append((rows[0]["date"], game, rows))
    for team in team_schedule:
        team_schedule[team].sort(key=lambda item: (item[0], item[1]))
    for record in records:
        latest = record["latestGame"]
        team = record["latestTeam"]
        target_rows = [rows for d, g, rows in team_schedule.get(team, [])
                       if g == latest]
        if not target_rows:
            record["teammateAbsence"] = False
            continue
        team_rows_on_game = target_rows[0]
        dnp_teammates = {str(r["player"]) for r in team_rows_on_game if r.get("min", 0) <= 0}
        if not dnp_teammates:
            record["teammateAbsence"] = False
            continue
        candidates = set()
        for d, g, rows in team_schedule.get(team, []):
            if d < record["originDate"] and d >= (date.fromisoformat(record["originDate"])
                                                  - timedelta(days=21)).isoformat():
                for r in rows:
                    if r.get("min", 0) >= 15:
                        candidates.add(str(r["player"]))
        record["teammateAbsence"] = bool(candidates & dnp_teammates)


def evaluate_alerts(prepared, histories, pace, blocks, thresholds, *,
                    evidence_for=None):
    out = {}
    all_trade_dates = defaultdict(list)
    if evidence_for is None:
        for pid, rows in histories.items():
            played_rows = [r for r in rows if r.get("min", 0) > 0]
            for before, after in zip(played_rows, played_rows[1:]):
                if before.get("team") != after.get("team"):
                    all_trade_dates[pid].append(_date(after["date"]))
    for block_name, (start, end) in blocks.items():
        records = collect_alert_records(
            prepared, start, end, histories=histories, pace=pace,
            evidence_for=evidence_for)
        if records:
            _teammate_absence(records, histories, pace, evidence_for=evidence_for)
        role = _alert_summary(records, "roleRatio", thresholds["role"], "rolePersistent")
        usage = _alert_summary(records, "usageRatio", thresholds["usage"], "usagePersistent")
        role_alerts = [r for r in records if r["roleRatio"] >= thresholds["role"]]
        usage_alerts = [r for r in records if r["usageRatio"] >= thresholds["usage"]]

        def subset(metric_name, predicate, persistent_key):
            subset_alerts = [r for r in (role_alerts if metric_name == "role" else usage_alerts)
                             if predicate(r)]
            if not subset_alerts:
                return {"alerts": 0, "precision": None}
            return {"alerts": len(subset_alerts),
                    "precision": round(float(np.mean([r[persistent_key] for r in subset_alerts])), 4)}

        if evidence_for is not None:
            def near_trade(r):
                origin = date.fromisoformat(r["originDate"])
                return any(0 <= (origin - date.fromisoformat(day)).days <= 14
                           for day in (r.get("tradeDatesBefore") or []))
            trade_map = defaultdict(set)
            for record in records:
                for day_text in record.get("tradeDatesBefore") or []:
                    trade_map[record["pid"]].add(day_text)
            trades = [(pid, date.fromisoformat(day_text))
                      for pid, days in trade_map.items() for day_text in days
                      if _date(start) <= date.fromisoformat(day_text) <= _date(end)]
        else:
            def near_trade(r):
                origin = date.fromisoformat(r["originDate"])
                return any(0 <= (origin - trade_day).days <= 14
                           for trade_day in all_trade_dates.get(r["pid"], []))
            trades = [(pid, trade_day) for pid, days in all_trade_dates.items()
                      for trade_day in days if _date(start) <= trade_day <= _date(end)]
        trade_lead = []
        for pid, trade_day in trades:
            matching = [r for r in role_alerts if r["pid"] == pid
                        and 0 <= (date.fromisoformat(r["originDate"]) - trade_day).days <= 14]
            if matching:
                trade_lead.extend((date.fromisoformat(r["originDate"]) - trade_day).days
                                  for r in matching[:1])
        out[block_name] = {
            "role": role,
            "usage": usage,
            "roleAfterHotThreeGame": subset("role", lambda r: r["latestFg3m"] >= 5, "rolePersistent"),
            "roleAfterOvertime": subset("role", lambda r: r["latestOvertime"], "rolePersistent"),
            "roleAfterTeammateAbsence": subset("role", lambda r: r.get("teammateAbsence"),
                                               "rolePersistent"),
            "roleAfterRecentTrade": subset("role", near_trade, "rolePersistent"),
            "usageAfterHotThreeGame": subset("usage", lambda r: r["latestFg3m"] >= 5,
                                             "usagePersistent"),
            "usageAfterOvertime": subset("usage", lambda r: r["latestOvertime"], "usagePersistent"),
            "usageAfterTeammateAbsence": subset("usage", lambda r: r.get("teammateAbsence"),
                                                "usagePersistent"),
            "usageAfterRecentTrade": subset("usage", near_trade, "usagePersistent"),
            "tradesInBlock": len(trades),
            "tradesWithRoleAlertWithin14Days": len(trade_lead),
            "medianDaysTradeToAlert": (float(np.median(trade_lead)) if trade_lead else None),
        }
    return out


# ---------------------------------------------------------------------------
# Persistence of updated shooting efficiency


def _normal_cdf(x):
    return .5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _beta_moments(a, b):
    mean = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1))
    return mean, var


def _efficiency_alerts_origin(prepared, blocks, priors_by_block, histories, pace,
                              evidence_for, max_follow_attempts):
    out = {}
    for block_name, (start, end) in blocks.items():
        start, end = _date(start), _date(end)
        priors = priors_by_block.get(block_name)
        gate_probability = form.EFFICIENCY_GATE_PROBABILITY
        if priors is None:
            out[block_name] = {
                "attemptWindows": 0, "gatePassed": 0,
                "gateProbability": gate_probability, "alerts": 0,
                "unavailable": "BLOCK_START_ROLE_PRIORS_UNAVAILABLE",
            }
            continue
        start_day = start.isoformat()
        start_evidence = evidence_for(start_day)
        priors_map = {}
        for pid in histories:
            played = _origin_played(start_evidence, pid, start_day)
            cohort = form.assign_cohort(played, priors)
            priors_map[str(pid)] = (
                form._prior_for(priors, cohort, "rates"),
                form._prior_for(priors, cohort, "conversion"))
        alerts = []
        attempt_windows = 0
        gate_passed = 0
        for pid in sorted(histories):
            raw_obs = form.prepare_observations(histories.get(pid, []), pace or {})
            raw_played = [o for o in raw_obs if o["played"]]
            if len(raw_played) < 9:
                continue
            _, conversion = priors_map[str(pid)]
            for idx in range(8, len(raw_played)):
                target = raw_played[idx]
                if not (start <= target["date"] <= end):
                    continue
                day_text = target["date"].isoformat()
                evidence_origin = evidence_for(day_text)
                prefix = _origin_played(evidence_origin, pid, day_text)
                if len(prefix) < 8:
                    continue
                evidence = prefix[-8:]
                baseline_hist = prefix[:-8]
                for shot in form.SHOT_STATS:
                    attempt_key = "fga2" if shot == "fg2" else "fga3" if shot == "fg3" else "fta"
                    make_key = shot + "m"
                    half_life = form.EFFICIENCY_HALF_LIVES[shot]
                    prior = form._beta_prior(conversion[shot], form.SHOT_PRIOR_ATTEMPTS[shot])
                    gate = form.EFFICIENCY_GATE_ATTEMPTS[shot]
                    ev_attempts = sum(o["counts"].get(attempt_key, 0) for o in evidence)
                    if ev_attempts < gate:
                        continue
                    attempt_windows += 1
                    evidence_start = evidence[0]["date"] if evidence else target["date"]
                    base_post = form.beta_posterior(
                        baseline_hist, shot, prior, half_life, through=evidence_start)
                    cur_post = form.beta_posterior(
                        prefix, shot, prior, half_life, through=target["date"])
                    base_mean, base_var = _beta_moments(*base_post)
                    cur_mean, cur_var = _beta_moments(*cur_post)
                    diff = cur_mean - base_mean
                    se = math.sqrt(base_var + cur_var)
                    if se <= 0:
                        continue
                    p_up = _normal_cdf(diff / se)
                    if max(p_up, 1 - p_up) < gate_probability:
                        continue
                    gate_passed += 1
                    future_attempts = 0
                    future_makes = 0
                    for row in raw_played[idx:]:
                        a_count = row["counts"].get(attempt_key, 0)
                        if future_attempts + a_count > max_follow_attempts:
                            a_count = max_follow_attempts - future_attempts
                        if a_count <= 0:
                            continue
                        share = a_count / max(row["counts"].get(attempt_key, 0), 1)
                        future_attempts += a_count
                        future_makes += row["counts"].get(make_key, 0) * share
                        if future_attempts >= max_follow_attempts:
                            break
                    future_makes = int(round(future_makes))
                    if future_attempts < 30:
                        continue
                    future_rate = future_makes / future_attempts
                    log_base = _bb_logpmf(future_makes, future_attempts, *base_post)
                    log_cur = _bb_logpmf(future_makes, future_attempts, *cur_post)
                    predictive_var = cur_var + cur_mean * (1 - cur_mean) / max(future_attempts, 1)
                    pred_low = cur_mean - NORM_80 * math.sqrt(max(predictive_var, 1e-12))
                    pred_high = cur_mean + NORM_80 * math.sqrt(max(predictive_var, 1e-12))
                    alerts.append({
                        "pid": str(pid), "shot": shot, "date": day_text,
                        "attemptsEvidence": ev_attempts,
                        "baselineRate": round(base_mean, 5),
                        "currentRate": round(cur_mean, 5),
                        "changeDirection": "up" if diff > 0 else "down",
                        "pUp": round(p_up, 5),
                        "futureAttempts": future_attempts,
                        "futureRate": round(future_rate, 5),
                        "directionCorrect": bool((future_rate > base_mean) == (diff > 0)),
                        "logScoreGain": round(log_cur - log_base, 5),
                        "futureRateCovered80": bool(pred_low <= future_rate <= pred_high),
                        **_origin_case_row(evidence_origin, pid, day_text, target["raw"]),
                    })
        n = len(alerts)
        if n:
            high = [a for a in alerts if a["pUp"] >= .5]
            low = [a for a in alerts if a["pUp"] < .5]
            out[block_name] = {
                "attemptWindows": attempt_windows,
                "gatePassed": gate_passed,
                "alerts": n,
                "gateProbability": gate_probability,
                "meanEvidenceAttempts": round(float(np.mean([a["attemptsEvidence"] for a in alerts])), 2),
                "directionAccuracy": round(float(np.mean([a["directionCorrect"] for a in alerts])), 4),
                "meanLogScoreGainVsBaseline": round(float(np.mean([a["logScoreGain"] for a in alerts])), 5),
                "futureRateInterval80Coverage": round(
                    float(np.mean([a["futureRateCovered80"] for a in alerts])), 4),
                "meanFutureAttempts": round(float(np.mean([a["futureAttempts"] for a in alerts])), 2),
                "upAlertDirectionAccuracy": (round(float(np.mean([a["directionCorrect"] for a in high])), 4)
                                             if high else None),
                "downAlertDirectionAccuracy": (round(float(np.mean([a["directionCorrect"] for a in low])), 4)
                                               if low else None),
                "upAlertRealizedRateAboveBaseline": (
                    round(float(np.mean([a["futureRate"] > a["baselineRate"] for a in high])), 4)
                    if high else None),
                "downAlertRealizedRateBelowBaseline": (
                    round(float(np.mean([a["futureRate"] < a["baselineRate"] for a in low])), 4)
                    if low else None),
            }
        else:
            out[block_name] = {"attemptWindows": attempt_windows, "gatePassed": gate_passed,
                               "gateProbability": gate_probability, "alerts": 0}
    return out


def evaluate_efficiency_alerts(prepared, blocks, priors_by_block, max_follow_attempts=100, *,
                               evidence_for=None, histories=None, pace=None):
    if evidence_for is not None:
        return _efficiency_alerts_origin(
            prepared, blocks, priors_by_block, histories or {}, pace or {},
            evidence_for, max_follow_attempts)
    out = {}
    for block_name, (start, end) in blocks.items():
        start, end = _date(start), _date(end)
        priors_map = cohort_map(prepared, start, priors_by_block[block_name])
        alerts = []
        attempt_windows = 0
        gate_passed = 0
        for pid, played in prepared.items():
            if not played:
                continue
            _, conversion = priors_map[pid]
            for shot in form.SHOT_STATS:
                attempt_key = "fga2" if shot == "fg2" else "fga3" if shot == "fg3" else "fta"
                make_key = shot + "m"
                half_life = form.EFFICIENCY_HALF_LIVES[shot]
                prior = form._beta_prior(conversion[shot], form.SHOT_PRIOR_ATTEMPTS[shot])
                gate = form.EFFICIENCY_GATE_ATTEMPTS[shot]
                # Sliding candidate check before computing the slower posteriors.
                for idx in range(8, len(played)):
                    target = played[idx]
                    if not (start <= target["date"] <= end):
                        continue
                    evidence = played[idx - 8:idx]
                    ev_attempts = sum(o["counts"].get(attempt_key, 0) for o in evidence)
                    if ev_attempts < gate:
                        continue
                    attempt_windows += 1
                    baseline_hist = played[:idx - 8]
                    evidence_start = evidence[0]["date"] if evidence else target["date"]
                    base_post = form.beta_posterior(
                        baseline_hist, shot, prior, half_life, through=evidence_start)
                    cur_post = form.beta_posterior(
                        played[:idx], shot, prior, half_life, through=target["date"])
                    base_mean, base_var = _beta_moments(*base_post)
                    cur_mean, cur_var = _beta_moments(*cur_post)
                    diff = cur_mean - base_mean
                    se = math.sqrt(base_var + cur_var)
                    if se <= 0:
                        continue
                    p_up = _normal_cdf(diff / se)
                    if max(p_up, 1 - p_up) < form.EFFICIENCY_GATE_PROBABILITY:
                        continue
                    gate_passed += 1
                    # Follow-up attempts start with the target game and continue
                    # until 100 attempts or the available history ends.
                    future_attempts = 0
                    future_makes = 0
                    for row in played[idx:]:
                        a_count = row["counts"].get(attempt_key, 0)
                        if future_attempts + a_count > max_follow_attempts:
                            a_count = max_follow_attempts - future_attempts
                        if a_count <= 0:
                            continue
                        share = a_count / max(row["counts"].get(attempt_key, 0), 1)
                        future_attempts += a_count
                        future_makes += row["counts"].get(make_key, 0) * share
                        if future_attempts >= max_follow_attempts:
                            break
                    future_makes = int(round(future_makes))
                    if future_attempts < 30:
                        continue
                    future_rate = future_makes / future_attempts
                    log_base = _bb_logpmf(future_makes, future_attempts, *base_post)
                    log_cur = _bb_logpmf(future_makes, future_attempts, *cur_post)
                    predictive_var = cur_var + cur_mean * (1 - cur_mean) / max(future_attempts, 1)
                    pred_low = cur_mean - NORM_80 * math.sqrt(max(predictive_var, 1e-12))
                    pred_high = cur_mean + NORM_80 * math.sqrt(max(predictive_var, 1e-12))
                    alerts.append({
                        "pid": pid, "shot": shot, "date": target["date"].isoformat(),
                        "attemptsEvidence": ev_attempts,
                        "baselineRate": round(base_mean, 5),
                        "currentRate": round(cur_mean, 5),
                        "changeDirection": "up" if diff > 0 else "down",
                        "pUp": round(p_up, 5),
                        "futureAttempts": future_attempts,
                        "futureRate": round(future_rate, 5),
                        "directionCorrect": bool((future_rate > base_mean) == (diff > 0)),
                        "logScoreGain": round(log_cur - log_base, 5),
                        "futureRateCovered80": bool(pred_low <= future_rate <= pred_high),
                    })
        n = len(alerts)
        if n:
            high = [a for a in alerts if a["pUp"] >= .5]
            low = [a for a in alerts if a["pUp"] < .5]
            out[block_name] = {
                "attemptWindows": attempt_windows,
                "gatePassed": gate_passed,
                "alerts": n,
                "gateProbability": form.EFFICIENCY_GATE_PROBABILITY,
                "meanEvidenceAttempts": round(float(np.mean([a["attemptsEvidence"] for a in alerts])), 2),
                "directionAccuracy": round(float(np.mean([a["directionCorrect"] for a in alerts])), 4),
                "meanLogScoreGainVsBaseline": round(float(np.mean([a["logScoreGain"] for a in alerts])), 5),
                "futureRateInterval80Coverage": round(
                    float(np.mean([a["futureRateCovered80"] for a in alerts])), 4),
                "meanFutureAttempts": round(float(np.mean([a["futureAttempts"] for a in alerts])), 2),
                "upAlertDirectionAccuracy": (round(float(np.mean([a["directionCorrect"] for a in high])), 4)
                                             if high else None),
                "downAlertDirectionAccuracy": (round(float(np.mean([a["directionCorrect"] for a in low])), 4)
                                               if low else None),
                "upAlertRealizedRateAboveBaseline": (
                    round(float(np.mean([a["futureRate"] > a["baselineRate"] for a in high])), 4)
                    if high else None),
                "downAlertRealizedRateBelowBaseline": (
                    round(float(np.mean([a["futureRate"] < a["baselineRate"] for a in low])), 4)
                    if low else None),
            }
        else:
            out[block_name] = {"attemptWindows": attempt_windows, "gatePassed": gate_passed,
                               "gateProbability": form.EFFICIENCY_GATE_PROBABILITY, "alerts": 0}
    return out


# ---------------------------------------------------------------------------
# Latest-game surprise calibration


def surprise_calibration(histories, pace, blocks, priors_by_block, weights, sample=100, *,
                         hmm_by_block=None, evidence_for=None):
    out = {}
    for block_name, (start, end) in blocks.items():
        start, end = _date(start), _date(end)
        hmm = None
        if hmm_by_block is not None:
            hmm = hmm_by_block.get(block_name)
        if hmm is None:
            if evidence_for is not None:
                start_evidence = evidence_for(start.isoformat())
                fit_histories = start_evidence.get("histories") or {}
                fit_pace = _origin_pace(start_evidence)
            else:
                fit_histories, fit_pace = histories, pace
            try:
                hmm = form.fit_hmm(fit_histories, start, fit_pace)
            except ValueError:
                hmm = None
        if hmm is None or priors_by_block.get(block_name) is None:
            out[block_name] = {
                "sampledGames": 0,
                "unavailable": "BLOCK_START_ROLE_MODEL_UNAVAILABLE",
                "intervalCoverage": {},
                "minuteTailProbs": {}, "fptsPit": {}, "fptsTailProbs": {},
                "conversionMidTail": {}, "countTailProbs": {},
            }
            continue
        candidates = []
        for pid, rows in histories.items():
            for row in rows:
                day = _date(row["date"])
                if row.get("min", 0) > 0 and start <= day <= end:
                    candidates.append((row["date"], row["game"], pid))
        candidates.sort()
        if len(candidates) > sample:
            picks = np.linspace(0, len(candidates) - 1, sample).round().astype(int)
            targets = [(c[2], c[1], _date(c[0])) for i, c in enumerate(candidates)
                       if i in set(picks)]
        else:
            targets = [(c[2], c[1], _date(c[0])) for c in candidates]
        interval_hits = defaultdict(int)
        interval_total = defaultdict(int)
        minutes_tails = []
        fpts_pit = []
        fpts_tails = []
        conversion_mid = []
        count_tails = []
        for pid, game, day in targets:
            rows = histories[pid]
            cutoff_key = (day.isoformat(), game)
            if evidence_for is not None:
                day_text = day.isoformat()
                evidence = evidence_for(day_text)
                origin_rows = _origin_rows_for(evidence, pid)
                raw_target = next(
                    (r for r in rows
                     if str(r.get("date", ""))[:10] == day_text
                     and str(r.get("game")) == str(game)), None)
                if raw_target is None:
                    continue
                upto = [dict(r) for r in origin_rows
                        if str(r.get("date", ""))[:10] < day_text]
                upto.append(dict(raw_target))
                upto.sort(key=lambda r: (str(r["date"]), str(r["game"])))
                case_pace = _origin_pace(evidence)
                case_weights = {str(k): float(v) for k, v in
                                (evidence.get("scoring") or weights).items()}
                events = replay_origin.events_for_origin(evidence, pid)
            else:
                upto = [r for r in rows if (r["date"], r["game"]) <= cutoff_key]
                case_pace = pace
                case_weights = weights
                events = []
            obs = form.prepare_observations(upto, case_pace)
            played = [o for o in obs if o["played"]]
            if not played:
                continue
            try:
                latest = form._latest_game_surprise(
                    obs, played, pid, {"id": pid}, case_weights, hmm,
                    priors_by_block[block_name], case_pace, as_of=day,
                    events=events, draws=100,
                    basis=form._exposure_basis(played), center=None)
            except Exception:
                continue
            minutes = latest.get("minutes", {})
            if minutes.get("actual") is not None and minutes.get("expectedInterval80"):
                lo, hi = minutes["expectedInterval80"]
                if lo is not None:
                    interval_total["minutes"] += 1
                    interval_hits["minutes"] += int(lo <= minutes["actual"] <= hi)
                    if minutes.get("upperTailProbability") is not None:
                        minutes_tails.append(minutes["upperTailProbability"])
            for stat, info in latest.get("attempts", {}).items():
                if info.get("expectedInterval80"):
                    lo, hi = info["expectedInterval80"]
                    if lo is not None:
                        interval_total["attempts"] += 1
                        interval_hits["attempts"] += int(lo <= info["actual"] <= hi)
            for shot, info in latest.get("conversion", {}).items():
                if info.get("midTailProbability") is not None:
                    conversion_mid.append(info["midTailProbability"])
            for stat, info in latest.get("counts", {}).items():
                if info.get("pAtLeastObserved") is not None:
                    count_tails.append(info["pAtLeastObserved"])
            fpts = latest.get("fpts", {})
            if fpts.get("actual") is not None and fpts.get("expectedInterval80"):
                lo, hi = fpts["expectedInterval80"]
                if lo is not None:
                    interval_total["fpts"] += 1
                    interval_hits["fpts"] += int(lo <= fpts["actual"] <= hi)
                if fpts.get("percentile") is not None:
                    fpts_pit.append(fpts["percentile"])
                if fpts.get("upperTailProbability") is not None:
                    fpts_tails.append(fpts["upperTailProbability"])

        def summary(hits, total):
            return {"n": total, "coverage80": round(hits / total, 4) if total else None}

        out[block_name] = {
            "sampledGames": len(targets),
            "intervalCoverage": {key: summary(interval_hits[key], interval_total[key])
                                 for key in ("minutes", "attempts", "fpts")},
            "minuteTailProbs": {
                "n": len(minutes_tails),
                "fractionAtMost05": round(float(np.mean([p <= .05 for p in minutes_tails])), 4)
                if minutes_tails else None,
                "fractionAtMost20": round(float(np.mean([p <= .20 for p in minutes_tails])), 4)
                if minutes_tails else None,
            },
            "fptsPit": {
                "n": len(fpts_pit),
                "mean": round(float(np.mean(fpts_pit)), 4) if fpts_pit else None,
                "fractionAtMost10": round(float(np.mean([p <= .10 for p in fpts_pit])), 4)
                if fpts_pit else None,
                "fractionAtLeast90": round(float(np.mean([p >= .90 for p in fpts_pit])), 4)
                if fpts_pit else None,
            },
            "fptsTailProbs": {
                "n": len(fpts_tails),
                "fractionAtMost05": round(float(np.mean([p <= .05 for p in fpts_tails])), 4)
                if fpts_tails else None,
                "fractionAtMost20": round(float(np.mean([p <= .20 for p in fpts_tails])), 4)
                if fpts_tails else None,
            },
            "conversionMidTail": {
                "n": len(conversion_mid),
                "mean": round(float(np.mean(conversion_mid)), 4) if conversion_mid else None,
                "fractionAtMost05": round(float(np.mean([p <= .05 for p in conversion_mid])), 4)
                if conversion_mid else None,
                "fractionAtMost10": round(float(np.mean([p <= .10 for p in conversion_mid])), 4)
                if conversion_mid else None,
            },
            "countTailProbs": {
                "n": len(count_tails),
                "fractionAtMost05": round(float(np.mean([p <= .05 for p in count_tails])), 4)
                if count_tails else None,
                "fractionAtMost20": round(float(np.mean([p <= .20 for p in count_tails])), 4)
                if count_tails else None,
            },
        }
    return out


# ---------------------------------------------------------------------------
# Fantasy impact: form scenarios vs current model


def _crps(draws, actual):
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    return float(np.abs(x - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, x) / (n * n))


def distribution_metrics(draws, actual, threshold):
    x = np.asarray(draws, dtype=float)
    q25, q75 = np.quantile(x, [.25, .75])
    q10, q90 = np.quantile(x, [.10, .90])
    beat_prob = float(np.mean(x > threshold))
    return {
        "crps": round(_crps(x, actual), 5),
        "medianMae": round(abs(float(np.median(x)) - actual), 5),
        "iqrCoverage": int(q25 <= actual <= q75),
        "interval80Coverage": int(q10 <= actual <= q90),
        "beatBrier": round((beat_prob - float(actual > threshold)) ** 2, 5),
    }


def _aggregate_metrics(rows, key, default_threshold):
    subset = [r for r in rows if r.get(key) is not None]
    if not subset:
        return {"n": 0}
    metrics = [distribution_metrics(r[key], r["actual"],
                                    r.get("threshold", default_threshold)) for r in subset]
    result = {"n": len(subset)}
    for field in ("crps", "medianMae", "iqrCoverage", "interval80Coverage", "beatBrier"):
        result[field] = round(float(np.mean([m[field] for m in metrics])), 5)
    return result


def _form_scenario_draws(rows_before, pid, team, weights, hmm, priors, pace, upcoming,
                         as_of, scenario_draws=200, interval_draws=250):
    return form.build_form(
        rows_before, {"id": pid, "team": team}, weights, upcoming,
        hmm_params=hmm, role_priors=priors, pace_by_game=pace,
        as_of=as_of, cutoff_date=as_of[:10],
        scenario_draws=scenario_draws, interval_draws=interval_draws,
        capture_draws=True)


def _scoring_row(row):
    row = dict(row)
    if "pts" not in row:
        row["pts"] = (2 * int(row.get("fgm", 0) or 0) + int(row.get("fg3m", 0) or 0)
                      + int(row.get("ftm", 0) or 0))
    return row


def _week_key(date_text, week_map):
    value = week_map.get(str(date_text)[:10])
    if value is not None:
        return str(value)
    day = _date(date_text)
    return (day - timedelta(days=day.weekday())).isoformat()


def _forecast_game(row, team, week_value):
    # Legacy direct-fixture helper retained for tests; origin-path callers use
    # ``_case_game_for_forecast`` with resolver identity only.
    return {
        "id": row["game"], "gameId": row["game"],
        "week": int(week_value) if isinstance(week_value, int) or str(week_value).isdigit() else 0,
        "date": row["date"], "home": team, "away": row.get("opponent"),
        "tipoff": row["date"] + "T00:00:00Z",
    }


def _schedule_game_for(evidence, game_id):
    schedule = evidence.get("schedule") or {}
    for game in schedule.get("games") or []:
        if str(game.get("gameId") or game.get("id")) == str(game_id):
            return game
    return None


def _case_game_for_forecast(evidence, outcome_row, team_id, opponent_id, week_value,
                            target_day, *, identity=None, player_id=None):
    """Build the forecast game object from origin identity only."""
    game_id = str(outcome_row["game"])
    if identity is None:
        pid = player_id if player_id is not None else outcome_row.get(
            "player", outcome_row.get("playerId", ""))
        identity = replay_origin.resolve_origin_identity(
            evidence, player_id=str(pid), game_id=game_id,
            target_date=str(target_day)[:10])
    return replay_origin.forecast_game_from_identity(
        identity, game_id=game_id, target_date=str(target_day)[:10],
        week=week_value)


def _resolve_origin_opponent(identity):
    """Origin-resolved opponent only; target outcome rows never participate."""
    identity = identity if isinstance(identity, dict) else {}
    return identity.get("opponent")


def _resolve_outcome_opponent(evidence, outcome_row, team_id, game_id, *,
                              identity=None, player_id=None):
    """Compatibility wrapper returning only the origin-resolved opponent."""
    if identity is None:
        pid = player_id if player_id is not None else outcome_row.get(
            "player", outcome_row.get("playerId", ""))
        try:
            identity = replay_origin.resolve_origin_identity(
                evidence, player_id=str(pid), game_id=str(game_id),
                target_date=str(outcome_row.get("date", ""))[:10])
        except Exception:
            identity = {}
    return _resolve_origin_opponent(identity)


def _production_trace_summary(trace):
    return {
        "role": trace.get("role"), "closing": trace.get("closing"),
        "context": trace.get("context"), "injury": trace.get("injury"),
        "calibration": trace.get("calibration"),
        "roleModelApplied": trace.get("roleModelApplied"),
        "matchupApplied": trace.get("matchupApplied"),
        "closingApplied": trace.get("closingApplied"),
        "calibrationStatus": trace.get("calibrationStatus"),
        "seed": trace.get("seed"), "seedRule": trace.get("seedRule"),
        "caseId": trace.get("caseId"), "origin": trace.get("origin"),
        "targetDate": trace.get("targetDate"),
        "evidenceAblations": trace.get("evidenceAblations"),
        "approximations": trace.get("approximations"),
        "unavailable": trace.get("unavailable"),
    }


def _summarize_production(rows, *, weekly=False):
    traces = []
    for row in rows:
        item = row.get("productionForecast")
        if weekly:
            traces.extend(item or [])
        elif isinstance(item, dict):
            traces.append(item)
    if not traces:
        return {"cases": 0, "drawCount": None, "seedRule": "deployment_default_player_seed",
                "armLabels": {
                    "currentModel": "production_equivalent_replay",
                    "formPriorRole": "form_experimental_ablation",
                    "formCurrentRole": "form_experimental_ablation",
                    "formUpdatedEfficiency": "form_experimental_ablation",
                    "rawQuarterModel": "legacy_raw_quarter_ablation_diagnostic_only",
                }}
    def count(predicate):
        return sum(1 for t in traces if predicate(t))
    role_counts = defaultdict(int)
    closing_counts = defaultdict(int)
    context_counts = defaultdict(int)
    calibration_counts = defaultdict(int)
    for t in traces:
        role_counts[str(t.get("role"))] += 1
        closing_counts[str(t.get("closing"))] += 1
        context_counts[str(t.get("context"))] += 1
        cal = t.get("calibration")
        cal_name = (cal.get("status") if isinstance(cal, dict) else str(cal))
        calibration_counts[str(cal_name)] += 1
    return {
        "cases": len(rows),
        "forecastInstances": len(traces),
        "roleApplied": count(lambda t: t.get("role") == "applied"),
        "closingApplied": count(lambda t: t.get("closingApplied")),
        "matchupApplied": count(lambda t: t.get("matchupApplied")),
        "roleStatusCounts": dict(sorted(role_counts.items())),
        "closingStatusCounts": dict(sorted(closing_counts.items())),
        "contextStatusCounts": dict(sorted(context_counts.items())),
        "calibrationStatusCounts": dict(sorted(calibration_counts.items())),
        "seedRule": "deployment_default_player_seed",
        "caseIdRule": "origin|targetDate|playerId|gameId",
        "armLabels": {
            "currentModel": "production_equivalent_replay",
            "formPriorRole": "form_experimental_ablation",
            "formCurrentRole": "form_experimental_ablation",
            "formUpdatedEfficiency": "form_experimental_ablation",
            "rawQuarterModel": "legacy_raw_quarter_ablation_diagnostic_only",
        },
    }


def fantasy_comparison(histories, pace, weights, week_map, blocks, priors_by_block, hmm_by_block,
                       *, prepared=None, sample_games=80, sample_weeks=40, threshold=22.0,
                       scenario_draws=200, interval_draws=250, evidence_for=None,
                       week_map_for=None, profile_cache=None):
    out = {}
    if prepared is None:
        prepared = {}
        for pid, rows in histories.items():
            prepared[pid] = [o for o in form.prepare_observations(rows, pace) if o["played"]]
    if profile_cache is None:
        profile_cache = {}
    prepared_index = {}
    for pid, played in prepared.items():
        prepared_index[pid] = {o["game"]: i for i, o in enumerate(played)}

    def gate_passes(pid, game_id, priors, cutoff_date, day_text=None):
        if priors is None:
            return False
        if evidence_for is not None:
            case_evidence = evidence_for(str(day_text)[:10])
            case_pace = _origin_pace(case_evidence) or pace
            played = _origin_played(case_evidence, pid, str(day_text)[:10])
            played = [o for o in played if o["date"] < _date(day_text)]
        else:
            pi = prepared_index.get(pid, {}).get(game_id)
            if pi is None:
                return False
            played = prepared[pid][:pi]
        if len(played) < 9:
            return False
        start = len(played) - 8
        cohort = form.assign_cohort(played[:start], priors)
        conversion = form._prior_for(priors, cohort, "conversion")
        evidence = played[start:]
        for shot in form.SHOT_STATS:
            attempt_key = "fga2" if shot == "fg2" else "fga3" if shot == "fg3" else "fta"
            attempts = sum(o["counts"].get(attempt_key, 0) for o in evidence)
            if attempts < form.EFFICIENCY_GATE_ATTEMPTS[shot]:
                continue
            prior = form._beta_prior(conversion[shot], form.SHOT_PRIOR_ATTEMPTS[shot])
            half_life = form.EFFICIENCY_HALF_LIVES[shot]
            base_post = form.beta_posterior(
                played[:start], shot, prior, half_life, through=evidence[0]["date"])
            cur_post = form.beta_posterior(played, shot, prior, half_life, through=cutoff_date)
            base_mean, base_var = _beta_moments(*base_post)
            cur_mean, cur_var = _beta_moments(*cur_post)
            diff = cur_mean - base_mean
            se = math.sqrt(base_var + cur_var)
            if se <= 0:
                continue
            p_up = _normal_cdf(diff / se)
            if max(p_up, 1 - p_up) >= form.EFFICIENCY_GATE_PROBABILITY:
                return True
        return False

    # All team games present in the appearance archive, used to ensure a
    # rest-of-week sample covers every game the player's team played.
    team_schedule = defaultdict(lambda: defaultdict(set))
    for pid, rows in histories.items():
        for row in rows:
            team = row.get("team")
            if team is not None:
                team_schedule[str(team)][str(row["date"])].add(row["game"])

    for block_name, (start, end) in blocks.items():
        start_date, end_date = _date(start), _date(end)
        hmm = hmm_by_block.get(block_name)
        priors = priors_by_block.get(block_name)
        game_exclusions = defaultdict(int)
        week_exclusions = defaultdict(int)
        all_targets = []
        for pid, rows in histories.items():
            for i, row in enumerate(rows):
                day = _date(row["date"])
                if row.get("min", 0) > 0 and start_date <= day <= end_date:
                    if evidence_for is not None:
                        day_text = day.isoformat()
                        evidence = evidence_for(day_text)
                        prior_count = len([o for o in _origin_played(evidence, pid, day_text)
                                           if o["date"] < day])
                    else:
                        prior_count = sum(1 for r in rows[:i] if r.get("min", 0) > 0)
                    if prior_count >= 8:
                        all_targets.append((row["date"], row["game"], pid, i))
        all_targets.sort()
        targets = list(all_targets)
        if len(targets) > sample_games:
            picks = np.linspace(0, len(targets) - 1, sample_games).round().astype(int)
            targets = [targets[i] for i in sorted(set(picks))]
        gated_targets = []
        for date_str, game_id, pid, index in all_targets:
            pi = prepared_index.get(pid, {}).get(game_id)
            gate_ok = (gate_passes(pid, game_id, priors, _date(date_str), date_str)
                       if evidence_for is not None
                       else (pi is not None and gate_passes(pid, game_id, priors, _date(date_str))))
            if gate_ok:
                gated_targets.append((date_str, game_id, pid, index))
        gated_candidates_total = len(gated_targets)
        if len(gated_targets) > 80:
            picks = np.linspace(0, len(gated_targets) - 1, 80).round().astype(int)
            gated_targets = [gated_targets[i] for i in sorted(set(picks))]

        def evaluate_game(date_str, game_id, pid, index):
            rows = histories[pid]
            row = rows[index]
            day_text = str(date_str)[:10]
            if evidence_for is not None:
                case_evidence = evidence_for(day_text)
                rows_before = [r for r in _origin_rows_for(case_evidence, pid)
                               if _date(r.get("date")) < _date(day_text)]
                case_weights = {str(k): float(v) for k, v in
                                (case_evidence.get("scoring") or weights).items()}
                identity = replay_origin.resolve_origin_identity(
                    case_evidence, player_id=pid, game_id=str(game_id),
                    target_date=day_text)
                team = identity.get("team")
                team = str(team) if team is not None else None
                if team is None:
                    reasons = list(identity.get("reasons") or ())
                    reason = ("ORIGIN_ROSTER_AMBIGUOUS"
                              if "ORIGIN_ROSTER_AMBIGUOUS" in reasons
                              else (reasons[0] if reasons else "TEAM_UNAVAILABLE"))
                    return None, False, reason
                opponent = _resolve_origin_opponent(identity)
                case_evidence_for_game = case_evidence
            else:
                case_evidence = _fixture_evidence(
                    day_text, rows, pace, weights, hmm, priors)
                rows_before = [r for r in _origin_rows_for(case_evidence, pid)
                               if _date(r.get("date")) < _date(day_text)]
                case_weights = weights
                identity = replay_origin.resolve_origin_identity(
                    case_evidence, player_id=pid, game_id=str(game_id),
                    target_date=day_text)
                team = identity.get("team")
                team = str(team) if team is not None else None
                opponent = _resolve_origin_opponent(identity)
                case_evidence_for_game = case_evidence
            case_pace = _origin_pace(case_evidence)
            case_week_map = week_map_for(day_text) if week_map_for else week_map
            week_value = case_week_map.get(day_text, 0) or 0
            game = _case_game_for_forecast(
                case_evidence_for_game, row, team, opponent, week_value, day_text,
                identity=identity, player_id=pid)
            opponent_id = (replay_origin.resolve_team_id(case_evidence, opponent)
                           if opponent is not None else None)
            pace_value = (case_pace.get((row["game"], team))
                          or case_pace.get((row["game"], str(team))) or 100.0)
            upcoming = [{
                "gameId": row["game"], "date": day_text, "week": game["week"],
                "opponent": opponent_id if opponent_id is not None else opponent,
                "tipoff": game["tipoff"],
                "forecastBasis": "assumes_playing", "availability": None,
                "forecastId": None, "paceFactor": float(pace_value) / 100.0,
            }]
            form_draws = {}
            if hmm is not None and priors is not None:
                try:
                    _, captured = _form_scenario_draws(
                        rows_before, pid, team, case_weights, hmm, priors, case_pace,
                        upcoming, replay_origin.origin_for_day(day_text),
                        scenario_draws=scenario_draws, interval_draws=interval_draws)
                    form_draws = captured.get(row["game"]) or {}
                except Exception:
                    form_draws = {}
            player_obj = (replay_origin.forecast_player_from_identity(identity, pid)
                          if identity is not None
                          else {"id": str(pid), "team": team, "nbaTeamId": team})
            seed = replay_origin.deployment_seed(pid)
            trace = {}
            internal = {}
            try:
                result = replay_origin.production_forecast(
                    case_evidence, player_id=pid, game=game, team=team,
                    opponent=opponent_id, player=player_obj, target_date=day_text,
                    n=scenario_draws, seed=seed, profile_cache=profile_cache,
                    trace=trace, internal=internal)
            except Exception as error:
                return None, True, f"PRODUCTION_FORECAST_ERROR:{type(error).__name__}"
            if (result.get("forecastBasis") != "assumes_playing"
                    or not result.get("_draws")):
                return None, False, result.get("forecastBasis") or "FORECAST_UNAVAILABLE"
            current_draws = list(result.get("_draws"))
            raw_draws = None
            try:
                profile = make_profile(rows_before, team, _date(day_text))
                if profile is not None:
                    raw_result = forecast(
                        player_obj, game, rows_before, case_weights, None,
                        n=scenario_draws, profile=profile, seed=seed)
                    raw_draws = raw_result.get("_draws")
            except Exception:
                raw_draws = None
            if evidence_for is not None:
                grading = replay_origin.resolve_grading_target(
                    case_evidence, row, player_id=pid)
                if not grading.get("usable"):
                    reasons = grading.get("exclusionReasons") or [
                        "TEAM_RESOLUTION_UNAVAILABLE"]
                    return None, False, reasons[0]
            actual = score(_scoring_row(row), case_weights)
            production_meta = _production_trace_summary(trace)
            return {
                "actual": actual, "threshold": threshold,
                "currentModel": current_draws,
                "rawQuarterModel": list(raw_draws) if raw_draws is not None else None,
                "formPriorRole": form_draws.get("priorRoleBaselineConversion"),
                "formCurrentRole": form_draws.get("currentRoleBaselineConversion"),
                "formUpdatedEfficiency": form_draws.get("currentRoleUpdatedEfficiency"),
                "formUpdatedAvailable": form_draws.get("currentRoleUpdatedEfficiency") is not None,
                "formScenarioAvailable": bool(form_draws),
                "caseId": production_meta.get("caseId") or replay_origin.case_id(
                    case_evidence.get("origin") or replay_origin.origin_for_day(day_text),
                    day_text, pid, row["game"]),
                "origin": case_evidence.get("origin") or replay_origin.origin_for_day(day_text),
                "targetDate": day_text,
                "productionForecast": production_meta,
            }, False, None

        game_rows = []
        game_errors = 0
        for target in targets:
            row, error, reason = evaluate_game(*target)
            game_errors += int(bool(error))
            if row is not None:
                game_rows.append(row)
            elif reason:
                game_exclusions[str(reason)] += 1
        gated_rows = []
        gated_errors = 0
        gated_exclusions = defaultdict(int)
        for target in gated_targets:
            row, error, reason = evaluate_game(*target)
            gated_errors += int(bool(error))
            if row is not None:
                gated_rows.append(row)
            elif reason:
                gated_exclusions[str(reason)] += 1
        gated_available = [r for r in gated_rows if r["formUpdatedAvailable"]]
        next_game = {
            "targets": len(game_rows), "errors": game_errors,
            "exclusions": dict(sorted(game_exclusions.items())),
            "threshold": threshold,
            "currentModel": _aggregate_metrics(game_rows, "currentModel", threshold),
            "rawQuarterModelDiagnostic": _aggregate_metrics(
                game_rows, "rawQuarterModel", threshold),
            "formPriorRole": _aggregate_metrics(game_rows, "formPriorRole", threshold),
            "formCurrentRole": _aggregate_metrics(game_rows, "formCurrentRole", threshold),
            "formUpdatedEfficiency": _aggregate_metrics(game_rows, "formUpdatedEfficiency", threshold),
            "updatedEfficiencyAvailable": sum(r["formUpdatedAvailable"] for r in game_rows),
            "production": _summarize_production(game_rows),
            "updatedEfficiencyCases": {
                "description": "Player-games passing the efficiency gate, oversampled separately from the uniform date sample",
                "gateAttempts": form.EFFICIENCY_GATE_ATTEMPTS,
                "gateProbability": form.EFFICIENCY_GATE_PROBABILITY,
                "candidatesPassingApproxGate": gated_candidates_total,
                "sampledCases": len(gated_targets),
                "targets": len(gated_rows), "errors": gated_errors,
                "exclusions": dict(sorted(gated_exclusions.items())),
                "updatedEfficiencyAvailable": len(gated_available),
                "currentModel": _aggregate_metrics(gated_available, "currentModel", threshold),
                "formPriorRole": _aggregate_metrics(gated_available, "formPriorRole", threshold),
                "formCurrentRole": _aggregate_metrics(gated_available, "formCurrentRole", threshold),
                "formUpdatedEfficiency": _aggregate_metrics(gated_available, "formUpdatedEfficiency", threshold),
            },
        }
        subset = [r for r in game_rows if r["formUpdatedAvailable"]]
        next_game["currentModelOnUpdatedSubset"] = _aggregate_metrics(
            subset, "currentModel", threshold)
        next_game["formCurrentRoleOnUpdatedSubset"] = _aggregate_metrics(
            subset, "formCurrentRole", threshold)

        # Rest-of-week: start before a player's first played game in a complete
        # week where the player appeared in every team game.
        weeks_groups = defaultdict(list)
        for pid, rows in histories.items():
            for i, row in enumerate(rows):
                day = _date(row["date"])
                if start_date <= day <= end_date:
                    weeks_groups[(pid, _week_key(row["date"], week_map))].append(i)
        all_week_candidates = []
        for (pid, week), indices in sorted(weeks_groups.items()):
            rows = histories[pid]
            indices = sorted(indices)
            player_rows = [rows[i] for i in indices]
            if any(r.get("min", 0) <= 0 for r in player_rows):
                continue
            played_indices = [i for i in indices if rows[i].get("min", 0) > 0]
            if len(played_indices) < 2:
                continue
            first = rows[played_indices[0]]
            team = str(first.get("team"))
            all_team_games = set()
            for day_text, game_ids in team_schedule.get(team, {}).items():
                if _week_key(day_text, week_map) == week:
                    all_team_games.update(game_ids)
            player_games = {rows[i]["game"] for i in indices}
            if not all_team_games or not all_team_games <= player_games:
                continue
            first_day = _date(rows[played_indices[0]]["date"])
            last_day = _date(rows[played_indices[-1]]["date"])
            if first_day < start_date or last_day > end_date:
                continue
            if len({rows[i].get("team") for i in played_indices}) > 1:
                continue
            all_week_candidates.append((str(first["date"]), pid, week, played_indices))
        all_week_candidates.sort(key=lambda item: (item[0], item[1], str(item[2])))
        week_candidates = list(all_week_candidates)
        if len(week_candidates) > sample_weeks:
            picks = np.linspace(0, len(week_candidates) - 1, sample_weeks).round().astype(int)
            week_candidates = [week_candidates[i] for i in sorted(set(picks))]
        gated_week_candidates = []
        for first_date_text, pid, week, indices in all_week_candidates:
            rows = histories[pid]
            first_game = rows[indices[0]]["game"]
            gate_ok = (gate_passes(pid, first_game, priors, _date(first_date_text), first_date_text)
                       if evidence_for is not None
                       else gate_passes(pid, first_game, priors, _date(first_date_text)))
            if gate_ok:
                gated_week_candidates.append((first_date_text, pid, week, indices))
        gated_week_candidates_total = len(gated_week_candidates)
        if len(gated_week_candidates) > 40:
            picks = np.linspace(0, len(gated_week_candidates) - 1, 40).round().astype(int)
            gated_week_candidates = [gated_week_candidates[i] for i in sorted(set(picks))]

        def evaluate_week(_first_date_text, pid, week, indices):
            rows = histories[pid]
            games = [rows[j] for j in indices]
            first = games[0]
            first_day = str(first["date"])[:10]
            case_weights = weights
            case_week_map = week_map_for(first_day) if week_map_for else week_map
            if case_week_map and first_day in case_week_map:
                week = case_week_map.get(first_day)
            week_identities = {}
            if evidence_for is not None:
                first_evidence = evidence_for(first_day)
                rows_before = [r for r in _origin_rows_for(first_evidence, pid)
                               if _date(r.get("date")) < _date(first_day)]
                case_weights = {str(k): float(v) for k, v in
                                (first_evidence.get("scoring") or weights).items()}
                identity_first = replay_origin.resolve_origin_identity(
                    first_evidence, player_id=pid,
                    game_id=str(first["game"]), target_date=first_day)
                team = identity_first.get("team")
                if team is None:
                    reasons = list(identity_first.get("reasons") or ())
                    reason = ("ORIGIN_ROSTER_AMBIGUOUS"
                              if "ORIGIN_ROSTER_AMBIGUOUS" in reasons
                              else (reasons[0] if reasons else "TEAM_UNAVAILABLE"))
                    return None, False, reason
                team = str(team)
                for game_row in games:
                    game_key = str(game_row["game"])
                    game_day = str(game_row["date"])[:10]
                    game_identity = replay_origin.resolve_origin_identity(
                        first_evidence, player_id=pid, game_id=game_key,
                        target_date=game_day)
                    game_team = game_identity.get("team")
                    if game_team is None:
                        reasons = list(game_identity.get("reasons") or ())
                        return None, False, (reasons[0] if reasons
                                             else "TEAM_UNAVAILABLE")
                    if str(game_team) != team:
                        return None, False, "TEAM_CHANGED_OR_ROSTER_UNAVAILABLE"
                    week_identities[game_key] = game_identity
            else:
                first_evidence = _fixture_evidence(
                    first_day, rows, pace, weights, hmm, priors)
                rows_before = [r for r in _origin_rows_for(first_evidence, pid)
                               if _date(r.get("date")) < _date(first_day)]
                identity_first = replay_origin.resolve_origin_identity(
                    first_evidence, player_id=pid,
                    game_id=str(first["game"]), target_date=first_day)
                team = identity_first.get("team")
                team = str(team) if team is not None else None
                for game_row in games:
                    game_day = str(game_row["date"])[:10]
                    game_identity = replay_origin.resolve_origin_identity(
                        first_evidence, player_id=pid,
                        game_id=str(game_row["game"]), target_date=game_day)
                    if team is not None and str(game_identity.get("team")) != team:
                        return None, False, "TEAM_CHANGED_OR_ROSTER_UNAVAILABLE"
                    week_identities[str(game_row["game"])] = game_identity
            if sum(1 for r in rows_before if r.get("min", 0) > 0) < 8:
                return None, False, "INSUFFICIENT_ORIGIN_HISTORY"
            case_pace = _origin_pace(first_evidence)
            upcoming = []
            game_specs = []
            for row in games:
                game_day = str(row["date"])[:10]
                identity = week_identities.get(str(row["game"])) or identity_first
                opponent = _resolve_origin_opponent(identity)
                opponent_id = (replay_origin.resolve_team_id(first_evidence, opponent)
                               if opponent is not None else None)
                game = _case_game_for_forecast(
                    first_evidence, row, team, opponent, week, game_day,
                    identity=identity, player_id=pid)
                pace_value = (case_pace.get((row["game"], team))
                              or case_pace.get((row["game"], str(team))) or 100.0)
                upcoming.append({
                    "gameId": row["game"], "date": game_day, "week": week,
                    "opponent": opponent_id if opponent_id is not None else opponent,
                    "tipoff": game["tipoff"],
                    "forecastBasis": "assumes_playing", "availability": None,
                    "forecastId": None, "paceFactor": float(pace_value) / 100.0,
                })
                game_specs.append((row, game, opponent_id, game_day, identity))
            form_draws = {}
            if hmm is not None and priors is not None:
                try:
                    _, captured = _form_scenario_draws(
                        rows_before, pid, team, case_weights, hmm, priors, case_pace,
                        upcoming, replay_origin.origin_for_day(first_day),
                        scenario_draws=scenario_draws, interval_draws=interval_draws)
                    form_draws = captured or {}
                except Exception:
                    form_draws = {}
            scenario_sums = {}
            for scenario_name in ("priorRoleBaselineConversion", "currentRoleBaselineConversion",
                                  "currentRoleUpdatedEfficiency"):
                draws = []
                for row in games:
                    game_draw = (form_draws.get(row["game"]) or {}).get(scenario_name)
                    if game_draw is None:
                        draws = None
                        break
                    draws.append(game_draw)
                scenario_sums[scenario_name] = (
                    np.sum(draws, axis=0) if draws is not None and len(draws) else None)
            seed = replay_origin.deployment_seed(pid)
            current_games = []
            production_traces = []
            for row, game, opponent_id, game_day, identity in game_specs:
                player_obj = replay_origin.forecast_player_from_identity(identity, pid)
                trace = {}
                internal = {}
                try:
                    result = replay_origin.production_forecast(
                        first_evidence, player_id=pid, game=game, team=team,
                        opponent=opponent_id, player=player_obj,
                        target_date=game_day, n=scenario_draws, seed=seed,
                        profile_cache=profile_cache, trace=trace, internal=internal)
                except Exception as error:
                    return None, True, f"PRODUCTION_FORECAST_ERROR:{type(error).__name__}"
                draws = result.get("_draws")
                if (result.get("forecastBasis") != "assumes_playing"
                        or not draws):
                    return None, False, result.get("forecastBasis") or "FORECAST_UNAVAILABLE"
                # Match the existing week Lock-In assumption: independent draw
                # order per game, and no shared residual dependence across dates.
                perm_seed = int(hashlib.sha256(str(row["game"]).encode()).hexdigest()[:16], 16)
                current_games.append(np.random.default_rng(perm_seed).permutation(list(draws)))
                meta = _production_trace_summary(trace)
                meta["targetDate"] = game_day
                meta["firstGameOrigin"] = first_evidence.get("origin") or replay_origin.origin_for_day(first_day)
                production_traces.append(meta)
            if evidence_for is not None:
                for row in games:
                    grading = replay_origin.resolve_grading_target(
                        first_evidence, row, player_id=pid)
                    if not grading.get("usable"):
                        reasons = grading.get("exclusionReasons") or [
                            "TEAM_RESOLUTION_UNAVAILABLE"]
                        return None, False, reasons[0]
            actual = sum(score(_scoring_row(row), case_weights) for row in games)
            return {
                "actual": actual, "threshold": threshold * len(games), "games": len(games),
                "currentModel": np.sum(current_games, axis=0),
                "rawQuarterModel": None,
                "formPriorRole": scenario_sums.get("priorRoleBaselineConversion"),
                "formCurrentRole": scenario_sums.get("currentRoleBaselineConversion"),
                "formUpdatedEfficiency": scenario_sums.get("currentRoleUpdatedEfficiency"),
                "formUpdatedAvailable": scenario_sums.get("currentRoleUpdatedEfficiency") is not None,
                "formScenarioAvailable": bool(form_draws),
                "productionForecast": production_traces,
                "caseId": (production_traces[0].get("caseId")
                           if production_traces else replay_origin.case_id(
                               replay_origin.origin_for_day(first_day), first_day, pid, first["game"])),
                "origin": first_evidence.get("origin") or replay_origin.origin_for_day(first_day),
                "targetDate": first_day,
                "week": week,
            }, False, None

        week_rows = []
        week_errors = 0
        for candidate in week_candidates:
            row, error, reason = evaluate_week(*candidate)
            week_errors += int(bool(error))
            if row is not None:
                week_rows.append(row)
            elif reason:
                week_exclusions[str(reason)] += 1
        gated_week_rows = []
        gated_week_errors = 0
        gated_week_exclusions = defaultdict(int)
        for candidate in gated_week_candidates:
            row, error, reason = evaluate_week(*candidate)
            gated_week_errors += int(bool(error))
            if row is not None:
                gated_week_rows.append(row)
            elif reason:
                gated_week_exclusions[str(reason)] += 1
        gated_week_available = [r for r in gated_week_rows if r["formUpdatedAvailable"]]
        rest_of_week = {
            "targets": len(week_rows), "errors": week_errors,
            "exclusions": dict(sorted(week_exclusions.items())),
            "thresholdRule": f"{threshold:g} points per game summed over the sampled player-week",
            "meanGamesPerWeek": (round(float(np.mean([r["games"] for r in week_rows])), 3)
                                 if week_rows else None),
            "currentModel": _aggregate_metrics(week_rows, "currentModel", threshold),
            "formPriorRole": _aggregate_metrics(week_rows, "formPriorRole", threshold),
            "formCurrentRole": _aggregate_metrics(week_rows, "formCurrentRole", threshold),
            "formUpdatedEfficiency": _aggregate_metrics(week_rows, "formUpdatedEfficiency", threshold),
            "updatedEfficiencyAvailable": sum(r["formUpdatedAvailable"] for r in week_rows),
            "production": _summarize_production(week_rows, weekly=True),
            "updatedEfficiencyCases": {
                "description": "Complete player-weeks whose pre-week state passes the efficiency gate, oversampled separately from the uniform week sample",
                "candidatesPassingApproxGate": gated_week_candidates_total,
                "sampledCases": len(gated_week_candidates),
                "targets": len(gated_week_rows), "errors": gated_week_errors,
                "exclusions": dict(sorted(gated_week_exclusions.items())),
                "updatedEfficiencyAvailable": len(gated_week_available),
                "meanGamesPerWeek": (round(float(np.mean([r["games"] for r in gated_week_available])), 3)
                                     if gated_week_available else None),
                "currentModel": _aggregate_metrics(gated_week_available, "currentModel", threshold),
                "formPriorRole": _aggregate_metrics(gated_week_available, "formPriorRole", threshold),
                "formCurrentRole": _aggregate_metrics(gated_week_available, "formCurrentRole", threshold),
                "formUpdatedEfficiency": _aggregate_metrics(gated_week_available, "formUpdatedEfficiency", threshold),
            },
        }
        subset = [r for r in week_rows if r["formUpdatedAvailable"]]
        rest_of_week["currentModelOnUpdatedSubset"] = _aggregate_metrics(
            subset, "currentModel", threshold)
        rest_of_week["formCurrentRoleOnUpdatedSubset"] = _aggregate_metrics(
            subset, "formCurrentRole", threshold)
        out[block_name] = {
            "nextGame": next_game,
            "restOfWeek": rest_of_week,
            "provenance": {
                "currentModel": ("production-equivalent replay via "
                                 "replay_origin.production_forecast using the target "
                                 "date's origin evidence, production profile/role-HMM, "
                                 "closing probability, matchup context, origin-known "
                                 "league scoring and eligible calibration artifact or "
                                 "labelled uncalibrated fallback"),
                "currentModelArmLabel": "production_equivalent_replay",
                "rawQuarterModelArmLabel": "legacy_raw_quarter_ablation_diagnostic_only",
                "formArms": ("form scenario ablations using origin-known rows before the "
                             "first game origin, block-start HMM/role priors, origin "
                             "pace/scoring, and origin-known schedule team identity"),
                "restOfWeekOrigin": ("all week games forecast from the first-game-date "
                                     "origin evidence; outcomes used only for grading; "
                                     "independent per-game draw order as in Lock-In "
                                     "comparisons"),
                "caseIdRule": "origin|targetDate|playerId|gameId",
                "seedRule": "deployment_default_player_seed",
                "originRule": "each target date (and week's first date) replayed at "
                              "its chronological origin (date 12:00 UTC)",
                "strictPointInTime": True,
            },
        }
    return out


# ---------------------------------------------------------------------------
# Entry point


def run_validation(db, *, splits=None, sample_scale=1.0, tune=True, verbose=False,
                   league=None, season=None, roster=None):
    splits = splits or SPLITS
    histories, pace, weights, week_map = load_data(
        db, league=league, season=season, roster=roster)
    index = replay_origin.EvidenceIndex(db)
    raw_evidence_cache = {}
    evidence_cache = {}
    origin_meta = {}
    blocks = {
        "confirmation": (splits["confirmationStart"], splits["confirmationEnd"]),
        "holdout": (splits["holdoutStart"], splits["holdoutEnd"]),
    }
    split_starts = {
        "tune": splits.get("tuneStart"),
        **{name: start for name, (start, _end) in blocks.items()},
    }
    split_ranges = [
        ("tune", splits.get("tuneStart"), splits.get("tuneEnd")),
        ("confirmation", splits.get("confirmationStart"), splits.get("confirmationEnd")),
        ("holdout", splits.get("holdoutStart"), splits.get("holdoutEnd")),
    ]

    def block_for_day(day_text):
        day_text = str(day_text)[:10]
        for name, start, end in split_ranges:
            if start and end and str(start)[:10] <= day_text <= str(end)[:10]:
                return name
        if (splits.get("burnInStart") and splits.get("burnInEnd")
                and str(splits["burnInStart"])[:10] <= day_text
                <= str(splits["burnInEnd"])[:10]):
            return "tune"
        for name in ("confirmation", "holdout"):
            start = split_starts.get(name)
            if start and day_text < str(start)[:10]:
                return name
        return "holdout"

    def raw_evidence_for(day_text):
        day_text = str(day_text)[:10]
        if day_text in raw_evidence_cache:
            return raw_evidence_cache[day_text]
        origin = replay_origin.origin_for_day(day_text)
        evidence = index.evidence(
            origin, target_date=day_text, policy="strict",
            fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=MODEL_VERSION,
            calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True,
            include_injuries=True, include_schedule=True,
            league=league, season=season, roster=roster)
        raw_evidence_cache[day_text] = evidence
        return evidence

    block_model_cache = {}

    def block_prefit(block_name):
        if block_name in block_model_cache:
            return block_model_cache[block_name]
        start = split_starts.get(block_name)
        if not start:
            block_model_cache[block_name] = None
            return None
        start_text = str(start)[:10]
        block_evidence = raw_evidence_for(start_text)
        origin = replay_origin.origin_for_day(start_text)
        try:
            fitted = index.fit_prefix_models(
                block_evidence["histories"], block_evidence.get("teamHistory"),
                block_evidence.get("paceByGame") or {},
                block_evidence.get("knownDateBound"),
                include_hmm=True, include_priors=True, include_closing=True)
        except Exception as error:
            fitted = {"hmm": None, "rolePriors": None, "closing": None,
                      "provenance": {},
                      "unavailable": [{
                          "evidence": "block_prefix_models",
                          "reason": f"MODEL_FIT_FAILED:{type(error).__name__}"}]}
        fit_cutoff = block_evidence.get("knownDateBound")
        fit_cutoff_text = ((replay_origin._date(fit_cutoff) - timedelta(days=1)).isoformat()
                           if fit_cutoff else None)
        for item in (fitted.get("provenance") or {}).values():
            item["fitMode"] = "retrospective_block_start_prefix_fit"
            item["blockOrigin"] = origin
            item["blockStart"] = start_text
            if fit_cutoff_text is not None:
                item["fitCutoff"] = fit_cutoff_text
        block_model_cache[block_name] = fitted
        return fitted

    def evidence_for(day_text):
        day_text = str(day_text)[:10]
        if day_text in evidence_cache:
            return evidence_cache[day_text]
        evidence = raw_evidence_for(day_text)
        block_name = block_for_day(day_text)
        prefit = block_prefit(block_name)
        try:
            replay_origin.attach_production_models(
                index, evidence, fit_models=False, prefit=prefit,
                fit_mode="retrospective_block_start_prefix_fit")
        except Exception as error:
            evidence.setdefault("unavailable", []).append({
                "evidence": "model_artifacts",
                "reason": f"MODEL_FIT_FAILED:{type(error).__name__}"})
        if prefit:
            for item in prefit.get("unavailable") or []:
                reason = item.get("reason")
                if reason and not any(isinstance(u, dict) and u.get("reason") == reason
                                      for u in (evidence.get("unavailable") or [])):
                    evidence.setdefault("unavailable", []).append(dict(item))
        origin = replay_origin.origin_for_day(day_text)
        model_prov = {}
        for kind, item in (evidence.get("modelProvenance") or {}).items():
            if isinstance(item, dict):
                model_prov[kind] = {
                    "fitMode": item.get("fitMode"),
                    "fitCutoff": item.get("fitCutoff"),
                    "blockOrigin": item.get("blockOrigin"),
                    "blockStart": item.get("blockStart"),
                    "strictProspective": item.get("strictProspective"),
                    "approximationLabels": item.get("approximationLabels") or [],
                }
        scoring_provenance_meta = (evidence.get("scoringProvenance")
                                   if isinstance(evidence.get("scoringProvenance"), dict)
                                   else {})
        origin_meta[day_text] = {
            "origin": origin,
            "block": block_name,
            "knownDateBound": evidence.get("knownDateBound"),
            "scoringVersion": evidence.get("scoringVersion"),
            "scoringSource": scoring_provenance_meta.get("source"),
            "scoringProvenance": scoring_provenance_meta,
            "evidenceScope": evidence.get("evidenceScope"),
            "calibrationStatus": ((evidence.get("calibration") or {}).get("source")
                                  if isinstance(evidence.get("calibration"), dict)
                                  else "unavailable"),
            "modelProvenance": model_prov,
            "approximations": list(evidence.get("approximations") or []),
            "unavailable": list(evidence.get("unavailable") or []),
            "scheduleStrictProspective": (evidence.get("schedule") or {}).get(
                "strictProspective"),
        }
        evidence_cache[day_text] = evidence
        return evidence

    def week_map_for(day_text):
        origin = replay_origin.origin_for_day(day_text)
        resolved = index.resolve_weeks_at(
            origin, league=league, season=season, roster=roster)
        return dict(resolved.get("weekByDate") or {})

    prepared = prepare_played(histories, pace)
    block_evidences = {
        name: raw_evidence_for(start) for name, (start, _end) in blocks.items()
    }
    holdout_weights = {str(k): float(v) for k, v in
                       (block_evidences["holdout"].get("scoring") or weights).items()}
    played_rows = [o for v in prepared.values() for o in v]
    report = {
        "formVersion": form.FORM_VERSION,
        "hmmVersion": form.HMM_VERSION,
        "cohortVersion": form.COHORT_VERSION,
        "currentModelVersion": MODEL_VERSION,
        "splits": splits,
        "frozenSplitProvenance": {
            "splitSource": "predeclared constant SPLITS (frozen before validation)",
            "splits": dict(splits),
            "metricNames": ["crps", "medianMae", "iqrCoverage",
                            "interval80Coverage", "beatBrier"],
        },
        "scoringWeights": holdout_weights,
        "scoringWeightsByBlock": {
            name: {str(k): float(v) for k, v in
                   (ev.get("scoring") or {}).items()}
            for name, ev in block_evidences.items()
        },
        "methodology": {
            "evidenceWindowPlayedGames": form.EVIDENCE_GAMES,
            "baselineWindowPlayedGames": form.BASELINE_GAMES,
            "roleHmm": ("3 ordered states (reduced, typical, expanded) fitted on per-player-centred "
                        "log regulation minutes; transitions are fitted per played appearance and "
                        "propagated by elapsed calendar days; very short games have tempered emission "
                        "weight; DNPs and games without regulation minutes are skipped; starts are "
                        "reported separately and are not emissions; documented role events with "
                        "knownFrom <= cutoff blend with the propagated prior"),
            "rateUpdates": "discounted Gamma-Poisson on pace-adjusted exposure or verified on-court possessions; per-stat elapsed-day half-lives",
            "efficiencyUpdates": "discounted Beta-Binomial by shot type; slow discounted Gamma-Poisson production rates for counts",
            "efficiencyGate": {
                "attempts": form.EFFICIENCY_GATE_ATTEMPTS,
                "directionProbability": form.EFFICIENCY_GATE_PROBABILITY,
            },
            "halfLives": {
                "rateHalfLivesDays": form.RATE_HALF_LIVES,
                "efficiencyHalfLivesDays": form.EFFICIENCY_HALF_LIVES,
                "slowCountHalfLivesDays": form.SLOW_COUNT_HALF_LIVES,
            },
            "ratingModels": {
                "last5": "Gamma/Beta posterior using the last five played games with the same role prior pseudo-exposure",
                "prior20": "same using the last twenty played games before the target",
                "recency45": "same using elapsed-day 45-day exponential weights over the prior 45 played games",
                "form": "online per-stat discounted update using all prior played history",
            },
            "latestGameSurprise": ("pregame role state propagated by elapsed days to the game date; "
                                   "event notes filtered to knownFrom <= start of the game date; "
                                   "attempts conditional on pregame role, conversion exact Beta-Binomial "
                                   "conditional on actual attempts, counts Negative-Binomial conditional "
                                   "on actual exposure"),
            "simulation": {
                "scenarioDraws": 200,
                "intervalDraws": 250,
                "roleStatePropagation": ("elapsed-day transition from last appearance to each target "
                                         "game date; known events active on target blend with prior"),
                "commonContext": "same role/pace/overtime draws across before/after scenarios; league scoring applied per draw",
                "currentModelBaseline": (f"production-equivalent replay via replay_origin.production_forecast "
                                         f"(n=200, version {MODEL_VERSION}) using each target date's origin "
                                         "evidence, production profile/role-HMM, closing probability, matchup "
                                         "context, origin-known league scoring and eligible calibration artifact "
                                         "or labelled uncalibrated fallback; week totals forecast from the "
                                         "first-game-date origin and use independent per-game draw order as in "
                                         "Lock-In comparisons"),
            },
        },
        "limitations": list(form.LIMITATIONS) + [
            "NO_DATED_COACH_OR_LINEUP_EVENTS",
            "NO_HISTORICAL_STATUS_ZERO_CONDITIONING",
            "NO_ARCHIVED_INJURY_STATUS_IN_REPLAY",
            "RETROSPECTIVE_BLOCK_START_PREFIX_FIT_MODELS",
        ],
        "data": {
            "players": len(histories),
            "rawAppearances": sum(len(v) for v in histories.values()),
            "playedAppearances": len(played_rows),
            "playedWithRegulationMinutes": sum(1 for o in played_rows if o.get("regulationMinutes") is not None),
            "through": max((o["date"] for o in played_rows), default=None),
        },
    }
    if tune:
        if verbose:
            print("Tuning half-lives on development block...", flush=True)
        # Development tuning uses the tune-block start origin for priors and
        # cohort assignment, and a tune-block end origin (day after tuneEnd,
        # 12:00 UTC) for within-block rolling updates: later-knowledge
        # revisions of tune-block rows are excluded; within-block row updates
        # are a labelled frozen-development-block approximation.
        tune_start_evidence = raw_evidence_for(splits["tuneStart"])
        tune_start_prepared = prepare_played(
            tune_start_evidence["histories"],
            tune_start_evidence.get("paceByGame") or {})
        tune_after_day = (_date(splits["tuneEnd"]) + timedelta(days=1)).isoformat()
        tune_end_evidence = index.evidence(
            replay_origin.origin_for_day(tune_after_day), target_date=None,
            policy="strict", fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=MODEL_VERSION,
            calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True,
            include_injuries=True, include_schedule=True,
            league=league, season=season, roster=roster)
        tuning_histories = tune_end_evidence.get("histories") or {}
        tuning_pace = tune_end_evidence.get("paceByGame") or {}
        tuning_prepared = prepare_played(tuning_histories, tuning_pace)
        # Cohort priors use the cutoff-snapshot rows for every player in the
        # tune block; players first seen after tuneStart get an empty prefix
        # (league prior) rather than pre-cutoff rows revised later.
        tuning_cohort_prepared = {
            pid: tune_start_prepared.get(pid, []) for pid in tuning_prepared}
        tuning = tune_half_lives(
            tuning_prepared, splits, tuning_histories, tuning_pace,
            prior_histories=tune_start_evidence["histories"],
            prior_pace=tune_start_evidence.get("paceByGame") or {},
            cohort_prepared=tuning_cohort_prepared,
            provenance={
                "originRule": ("tune-block start origin for priors/cohorts; "
                               "day-after-tuneEnd origin for tune-block rows"),
                "tuneStartOrigin": replay_origin.origin_for_day(splits["tuneStart"]),
                "tuneRowsKnownAtOrigin": replay_origin.origin_for_day(tune_after_day),
                "approximation": "TUNING_DEVELOPMENT_BLOCK_FROZEN_AT_TUNE_END_APPROXIMATION",
                "knownFromApproximation": "legacy rows without known_from use strict date cutoff",
            })
        report["tuning"] = tuning
        if verbose:
            print("Tuned half-lives:", json.dumps(
                {k: tuning[k] for k in ("rateHalfLivesDays", "efficiencyHalfLivesDays",
                                        "slowCountHalfLivesDays")}, indent=1), flush=True)
    else:
        report["halfLivesUsed"] = {
            "rateHalfLivesDays": form.RATE_HALF_LIVES,
            "efficiencyHalfLivesDays": form.EFFICIENCY_HALF_LIVES,
            "slowCountHalfLivesDays": form.SLOW_COUNT_HALF_LIVES,
        }
    # Fit one pooled HMM/cohort prior per evaluation block strictly before block start.
    priors_by_block = {}
    hmm_by_block = {}
    for block_name, (start, _) in blocks.items():
        if verbose:
            print(f"Fitting block-start parameters for {block_name}...", flush=True)
        cutoff = _date(start)
        block_evidence = block_evidences[block_name]
        block_histories = block_evidence.get("histories") or {}
        block_pace = block_evidence.get("paceByGame") or pace
        fitted_block = block_prefit(block_name) or {}
        priors_by_block[block_name] = fitted_block.get("rolePriors")
        hmm_by_block[block_name] = fitted_block.get("hmm")
        if priors_by_block[block_name] is None:
            priors_by_block[block_name] = form.fit_role_priors(
                block_histories, cutoff, block_pace)
        if hmm_by_block[block_name] is None:
            hmm_by_block[block_name] = form.fit_hmm(
                block_histories, cutoff, block_pace)
    if verbose:
        print("Rolling rate model comparison...", flush=True)
    report["rateLogScores"] = evaluate_rate_models(
        prepared, blocks, histories, pace, priors_by_block,
        evidence_for=evidence_for)
    if verbose:
        print("Role replay and persistence calibration...", flush=True)
    report["role"] = {}
    role_records_by_block = {}
    for block_name, (start, end) in blocks.items():
        records = replay_role(
            prepared, start, end, hmm_by_block[block_name],
            priors_by_block[block_name], evidence_for=evidence_for,
            histories=histories)
        role_records_by_block[block_name] = records
        report["role"][block_name] = role_metrics(records)
    if verbose:
        print("Tuning and evaluating persistence alerts...", flush=True)
    dev_records = collect_alert_records(
        prepared, splits["tuneStart"], splits["tuneEnd"],
        histories=histories, pace=pace, evidence_for=evidence_for)
    role_threshold, role_dev = tune_alert_threshold(
        dev_records, "roleRatio", "rolePersistent", (1.10, 1.12, 1.15, 1.18, 1.20, 1.25, 1.30))
    usage_threshold, usage_dev = tune_alert_threshold(
        dev_records, "usageRatio", "usagePersistent", (1.10, 1.15, 1.20, 1.25, 1.30, 1.35))
    thresholds = {"role": role_threshold, "usage": usage_threshold}
    report["persistence"] = {
        "definitions": {
            "roleAlert": "last-8 mean regulation minutes / prior-20-before-evidence mean",
            "usageAlert": "last-8 (FGA + 0.44*FTA) per pace-adjusted exposure / prior-20",
            "rolePersistence": f"next-five played mean regulation minutes >= baseline * {ROLE_PERSISTENCE_MULTIPLIER}",
            "usagePersistence": f"next-five played usage >= baseline * {USAGE_PERSISTENCE_MULTIPLIER}",
            "efficiencyGate": (f"evidence attempts >= per-shot threshold and posterior direction "
                               f"probability >= {form.EFFICIENCY_GATE_PROBABILITY}"),
        },
        "thresholds": thresholds,
        "development": {"role": role_dev, "usage": usage_dev},
        "blocks": evaluate_alerts(
            prepared, histories, pace, blocks, thresholds,
            evidence_for=evidence_for),
    }
    if verbose:
        print("Evaluating updated-efficiency persistence...", flush=True)
    report["efficiencyAlerts"] = evaluate_efficiency_alerts(
        prepared, blocks, priors_by_block, evidence_for=evidence_for,
        histories=histories, pace=pace)
    if verbose:
        print("Evaluating latest-game surprise calibration...", flush=True)
    report["surpriseCalibration"] = surprise_calibration(
        histories, pace, blocks, priors_by_block, weights,
        sample=max(40, int(100 * sample_scale)),
        hmm_by_block=hmm_by_block, evidence_for=evidence_for)
    if verbose:
        print("Comparing fantasy distributions against the current model...", flush=True)
    report["fantasyImpact"] = fantasy_comparison(
        histories, pace, weights, week_map, blocks, priors_by_block, hmm_by_block,
        prepared=prepared,
        sample_games=max(30, int(80 * sample_scale)),
        sample_weeks=max(20, int(40 * sample_scale)),
        threshold=22.0,
        evidence_for=evidence_for, week_map_for=week_map_for,
        profile_cache={})
    report["provenance"] = {
        "builderVersion": replay_origin.ORIGIN_VERSION,
        "entryPoint": "form_validation.run_validation",
        "originRule": "each target date replayed at its chronological origin "
                      "(date 12:00 UTC); block-start priors/HMM fitted on "
                      "origin-known histories strictly before block start",
        "knownFromApproximation": "legacy rows without known_from use strict "
                                  "date cutoff and are labelled",
        "splitsFrozen": dict(splits),
        "blockStartOrigins": {
            name: replay_origin.origin_for_day(start)
            for name, (start, _end) in blocks.items()
        },
        "blockFitCutoffs": {
            name: {
                kind: item.get("fitCutoff")
                for kind, item in ((block_model_cache.get(name) or {}).get("provenance") or {}).items()
                if isinstance(item, dict)
            }
            for name in blocks
        },
        "blockModelProvenance": {
            name: {
                kind: {key: value for key, value in item.items() if key != "selection"}
                for kind, item in ((block_model_cache.get(name) or {}).get("provenance") or {}).items()
                if isinstance(item, dict)
            }
            for name in blocks
        },
        "sectionStatus": {
            "fantasyImpact": "origin-aware per-target evidence, team/opponent "
                             "identity, origin scoring and week map; currentModel "
                             "is production-equivalent replay; form arms remain "
                             "experimental ablations; raw quarter model exposed only "
                             "as a labelled diagnostic",
            "role/rateLogScores/persistence/efficiencyAlerts/surpriseCalibration":
                "per-target origin-known rows strictly before each target date for "
                "features, block-start priors/HMM fitted on origin-known histories "
                "before block start, outcomes used only for grading; tuning block "
                "frozen at tuneEnd origin (labelled approximation)",
        },
        "approximations": sorted({
            label for meta in origin_meta.values()
            for label in (meta.get("approximations") or [])
        } | {
            "TUNING_DEVELOPMENT_BLOCK_FROZEN_AT_TUNE_END_APPROXIMATION"
            if tune else "HALF_LIVES_FROZEN_CONSTANTS",
            "RETROSPECTIVE_BLOCK_START_PREFIX_FIT_MODELS",
        }),
        "unavailable": sorted({
            str(item.get("reason") if isinstance(item, dict) else item)
            for meta in origin_meta.values()
            for item in (meta.get("unavailable") or [])
        }),
        "perDate": origin_meta,
    }
    report["limitations"] = list(report.get("limitations") or []) + [
        "TUNING_DEVELOPMENT_BLOCK_FROZEN_AT_TUNE_END_APPROXIMATION",
        "ORIGIN_KNOWN_NO_ARCHIVED_CALIBRATION_FALLBACK_LABELLED",
    ]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=service.DEFAULT_DB)
    parser.add_argument("--output", type=Path, help="Write JSON report to this path")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="Do not retune half-lives; report the constants in form.py")
    parser.add_argument("--sample-scale", type=float, default=1.0)
    parser.add_argument("--league", help="Scoped league ID")
    parser.add_argument("--season", help="Scoped season label")
    parser.add_argument("--roster", help="Optional scoped roster id")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    db = service.connect(args.db)
    try:
        with db:
            report = run_validation(db, sample_scale=args.sample_scale,
                                    tune=not args.skip_tuning,
                                    verbose=not args.quiet, league=args.league,
                                    season=args.season, roster=args.roster)
    finally:
        try:
            db.close()
        except Exception:
            pass
    text = json.dumps(report, indent=2, default=str)
    if args.output:
        args.output.write_text(text)
        print(f"Wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
