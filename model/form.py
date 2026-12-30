"""Role and form state for player lookup.

The model separates fast moving playing time and opportunity rates from slow
shooting efficiency and persistent count production. All updates are
exposure-weighted and use only information available at the forecast cutoff.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import numpy as np

from .model import ALIASES, BONUSES, score, scoring_terms, quantiles

FORM_VERSION = "role-form-1.2.0"
HMM_VERSION = "role-hmm-4"
COHORT_VERSION = "role-cohorts-1"
SCENARIO_DRAWS = 1000
INTERVAL_DRAWS = 3000
EVIDENCE_GAMES = 8
BASELINE_GAMES = 20

RATE_STATS = ("fga2", "fga3", "fta", "ast", "oreb", "dreb", "stl", "blk",
              "tov", "pf", "tf", "ff")
CORE_RATE_STATS = ("fga2", "fga3", "fta", "ast", "oreb", "dreb", "stl", "blk")
AUX_RATE_STATS = ("tov", "pf", "tf", "ff")
SHOT_STATS = ("fg2", "fg3", "ft")
COUNT_EFF_STATS = ("ast", "oreb", "dreb", "stl", "blk")

# Elapsed-day half-lives selected on rolling next-game log scores over the
# 2026-01-01..2026-04-30 development block by ``form_validation.py``. The
# selection used only earlier data for role priors; the confirmation and
# holdout blocks are never used to choose these values.
RATE_HALF_LIVES = {
    "fga2": 180.0, "fga3": 600.0, "fta": 30.0, "ast": 60.0, "oreb": 180.0,
    "dreb": 600.0, "stl": 120.0, "blk": 600.0, "tov": 60.0, "pf": 120.0,
    "tf": 90.0, "ff": 5.0,
}
EFFICIENCY_HALF_LIVES = {"fg2": 3000.0, "fg3": 120.0, "ft": 3000.0}
SLOW_COUNT_HALF_LIVES = {"ast": 90.0, "oreb": 600.0, "dreb": 1200.0,
                         "stl": 240.0, "blk": 1200.0}
# Starting designation changes faster than minutes or skill. It is estimated
# separately and only acts as a mild similarity weight on historical games.
START_HALF_LIFE = 18.0
TYPICAL_GAME_GAP_DAYS = 2.5
SHORT_GAME_RELIABILITY_FLOOR = .35
EVENT_PRIOR_BLEND = .5

RATE_PRIOR_EXPOSURE = {
    "fga2": 150.0, "fga3": 120.0, "fta": 100.0, "ast": 120.0, "oreb": 120.0,
    "dreb": 120.0, "stl": 220.0, "blk": 220.0, "tov": 120.0, "pf": 120.0,
    "tf": 500.0, "ff": 500.0,
}
SHOT_PRIOR_ATTEMPTS = {"fg2": 200.0, "fg3": 120.0, "ft": 100.0}
SLOW_COUNT_PRIOR_EXPOSURE = {"ast": 180.0, "oreb": 180.0, "dreb": 180.0,
                             "stl": 320.0, "blk": 320.0}

# An updated-efficiency scenario is only shown when a shot type has enough
# recent attempts and the posterior probability of a change in the stated
# direction is at least 80%. The change interval stays a central 80% interval
# for display; a central interval excludes zero only at ~90% one-sided
# confidence, which never activated on validation data.
EFFICIENCY_GATE_ATTEMPTS = {"fg2": 80, "fg3": 60, "ft": 40}
EFFICIENCY_GATE_PROBABILITY = 0.80

THIN_EVIDENCE_GAMES = 5
THIN_RATE_EXPOSURE = 100.0
THIN_SHOT_ATTEMPTS = {"fg2": 20, "fg3": 15, "ft": 10}

LIMITATIONS = [
    "NO_VERIFIED_ON_COURT_POSSESSIONS",
    "NO_SHOT_QUALITY_OR_LOCATION",
    "NO_VERIFIED_ASSIST_OR_REBOUND_CHANCES",
    "OPPONENT_DEFENSE_NOT_ADJUSTED",
]


def _r(value, digits=5):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def _interval(values, probs=(.10, .50, .90)):
    if values is None or not len(values):
        return None
    q = np.quantile(values, probs)
    return [_r(x) for x in q]


def _seed(*parts):
    text = ":".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _known_by(known, as_of):
    """Whether an event's publication time is no later than the cutoff.

    ``knownFrom`` is a timestamp and is compared at full precision so a note
    published later on the same day stays hidden from an earlier forecast.
    A date-only cutoff covers that whole day, preserving the existing API for
    callers that pass a calendar date.
    """
    if not known:
        # A documented role change is unusable without its publication time.
        return False
    if not as_of:
        return True
    if isinstance(known, datetime):
        known_dt = known
    else:
        text = str(known)
        if len(text) <= 10:
            known_dt = datetime.fromisoformat(text[:10])
        else:
            known_dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if isinstance(as_of, datetime):
        as_of_dt = as_of
    else:
        text = str(as_of)
        if len(text) <= 10:
            as_of_dt = datetime.fromisoformat(text[:10]).replace(hour=23, minute=59, second=59,
                                                                  microsecond=999999)
        else:
            as_of_dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if known_dt.tzinfo is None:
        known_dt = known_dt.replace(tzinfo=timezone.utc)
    if as_of_dt.tzinfo is None:
        as_of_dt = as_of_dt.replace(tzinfo=timezone.utc)
    return known_dt.astimezone(timezone.utc) <= as_of_dt.astimezone(timezone.utc)


def _event_known(event, as_of):
    """Availability-aware event check using resolved role-event metadata."""
    if isinstance(event, dict) and (
            event.get("availableFrom") or event.get("available_from")
            or event.get("provenanceStatus") or event.get("evidenceQuality")):
        from . import role_events as role_event_store
        return role_event_store.event_is_available(event, as_of)
    return _known_by(event.get("knownFrom") if isinstance(event, dict)
                     else None, as_of)


def _pace(row, pace_by_game=None):
    if pace_by_game:
        value = pace_by_game.get((row.get("game"), row.get("team")))
        if value is None:
            value = pace_by_game.get((row.get("game"), str(row.get("team"))))
        if value:
            return float(value) / 100.0, True
    return 1.0, False


def regulation_minutes(row):
    """Regulation minutes from the first four quarter cells, including zeros."""
    quarters = row.get("quarter")
    if not quarters or len(quarters) < 4:
        return None
    value = sum(float(q.get("seconds", 0)) for q in quarters[:4]) / 60.0
    return value if value > 0 else None


def overtime(row):
    quarters = row.get("quarter")
    if not quarters:
        return False
    return any(float(q.get("seconds", 0)) > 0 for q in quarters[4:])


def _counts(row):
    fga = int(row.get("fga", 0) or 0)
    fgm = int(row.get("fgm", 0) or 0)
    fg3a = int(row.get("fg3a", 0) or 0)
    fg3m = int(row.get("fg3m", 0) or 0)
    return {
        "fga2": max(0, fga - fg3a), "fga3": max(0, fg3a), "fta": int(row.get("fta", 0) or 0),
        "fg2m": max(0, fgm - fg3m), "fg3m": max(0, fg3m), "ftm": int(row.get("ftm", 0) or 0),
        "ast": int(row.get("ast", 0) or 0), "oreb": int(row.get("oreb", 0) or 0),
        "dreb": int(row.get("dreb", 0) or 0), "stl": int(row.get("stl", 0) or 0),
        "blk": int(row.get("blk", 0) or 0), "tov": int(row.get("tov", 0) or 0),
        "pf": int(row.get("pf", 0) or 0), "tf": int(row.get("tf", 0) or 0),
        "ff": int(row.get("ff", 0) or 0),
    }


def prepare_observations(rows, pace_by_game=None, cutoff=None, strict_before=None):
    """Normalize played and DNP rows for state estimation."""
    limit = _date(cutoff) if cutoff else None
    before = _date(strict_before) if strict_before else None
    output = []
    for row in sorted(rows, key=lambda r: (r["date"], r["game"])):
        day = _date(row["date"])
        if limit and day > limit:
            continue
        if before and day >= before:
            continue
        minutes = float(row.get("min", 0) or 0)
        if minutes <= 0:
            output.append({"date": day, "dateStr": row["date"], "game": row["game"], "played": False})
            continue
        counts = _counts(row)
        pace_factor, pace_known = _pace(row, pace_by_game)
        verified_poss = (row.get("possessionsVerified") is True
                         and row.get("onCourtPossessions") is not None
                         and float(row.get("onCourtPossessions") or 0) > 0)
        exposure = (float(row["onCourtPossessions"]) if verified_poss
                    else minutes * (pace_factor if pace_known else 1.0))
        reg = regulation_minutes(row)
        output.append({
            "date": day, "dateStr": row["date"], "game": row["game"], "played": True,
            "team": row.get("team"), "opponent": row.get("opponent"),
            "minutes": minutes, "regulationMinutes": reg,
            "starter": row.get("starter") if isinstance(row.get("starter"), bool) else None,
            "overtime": overtime(row), "paceFactor": pace_factor if pace_known else 1.0,
            "paceKnown": pace_known, "verifiedPossessions": verified_poss,
            "exposure": exposure, "counts": counts, "raw": row,
        })
    return output


def _exposure_basis(played):
    if not played:
        return "minutes"
    if all(o.get("verifiedPossessions") for o in played):
        return "per_possession"
    if any(o.get("paceKnown") for o in played):
        return "minutes_pace_adjusted"
    return "minutes"


# ---------------------------------------------------------------------------
# Hidden Markov model for playing time


def _hmm_sequences(histories, cutoff, pace_by_game=None):
    """Played appearances with regulation minutes, in player order."""
    sequences = []
    for pid in sorted(histories):
        obs = prepare_observations(histories[pid], pace_by_game, strict_before=cutoff)
        seq = [o for o in obs if o["played"] and o["regulationMinutes"]]
        if seq:
            sequences.append((pid, seq))
    return sequences


def _player_center(seq, params, shrink=4.0):
    """Player-specific log-minute centre, shrunk to the league default."""
    default = float(params.get("defaultCenter", math.log(28.0)))
    logs = [math.log(max(o["regulationMinutes"], .5)) for o in seq if o.get("regulationMinutes")]
    if not logs:
        return default
    n = len(logs)
    return (n * float(np.median(logs)) + shrink * default) / (n + shrink)


def _log_emissions(seq, params, center):
    """Minutes emissions relative to the player's own role baseline.

    Starts are reported as evidence and can anchor state changes, but are not
    used as an emission here: doing so collapses the upper two states into
    interchangeable "starter" and "bench" clusters rather than minutes roles.
    """
    x = np.array([math.log(max(o["regulationMinutes"], .5)) for o in seq])
    z = (x - center)[:, None]
    mu = np.asarray(params["mu"])[None, :]
    sigma = np.asarray(params["sigma"])[None, :]
    return -.5 * ((z - mu) / sigma) ** 2 - np.log(sigma) - .5 * math.log(2 * math.pi)


def _observation_reliability(seq, center):
    """Temper a game's state evidence when its minutes are unusually short.

    A four-minute game still carries some evidence, but a single blowout or
    foul-shortened appearance cannot move the role posterior as far as a full
    game. Repeated short games accumulate and can still establish a new state.
    """
    baseline = max(math.exp(float(center)), 4.0)
    return np.asarray([
        float(np.clip(o.get("regulationMinutes", baseline) / baseline,
                      SHORT_GAME_RELIABILITY_FLOOR, 1.0))
        for o in seq
    ])


def _weighted_log_emissions(seq, params, center):
    log_emit = _log_emissions(seq, params, center)
    weights = _observation_reliability(seq, center)
    return log_emit * weights[:, None]


def _daily_transition(transition, typical_gap=TYPICAL_GAME_GAP_DAYS):
    """Convert a per-appearance transition matrix to a per-elapsed-day one.

    A first-order scaling of the off-diagonal flow preserves row sums and
    positivity without relying on an unstable eigendecomposition. With the
    fitted per-appearance matrices the transitions are small enough that this
    is an accurate daily step and remains conservative on long gaps.
    """
    matrix = np.asarray(transition, dtype=float)
    gap = max(float(typical_gap), 1.0)
    daily = np.eye(len(matrix)) + (matrix - np.eye(len(matrix))) / gap
    daily = np.clip(daily, 0.0, 1.0)
    return _normalize_rows(daily)


def _matrix_power(matrix, power):
    """Integer matrix power used for elapsed-day state propagation."""
    result = np.eye(len(matrix))
    base = np.asarray(matrix, dtype=float)
    steps = max(0, int(power))
    while steps:
        if steps & 1:
            result = result @ base
        base = base @ base
        steps >>= 1
    return result


def _transition_for_gap(params, previous_date, current_date):
    daily = params.get("transitionDaily")
    if daily is None or previous_date is None or current_date is None:
        return np.asarray(params["transition"], dtype=float)
    gap = max(1, (current_date - previous_date).days)
    return _matrix_power(np.asarray(daily, dtype=float), gap)


def _forward_backward(seq, params, center):
    log_emit = _log_emissions(seq, params, center)
    emit = np.exp(log_emit - log_emit.max(axis=1, keepdims=True))
    n = len(seq)
    states = emit.shape[1]
    trans = np.asarray(params["transition"])
    init = np.asarray(params["initial"])
    alpha = np.zeros((n, states))
    scales = np.zeros(n)
    a = init * emit[0]
    s = a.sum()
    scales[0] = s
    alpha[0] = a / s
    for t in range(1, n):
        a = (alpha[t - 1] @ trans) * emit[t]
        s = a.sum()
        scales[t] = s
        alpha[t] = a / s
    beta = np.ones((n, states))
    xi_sum = np.zeros((states, states))
    for t in range(n - 2, -1, -1):
        b = trans @ (emit[t + 1] * beta[t + 1])
        beta[t] = b / scales[t + 1]
        xi = ((alpha[t][:, None] * trans) * (emit[t + 1] * beta[t + 1])[None, :]
              / scales[t + 1])
        xi_sum += xi
    gamma = alpha * beta
    gamma = gamma / gamma.sum(axis=1, keepdims=True)
    loglik = float(np.log(scales).sum() + log_emit.max(axis=1).sum())
    return gamma, xi_sum, loglik, alpha


def _normalize_rows(matrix):
    return matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1e-12)


def _sort_states(params):
    order = np.argsort(params["mu"])
    return {
        "initial": np.asarray(params["initial"])[order],
        "transition": np.asarray(params["transition"])[np.ix_(order, order)],
        "mu": np.asarray(params["mu"])[order],
        "sigma": np.asarray(params["sigma"])[order],
        "defaultCenter": params.get("defaultCenter"),
    }


HMM_MU_PRIOR = np.array([-.35, 0.0, .20])
HMM_SIGMA_PRIOR = np.array([.42, .17, .20])
HMM_PRIOR_WEIGHT = 4000.0


def fit_hmm(histories, cutoff, pace_by_game=None, max_iter=25, tol=1e-4):
    """Fit the pooled three-state minutes HMM on data before cutoff (exclusive).

    Minutes are centred on each player's own median log-minute level. Hidden
    states describe reduced, typical, and expanded roles relative to that
    player. State means and scales are shrunk toward sensible priors so a
    lopsided training sample cannot collapse two states together or force an
    implausible expansion multiplier.
    """
    sequences = _hmm_sequences(histories, cutoff, pace_by_game)
    sequences = [(pid, seq) for pid, seq in sequences if len(seq) >= 5]
    if not sequences:
        raise ValueError("No played games with verified regulation minutes for the role model")
    all_x = np.array([o["regulationMinutes"] for _, seq in sequences for o in seq])
    log_all = np.log(np.maximum(all_x, .5))
    default_center = float(np.median(log_all))
    params = {
        "initial": np.array([.15, .60, .25]),
        "transition": np.array([[.90, .08, .02], [.03, .94, .03], [.015, .085, .90]]),
        "mu": HMM_MU_PRIOR.copy(),
        "sigma": HMM_SIGMA_PRIOR.copy(),
        "defaultCenter": default_center,
    }
    centers = {pid: _player_center(seq, params, shrink=4.0) for pid, seq in sequences}
    previous = -math.inf
    for _ in range(max_iter):
        init_sum = np.zeros(3)
        trans_sum = np.zeros((3, 3))
        mu_num = np.zeros(3)
        mu_den = np.zeros(3)
        second = np.zeros(3)
        loglik = 0.0
        gammas = []
        for pid, seq in sequences:
            center = centers[pid]
            gamma, xi_sum, ll, _ = _forward_backward(seq, params, center)
            loglik += ll
            init_sum += gamma[0]
            trans_sum += xi_sum
            x = np.log(np.maximum([o["regulationMinutes"] for o in seq], .5)) - center
            weights = gamma.sum(axis=0)
            mu_num += (gamma * x[:, None]).sum(axis=0)
            mu_den += weights
            gammas.append((gamma, x))
        mu = (mu_num + HMM_PRIOR_WEIGHT * HMM_MU_PRIOR) / (mu_den + HMM_PRIOR_WEIGHT)
        for gamma, x in gammas:
            second += (gamma * (x[:, None] - mu[None, :]) ** 2).sum(axis=0)
        var = ((second + HMM_PRIOR_WEIGHT * HMM_SIGMA_PRIOR ** 2)
               / (mu_den + HMM_PRIOR_WEIGHT))
        sigma = np.sqrt(np.clip(var, .10 ** 2, .60 ** 2))
        new = {
            "initial": init_sum + .3,
            "transition": trans_sum + .5 * np.ones((3, 3)),
            "mu": mu,
            "sigma": sigma,
            "defaultCenter": default_center,
        }
        new["initial"] /= new["initial"].sum()
        new["transition"] = _normalize_rows(new["transition"])
        params = _sort_states(new)
        if loglik - previous < tol:
            break
        previous = loglik
    ot_games = [o for _, seq in sequences for o in seq]
    ot_rate = float(np.mean([o["overtime"] for o in ot_games])) if ot_games else .07
    return {
        "version": HMM_VERSION, "states": ["reduced", "typical", "expanded"],
        "initial": [_r(x, 8) for x in params["initial"]],
        "transition": [[_r(x, 8) for x in row] for row in params["transition"]],
        "transitionDaily": [[_r(x, 8) for x in row]
                            for row in _daily_transition(params["transition"])],
        "typicalGapDays": TYPICAL_GAME_GAP_DAYS,
        "mu": [_r(x, 8) for x in params["mu"]],
        "sigma": [_r(x, 8) for x in params["sigma"]],
        "defaultCenter": _r(default_center, 8), "overtimeRate": _r(ot_rate, 5),
        "trainingPlayers": len(sequences), "trainingGames": len(ot_games),
        "through": (cutoff.isoformat() if isinstance(cutoff, date) else str(cutoff)),
    }


def _anchor_prior(event_type):
    return {
        "starter": [.04, .36, .60],
        "bench": [.20, .68, .12],
        "minutes_cap": [.78, .21, .01],
        "minutes_restriction": [.78, .21, .01],
        "trade": [.25, .55, .20],
        "coach_change": [.25, .55, .20],
        "teammate_absence": [.12, .68, .20],
        "teammate_return": [.28, .60, .12],
    }.get(event_type, [.20, .60, .20])


def _anchors_by_observation(seq, events, as_of=None):
    """Dated role events, never visible before their ``knownFrom`` time.

    An event with ``endDate`` applies through that appearance; otherwise it
    affects the first appearance on or after its effective date. Multiple
    active events are averaged so one note cannot override all other evidence.
    """
    anchors = defaultdict(list)
    if not events:
        return {}
    for event in events:
        if not event.get("effectiveDate"):
            continue
        if not _event_known(event, as_of):
            continue
        effective = _date(event["effectiveDate"])
        end = _date(event["endDate"]) if event.get("endDate") else None
        prior = np.asarray(_anchor_prior(event.get("type")), dtype=float)
        applied = False
        for index, obs in enumerate(seq):
            day = obs["date"]
            if day >= effective and (end is None or day <= end):
                anchors[index].append(prior)
                applied = True
                if end is None:
                    break
        if not applied and end is not None:
            # A still-open absence/cap affects the next appearance after the
            # last observed game, which the predictive step handles upstream.
            continue
    return {index: _normalize_rows(np.sum(rows, axis=0)[None, :])[0]
            for index, rows in anchors.items()}


def filter_hmm(seq, params, events=None, as_of=None, center=None):
    """Filtered state probabilities after each valid observation.

    Transitions use elapsed calendar days when a daily matrix is available,
    and event notes blend with the propagated prior rather than replacing it.
    """
    if not seq:
        return []
    if center is None:
        center = _player_center(seq, params)
    init = np.asarray(params["initial"], dtype=float)
    trans = np.asarray(params["transition"], dtype=float)
    anchors = _anchors_by_observation(seq, events, as_of)
    log_emit = _weighted_log_emissions(seq, params, center)
    emit = np.exp(log_emit - log_emit.max(axis=1, keepdims=True))
    alpha = np.zeros((len(seq), 3))
    for t in range(len(seq)):
        if t == 0:
            prior = init
        else:
            prior = alpha[t - 1] @ _transition_for_gap(params, seq[t - 1]["date"], seq[t]["date"])
        if t in anchors:
            anchor = np.asarray(anchors[t], dtype=float)
            prior = (1.0 - EVENT_PRIOR_BLEND) * prior + EVENT_PRIOR_BLEND * anchor
            prior = prior / max(prior.sum(), 1e-12)
        value = prior * emit[t]
        total = value.sum()
        alpha[t] = value / total if total > 0 else prior
    return alpha


def _viterbi(seq, params, events=None, as_of=None, center=None):
    if not seq:
        return []
    if center is None:
        center = _player_center(seq, params)
    init = np.asarray(params["initial"], dtype=float)
    trans = np.asarray(params["transition"], dtype=float)
    anchors = _anchors_by_observation(seq, events, as_of)
    emit = np.exp(_weighted_log_emissions(seq, params, center) -
                  _weighted_log_emissions(seq, params, center).max(axis=1, keepdims=True))
    n = len(seq)
    score_matrix = np.zeros((n, 3))
    back = np.zeros((n, 3), dtype=int)
    score_matrix[0] = np.log(np.maximum(init * emit[0], 1e-300))
    for t in range(1, n):
        trans_t = _transition_for_gap(params, seq[t - 1]["date"], seq[t]["date"])
        candidates = score_matrix[t - 1][:, None] + np.log(np.maximum(trans_t, 1e-300))
        back[t] = np.argmax(candidates, axis=0)
        if t in anchors:
            anchor = np.asarray(anchors[t], dtype=float)
            candidates = np.log(np.maximum(anchor, 1e-300))[None, :] * np.ones((3, 1))
            back[t] = np.arange(3)
        score_matrix[t] = candidates.max(axis=0) + np.log(np.maximum(emit[t], 1e-300))
    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(score_matrix[-1]))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return [int(x) for x in path]


def _state_mean_minutes(params, center):
    if isinstance(center, dict):
        center = center.get("center", params.get("defaultCenter", math.log(28.0)))
    mu = np.asarray(params["mu"])
    sigma = np.asarray(params["sigma"])
    return np.clip(np.exp(center + mu + .5 * sigma ** 2), .5, 48.0)


def role_minutes_samples(probabilities, params, n, rng, center=None):
    if center is None:
        center = float(params.get("defaultCenter", math.log(28.0)))
    states = _state_draws(probabilities, n, rng)
    mu = np.asarray(params["mu"])[states] + center
    sigma = np.asarray(params["sigma"])[states]
    return np.clip(np.exp(rng.normal(mu, sigma)), .5, 48.0)


def _state_draws(probabilities, n, rng):
    probs = np.asarray(probabilities, dtype=float)
    probs = probs / probs.sum()
    return np.searchsorted(np.cumsum(probs), rng.random(n), side="right").clip(0, 2)


def _role_change_interval(baseline_probs, current_probs, params, center, n=INTERVAL_DRAWS):
    rng = np.random.default_rng(_seed("role-change", json.dumps([list(baseline_probs), list(current_probs), center])))
    u = rng.random(n)
    means = _state_mean_minutes(params, center)
    base = np.searchsorted(np.cumsum(baseline_probs), u, side="right").clip(0, 2)
    cur = np.searchsorted(np.cumsum(current_probs), u, side="right").clip(0, 2)
    diff = means[cur] - means[base]
    return {"median": _r(np.median(diff), 2), "interval80": [_r(x, 2) for x in np.quantile(diff, [.10, .90])]}


def _active_events(events, as_of, target_date, *, future_only=False):
    """Return documented events known by the cutoff and active on target date."""
    target = _date(target_date) if target_date else None
    active = []
    for event in events or []:
        if not event.get("effectiveDate"):
            continue
        if not _event_known(event, as_of):
            continue
        effective = _date(event["effectiveDate"])
        end = _date(event["endDate"]) if event.get("endDate") else None
        if target and effective > target:
            continue
        if end and target and end < target:
            continue
        if future_only and target and effective < target:
            continue
        active.append(event)
    return sorted(active, key=lambda e: (str(e.get("effectiveDate")), str(e.get("type"))))


def _forward_role_probs(probs, params, from_date, target_date, events=None, as_of=None):
    """Propagate filtered role probabilities forward and apply known events.

    The filtered posterior stops at the last observed appearance. Scenarios
    and latest-game baselines need the role distribution on a later target date,
    so the elapsed-day transition is applied and documented events that become
    active after the last appearance are blended into the prior.
    """
    prior = np.asarray(probs, dtype=float)
    prior = prior / max(prior.sum(), 1e-12)
    if from_date is not None and target_date is not None:
        gap = (_date(target_date) - _date(from_date)).days
        if gap > 0:
            prior = prior @ _transition_for_gap(params, from_date, target_date)
    if events:
        target = _date(target_date) if target_date else None
        last = _date(from_date) if from_date is not None else None
        for event in _active_events(events, as_of, target):
            if not event.get("effectiveDate"):
                continue
            effective = _date(event["effectiveDate"])
            if last is not None and effective <= last:
                continue
            anchor = np.asarray(_anchor_prior(event.get("type")), dtype=float)
            prior = (1.0 - EVENT_PRIOR_BLEND) * prior + EVENT_PRIOR_BLEND * anchor
    return prior / max(prior.sum(), 1e-12)


def _start_probability(played, events, as_of, target_date, half_life=START_HALF_LIFE):
    known = [o for o in played if isinstance(o.get("starter"), bool)]
    target = _date(target_date) if target_date else None
    if not known:
        probability, evidence = .5, 0.0
    else:
        last = target or max(o["date"] for o in known)
        weights = np.asarray([2 ** (-max(0, (last - o["date"]).days) / half_life)
                              for o in known], dtype=float)
        starts = np.asarray([1.0 if o["starter"] else 0.0 for o in known])
        # A weak .5 prior keeps one start or bench designation from being
        # treated as certainty when the player has little history.
        weight = float(weights.sum())
        probability = (float(np.dot(weights, starts)) + 1.0) / (weight + 2.0)
        evidence = weight
    applied = []
    for event in _active_events(events, as_of, target_date):
        if event.get("type") == "starter":
            probability = (1 - EVENT_PRIOR_BLEND) * probability + EVENT_PRIOR_BLEND
            applied.append(event.get("type"))
        elif event.get("type") == "bench":
            probability = (1 - EVENT_PRIOR_BLEND) * probability
            applied.append(event.get("type"))
    return {"probability": _r(probability, 5), "halfLifeDays": half_life,
            "effectiveAppearances": _r(evidence, 3), "appliedEvents": applied}


def role_forecast_context(rows, player, *, as_of, hmm_params, cutoff_date=None,
                          target_date=None, pace_by_game=None, events=None, draws=600):
    """Point-in-time role state used by the full-game forecast.

    The centre is estimated from the baseline before the recent evidence
    window, so a sustained minutes change is represented as a state change
    rather than absorbed into the player's own reference level.
    """
    cutoff = _date(cutoff_date) if cutoff_date else _date(as_of)
    target = _date(target_date) if target_date else cutoff
    pid = str(player.get("id", player.get("playerId", "")))
    obs = prepare_observations(rows, pace_by_game, cutoff=cutoff)
    played = [o for o in obs if o["played"]]
    valid = [o for o in played if o["regulationMinutes"] is not None]
    if not valid:
        return None
    baseline = valid[:-EVIDENCE_GAMES] if len(valid) > EVIDENCE_GAMES else []
    center_seq = baseline[-BASELINE_GAMES:] if baseline else valid
    center = _player_center(center_seq, hmm_params)
    alpha = filter_hmm(valid, hmm_params, events, as_of, center=center)
    probs = np.asarray(alpha[-1] if len(alpha) else hmm_params.get("initial", [.15, .60, .25]),
                       dtype=float)
    last = valid[-1]["date"]
    prior = _forward_role_probs(probs, hmm_params, last, target, events, as_of)
    active = _active_events(events, as_of, target)
    rng = np.random.default_rng(_seed("forecast-role", pid, as_of, target.isoformat()))
    predictive = role_minutes_samples(prior, hmm_params, draws, rng, center)
    states = list(hmm_params.get("states", ["reduced", "typical", "expanded"]))
    start = _start_probability(played, events, as_of, target)
    applied = [{"type": e.get("type"), "effectiveDate": e.get("effectiveDate"),
                "endDate": e.get("endDate"), "knownFrom": e.get("knownFrom")}
               for e in active]
    return {
        "version": FORM_VERSION, "hmmVersion": hmm_params.get("version", HMM_VERSION),
        "asOf": str(as_of), "targetDate": target.isoformat(),
        "basis": "regulation_minutes", "decayClock": "elapsed_calendar_days",
        "stateNames": states,
        "stateProbabilities": [_r(p, 5) for p in prior],
        "stateMu": [_r(x, 6) for x in hmm_params["mu"]],
        "stateSigma": [_r(x, 6) for x in hmm_params["sigma"]],
        "center": _r(center, 6),
        "expectedMinutes": _r(float(np.dot(prior, _state_mean_minutes(hmm_params, center))), 2),
        "predictiveMinutes": quantiles(predictive),
        "startProbability": start["probability"],
        "startModel": {"halfLifeDays": START_HALF_LIFE,
                       "effectiveAppearances": start["effectiveAppearances"],
                       "appliedEvents": start["appliedEvents"]},
        "evidenceGames": len(valid),
        "appliedEvents": applied,
        "eventPolicy": "knownFrom <= forecast issue time; effectiveDate <= target date; blended with the propagated state",
    }


# ---------------------------------------------------------------------------
# Role priors and catalogues


def _profile_features(played):
    if not played or sum(o["minutes"] for o in played) <= 0:
        return None
    minutes = sum(o["minutes"] for o in played)
    exposure = sum(o["exposure"] for o in played)
    return [
        math.log1p(minutes / len(played)),
        (sum(o["counts"]["fga2"] + o["counts"]["fga3"] for o in played) / exposure) * 36.0,
        (sum(o["counts"]["fga3"] for o in played) / exposure) * 36.0,
        (sum(o["counts"]["ast"] for o in played) / exposure) * 36.0,
        (sum(o["counts"]["oreb"] + o["counts"]["dreb"] for o in played) / exposure) * 36.0,
    ]


def _league_rates(played):
    exposure = sum(o["exposure"] for o in played)
    rates = {stat: (sum(o["counts"][stat] for o in played) / exposure if exposure else 0.0)
             for stat in RATE_STATS}
    makes = {stat: sum(o["counts"][stat + "m"] for o in played) for stat in SHOT_STATS}
    attempts = {
        "fg2": sum(o["counts"]["fga2"] for o in played),
        "fg3": sum(o["counts"]["fga3"] for o in played),
        "ft": sum(o["counts"]["fta"] for o in played),
    }
    # ``SHOT_STATS`` names map to attempt fields except for fg3/ft.
    conversion = {key: makes[key] / attempts[key] if attempts[key] else 0.0 for key in SHOT_STATS}
    return {"rates": rates, "conversion": conversion, "attempts": attempts, "makes": makes,
            "exposure": exposure}


def _kmeans(features, k=4, iterations=25):
    if len(features) <= k:
        return list(range(len(features))), np.asarray(features, dtype=float)
    data = np.asarray(features, dtype=float)
    order = np.argsort(data @ np.array([1.0, .7, .4, .4, .5]))
    picks = [int(round(q * (len(order) - 1))) for q in np.linspace(.12, .88, k)]
    centres = data[order[picks]].copy()
    labels = np.zeros(len(data), dtype=int)
    for _ in range(iterations):
        distances = ((data[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(distances, axis=1)
        for j in range(k):
            members = data[labels == j]
            if len(members):
                centres[j] = members.mean(axis=0)
            else:
                far = int(np.argmax(distances.min(axis=1)))
                centres[j] = data[far]
    return [int(x) for x in labels], centres


def fit_role_priors(histories, cutoff, pace_by_game=None):
    """Fit pooled league/role priors on data before cutoff (exclusive)."""
    cutoff_date = _date(cutoff)
    profiles = {}
    player_played = {}
    all_played = []
    for pid, rows in histories.items():
        played = [o for o in prepare_observations(rows, pace_by_game, strict_before=cutoff_date)
                  if o["played"]]
        if not played:
            continue
        player_played[pid] = played
        all_played.extend(played)
        if len(played) >= 8:
            feature = _profile_features(played)
            if feature:
                profiles[pid] = feature
    if not all_played:
        raise ValueError("No played games available for role priors")
    league_stats = _league_rates(all_played)
    pids = sorted(profiles)
    features = np.asarray([profiles[pid] for pid in pids])
    if len(features) >= 8:
        mean = features.mean(axis=0)
        scale = np.maximum(features.std(axis=0), .10)
        normalized = (features - mean) / scale
        labels, centres = _kmeans(normalized, k=4)
    else:
        mean, scale = np.zeros(5), np.ones(5)
        normalized, labels, centres = features, [0] * len(pids), np.zeros((1, 5))
    assignments = {pid: int(label) for pid, label in zip(pids, labels)}
    cohorts = []
    k = len(centres)
    for j in range(k):
        members = [pid for pid, label in assignments.items() if label == j]
        played = [o for pid in members for o in player_played[pid]]
        stats = _league_rates(played) if played else {"rates": {}, "conversion": {}, "exposure": 0}
        # Pool thin cohorts toward the league rate.
        rates = {}
        for stat in RATE_STATS:
            if played:
                count = sum(o["counts"][stat] for o in played)
                exposure = sum(o["exposure"] for o in played)
                weight = 240.0
                rates[stat] = (count + league_stats["rates"][stat] * weight) / max(exposure + weight, 1e-9)
            else:
                rates[stat] = league_stats["rates"][stat]
        conversion = {}
        for key in SHOT_STATS:
            attempts = stats.get("attempts", {}).get(key, 0)
            makes = stats.get("makes", {}).get(key, 0)
            pseudo = 250.0
            conversion[key] = (makes + league_stats["conversion"][key] * pseudo) / (attempts + pseudo)
        cohorts.append({"centroid": [_r(x, 6) for x in centres[j]], "rates": {k_: _r(v, 8) for k_, v in rates.items()},
                        "conversion": {k_: _r(v, 8) for k_, v in conversion.items()},
                        "trainingPlayers": len(members), "trainingExposure": _r(sum(o["exposure"] for o in played), 1)})
    return {
        "version": COHORT_VERSION, "featureMean": [_r(x, 6) for x in mean],
        "featureScale": [_r(x, 6) for x in scale], "cohorts": cohorts,
        "league": {"rates": {k_: _r(v, 8) for k_, v in league_stats["rates"].items()},
                   "conversion": {k_: _r(v, 8) for k_, v in league_stats["conversion"].items()}},
        "through": cutoff_date.isoformat(),
    }


def assign_cohort(played, priors):
    """Nearest role cohort for a player's pre-window profile."""
    if not priors or not priors.get("cohorts"):
        return None
    feature = _profile_features(played)
    if feature is None or len(played) < 8:
        return None
    x = (np.asarray(feature) - np.asarray(priors["featureMean"])) / np.maximum(priors["featureScale"], .10)
    centres = np.asarray([c["centroid"] for c in priors["cohorts"]])
    return int(np.argmin(((centres - x[None, :]) ** 2).sum(axis=1)))


def _prior_for(priors, cohort, key):
    if priors:
        if cohort is not None and cohort < len(priors.get("cohorts", [])):
            return priors["cohorts"][cohort][key]
        if "league" in priors:
            return priors["league"][key]
    if key == "rates":
        return {stat: (.45 if stat in {"fga2", "fga3"} else .05 if stat in {"stl", "blk"} else .05)
                for stat in RATE_STATS}
    return {key_: .45 for key_ in SHOT_STATS}


# ---------------------------------------------------------------------------
# Discounted conjugate updates


def _gamma_prior(rate, strength):
    mean = max(float(rate), 1e-5)
    return mean * strength, strength


def _beta_prior(rate, strength):
    mean = min(max(float(rate), .005), .995)
    return mean * strength, (1 - mean) * strength


def gamma_posterior(obs, stat, prior, half_life, count_prefix=None, through=None):
    """Discounted Gamma posterior. ``count_prefix`` limits observations used."""
    a0, b0 = prior
    a, b = a0, b0
    last = None
    selected = obs if count_prefix is None else obs[:count_prefix]
    for row in selected:
        day = row["date"]
        if last is not None:
            days = max(0, (day - last).days)
            decay = .5 ** (days / half_life)
            a = a0 + decay * (a - a0)
            b = b0 + decay * (b - b0)
        a += row["counts"].get(stat, 0)
        b += row["exposure"]
        last = day
    end = _date(through) if through else (last or (selected[-1]["date"] if selected else None))
    if end is not None:
        reference = last or end
        days = max(0, (end - reference).days)
        decay = .5 ** (days / half_life)
        a = a0 + decay * (a - a0)
        b = b0 + decay * (b - b0)
    return max(a, a0 * 1e-6), max(b, b0 * 1e-6)


def beta_posterior(obs, shot, prior, half_life, count_prefix=None, through=None):
    """Discounted Beta posterior for makes out of attempts."""
    a0, b0 = prior
    a, b = a0, b0
    last = None
    selected = obs if count_prefix is None else obs[:count_prefix]
    attempt_key = "fga2" if shot == "fg2" else "fga3" if shot == "fg3" else "fta"
    make_key = shot + "m"
    for row in selected:
        day = row["date"]
        if last is not None:
            days = max(0, (day - last).days)
            decay = .5 ** (days / half_life)
            a = a0 + decay * (a - a0)
            b = b0 + decay * (b - b0)
        attempts = row["counts"].get(attempt_key, 0)
        a += row["counts"].get(make_key, 0)
        b += attempts - row["counts"].get(make_key, 0)
        last = day
    end = _date(through) if through else (last or (selected[-1]["date"] if selected else None))
    if end is not None:
        reference = last or end
        days = max(0, (end - reference).days)
        decay = .5 ** (days / half_life)
        a = a0 + decay * (a - a0)
        b = b0 + decay * (b - b0)
    return max(a, a0 * 1e-6), max(b, b0 * 1e-6)


def _gamma_estimate(a, b, digits=5):
    rng = np.random.default_rng(_seed("gamma-est", a, b))
    draws = rng.gamma(a, 1 / b, INTERVAL_DRAWS)
    q = np.quantile(draws, [.10, .50, .90])
    return {"median": _r(a / b, digits), "interval80": [_r(q[0], digits), _r(q[2], digits)]}


def _beta_estimate(a, b, digits=5):
    rng = np.random.default_rng(_seed("beta-est", a, b))
    draws = rng.beta(a, b, INTERVAL_DRAWS)
    q = np.quantile(draws, [.10, .50, .90])
    return {"median": _r(a / (a + b), digits), "interval80": [_r(q[0], digits), _r(q[2], digits)]}


def _difference_samples(kind, first, second, draws=INTERVAL_DRAWS):
    rng = np.random.default_rng(_seed("difference", kind, first, second))
    (a1, b1), (a2, b2) = first, second
    if kind == "gamma":
        return rng.gamma(a2, 1 / b2, draws) - rng.gamma(a1, 1 / b1, draws)
    return rng.beta(a2, b2, draws) - rng.beta(a1, b1, draws)


def _change(kind, first, second, scale=1.0, digits=5):
    diff = _difference_samples(kind, first, second)
    return {"median": _r(np.median(diff) * scale, digits),
            "interval80": [_r(x * scale, digits) for x in np.quantile(diff, [.10, .90])],
            "probabilityPositive": _r(float(np.mean(diff > 0)), 4)}


# ---------------------------------------------------------------------------
# Summary construction


def _reasonable_coverage(evidence_games, *, exposure=None, shot_attempts=None, shot=None, change=None):
    reasons = []
    if evidence_games < THIN_EVIDENCE_GAMES:
        reasons.append("FEW_EVIDENCE_GAMES")
    if exposure is not None and exposure < THIN_RATE_EXPOSURE:
        reasons.append("THIN_EXPOSURE")
    if shot_attempts is not None and shot_attempts < THIN_SHOT_ATTEMPTS.get(shot, 0):
        reasons.append("THIN_SHOT_ATTEMPTS")
    if change is not None and change["interval80"][0] is not None:
        if change["interval80"][0] <= 0 <= change["interval80"][1]:
            reasons.append("INTERVAL_INCLUDES_ZERO")
    if not reasons:
        return {"status": "adequate", "reasons": []}
    status = ("thin" if "FEW_EVIDENCE_GAMES" in reasons
              or "THIN_EXPOSURE" in reasons or "THIN_SHOT_ATTEMPTS" in reasons else "inconclusive")
    return {"status": status, "reasons": reasons}


def _period(played, all_obs, start, end):
    selected = played[start:end]
    if not selected:
        return {"from": None, "to": None, "playedGames": 0, "explicitDnps": 0, "minutes": 0.0,
                "regulationMinutes": 0.0, "starts": 0, "startStatusKnown": 0,
                "exposure": 0.0, "_rows": []}
    dates = {o["dateStr"] for o in selected}
    first, last = min(dates), max(dates)
    dnps = sum(1 for o in all_obs if not o["played"] and first <= o["dateStr"] <= last)
    regs = [o["regulationMinutes"] for o in selected if o["regulationMinutes"] is not None]
    return {
        "from": first, "to": last, "playedGames": len(selected), "explicitDnps": dnps,
        "minutes": _r(sum(o["minutes"] for o in selected), 2),
        "regulationMinutes": _r(sum(regs), 2) if regs else None,
        "starts": sum(o["starter"] is True for o in selected),
        "startStatusKnown": sum(o["starter"] is not None for o in selected),
        "exposure": _r(sum(o["exposure"] for o in selected), 2),
        "medianMinutes": _r(np.median([o["minutes"] for o in selected]), 2),
        "overtimeGames": sum(o["overtime"] for o in selected),
        "_rows": selected,
    }


def _public_period(period):
    return {k: v for k, v in period.items() if not k.startswith("_")}


def _raw_counts(period, stats):
    rows = period["_rows"]
    return {stat: sum(o["counts"][stat] for o in rows) for stat in stats}


def _observed_signal(period, stat, stat_kind):
    rows = period["_rows"]
    if not rows:
        return None
    if stat_kind == "shot":
        attempt_key = "fga2" if stat == "fg2" else "fga3" if stat == "fg3" else "fta"
        make_key = stat + "m"
        attempts = sum(o["counts"][attempt_key] for o in rows)
        makes = sum(o["counts"][make_key] for o in rows)
        return {"attempts": attempts, "makes": makes,
                "observedRate": _r(makes / attempts) if attempts else None}
    exposure = sum(o["exposure"] for o in rows)
    count = sum(o["counts"][stat] for o in rows)
    return {"count": count, "exposure": _r(exposure, 2),
            "observedRate": _r(count / exposure) if exposure else None}


def _score_box_arrays(values, minutes, weights):
    """Score simulated box-score arrays, matching ``model.score`` exactly."""
    terms, cents = scoring_terms(tuple(weights.items()))
    if not terms:
        return np.zeros(len(minutes), dtype=float)
    if cents and all(key != "min" for key, _ in terms):
        fpts = sum(weight * values.get(key, 0) for key, weight in terms) / 100.0
        return np.asarray(fpts, dtype=float)
    # Rare non-cent scoring or explicit minute weights: build lines and use the
    # canonical scorer so rounding matches the rest of the service.
    lines = []
    for i in range(len(minutes)):
        lines.append({
            "min": round(float(minutes[i]), 2),
            **{key: int(values[key][i]) for key in (
                "pts", "fgm", "fga", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb",
                "ast", "stl", "blk", "tov", "pf", "tf", "ff")},
        })
    return np.asarray([score(line, weights) for line in lines], dtype=float)


def _simulate_box_scores(role_probs, rate_post, shot_post, pace_factor, n, seed,
                         weights, hmm_params, overtime_rate=None, aux_post=None, center=None):
    """Common-random-number full box-score simulator for form scenarios."""
    rng = np.random.default_rng(seed)
    probs = np.asarray(role_probs, dtype=float)
    probs = probs / probs.sum()
    if center is None:
        center = float(hmm_params.get("defaultCenter", math.log(28.0)))
    states = np.searchsorted(np.cumsum(probs), rng.random(n), side="right").clip(0, 2)
    mu = np.asarray(hmm_params["mu"])[states] + center
    sigma = np.asarray(hmm_params["sigma"])[states]
    regulation = np.clip(np.exp(rng.normal(mu, sigma)), .5, 48.0)
    ot_rate = hmm_params.get("overtimeRate", .07) if overtime_rate is None else overtime_rate
    ot = rng.random(n) < ot_rate
    minutes = np.minimum(48.0, regulation + ot * 5.0 * regulation / 48.0)

    def rate_draws(key, posterior_map):
        shape, rate = posterior_map[key]
        return rng.gamma(max(shape, 1e-6), 1.0 / max(rate, 1e-9), n)

    exposure = minutes * max(float(pace_factor or 1.0), .5)
    attempts = {}
    for stat in ("fga2", "fga3", "fta"):
        lam = rate_draws(stat, rate_post)
        attempts[stat] = np.maximum(0, rng.poisson(np.clip(lam * exposure, 0, 120)))

    # The same uniform streams drive baseline and updated conversion scenarios.
    makes = {}
    for shot, attempt_stat in (("fg2", "fga2"), ("fg3", "fga3"), ("ft", "fta")):
        alpha, beta = shot_post[shot]
        p = rng.beta(max(alpha, 1e-6), max(beta, 1e-6), n)
        makes[shot] = np.minimum(attempts[attempt_stat], rng.binomial(attempts[attempt_stat], p))

    counts = {}
    for stat in ("ast", "oreb", "dreb", "stl", "blk"):
        source = rate_post if stat in rate_post else (aux_post or rate_post)
        shape, rate = source[stat]
        lam = rng.gamma(max(shape, 1e-9), 1.0 / max(rate, 1e-9), n)
        counts[stat] = rng.poisson(np.clip(lam * exposure, 0, 80))
    aux_source = aux_post or rate_post
    for stat in AUX_RATE_STATS:
        shape, rate = aux_source[stat]
        lam = rng.gamma(max(shape, 1e-9), 1.0 / max(rate, 1e-9), n)
        counts[stat] = rng.poisson(np.clip(lam * exposure, 0, 40))

    fgm = np.asarray(makes["fg2"] + makes["fg3"], dtype=int)
    fga = np.asarray(attempts["fga2"] + attempts["fga3"], dtype=int)
    fg3a = np.asarray(attempts["fga3"], dtype=int)
    fg3m = np.asarray(makes["fg3"], dtype=int)
    fta = np.asarray(attempts["fta"], dtype=int)
    ftm = np.asarray(makes["ft"], dtype=int)
    points = 2 * (fgm - fg3m) + 3 * fg3m + ftm
    oreb = np.asarray(counts["oreb"], dtype=int)
    dreb = np.asarray(counts["dreb"], dtype=int)
    ast = np.asarray(counts["ast"], dtype=int)
    stl = np.asarray(counts["stl"], dtype=int)
    blk = np.asarray(counts["blk"], dtype=int)
    tov = np.asarray(counts["tov"], dtype=int)
    pf = np.asarray(counts["pf"], dtype=int)
    tf = np.asarray(counts["tf"], dtype=int)
    ff = np.asarray(counts["ff"], dtype=int)
    values = {
        "pts": points, "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta, "oreb": oreb, "dreb": dreb, "ast": ast,
        "stl": stl, "blk": blk, "tov": tov, "pf": pf, "tf": tf, "ff": ff,
        "reb": oreb + dreb, "fgmi": fga - fgm, "ftmi": fta - ftm,
    }
    for alias, target in ALIASES.items():
        if target in values:
            values[alias] = values[target]
    doubles = sum((values[key] >= 10).astype(int)
                  for key in ("pts", "reb", "ast", "stl", "blk"))
    values["dd"] = (doubles >= 2).astype(int)
    values["td"] = (doubles >= 3).astype(int)
    for key, (stat, threshold) in BONUSES.items():
        values[key] = (values[stat] >= threshold).astype(int)
    fpts = _score_box_arrays(values, minutes, weights)
    return minutes, fpts


def _box_quantiles(minutes, fpts):
    result = {
        "projectedFpts": quantiles(np.asarray(fpts)),
        "minutesIfPlays": quantiles(np.round(np.asarray(minutes), 2)),
    }
    return result


def _zero_scenario():
    zero = quantiles(np.asarray([0.0]))
    return {"projectedFpts": zero, "minutesIfPlays": None}


# ---------------------------------------------------------------------------
# Public form builder


def _neutral_hmm_params(center=None):
    """Leak-free fallback HMM when no pregame player history can fit one."""
    transition = np.array([[.90, .08, .02], [.03, .94, .03], [.015, .085, .90]])
    return {
        "version": HMM_VERSION, "states": ["reduced", "typical", "expanded"],
        "initial": [.15, .60, .25],
        "transition": transition.tolist(),
        "transitionDaily": _daily_transition(transition).tolist(),
        "typicalGapDays": TYPICAL_GAME_GAP_DAYS,
        "mu": HMM_MU_PRIOR.tolist(), "sigma": HMM_SIGMA_PRIOR.tolist(),
        "defaultCenter": float(center if center is not None else math.log(28.0)),
        "overtimeRate": .07,
    }


def _pregame_surprise_params(rows, pid, game_date, pace_by_game, *,
                             hmm_params=None, role_priors=None):
    """Pooled parameters available strictly before ``game_date``.

    Service refreshes can supply pooled fits made at the target game's cutoff.
    Direct callers that only hold refresh-time parameters get a player-local
    pregame fit (or a neutral fallback) so later games cannot leak backwards.
    """
    def fit_from_rows(use_rows):
        raw = [row for row in use_rows
               if str(row.get("date", ""))[:10] < game_date.isoformat()]
        try:
            hmm = fit_hmm({pid: raw}, game_date, pace_by_game)
        except ValueError:
            hmm = None
        try:
            priors = fit_role_priors({pid: raw}, game_date, pace_by_game)
        except ValueError:
            priors = None
        return hmm, priors

    supplied_hmm = hmm_params
    supplied_priors = role_priors
    hmm_ok = (supplied_hmm is not None
              and str(supplied_hmm.get("through", ""))[:10] <= game_date.isoformat())
    priors_ok = (supplied_priors is not None
                 and str(supplied_priors.get("through", ""))[:10] <= game_date.isoformat())
    if hmm_ok and priors_ok:
        return supplied_hmm, supplied_priors
    local_hmm, local_priors = fit_from_rows(rows)
    if supplied_hmm is None or not hmm_ok:
        hmm = local_hmm or _neutral_hmm_params()
    else:
        hmm = supplied_hmm
    if supplied_priors is None or not priors_ok:
        priors = local_priors
    else:
        priors = supplied_priors
    return hmm, priors


def build_form(rows, player, weights, upcoming=None, *, hmm_params, role_priors,
               pace_by_game=None, as_of, data_through=None, cutoff_date=None,
               events=None, scenario_draws=SCENARIO_DRAWS, interval_draws=INTERVAL_DRAWS,
               capture_draws=False, surprise_hmm_params=None, surprise_role_priors=None,
               surprise_pace_factor=None, scenario_seed=None):
    """Build the optional ``form`` lookup section for one player."""
    upcoming = upcoming or []
    captured = {}
    as_of_date = _date(as_of)
    cutoff = _date(cutoff_date) if cutoff_date else as_of_date
    all_obs = prepare_observations(rows, pace_by_game, cutoff=cutoff)
    played = [o for o in all_obs if o["played"]]
    pid = str(player.get("id", player.get("playerId", "")))
    basis = _exposure_basis(played)
    if not played:
        empty = {
            "schemaVersion": 1, "formVersion": FORM_VERSION, "hmmVersion": hmm_params.get("version", HMM_VERSION),
            "stateVersion": _state_hash(pid, rows, cutoff, events, as_of), "asOf": str(as_of),
            "dataThrough": str(data_through) if data_through else None,
            "periods": {"baseline": {"playedGames": 0}, "evidence": {"playedGames": 0}},
            "coverage": {"status": "unavailable", "reasons": ["NO_PLAYED_HISTORY"]},
            "limitations": LIMITATIONS, "scenarios": [],
        }
        return (empty, captured) if capture_draws else empty
    start = max(0, len(played) - EVIDENCE_GAMES)
    baseline_period = _period(played, all_obs, max(0, start - BASELINE_GAMES), start)
    evidence_period = _period(played, all_obs, start, len(played))
    evidence_start = played[start]["date"] if start < len(played) else None
    prefix_played = played[:start]
    cohort = assign_cohort(prefix_played, role_priors)
    rate_priors = _prior_for(role_priors, cohort, "rates")
    conv_priors = _prior_for(role_priors, cohort, "conversion")

    # ---- minutes HMM ----
    valid_seq = [o for o in all_obs if o["played"] and o["regulationMinutes"]]
    start_date = played[start]["date"]
    prefix_valid = [o for o in valid_seq if o["date"] < start_date]
    # One fixed pre-evidence centre from the recent baseline window makes
    # baseline and current states comparable: a sustained minutes change shows
    # up as a state change rather than being partly absorbed into a moving
    # player baseline.
    baseline_ids = {id(o) for o in played[max(0, start - BASELINE_GAMES):start]
                    if o.get("regulationMinutes") is not None}
    baseline_center_seq = [o for o in valid_seq if id(o) in baseline_ids]
    center = _player_center(baseline_center_seq or prefix_valid or valid_seq, hmm_params)
    baseline_alpha_all = filter_hmm(prefix_valid, hmm_params, events, as_of, center=center)
    current_alpha_all = filter_hmm(valid_seq, hmm_params, events, as_of, center=center)
    baseline_probs = (baseline_alpha_all[-1] if len(baseline_alpha_all)
                      else np.asarray(hmm_params["initial"]))
    current_probs = (current_alpha_all[-1] if len(current_alpha_all)
                     else np.asarray(hmm_params["initial"]))
    if not prefix_valid:
        baseline_probs = np.asarray(hmm_params["initial"])
    baseline_probs = np.asarray(baseline_probs, dtype=float)
    current_probs = np.asarray(current_probs, dtype=float)
    state_names = hmm_params.get("states", ["reduced", "typical", "expanded"])
    role_change = _role_change_interval(baseline_probs, current_probs, hmm_params, center, interval_draws)
    baseline_anchor_date = prefix_valid[-1]["date"] if prefix_valid else None
    current_anchor_date = valid_seq[-1]["date"] if valid_seq else None
    upcoming_dates = sorted({
        _date(item["date"]) for item in upcoming
        if item.get("date") and item.get("forecastBasis") not in {"official_status_zero", "unavailable"}
    })
    predictive_probs = (current_probs if not upcoming_dates else
                        _forward_role_probs(current_probs, hmm_params, current_anchor_date,
                                            upcoming_dates[0], events, as_of))
    rng = np.random.default_rng(_seed("role-predictive", pid, str(as_of)))
    predictive_minutes = role_minutes_samples(predictive_probs, hmm_params, interval_draws, rng, center)
    state_means = _state_mean_minutes(hmm_params, center)
    base_expected_minutes = float(np.dot(baseline_probs, state_means))
    current_expected_minutes = float(np.dot(current_probs, state_means))
    path = _viterbi(valid_seq, hmm_params, events, as_of, center)
    suspected_date = None
    if path and int(np.argmax(current_probs)) != int(np.argmax(baseline_probs)):
        last_state = path[-1]
        first_run = len(path) - 1
        while first_run > 0 and path[first_run - 1] == last_state:
            first_run -= 1
        if (float(np.max(current_probs)) >= .55 and float(np.max(baseline_probs)) >= .50
                and valid_seq[first_run]["date"] >= cutoff - timedelta(days=120)):
            suspected_date = valid_seq[first_run]["dateStr"]
    minutes_change = {
        "median": _r(current_expected_minutes - base_expected_minutes, 2),
        "interval80": role_change["interval80"],
        "unit": "expected_minutes",
    }
    if not prefix_valid:
        minutes_change["interval80"] = [None, None]
    baseline_reg = [o["regulationMinutes"] for o in played[:start] if o["regulationMinutes"] is not None]
    current_reg = [o["regulationMinutes"] for o in played if o["regulationMinutes"] is not None]
    minutes_coverage = _reasonable_coverage(
        len(evidence_period["_rows"]), exposure=evidence_period["exposure"],
        change=minutes_change if prefix_valid else None)
    minutes_section = {
        "baseline": {
            "observedMedianMinutes": _r(np.median(baseline_reg), 2) if baseline_reg else None,
            "expectedMinutes": _r(base_expected_minutes, 2),
            "stateProbabilities": {name: _r(p, 5) for name, p in zip(state_names, baseline_probs)},
        },
        "current": {
            "observedMedianMinutes": _r(np.median(current_reg[-EVIDENCE_GAMES:]), 2) if current_reg else None,
            "expectedMinutes": _r(current_expected_minutes, 2),
            "predictiveMinutes": quantiles(predictive_minutes),
            "stateProbabilities": {name: _r(p, 5) for name, p in zip(state_names, current_probs)},
        },
        "change": minutes_change,
        "suspectedChangeDate": suspected_date,
        "coverage": minutes_coverage,
        "basis": "regulation_minutes",
        "evidence": {"playedGames": len(evidence_period["_rows"]),
                     "regulationMinutes": evidence_period["regulationMinutes"],
                     "starts": evidence_period["starts"]},
        "starts": _start_probability(played, events, as_of, cutoff),
    }

    # ---- rate signals ----
    def signal_section(stat_list, kind="rate"):
        output = {}
        for stat in stat_list:
            prior = _gamma_prior(rate_priors[stat], RATE_PRIOR_EXPOSURE[stat])
            half_life = RATE_HALF_LIVES[stat]
            base_post = gamma_posterior(played, stat, prior, half_life, count_prefix=start,
                                        through=played[start]["date"] if start < len(played) else cutoff)
            cur_post = gamma_posterior(played, stat, prior, half_life, through=cutoff)
            base_est = _gamma_estimate(*base_post)
            cur_est = _gamma_estimate(*cur_post)
            change = _change("gamma", base_post, cur_post)
            change["relativePercent"] = (_r(100 * change["median"] / base_est["median"])
                                         if base_est["median"] else None)
            observed_base = _observed_signal(baseline_period, stat, "rate")
            observed_cur = _observed_signal(evidence_period, stat, "rate")
            exposure = sum(o["exposure"] for o in evidence_period["_rows"])
            cov = _reasonable_coverage(len(evidence_period["_rows"]), exposure=exposure, change=change)
            output[stat] = {
                "estimateType": "production_rate" if stat in {"ast", "oreb", "dreb", "stl", "blk"} else "opportunity_rate",
                "exposureBasis": basis,
                "baseline": {**base_est, "observed": observed_base},
                "current": {**cur_est, "observed": observed_cur},
                "change": change, "coverage": cov,
            }
        return output

    opportunities = {
        "scoring": {
            "label": "Shot and free-throw volume",
            "signals": signal_section(("fga2", "fga3", "fta")),
            "exposureBasis": basis,
        },
        "playmaking": {
            "label": "Assists (production rate)" if basis != "per_possession" else "Assists",
            "signals": signal_section(("ast",)),
            "exposureBasis": basis,
            "note": "Assists are production, not a direct playmaking-opportunity measure, unless potential assists are available.",
        },
        "rebounding": {
            "label": "Rebounds (production rate)" if basis != "per_possession" else "Rebounds",
            "signals": signal_section(("oreb", "dreb")),
            "exposureBasis": basis,
            "note": "Rebounds are production, not a direct rebound-chance measure, unless chances are available.",
        },
    }

    # ---- efficiency ----
    efficiency = {}
    efficiency_gate_reasons = []
    efficiency_gate_passed = {}
    efficiency_gate_by_shot = {}
    gate_evidence = []
    for shot in SHOT_STATS:
        prior = _beta_prior(conv_priors[shot], SHOT_PRIOR_ATTEMPTS[shot])
        half_life = EFFICIENCY_HALF_LIVES[shot]
        base_post = beta_posterior(played, shot, prior, half_life, count_prefix=start,
                                   through=played[start]["date"] if start < len(played) else cutoff)
        cur_post = beta_posterior(played, shot, prior, half_life, through=cutoff)
        base_est = _beta_estimate(*base_post)
        cur_est = _beta_estimate(*cur_post)
        change = _change("beta", base_post, cur_post)
        change["percentagePoints"] = _r(100 * change["median"], 3)
        observed_base = _observed_signal(baseline_period, shot, "shot")
        observed_cur = _observed_signal(evidence_period, shot, "shot")
        attempts = (observed_cur or {}).get("attempts", 0)
        cov = _reasonable_coverage(
            len(evidence_period["_rows"]), shot_attempts=attempts, shot=shot, change=change
        ) if attempts else {"status": "unavailable", "reasons": ["ZERO_RECENT_ATTEMPTS"]}
        efficiency[shot] = {
            "estimateType": "conversion", "exposureBasis": "attempts",
            "baseline": {**base_est, "observed": observed_base},
            "current": {**cur_est, "observed": observed_cur},
            "change": change, "coverage": cov,
            "evidence": {"attempts": attempts, "makes": (observed_cur or {}).get("makes", 0)},
        }
        gate_evidence.append((shot, attempts, change))
        prob_positive = change.get("probabilityPositive")
        direction_probability = (max(prob_positive, 1.0 - prob_positive)
                                 if prob_positive is not None else 0.0)
        if (attempts >= EFFICIENCY_GATE_ATTEMPTS[shot]
                and direction_probability >= EFFICIENCY_GATE_PROBABILITY):
            reason = f"CREDIBLE_{shot.upper()}_CHANGE_WITH_EXPOSURE"
            efficiency_gate_passed[shot] = True
        elif attempts < EFFICIENCY_GATE_ATTEMPTS[shot]:
            reason = f"THIN_{shot.upper()}_ATTEMPTS"
            efficiency_gate_passed[shot] = False
        else:
            reason = f"INCONCLUSIVE_{shot.upper()}_CHANGE"
            efficiency_gate_passed[shot] = False
        efficiency_gate_reasons.append(reason)
        efficiency_gate_by_shot[shot] = {"included": efficiency_gate_passed[shot], "reason": reason}
    for stat in COUNT_EFF_STATS:
        prior = _gamma_prior(rate_priors[stat], SLOW_COUNT_PRIOR_EXPOSURE[stat])
        half_life = SLOW_COUNT_HALF_LIVES[stat]
        base_post = gamma_posterior(played, stat, prior, half_life, count_prefix=start,
                                    through=played[start]["date"] if start < len(played) else cutoff)
        cur_post = gamma_posterior(played, stat, prior, half_life, through=cutoff)
        base_est = _gamma_estimate(*base_post)
        cur_est = _gamma_estimate(*cur_post)
        change = _change("gamma", base_post, cur_post)
        observed_base = _observed_signal(baseline_period, stat, "rate")
        observed_cur = _observed_signal(evidence_period, stat, "rate")
        exposure = sum(o["exposure"] for o in evidence_period["_rows"])
        cov = _reasonable_coverage(len(evidence_period["_rows"]), exposure=exposure, change=change)
        efficiency[stat] = {
            "estimateType": "production_rate", "exposureBasis": basis,
            "baseline": {**base_est, "observed": observed_base},
            "current": {**cur_est, "observed": observed_cur},
            "change": change, "coverage": cov,
        }
    updated_efficiency_allowed = any(efficiency_gate_passed.get(shot, False) for shot in SHOT_STATS)

    # Full posterior maps for simulation. Baseline scenarios use the baseline
    # role and fast-rate estimates; efficiency uses its own baseline posterior.
    # Compute parameter tuples once for the current and baseline states.
    current_rate_posts = {}
    baseline_rate_posts = {}
    for stat in RATE_STATS:
        prior = _gamma_prior(rate_priors[stat], RATE_PRIOR_EXPOSURE[stat])
        half_life = RATE_HALF_LIVES[stat]
        baseline_rate_posts[stat] = gamma_posterior(
            played, stat, prior, half_life, count_prefix=start,
            through=played[start]["date"] if start < len(played) else cutoff)
        current_rate_posts[stat] = gamma_posterior(played, stat, prior, half_life, through=cutoff)
    baseline_shot_posts = {}
    current_shot_posts = {}
    for shot in SHOT_STATS:
        prior = _beta_prior(conv_priors[shot], SHOT_PRIOR_ATTEMPTS[shot])
        half_life = EFFICIENCY_HALF_LIVES[shot]
        baseline_shot_posts[shot] = beta_posterior(
            played, shot, prior, half_life, count_prefix=start,
            through=played[start]["date"] if start < len(played) else cutoff)
        current_shot_posts[shot] = beta_posterior(played, shot, prior, half_life, through=cutoff)

    # ---- latest game surprise ----
    # Predictive surprise must not borrow pooled parameters fitted after the
    # target game's tipoff. Service refreshes supply point-in-time pooled fits
    # for the target game date; direct callers can supply them explicitly. If
    # only refresh-time parameters are available, sanitize them down to a
    # pregame player-local fit (or neutral HMM) before evaluating the surprise.
    latest_date = played[-1]["date"]
    surprise_hmm, surprise_priors = _pregame_surprise_params(
        rows, pid, latest_date, pace_by_game,
        hmm_params=surprise_hmm_params, role_priors=surprise_role_priors)
    latest_game = _latest_game_surprise(
        all_obs, played, pid, player, weights, surprise_hmm, surprise_priors, pace_by_game,
        as_of, events, interval_draws, basis, None,
        expected_pace_factor=surprise_pace_factor)

    # ---- scenarios ----
    scenarios = []
    for forecast in upcoming:
        game_id = forecast.get("gameId") or forecast.get("id")
        scenario_row = {
            "gameId": game_id, "date": forecast.get("date"), "week": forecast.get("week"),
            "opponent": forecast.get("opponent"), "tipoff": forecast.get("tipoff"),
            "forecastBasis": forecast.get("forecastBasis", "assumes_playing"),
            "availability": forecast.get("availability"),
            "sourceForecastId": forecast.get("forecastId"),
        }
        if forecast.get("forecastBasis") == "official_status_zero":
            scenario_row.update({"scenarios": {
                name: _zero_scenario() for name in
                ("priorRoleBaselineConversion", "currentRoleBaselineConversion", "currentRoleUpdatedEfficiency")
            }, "updatedEfficiencyGate": {"included": False, "reasons": ["OFFICIAL_STATUS_ZERO"]},
                "limitations": ["ZERO_BY_OFFICIAL_STATUS"]})
            if capture_draws:
                captured[str(game_id)] = {name: np.zeros(1) for name in
                                          ("priorRoleBaselineConversion",
                                           "currentRoleBaselineConversion",
                                           "currentRoleUpdatedEfficiency")}
            scenarios.append(scenario_row)
            continue
        if forecast.get("forecastBasis") == "unavailable":
            scenario_row.update({"scenarios": None, "coverage": {"status": "unavailable", "reasons": ["NO_UPCOMING_FORECAST"]}})
            scenarios.append(scenario_row)
            continue
        pace_factor = forecast.get("paceFactor", 1.0)
        if scenario_seed is None:
            seed = _seed("scenario", pid, game_id, as_of_date.isoformat())
        else:
            if isinstance(scenario_seed, bool):
                raise ValueError("scenario_seed must be an integer")
            seed = int(scenario_seed)
        target_day = _date(forecast["date"]) if forecast.get("date") else cutoff
        base_probs = _forward_role_probs(
            baseline_probs, hmm_params, baseline_anchor_date, target_day, events, as_of)
        cur_probs = _forward_role_probs(
            current_probs, hmm_params, current_anchor_date, target_day, events, as_of)
        # Baseline role + baseline fast rates + baseline conversion.
        base_aux = {stat: baseline_rate_posts[stat] for stat in AUX_RATE_STATS}
        cur_aux = {stat: current_rate_posts[stat] for stat in AUX_RATE_STATS}
        base_minutes, base_fpts = _simulate_box_scores(
            base_probs, baseline_rate_posts, baseline_shot_posts, pace_factor, scenario_draws,
            seed, weights, hmm_params, aux_post=base_aux, center=center)
        cur_minutes, cur_fpts = _simulate_box_scores(
            cur_probs, current_rate_posts, baseline_shot_posts, pace_factor, scenario_draws,
            seed, weights, hmm_params, aux_post=cur_aux, center=center)
        result = {
            "priorRoleBaselineConversion": _box_quantiles(base_minutes, base_fpts),
            "currentRoleBaselineConversion": _box_quantiles(cur_minutes, cur_fpts),
        }
        if capture_draws:
            captured[str(game_id)] = {
                "priorRoleBaselineConversion": base_fpts,
                "currentRoleBaselineConversion": cur_fpts,
            }
        if updated_efficiency_allowed:
            # Only shot types that pass their own evidence gate use updated
            # conversion; thin or inconclusive shot types keep baseline conversion.
            scenario_shot_posts = {
                shot: (current_shot_posts[shot] if efficiency_gate_passed.get(shot, False)
                       else baseline_shot_posts[shot])
                for shot in SHOT_STATS
            }
            upd_minutes, upd_fpts = _simulate_box_scores(
                cur_probs, current_rate_posts, scenario_shot_posts, pace_factor, scenario_draws,
                seed, weights, hmm_params, aux_post=cur_aux, center=center)
            result["currentRoleUpdatedEfficiency"] = _box_quantiles(upd_minutes, upd_fpts)
            if capture_draws:
                captured[str(game_id)]["currentRoleUpdatedEfficiency"] = upd_fpts
        else:
            result["currentRoleUpdatedEfficiency"] = None
            if capture_draws:
                captured[str(game_id)]["currentRoleUpdatedEfficiency"] = None
        result["currentRoleBaselineConversion"]["changeFromPriorRoleP50"] = _r(
            result["currentRoleBaselineConversion"]["projectedFpts"]["p50"]
            - result["priorRoleBaselineConversion"]["projectedFpts"]["p50"], 2)
        updated_shot_types = [shot for shot in SHOT_STATS
                              if efficiency_gate_passed.get(shot, False)]
        scenario_row.update({
            "scenarios": result,
            "updatedEfficiencyGate": {"included": updated_efficiency_allowed,
                                      "reasons": efficiency_gate_reasons,
                                      "shotTypes": efficiency_gate_by_shot,
                                      "updatedShotTypes": updated_shot_types,
                                      "changedShotTypes": updated_shot_types,
                                      "probabilityThreshold": EFFICIENCY_GATE_PROBABILITY,
                                      "minimumAttempts": EFFICIENCY_GATE_ATTEMPTS},
            "unchangedContext": ["pace", "overtime_probability", "opponent_identity", "status_rule"],
            "limitations": LIMITATIONS,
        })
        scenarios.append(scenario_row)

    coverage_reasons = set()
    if basis != "per_possession":
        coverage_reasons.add("NO_VERIFIED_ON_COURT_POSSESSIONS")
    if basis == "minutes":
        coverage_reasons.add("NO_TEAM_PACE_FOR_EXPOSURE")
    if not updated_efficiency_allowed:
        coverage_reasons.add("UPDATED_EFFICIENCY_SCENARIO_WITHHELD")
    if any(not o.get("regulationMinutes") for o in played):
        coverage_reasons.add("SOME_GAMES_LACK_REGULATION_MINUTES")
    if len(played) < THIN_EVIDENCE_GAMES:
        coverage_reasons.add("THIN_PLAYED_HISTORY")
    overall = "partial" if coverage_reasons else "complete"
    form = {
        "schemaVersion": 1, "formVersion": FORM_VERSION,
        "hmmVersion": hmm_params.get("version", HMM_VERSION),
        "stateVersion": _state_hash(pid, rows, cutoff, events, as_of),
        "asOf": str(as_of), "dataThrough": str(data_through) if data_through else None,
        "periods": {"baseline": _public_period(baseline_period),
                    "evidence": _public_period(evidence_period)},
        "coverage": {"status": overall, "reasons": sorted(coverage_reasons),
                     "updatedEfficiencyScenario": updated_efficiency_allowed},
        "role": {"minutes": minutes_section, "opportunities": opportunities},
        "efficiency": efficiency,
        "latestGame": latest_game,
        "scenarios": scenarios,
        "limitations": LIMITATIONS,
        "method": {
            "evidenceWindowPlayedGames": EVIDENCE_GAMES, "baselineWindowPlayedGames": BASELINE_GAMES,
            "rateHalfLivesDays": RATE_HALF_LIVES, "efficiencyHalfLivesDays": EFFICIENCY_HALF_LIVES,
            "slowCountHalfLivesDays": SLOW_COUNT_HALF_LIVES,
            "startHalfLifeDays": START_HALF_LIFE,
            "exposureBasis": basis, "decayClock": "elapsed_calendar_days",
            "roleStates": state_names, "roleTransitions": "elapsed_calendar_days",
            "shortGameReliabilityFloor": SHORT_GAME_RELIABILITY_FLOOR,
            "eventPriorBlend": EVENT_PRIOR_BLEND,
            "eventPolicy": "knownFrom <= asOf; effectiveDate <= target date; blended with the propagated prior",
            "scenarioDraws": scenario_draws, "intervalDraws": interval_draws,
        },
    }
    return (form, captured) if capture_draws else form


def annotate_saved_form_scoring(form):
    """Annotate a saved form payload's FPTS evidence without mutating it.

    New snapshots built by :func:`build_form` carry explicit
    ``latestGame.fpts.scoringEvidenceStatus`` metadata.  Legacy saved
    summaries lacking that metadata are labelled evidence-unavailable rather
    than silently certifying their raw historical score.
    """
    if not isinstance(form, dict):
        return form
    result = {**form}
    latest = result.get("latestGame")
    if isinstance(latest, dict):
        latest_copy = {**latest}
        fpts = latest_copy.get("fpts")
        if isinstance(fpts, dict):
            fpts_copy = {**fpts}
            if not fpts_copy.get("scoringEvidenceStatus"):
                fpts_copy.update({
                    "scoringEvidenceStatus": "unavailable_legacy_saved_summary",
                    "authoritativeAvailable": False,
                    "provisionalAvailable": False,
                    "evidenceUnavailable": True,
                    "legacySavedSummary": True,
                    "certified": False,
                    "reason": "LEGACY_SAVED_FORM_LACKS_SCORING_EVIDENCE",
                })
            latest_copy["fpts"] = fpts_copy
        result["latestGame"] = latest_copy
    return result


def _state_hash(pid, rows, cutoff, events=None, as_of=None):
    h = hashlib.sha256()
    h.update(f"{FORM_VERSION}:{HMM_VERSION}:{COHORT_VERSION}:{cutoff}".encode())
    for row in sorted(rows, key=lambda r: (r["date"], r["game"])):
        if str(row.get("date", ""))[:10] > cutoff.isoformat():
            continue
        keys = ("game", "date", "team", "min", "starter", "fga", "fgm", "fg3a", "fg3m",
                "fta", "ftm", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf")
        h.update(json.dumps([row.get(k) for k in keys], separators=(",", ":")).encode())
    if events:
        visible = [e for e in events if _event_known(e, as_of)]
        if visible:
            normalized = sorted(visible, key=lambda e: (str(e.get("effectiveDate")), str(e.get("type")),
                                                         str(e.get("knownFrom")), str(e.get("endDate"))))
            h.update(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()[:20]


# ---------------------------------------------------------------------------
# Latest-game surprise


def _beta_binomial_tail(attempts, observed, alpha, beta_alpha):
    """P(M >= observed | attempts, Beta(alpha, beta_alpha))."""
    attempts, observed = int(attempts), int(observed)
    if attempts <= 0:
        return None
    if observed <= 0:
        return 1.0
    if observed > attempts:
        return 0.0
    log_beta_den = (
        math.lgamma(alpha) + math.lgamma(beta_alpha) - math.lgamma(alpha + beta_alpha)
    )
    # Probability of the complement is cheaper when observed is near zero.
    def log_pmf(m):
        return (math.lgamma(attempts + 1) - math.lgamma(m + 1) - math.lgamma(attempts - m + 1)
                + math.lgamma(m + alpha) + math.lgamma(attempts - m + beta_alpha)
                - math.lgamma(attempts + alpha + beta_alpha) - log_beta_den)
    if observed <= attempts / 2:
        probability = sum(math.exp(log_pmf(m)) for m in range(observed, attempts + 1))
        return min(1.0, max(0.0, probability))
    upper_complement = sum(math.exp(log_pmf(m)) for m in range(0, observed))
    return min(1.0, max(0.0, 1.0 - upper_complement))


def _nb_tail(count, exposure, shape, rate):
    """P(Y >= count) for NegativeBinomial(shape, p=rate/(rate+exposure))."""
    if exposure <= 0:
        return None
    if shape <= 0 or rate <= 0:
        return 1.0 if count <= 0 else 0.0
    if count <= 0:
        return 1.0
    p = rate / (rate + exposure)
    # P(Y < count) = sum_{k=0}^{count-1} C(k+shape-1,k) p^shape (1-p)^k
    log_p = math.log(max(p, 1e-300))
    log_q = math.log(max(1 - p, 1e-300))
    total = 0.0
    for k in range(0, int(count)):
        log_pmf = (math.lgamma(k + shape) - math.lgamma(shape) - math.lgamma(k + 1)
                   + shape * log_p + k * log_q)
        total += math.exp(log_pmf)
    return min(1.0, max(0.0, 1.0 - total))


def _tail_from_samples(samples, actual):
    samples = np.asarray(samples)
    if not len(samples):
        return None
    below = np.mean(samples < actual)
    equal = np.mean(samples == actual)
    return _r(1.0 - below - .5 * equal, 5)


def _latest_game_surprise(all_obs, played, pid, player, weights, hmm_params, role_priors,
                          pace_by_game, as_of, events, draws, basis, center=None,
                          expected_pace_factor=None):
    if not played:
        return {"coverage": {"status": "unavailable", "reasons": ["NO_PLAYED_HISTORY"]}}
    latest = played[-1]
    game_date = latest["date"]
    # Point-in-time safety: every predictive component below uses only rows
    # dated strictly before the target game, even if a caller hands in a wider
    # observation history containing later games.
    prefix_played = [o for o in played[:-1] if o["date"] < game_date]
    prefix_all = [o for o in all_obs if o["date"] < game_date]
    prefix_valid = [o for o in prefix_all if o["played"] and o["regulationMinutes"]]
    # Direct callers can pass refresh-time pooled parameters; refuse any fit
    # whose cutoff is after the target game and rebuild from pregame rows.
    if (hmm_params is None
            or str(hmm_params.get("through", ""))[:10] > game_date.isoformat()
            or (role_priors is not None
                and str(role_priors.get("through", ""))[:10] > game_date.isoformat())):
        raw_before = [o.get("raw") for o in prefix_all
                      if o.get("raw") is not None]
        hmm_params, role_priors = _pregame_surprise_params(
            raw_before, pid, game_date, pace_by_game,
            hmm_params=hmm_params if hmm_params is not None
            and str(hmm_params.get("through", ""))[:10] <= game_date.isoformat() else None,
            role_priors=role_priors if role_priors is not None
            and str(role_priors.get("through", ""))[:10] <= game_date.isoformat() else None)
        center = None
    if center is None:
        center = _player_center(prefix_valid[-BASELINE_GAMES:], hmm_params)
    start = max(0, len(played) - EVIDENCE_GAMES)
    cohort = assign_cohort(played[:start], role_priors)
    rate_priors = _prior_for(role_priors, cohort, "rates")
    conv_priors = _prior_for(role_priors, cohort, "conversion")
    # The latest-game baseline must exclude notes published after that game.
    pregame_as_of = game_date.isoformat() + "T00:00:00+00:00"
    alpha_hist = filter_hmm(prefix_valid, hmm_params, events, pregame_as_of, center=center)
    role_probs = alpha_hist[-1] if len(alpha_hist) else np.asarray(hmm_params["initial"])
    role_probs = np.asarray(role_probs, dtype=float)
    if prefix_valid:
        role_probs = _forward_role_probs(role_probs, hmm_params, prefix_valid[-1]["date"],
                                         game_date, events, pregame_as_of)
    rng = np.random.default_rng(_seed("surprise-role", pid, latest["game"]))
    minutes_draws = role_minutes_samples(role_probs, hmm_params, draws, rng, center)
    if expected_pace_factor is not None:
        pace_factor = float(expected_pace_factor)
    else:
        # Expected pace from prior games with known pace, available before
        # tipoff; never the target game's realized pace.
        known_pace = [o["paceFactor"] for o in prefix_played if o.get("paceKnown")]
        pace_factor = float(np.mean(known_pace[-20:])) if known_pace else 1.0

    minutes_info = {"actual": _r(latest["regulationMinutes"], 2),
                    "expectedMedian": _r(np.median(minutes_draws), 2),
                    "expectedInterval80": [_r(x, 2) for x in np.quantile(minutes_draws, [.10, .90])],
                    "percentile": _r(float(np.mean(minutes_draws <= (latest["regulationMinutes"] or 0))), 4),
                    "upperTailProbability": _tail_from_samples(minutes_draws, latest["regulationMinutes"])
                    if latest["regulationMinutes"] is not None else None,
                    "basis": "regulation_minutes"}
    if latest["regulationMinutes"] is None:
        minutes_info["coverage"] = {"status": "unavailable", "reasons": ["NO_REGULATION_MINUTES"]}

    pre_rate_posts = {}
    for stat in RATE_STATS:
        prior = _gamma_prior(rate_priors[stat], RATE_PRIOR_EXPOSURE[stat])
        pre_rate_posts[stat] = gamma_posterior(prefix_played, stat, prior, RATE_HALF_LIVES[stat],
                                               through=game_date)
    pre_shot_posts = {}
    for shot in SHOT_STATS:
        prior = _beta_prior(conv_priors[shot], SHOT_PRIOR_ATTEMPTS[shot])
        pre_shot_posts[shot] = beta_posterior(prefix_played, shot, prior, EFFICIENCY_HALF_LIVES[shot],
                                              through=game_date)

    # Attempts: predictive over pregame role minutes (including the normal
    # overtime chance) and rate uncertainty.
    ot_draws = rng.random(draws) < hmm_params.get("overtimeRate", .07)
    full_minutes_draws = np.minimum(48.0, minutes_draws + ot_draws * 5.0 * minutes_draws / 48.0)
    attempt_info = {}
    for stat in ("fga2", "fga3", "fta"):
        shape, rate = pre_rate_posts[stat]
        lam = rng.gamma(max(shape, 1e-9), 1 / max(rate, 1e-9), draws)
        predictive = rng.poisson(np.clip(lam * full_minutes_draws * pace_factor, 0, 60))
        actual = latest["counts"][stat]
        attempt_info[stat] = {
            "actual": actual, "expectedMedian": _r(np.median(predictive), 2),
            "expectedInterval80": [_r(x, 2) for x in np.quantile(predictive, [.10, .90])],
            "upperTailProbability": _tail_from_samples(predictive, actual),
            "conditionalOn": "pregame_role_minutes",
        }

    conversion_info = {}
    for shot, attempt_stat in (("fg2", "fga2"), ("fg3", "fga3"), ("ft", "fta")):
        attempts = latest["counts"][attempt_stat]
        makes = latest["counts"][shot + "m"]
        alpha, beta_alpha = pre_shot_posts[shot]
        tail = _beta_binomial_tail(attempts, makes, alpha, beta_alpha) if attempts else None
        next_tail = _beta_binomial_tail(attempts, makes + 1, alpha, beta_alpha) if attempts else None
        mid_tail = ((tail + next_tail) / 2 if tail is not None and next_tail is not None else None)
        conversion_info[shot] = {
            "attempts": attempts, "makes": makes,
            "baselineRate": _r(alpha / (alpha + beta_alpha)),
            "pAtLeastObserved": _r(tail, 5) if tail is not None else None,
            "midTailProbability": _r(mid_tail, 5) if mid_tail is not None else None,
        }

    count_info = {}
    actual_exposure = latest["exposure"]
    for stat in ("ast", "oreb", "dreb", "stl", "blk"):
        shape, rate = pre_rate_posts[stat]
        tail = _nb_tail(latest["counts"][stat], actual_exposure, shape, rate)
        count_info[stat] = {
            "actual": latest["counts"][stat],
            "expected": _r(shape / rate * actual_exposure, 2),
            "pAtLeastObserved": _r(tail, 5), "conditionalOn": "actual_minutes",
        }

    # FPTS predictive distribution from the same pregame component posteriors.
    aux_pre = {stat: pre_rate_posts[stat] for stat in AUX_RATE_STATS}
    pre_minutes, pre_fpts = _simulate_box_scores(
        role_probs, pre_rate_posts, pre_shot_posts, pace_factor, draws,
        _seed("surprise-fpts", pid, latest["game"]), weights, hmm_params, aux_post=aux_pre,
        center=center)
    from . import grading_evidence

    raw_latest = latest["raw"]
    source = (raw_latest.get("statusSource") or raw_latest.get("boxSource")
              or raw_latest.get("source"))
    classification = grading_evidence.classify(
        raw_latest, scoring_weights=weights, source=source)
    evidence = grading_evidence.evidence_summary(classification)
    authoritative = grading_evidence.is_authoritative_played(classification)
    provisional = grading_evidence.is_provisional_played(classification)
    authoritative_fpts = (evidence.get("authoritativeFpts")
                          if authoritative else None)
    provisional_fpts = evidence.get("provisionalFpts")
    computed_fpts = evidence.get("computedFpts")
    score_evidence = {
        "resultState": evidence.get("resultState"),
        "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
        "scoringReason": evidence.get("scoringReason"),
        "gradeAvailability": evidence.get("gradeAvailability"),
        "gradeStatus": evidence.get("gradeStatus"),
        "authoritativeEligible": bool(evidence.get("authoritativeEligible")),
        "provisionalSummaryEligible": bool(evidence.get("provisionalSummaryEligible")),
        "authoritativeFpts": authoritative_fpts,
        "provisionalFpts": provisional_fpts,
        "computedFpts": computed_fpts,
        "authoritativeFptsSource": evidence.get("authoritativeFptsSource"),
        "disciplineRequired": bool(evidence.get("disciplineRequired")),
        "disciplineVerified": evidence.get("disciplineVerified"),
        "missingInputs": list(evidence.get("missingInputs") or ()),
        "invalidInputs": list(evidence.get("invalidInputs") or ()),
        "postedTotalEvidence": evidence.get("postedTotalEvidence"),
        "reason": evidence.get("reason") or evidence.get("scoringReason"),
        "source": evidence.get("source"),
        "originalStatus": evidence.get("originalStatus"),
        "evidenceFingerprint": evidence.get("evidenceFingerprint"),
    }
    expected_median = _r(np.median(pre_fpts), 2)
    expected_interval = [_r(x, 2) for x in np.quantile(pre_fpts, [.10, .90])]
    if authoritative and authoritative_fpts is not None:
        actual_fpts = float(authoritative_fpts)
        fpts_info = {
            "actual": _r(actual_fpts, 2),
            "expectedMedian": expected_median,
            "expectedInterval80": expected_interval,
            "upperTailProbability": _r(float(np.mean(pre_fpts >= actual_fpts)), 5),
            "percentile": _r(float(np.mean(pre_fpts <= actual_fpts)), 4),
            "fptsSource": "authoritative",
            "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
            "authoritativeAvailable": True,
            "provisionalAvailable": provisional_fpts is not None,
            "authoritativeFpts": _r(authoritative_fpts, 2),
            "provisionalFpts": (_r(float(provisional_fpts), 2)
                                if provisional_fpts is not None else None),
            "diagnosticOnly": False,
            "reason": None,
            "missingInputs": [],
            "invalidInputs": [],
            "scoreEvidence": score_evidence,
        }
    elif provisional and provisional_fpts is not None:
        diagnostic_fpts = float(provisional_fpts)
        fpts_info = {
            "actual": None,
            "provisionalActual": _r(diagnostic_fpts, 2),
            "expectedMedian": expected_median,
            "expectedInterval80": expected_interval,
            "upperTailProbability": None,
            "percentile": None,
            "provisionalUpperTailProbability": _r(
                float(np.mean(pre_fpts >= diagnostic_fpts)), 5),
            "provisionalPercentile": _r(
                float(np.mean(pre_fpts <= diagnostic_fpts)), 4),
            "fptsSource": "provisional",
            "scoringEvidenceStatus": evidence.get("scoringEvidenceStatus"),
            "authoritativeAvailable": False,
            "provisionalAvailable": True,
            "authoritativeFpts": None,
            "provisionalFpts": _r(diagnostic_fpts, 2),
            "diagnosticOnly": True,
            "reason": evidence.get("scoringReason") or evidence.get("reason"),
            "missingInputs": [],
            "invalidInputs": [],
            "scoreEvidence": score_evidence,
        }
    else:
        fpts_info = {
            "actual": None,
            "provisionalActual": None,
            "expectedMedian": expected_median,
            "expectedInterval80": expected_interval,
            "upperTailProbability": None,
            "percentile": None,
            "fptsSource": None,
            "scoringEvidenceStatus": (evidence.get("scoringEvidenceStatus")
                                      or "unavailable"),
            "authoritativeAvailable": False,
            "provisionalAvailable": False,
            "authoritativeFpts": None,
            "provisionalFpts": None,
            "computedFpts": (float(computed_fpts)
                             if computed_fpts is not None else None),
            "diagnosticOnly": False,
            "reason": (evidence.get("scoringReason") or evidence.get("reason")
                       or "SCORE_EVIDENCE_UNAVAILABLE"),
            "missingInputs": list(evidence.get("missingInputs") or ()),
            "invalidInputs": list(evidence.get("invalidInputs") or ()),
            "scoreEvidence": score_evidence,
        }
    coverage_reasons = ["NO_SHOT_QUALITY_OR_LOCATION",
                        "CONDITIONAL_ON_REALIZED_OPPORTUNITIES"]
    if not authoritative:
        coverage_reasons.append(
            "LATEST_GAME_SCORE_PROVISIONAL" if provisional
            else "LATEST_GAME_SCORE_EVIDENCE_UNAVAILABLE")
    return {
        "gameId": latest["game"], "date": latest["dateStr"],
        "overtime": latest["overtime"], "exposure": _r(actual_exposure, 2),
        "exposureBasis": basis,
        "minutes": minutes_info, "attempts": attempt_info,
        "conversion": conversion_info, "counts": count_info, "fpts": fpts_info,
        "scoringEvidence": score_evidence,
        "coverage": {"status": "complete" if latest["regulationMinutes"] is not None else "partial",
                     "reasons": coverage_reasons},
    }
