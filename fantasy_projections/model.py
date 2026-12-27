"""Played-game projections from compact box scores and verified quarter features."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache

import numpy as np

from . import closing, game_sets, joint, thresholds, weekly

VERSION = "quarter-role-closing-6"
SIMULATION_SEED_VERSION = "quarter-conditional-3"
WEIGHT_HALF_LIFE = 45.0
COUNTS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
          "ast", "stl", "blk", "tov", "pf", "tf", "ff")
ALIASES = {"tpm": "fg3m", "tpa": "fg3a", "to": "tov", "trb": "reb"}
PERIOD_COUNTS = ("oreb", "dreb", "ast", "stl", "blk", "tov")
COUNT_MATCHUPS = {"oreb": "rebounds", "dreb": "rebounds", "ast": "assists",
                  "stl": "steals", "tov": "turnovers"}
BONUSES = {
    "bonus_pt_40p": ("pts", 40), "bonus_pt_50p": ("pts", 50),
    "bonus_ast_15p": ("ast", 15), "bonus_reb_20p": ("reb", 20),
}
SUPPORTED = {*COUNTS, *ALIASES, *BONUSES, "reb", "fgmi", "ftmi", "dd", "td", "min"}

# A03a private research export contract.  The wire-compatible ``contractVersion``
# consumed by the A03b provider stays ``released-score-lines-1``; the additive
# A03a schema revision records canonical A16a line/minute validation and
# applied/available forecast context.  Consumers must require the schema
# version (exports without canonical validation are stale).
RESEARCH_EXPORT_CONTRACT_VERSION = "released-score-lines-1"
RESEARCH_EXPORT_SCHEMA_VERSION = "a03a-released-score-export-2"
RESEARCH_EXPORT_SCHEMA_REVISION = 2
CANONICAL_SCORING_LINE_CONTRACT_VERSION = "canonical-scoring-line-1"
RESEARCH_DISCIPLINE_EVIDENCE_FIELDS = (
    "disciplineVerified", "disciplineMissingFields", "disciplineComplete",
    "boxSource", "source", "statusSource", "statusRaw", "statusDocumented",
    "statusCanonical", "knownFrom", "known_from", "_known_from",
    "knownUntil", "known_until", "_known_until", "status", "reason",
)


def scoring_version(weights):
    return hashlib.sha256(json.dumps(weights, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def events(line):
    """Return a copy of ``line`` with derived events and aliases resolved.

    ``line`` must be a compact canonical box-score mapping that supplies
    ``oreb`` and ``dreb`` (not only a combined ``reb``/``trb`` total, which
    cannot be decomposed).  Derived fields and bonuses are recomputed from the
    canonical counts, then every :data:`ALIASES` entry is populated from that
    computed result so ``trb`` carries the same value as ``reb``.  Repeated
    calls are idempotent.
    """
    result = dict(line)
    missing_rebounds = [field for field in ("oreb", "dreb") if field not in result]
    if missing_rebounds:
        raise ValueError(
            "compact box-score line requires oreb and dreb; missing "
            + ", ".join(missing_rebounds)
            + " (reb/trb-only lines are not supported)")
    result["reb"] = result["oreb"] + result["dreb"]
    result["fgmi"] = result["fga"] - result["fgm"]
    result["ftmi"] = result["fta"] - result["ftm"]
    doubles = sum(result[key] >= 10 for key in ("pts", "reb", "ast", "stl", "blk"))
    result["dd"], result["td"] = int(doubles >= 2), int(doubles >= 3)
    result.update({key: int(result[stat] >= threshold) for key, (stat, threshold) in BONUSES.items()})
    result.update({key: result[value] for key, value in ALIASES.items() if value in result})
    return result


@lru_cache(maxsize=16)
def scoring_terms(weights):
    terms = tuple((key, Decimal(str(weight))) for key, weight in weights if key in SUPPORTED and weight)
    if all(key != "min" and weight * 100 == int(weight * 100) for key, weight in terms):
        return tuple((key, int(weight * 100)) for key, weight in terms), True
    return terms, False


def score(line, weights):
    values = events(line)
    terms, cents = scoring_terms(tuple(weights.items()))
    if cents:
        return sum(weight * values.get(key, 0) for key, weight in terms) / 100
    total = sum((weight * Decimal(str(values.get(key, 0))) for key, weight in terms), Decimal(0))
    return float(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def quantiles(values):
    if not len(values):
        return None
    return {f"p{int(q * 100)}": round(float(v), 2)
            for q, v in zip((.10, .25, .50, .75, .90), np.quantile(values, [.10, .25, .50, .75, .90]))}


def weights_for(rows, day, team, half_life=WEIGHT_HALF_LIFE):
    weights = np.array([2 ** (-max(0, (day - date.fromisoformat(row["date"])).days) / half_life)
                        * (1 if row["team"] == team else .33) for row in rows])
    return weights / weights.sum()


def _regulation_minutes(row):
    quarter = row.get("quarter")
    if quarter and len(quarter) >= 4:
        return sum((cell.get("seconds", 0) or 0) for cell in quarter[:4]) / 60.0
    return float(row.get("min", 0) or 0)


def _role_similarity(minutes, role_context):
    """Relative likelihood of donor minutes under the current role state."""
    probs = np.asarray(role_context.get("stateProbabilities") or [], dtype=float)
    mu = np.asarray(role_context.get("stateMu") or [], dtype=float)
    sigma = np.asarray(role_context.get("stateSigma") or [], dtype=float)
    if len(probs) != 3 or len(mu) != 3 or len(sigma) != 3 or probs.sum() <= 0:
        return None
    probs = probs / probs.sum()
    log_minutes = np.log(np.maximum(np.asarray(minutes, dtype=float), .5))
    center = float(role_context.get("center", math.log(28.0)))
    # A small floor on the observation scale keeps a single extreme game from
    # dominating the similarity weight while preserving state separation.
    scale = np.sqrt(np.maximum(sigma, .10) ** 2 + .15 ** 2)[None, :]
    relative = log_minutes[:, None] - (center + mu[None, :])
    likelihood = np.exp(-.5 * (relative / scale) ** 2) / scale
    mixture = (likelihood * probs[None, :]).sum(axis=1)
    peak = float(mixture.max()) if len(mixture) else 0.0
    return mixture / peak if peak > 0 else None


def _branch_weights(weights, mask, shrink_games=4.0):
    """Conditional donor weights for a closing branch, shrunk to the base."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return weights.copy(), 0.0
    conditional = weights * mask
    total = float(conditional.sum())
    if total <= 0:
        return weights.copy(), 0.0
    conditional = conditional / total
    effective = 1.0 / float(np.dot(conditional, conditional))
    alpha = effective / (effective + shrink_games)
    result = alpha * conditional + (1.0 - alpha) * weights
    return result / result.sum(), effective


def make_profile(rows, team, day, role_context=None):
    """Use the observed role as a similarity weight while retaining low-minute games.

    When a point-in-time role state is supplied, donor games are also weighted
    by their likelihood under the state-space minutes distribution. Closing
    histories, when reconciled, produce separate close and lopsided donor
    weights; the scenario probability is supplied per game at forecast time.

    C18: every donor input group is validated through the shared
    :mod:`profile_donors` contract before it can reach the sampler. A valid
    played box row with unavailable/unreconciled period features stays a valid
    empirical/full-game donor, while only reconciled quarter rows contribute to
    the quarter model, only independently reconciled per-stat period counts
    contribute to that stat's count model, and only usable closed-form closing
    features contribute to closing scenarios. Raw/eligible/excluded counts,
    true reconciled quarter games/minutes and stat-specific support are
    recorded in ``profile["donorCoverage"]`` and bound to source revisions and
    their availability in ``profile["profileIdentity"]``.
    """
    from . import profile_donors

    if not isinstance(day, date):
        day = date.fromisoformat(str(day)[:10])
    selection = profile_donors.select_profile_donors(rows, day)
    eligible_infos = selection["eligible"]
    if not eligible_infos:
        return None
    rows = [info["row"] for info in eligible_infos]
    weights = weights_for(rows, day, team)
    current = [r for r in rows if r["team"] == team][-8:]
    usual = float(np.median([r["min"] for r in current or rows[-8:]]))
    weights *= np.exp(-np.abs(np.array([r["min"] for r in rows]) - usual) / 18)
    recent_roles = [r["starter"] for r in current if isinstance(r.get("starter"), bool)]
    if role_context and role_context.get("startProbability") is not None:
        p_start = float(role_context["startProbability"])
        weights *= np.array([1 if not isinstance(r.get("starter"), bool) else
                             .5 + (p_start if r["starter"] else 1 - p_start) for r in rows])
    elif len(recent_roles) >= 3:
        p_start = (sum(recent_roles) + 1) / (len(recent_roles) + 2)
        weights *= np.array([1 if not isinstance(r.get("starter"), bool) else
                             .5 + (p_start if r["starter"] else 1 - p_start) for r in rows])
    if role_context:
        role_minutes = [
            (info["quarter"]["regulationMinutes"]
             if info["quarter"]["valid"] else info["minutes"])
            for info in eligible_infos
        ]
        similarity = _role_similarity(role_minutes, role_context)
        if similarity is not None:
            weights *= np.clip(similarity, .05, 1.0)
    weights /= weights.sum()
    complete_infos = [info for info in eligible_infos
                      if info["quarter"]["valid"]]
    complete = [info["row"] for info in complete_infos]
    complete_indices = [
        index for index, info in enumerate(eligible_infos)
        if info["quarter"]["valid"]
    ]
    profile = {"rows": rows, "weights": weights, "usual": usual,
               "recentStarts": sum(recent_roles) if recent_roles else None,
               "roleGames": len(recent_roles),
               "quarterGames": len(complete),
               "quarterMinutes": round(sum(
                   info["quarter"]["fourthQuarterMinutes"]
                   for info in complete_infos), 1)}

    def attach_contract(profile, coverage):
        coverage = dict(coverage)
        closing_coverage = dict(coverage.get("closing") or {})
        closing_available = bool(
            (profile.get("closingModel") or {}).get("available"))
        closing_coverage["available"] = closing_available
        closing_coverage["modeled"] = closing_available
        coverage["closing"] = closing_coverage
        coverage["model"] = {
            "ratesAvailable": "rates" in profile,
            "quarterRows": len(profile.get("quarterRows") or ()),
            "closingModelAvailable": closing_available,
            "countModeledStats": sorted(profile.get("countGames", {})),
            "countParameters": sorted(profile.get("countParameters", {})),
            "countDonorSupport": dict(profile.get("countGames", {})),
        }
        profile["donorCoverage"] = coverage
        profile["profileIdentity"] = profile_donors.profile_identity(
            selection, team, day, model_version=VERSION)
        return profile

    if role_context:
        profile["roleContext"] = {
            "version": role_context.get("version"),
            "hmmVersion": role_context.get("hmmVersion"),
            "stateNames": role_context.get("stateNames"),
            "stateProbabilities": role_context.get("stateProbabilities"),
            "expectedMinutes": role_context.get("expectedMinutes"),
            "predictiveMinutes": role_context.get("predictiveMinutes"),
            "startProbability": role_context.get("startProbability"),
            "startModel": role_context.get("startModel"),
            "appliedEvents": role_context.get("appliedEvents"),
            "appliedToProjection": True,
            "donorSimilarity": "state-space minutes likelihood blended with recency, team and start weights",
        }
    if len(complete) < 5:
        return attach_contract(profile, selection["coverage"])

    # Learn period volumes per minute and conversion from separate attempt counts.
    # A prior based on all periods limits overfitting to 4Q shooting streaks.
    quarter_weights = weights[complete_indices]
    quarter_weights /= quarter_weights.sum()
    qw = quarter_weights * len(complete)
    exposure = np.array([info["quarter"]["minutes"]
                         for info in complete_infos])
    attempts = np.array([[q["attempts"] for q in r["quarter"]] for r in complete])
    makes = np.array([[q["makes"] for q in r["quarter"]] for r in complete])

    # Closing scenarios are only usable by the structured quarter simulator.
    # Their branch weights therefore align with the verified ``quarter_rows``
    # list, and overtime exposure is separated from the close/lopsided choice.
    closing_rows = [(pos, complete[pos]["closing"])
                    for pos in range(len(complete))
                    if complete_infos[pos]["closing"]["valid"]]
    if len(closing_rows) >= 5:
        close_mask = np.zeros(len(complete), dtype=bool)
        lopsided_mask = np.zeros(len(complete), dtype=bool)
        for pos, feature in closing_rows:
            if feature.get("close"):
                close_mask[pos] = True
            else:
                lopsided_mask[pos] = True
        if close_mask.sum() >= 2 and lopsided_mask.sum() >= 2:
            # Closing usage has its own faster elapsed-day clock: replace the
            # generic 45-day recency factor for branch donor weights with the
            # closing-usage clock, then mildly match each donor's window usage
            # to the recency-decayed branch estimate. Pass only closing-valid
            # features so malformed closing payloads cannot influence usage.
            usage_rows = [
                (info["row"] if info["closing"]["valid"]
                 else {**info["row"], "closing": None})
                for info in eligible_infos
            ]
            usage_estimate = closing.closing_usage_estimate(usage_rows, day)
            ages = np.array([
                max(0, (day - closing._date(complete[pos]["date"])).days)
                for pos in range(len(complete))
            ], dtype=float)
            closing_recency = 2.0 ** (-ages / closing.CLOSING_USAGE_HALF_LIFE)
            base_recency = 2.0 ** (-ages / WEIGHT_HALF_LIFE)
            recency_ratio = closing_recency / np.maximum(base_recency, 1e-12)
            usage_similarity = np.array([
                closing.closing_usage_similarity(
                    complete[pos]["closing"],
                    usage_estimate["close" if complete_infos[pos]["closing"]["close"]
                                   else "lopsided"]["ratePerMinute"])
                if complete_infos[pos]["closing"]["valid"] else 1.0
                for pos in range(len(complete))
            ], dtype=float)
            branch_base = quarter_weights * recency_ratio * usage_similarity
            branch_base /= branch_base.sum()
            close_weights, close_effective = _branch_weights(branch_base, close_mask)
            lopsided_weights, lopsided_effective = _branch_weights(branch_base, lopsided_mask)
            # Overtime is conditional on the branch, then sampled from the
            # player's historical overtime exposure minutes independently.
            close_mass = float(quarter_weights[close_mask].sum())
            lopsided_mass = float(quarter_weights[lopsided_mask].sum())
            ot_close = (
                float(np.dot(quarter_weights[close_mask],
                             [1.0 if complete[pos]["closing"].get("overtime") else 0.0
                              for pos in np.flatnonzero(close_mask)])) / close_mass
                if close_mass > 0 else 0.0
            )
            ot_lopsided = (
                float(np.dot(quarter_weights[lopsided_mask],
                             [1.0 if complete[pos]["closing"].get("overtime") else 0.0
                              for pos in np.flatnonzero(lopsided_mask)])) / lopsided_mass
                if lopsided_mass > 0 else 0.0
            )
            ot_pool = []
            for pos, feature in closing_rows:
                if feature.get("overtime"):
                    seconds = float(complete[pos]["quarter"][4].get("seconds", 0) or 0)
                    if seconds > 0:
                        ot_pool.append(seconds / 60.0)
            if not ot_pool:
                ot_pool = [5.0]
            profile["closingModel"] = {
                "version": closing.CLOSING_VERSION,
                "available": True,
                "closeWeights": close_weights,
                "lopsidedWeights": lopsided_weights,
                "closeWeightsEffective": close_effective,
                "lopsidedWeightsEffective": lopsided_effective,
                "closeGames": int(close_mask.sum()),
                "lopsidedGames": int(lopsided_mask.sum()),
                "overtimeProbabilityIfClose": round(ot_close, 5),
                "overtimeProbabilityIfLopsided": round(ot_lopsided, 5),
                "overtimeExposureMinutes": ot_pool,
                "shrinkGames": 4.0,
                "usageEstimate": usage_estimate,
                "usageHalfLifeDays": closing.CLOSING_USAGE_HALF_LIFE,
                "usageSimilarityScale": closing.CLOSING_USAGE_SIMILARITY_SCALE,
                "usageReliabilityMinutes": closing.CLOSING_USAGE_RELIABILITY_MINUTES,
                "branchRecencyHalfLifeDays": closing.CLOSING_USAGE_HALF_LIFE,
                "baseRecencyHalfLifeDays": WEIGHT_HALF_LIFE,
            }
    minutes = np.einsum("i,ij->j", qw, exposure)
    a = np.einsum("i,ijk->jk", qw, attempts)
    m = np.einsum("i,ijk->jk", qw, makes)
    pool_rate = a.sum(axis=0) / max(minutes.sum(), 1)
    pool_pct = (m.sum(axis=0) + np.array([5, 3.5, 7.5])) / (a.sum(axis=0) + 10)
    profile.update(quarterRows=complete, quarterWeights=qw / len(complete),
                   rates=(a + 30 * pool_rate) / (minutes[:, None] + 30),
                   conversion=(m + 25 * pool_pct) / (a + 25))
    count_parameters = {}
    count_games = {}
    # Base weights over rows with valid reconciled physical exposure preserve
    # the exact released count-weight normalization order for fully valid rows,
    # while each stat uses only independently reconciled stat donors.
    exposure_indices = [
        index for index, info in enumerate(eligible_infos)
        if info["exposure"]["valid"]
    ]
    exposure_weights = weights[exposure_indices]
    if len(exposure_weights) and exposure_weights.sum() > 0:
        exposure_weights /= exposure_weights.sum()
    else:
        exposure_weights = np.zeros(0, dtype=float)
    for stat in PERIOD_COUNTS:
        positions = [
            pos for pos, index in enumerate(exposure_indices)
            if eligible_infos[index]["periodCounts"]["stats"][stat]["valid"]
        ]
        verified = len(positions)
        if verified < 8:
            continue
        w = exposure_weights[positions]
        w = w * verified / w.sum()
        # Cap effective sample size at the number of weighted observations.
        w *= verified / np.dot(w, w)
        minutes_by_period = w @ np.array([
            eligible_infos[exposure_indices[pos]]["exposure"]["minutes"]
            for pos in positions
        ])
        counts = w @ np.array([
            eligible_infos[exposure_indices[pos]]["periodCounts"]["stats"][stat]["values"]
            for pos in positions
        ])
        rare = stat in {"stl", "blk"}
        pooled_count = weights @ np.array([r[stat] for r in rows])
        pooled_minutes = weights @ np.array([r["min"] for r in rows])
        effective_games = 1 / np.dot(weights, weights)
        # Half an event in 30 prior minutes for rare counts keeps a short
        # event-free history from imposing a hard zero.
        rate = ((pooled_count * effective_games + (.5 if rare else 0))
                / (pooled_minutes * effective_games + (30 if rare else 0)))
        prior_minutes = 180 if rare else 90
        prior = prior_minutes * rate
        if prior > 0:
            count_parameters[stat] = (counts + prior, minutes_by_period + prior_minutes)
            count_games[stat] = verified
    profile.update(countParameters=count_parameters, countGames=count_games)
    return attach_contract(profile, selection["coverage"])

def structured_lines(profile, n, rng, use_quarters=True, matchup=None, count_stats=(),
                     closing_probability=None):
    donors = profile["rows"]
    shot_factors = np.array([matchup["attempts"], matchup["attempts"], matchup["freeThrows"]]) if matchup else 1
    has_quarters = use_quarters and "rates" in profile
    if has_quarters:
        quarter_rows = profile["quarterRows"]
        closing_model = profile.get("closingModel")
        closing_applied = bool(closing_model and closing_model.get("available")
                               and closing_probability is not None)
        if closing_applied:
            # Draw the game script from pregame information, then select a
            # verified rotation shape representative of that branch.
            close = rng.random(n) < float(np.clip(closing_probability, 0.0, 1.0))
            picks = np.empty(n, dtype=int)
            if close.any():
                picks[close] = rng.choice(len(quarter_rows), int(close.sum()),
                                          p=closing_model["closeWeights"])
            if (~close).any():
                picks[~close] = rng.choice(len(quarter_rows), int((~close).sum()),
                                           p=closing_model["lopsidedWeights"])
            lines = [dict(quarter_rows[i]) for i in picks]
            exposures = np.array([[q["seconds"] / 60 for q in line["quarter"]] for line in lines])
            # Overtime is a separate component: its probability depends on the
            # branch, and its exposure is drawn from historical overtime games.
            ot_probability = np.where(
                close, float(closing_model.get("overtimeProbabilityIfClose", 0.0)),
                float(closing_model.get("overtimeProbabilityIfLopsided", 0.0)))
            plays_ot = rng.random(n) < ot_probability
            pool = np.asarray(closing_model.get("overtimeExposureMinutes", [5.0]), dtype=float)
            ot_minutes = np.zeros(n)
            if plays_ot.any():
                ot_minutes[plays_ot] = rng.choice(pool, int(plays_ot.sum()))
            exposures[:, 4] = ot_minutes
            # Minutes must follow the sampled exposures (including the
            # separately drawn overtime), not the donor's original box score.
            sampled_minutes = exposures.sum(axis=1)
            for line, minutes in zip(lines, sampled_minutes):
                line["min"] = round(float(minutes), 2)
        else:
            picks = rng.choice(len(quarter_rows), n, p=profile["quarterWeights"])
            lines = [dict(quarter_rows[i]) for i in picks]
            exposures = np.array([[q["seconds"] / 60 for q in line["quarter"]] for line in lines])
        # Keep the minutes in each observed, verified rotation shape intact.
        # A common pace shock links the sampled periods.
        pace = rng.lognormal(-.02, .20, size=n)
        a = rng.poisson(exposures[:, :, None] * profile["rates"] * pace[:, None, None] * shot_factors)
        m = rng.binomial(a, profile["conversion"])
        a, m = a.sum(axis=1), m.sum(axis=1)
    else:
        picks = rng.choice(len(donors), n, p=profile["weights"])
        lines = [dict(donors[i]) for i in picks]
        game = np.array([[d["fga"] - d["fg3a"], d["fg3a"], d["fta"]] for d in donors])
        made = np.array([[d["fgm"] - d["fg3m"], d["fg3m"], d["ftm"]] for d in donors])
        rates = np.average(game, axis=0, weights=profile["weights"]) / max(np.average(
            [d["min"] for d in donors], weights=profile["weights"]), 1)
        pct = (made.sum(axis=0) + np.array([5, 3.5, 7.5])) / (game.sum(axis=0) + 10)
        pace = rng.lognormal(-.02, .20, size=n)
        a = rng.poisson(np.array([line["min"] for line in lines])[:, None] * rates * pace[:, None] * shot_factors)
        m = rng.binomial(a, pct)

    for line, attempts, makes in zip(lines, a, m):
        twos, threes, free = map(int, attempts)
        two_m, three_m, free_m = map(int, makes)
        line.update(fga=twos + threes, fg3a=threes, fta=free, fgm=two_m + three_m,
                    fg3m=three_m, ftm=free_m, pts=2 * two_m + 3 * three_m + free_m)
        line.pop("quarter", None)
        if matchup:
            for key, factor_name in COUNT_MATCHUPS.items():
                multiplier = matchup[factor_name]
                count = line[key]
                line[key] = (int(rng.binomial(count, multiplier)) if multiplier < 1
                             else count + int(rng.poisson(count * (multiplier - 1))))
    if has_quarters and count_stats:
        count_seed = int(rng.integers(2**32))
        for i, stat in enumerate(PERIOD_COUNTS):
            if stat not in count_stats or stat not in profile["countParameters"]:
                continue
            shape, rate = profile["countParameters"][stat]
            stat_rng = np.random.default_rng([count_seed, i])
            factor = matchup.get(COUNT_MATCHUPS.get(stat), 1) if matchup else 1
            # Independent Gamma rate draws give a Poisson predictive mixture
            # with overdispersion. Observed rotation and shared pace link stats.
            stat_rate = stat_rng.gamma(shape, 1 / rate, size=exposures.shape)
            totals = stat_rng.poisson(exposures * stat_rate * pace[:, None] * factor).sum(axis=1)
            for line, total in zip(lines, totals):
                line[stat] = int(total)
    return lines


def samples(profile, seed, n=320, mode="ensemble", matchup=None, historical_weight=.5, count_stats=(),
            closing_probability=None):
    rng = np.random.default_rng(seed)
    n_history = n if mode == "empirical" else (round(n * historical_weight) if mode == "ensemble" else 0)
    picks = rng.choice(len(profile["rows"]), n_history, p=profile["weights"]) if n_history else []
    empirical = [profile["rows"][i] for i in picks]
    structured = (structured_lines(profile, n - n_history, rng, mode != "game_totals", matchup, count_stats,
                                   closing_probability)
                  if n > n_history else [])
    return empirical + structured


def _export_builtin(value):
    """Convert numpy scalars/containers to JSON-safe builtin values."""
    if isinstance(value, dict):
        return {str(key): _export_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_export_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_export_builtin(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _export_scoring_weights(weights):
    if not isinstance(weights, dict):
        try:
            weights = dict(weights or {})
        except (TypeError, ValueError):
            weights = {}
    return {str(key): _export_builtin(value) for key, value in weights.items()}


def _export_scoring_weights_sha256(weights_dict):
    try:
        encoded = json.dumps(weights_dict, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()
    except (TypeError, ValueError):
        encoded = json.dumps(weights_dict, sort_keys=True, separators=(",", ":"),
                             default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _research_line(line):
    """Project one simulated line onto the exact score counts plus minutes."""
    record = {}
    for key in COUNTS:
        value = line.get(key) if key in line else None
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        record[key] = value
    minutes = line.get("min") if "min" in line else None
    if isinstance(minutes, np.generic):
        minutes = minutes.item()
    record["min"] = (float(minutes) if minutes is not None else None)
    return record


def _research_discipline_evidence(source_line):
    """Preserve existing discipline/source evidence metadata, never invent it."""
    record = {}
    if "disciplineVerified" in source_line:
        value = source_line.get("disciplineVerified")
        if isinstance(value, np.bool_):
            value = bool(value)
        value = value if isinstance(value, bool) else (None if value is None else bool(value))
    else:
        value = None
    record["disciplineVerified"] = value
    for key in RESEARCH_DISCIPLINE_EVIDENCE_FIELDS:
        if key == "disciplineVerified" or key not in source_line:
            continue
        record[key] = _export_builtin(source_line.get(key))
    return record


def _canonical_research_line_validation(lines, minutes, score_draws, weights,
                                        scoring_version_value):
    """Apply the A16a canonical line/minute validator lazily to exported draws.

    The validator is imported only when a research export is requested so the
    ordinary released forecast path never imports the canonical scoring module.
    Missing/invalid counts or minutes are reported explicitly per draw instead
    of being zero-filled or fabricated.
    """
    result = {
        "validator": "fantasy_projections.scoring_line",
        "validatorContractVersion": CANONICAL_SCORING_LINE_CONTRACT_VERSION,
        "available": None,
        "valid": None,
        "status": "not_applicable",
        "requiresMinutes": None,
        "scoringVersion": scoring_version_value,
        "errors": [],
        "perDrawErrors": [],
        "invalidDrawCount": 0,
        "validDrawCount": 0,
        "missingCountFields": [],
        "wholeLineRescoreMaxAbsDiff": None,
        "wholeLineRescoreExact": None,
    }
    if not lines:
        result["available"] = None
        return result
    try:
        from . import scoring_line as sl
    except Exception as error:  # pragma: no cover - integration requires A16a
        result.update({
            "available": False,
            "valid": False,
            "status": "validator_unavailable",
            "errors": [f"CANONICAL_VALIDATOR_UNAVAILABLE:{type(error).__name__}: {error}"],
            "invalidDrawCount": len(lines),
        })
        return result
    result["available"] = True
    try:
        result["requiresMinutes"] = bool(sl.requires_minutes(weights or {}))
    except Exception:
        result["requiresMinutes"] = None
    per_draw_errors = []
    valid_count = 0
    all_missing = set()
    minutes_valid = len(minutes) == len(lines)
    minute_values = None
    if minutes_valid:
        try:
            minute_values = sl.validate_minutes_array(
                minutes, label="research export minutes", length=len(lines),
                allow_zero=True)
        except Exception as error:
            minutes_valid = False
            global_minute_error = {
                "code": getattr(error, "code", "invalid_minutes_array"),
                "message": str(error),
            }
        else:
            global_minute_error = None
    else:
        global_minute_error = {
            "code": "minutes_length_mismatch",
            "message": f"minutes length {len(minutes)} does not match draw count {len(lines)}",
        }
    for index, line in enumerate(lines):
        errors = []
        counts = {}
        for field in COUNTS:
            value = line.get(field)
            if value is None:
                all_missing.add(field)
            else:
                counts[field] = value
        if global_minute_error is not None:
            errors.append(dict(global_minute_error))
        elif minutes_valid:
            try:
                sl.validate_minutes_value(
                    minute_values[index], label=f"draw {index} minutes",
                    allow_zero=True)
            except Exception as error:
                errors.append({
                    "code": getattr(error, "code", "invalid_minutes"),
                    "message": str(error),
                })
        try:
            canonical = sl.validate_scoring_line(
                counts, require_complete=True,
                context=f"research export draw {index}")
            if minutes_valid and minute_values is not None:
                rescored = sl.score_scoring_line(
                    canonical, weights or {}, minutes=float(minute_values[index]),
                    context=f"research export draw {index}")
                stored = (float(score_draws[index])
                          if index < len(score_draws) else None)
                if stored is None or abs(float(rescored) - stored) > 1e-9:
                    errors.append({
                        "code": "score_draw_mismatch",
                        "message": (
                            f"canonical rescore {rescored} does not match "
                            f"exported scoreDraws[{index}]={stored}"),
                    })
            else:
                errors.append({
                    "code": "missing_minutes",
                    "message": f"cannot rescore draw {index} without aligned minutes",
                })
        except Exception as error:
            errors.append({
                "code": getattr(error, "code", "invalid_scoring_line"),
                "message": str(error),
            })
        if errors:
            per_draw_errors.append({"drawIndex": index, "errors": errors})
        else:
            valid_count += 1
    result["perDrawErrors"] = per_draw_errors
    result["validDrawCount"] = valid_count
    result["invalidDrawCount"] = len(lines) - valid_count
    result["missingCountFields"] = sorted(all_missing)
    if all_missing:
        result["errors"].append({
            "code": "missing_required_scoring_fields",
            "message": ("exported draws lack required counts: "
                        + ",".join(sorted(all_missing))),
        })
    if per_draw_errors:
        seen_codes = {item.get("code") for item in result["errors"]}
        for entry in per_draw_errors:
            for error in entry["errors"]:
                code = error.get("code")
                if code not in seen_codes:
                    seen_codes.add(code)
                    result["errors"].append(dict(error))
    if global_minute_error is not None:
        if not any(item.get("code") == global_minute_error["code"]
                   for item in result["errors"]):
            result["errors"].append(dict(global_minute_error))
    if not per_draw_errors and minutes_valid and minute_values is not None:
        try:
            fields = {field: [line[field] for line in lines] for field in COUNTS}
            resolved = sl.resolve_box_arrays(
                fields, context="research export whole lines")
            rescored = sl.score_box_arrays(
                resolved["fields"], weights or {},
                minutes=[float(x) for x in minute_values],
                context="research export whole lines")
            stored = [float(value) for value in score_draws]
            if len(stored) == len(rescored):
                max_diff = max(
                    (abs(float(a) - float(b)) for a, b in zip(rescored, stored)),
                    default=0.0)
                result["wholeLineRescoreMaxAbsDiff"] = max_diff
                result["wholeLineRescoreExact"] = bool(max_diff <= 1e-9)
                if not result["wholeLineRescoreExact"]:
                    result["errors"].append({
                        "code": "whole_line_score_draw_mismatch",
                        "message": f"whole-line canonical rescore max abs diff {max_diff}",
                    })
            else:
                result["wholeLineRescoreExact"] = False
                result["errors"].append({
                    "code": "score_draw_length_mismatch",
                    "message": "scoreDraws length does not match exported draws",
                })
        except Exception as error:
            result["wholeLineRescoreExact"] = False
            result["errors"].append({
                "code": getattr(error, "code", "whole_line_validation_error"),
                "message": str(error),
            })
    else:
        result["wholeLineRescoreExact"] = False
    valid = bool(
        not per_draw_errors and not result["errors"] and all_missing == set()
        and result["wholeLineRescoreExact"] is True)
    result["valid"] = valid
    if valid:
        result["status"] = "valid"
    elif all_missing:
        result["status"] = "missing_required_counts"
    elif not minutes_valid or any(
            error.get("code") in {"missing_minutes", "invalid_minutes",
                                  "nonfinite_minutes", "negative_minutes",
                                  "minutes_exceed_cap", "minutes_length_mismatch"}
            for entry in per_draw_errors for error in entry["errors"]):
        result["status"] = "invalid_minutes"
    else:
        result["status"] = "invalid"
    return _export_builtin(result)


def _research_line_evidence_status(lines, missing_counts, line_validation,
                                   forecast_basis):
    if not lines:
        return "not_applicable" if forecast_basis in {
            "official_status_zero", "unavailable"} else "empty"
    if any(missing_counts):
        return "missing_required_count_evidence"
    validation_status = line_validation.get("status")
    if validation_status == "valid" and line_validation.get("valid") is True:
        return "complete"
    if validation_status == "invalid_minutes":
        return "invalid_minute_evidence"
    if validation_status == "validator_unavailable":
        return "canonical_validator_unavailable"
    return "invalid_line_evidence"


def _research_payload(*, forecast_basis, seed, score_version, draws=None,
                      raw_fpts=None, minutes_draws=None, scenario_prefix=None,
                      weights=None, profile=None, calibration_version=None,
                      calibration_applied=False, calibration_indices=None,
                      role_applied=False, matchup_applied=False,
                      closing_applied=False, joint_applied=False,
                      historical_weight=0.0, stats_arm="shared_scored_draws",
                      status_override=None, unavailable_reason=None,
                      reason_codes=(), scenario_identity=None, context=None):
    """Private opt-in research export of the final calibrated score lines.

    Only ``forecast(..., research_export=True)`` attaches this object.  The
    normal forecast response is unchanged byte-for-byte when the flag is off.
    Lines are taken from the same ``draws`` list used to compute ``raw_fpts``
    after calibration indices and permutation have been applied, in exact
    order.  No extra random draws are consumed and no discipline or count
    values are inferred or fabricated.  A03a additionally applies the A16a
    canonical scoring-line/whole-line validator lazily and records explicit
    validation results/errors without altering the generated lines or scores.
    """
    draws = list(draws or ())
    raw_fpts = list(raw_fpts or ())
    minutes_draws = ([float(value) for value in minutes_draws]
                     if minutes_draws is not None else [])
    identity = scenario_identity or (
        scenario_prefix if scenario_prefix else
        f"{profile.get('playerId') if profile else 'unknown'}|draw")
    scenario_ids = [f"{identity}::draw::{index:04d}"
                    for index in range(len(draws))]
    lines = [_research_line(line) for line in draws]
    score_draws = [float(value) for value in raw_fpts]
    missing_counts = [
        [key for key in COUNTS if line.get(key) is None] for line in lines
    ]
    discipline_evidence = [
        _research_discipline_evidence(source_line) for source_line in draws
    ]
    discipline_per_draw = [item["disciplineVerified"]
                           for item in discipline_evidence]
    required_discipline = bool(weights and (weights.get("tf") or weights.get("ff")))
    verified = sum(value is True for value in discipline_per_draw)
    missing = sum(value is None for value in discipline_per_draw)
    unverified = len(discipline_per_draw) - verified - missing
    if not lines:
        discipline_status = "not_applicable"
    elif missing and unverified:
        discipline_status = "mixed_missing_and_unverified"
    elif missing:
        discipline_status = "missing"
    elif unverified:
        discipline_status = "partially_verified"
    else:
        discipline_status = "verified"
    missing_discipline_fields = []
    for source_line in draws:
        missing_discipline_fields.append([
            field for field in ("tf", "ff")
            if source_line.get(field) is None
        ])
    line_validation = _canonical_research_line_validation(
        lines, minutes_draws, score_draws, weights, score_version)
    line_evidence_complete = bool(
        lines and not any(missing_counts)
        and line_validation.get("valid") is True)
    line_evidence_status = _research_line_evidence_status(
        lines, missing_counts, line_validation, forecast_basis)
    weights_dict = _export_scoring_weights(weights)
    payload = {
        "contractVersion": RESEARCH_EXPORT_CONTRACT_VERSION,
        "exportSchemaVersion": RESEARCH_EXPORT_SCHEMA_VERSION,
        "exportSchemaRevision": RESEARCH_EXPORT_SCHEMA_REVISION,
        "scoreLineContractVersion": RESEARCH_EXPORT_CONTRACT_VERSION,
        "canonicalScoringLineContractVersion": CANONICAL_SCORING_LINE_CONTRACT_VERSION,
        "forecastBasis": forecast_basis,
        "drawCount": len(lines),
        "seed": int(seed) if seed is not None else None,
        "modelVersion": VERSION,
        "scoringVersion": score_version,
        "scoringWeights": weights_dict,
        "scoringWeightsSha256": _export_scoring_weights_sha256(weights_dict),
        "columns": list(COUNTS),
        "scenarioIds": scenario_ids,
        "lines": lines,
        "minutes": minutes_draws,
        "scoreDraws": score_draws,
        "discipline": {
            "requiredByScoring": required_discipline,
            "verifiedCount": verified,
            "unverifiedCount": unverified,
            "missingCount": missing,
            "allVerified": bool(lines) and verified == len(lines),
            "anyMissing": bool(missing),
            "status": discipline_status,
            "perDraw": discipline_per_draw,
            "evidencePerDraw": discipline_evidence,
            "missingFieldsPerDraw": missing_discipline_fields,
        },
        "missingCountsPerDraw": missing_counts,
        "lineEvidenceComplete": line_evidence_complete,
        "lineEvidenceStatus": line_evidence_status,
        "lineValidation": line_validation,
        "calibration": {
            "status": ("held_out_rank_adjustment" if calibration_applied
                       else "preliminary"),
            "version": calibration_version,
            "applied": bool(calibration_applied),
            "indices": ([int(value) for value in calibration_indices]
                        if calibration_indices is not None else None),
        },
        "flags": {
            "calibrationApplied": bool(calibration_applied),
            "roleApplied": bool(role_applied),
            "matchupApplied": bool(matchup_applied),
            "closingApplied": bool(closing_applied),
            "jointApplied": bool(joint_applied),
            "historicalWeight": float(historical_weight or 0.0),
            "statsArm": stats_arm,
            "statsArmDiffersFromScoreArm": bool(stats_arm != "shared_scored_draws"),
            "canonicalValidationApplied": bool(
                line_validation.get("available") and lines),
            "canonicalValidationValid": line_validation.get("valid"),
            "canonicalValidatorVersion": CANONICAL_SCORING_LINE_CONTRACT_VERSION,
            "lineEvidenceComplete": line_evidence_complete,
            "lineEvidenceStatus": line_evidence_status,
            "disciplineRequiredByScoring": required_discipline,
            "disciplineEvidenceStatus": discipline_status,
            "exportSchemaVersion": RESEARCH_EXPORT_SCHEMA_VERSION,
        },
        "context": _export_builtin(dict(context or {})),
        "statusOverride": status_override,
        "externalZeroOverride": bool(status_override is not None),
        "unavailableReason": unavailable_reason,
        "reasonCodes": list(reason_codes or ()),
    }
    return payload


def forecast(player, game, rows, weights, injury, n=320, profile=None, matchup=None, calibration=None,
             role_context=None, closing_probability=None, joint_config=None, seed=None,
             issued_at=None, lead_calibration=None, lead_timing=None,
             research_export=False, lead_release=None):

    # Explicitly normalize missing/ambiguous status (e.g. same-publication
    # conflicting durable editions with status=None) to unknown.  Ambiguity alone
    # never triggers the official Out/Doubtful zero override; only a verified
    # non-empty Out/Doubtful status does.
    if isinstance(injury, dict) and injury:
        raw_status = injury.get("status")
        if raw_status is None or not str(raw_status).strip():
            status = "unknown"
        else:
            status = str(raw_status).strip().casefold()
        availability = dict(injury)
        if status == "unknown":
            availability["status"] = "unknown"
            if injury.get("ambiguous"):
                availability["ambiguous"] = True
            if raw_status in (None, "") or not str(raw_status).strip():
                availability["statusRaw"] = raw_status
        # Additive source/authority provenance for every selected live
        # availability record (Sleeper primary or official PDF secondary).
        status_source = (
            availability.get("statusSource")
            or availability.get("source")
            or "UNKNOWN")
        availability.setdefault("statusSource", status_source)
        availability.setdefault("source", status_source)
        availability.setdefault(
            "statusRaw",
            injury.get("rawStatus", raw_status))
        availability.setdefault(
            "observedAt",
            injury.get("observedAt")
            or injury.get("statusPublishedAt")
            or injury.get("publishedAt"))
        availability.setdefault(
            "conflict", bool(injury.get("conflict")))
    else:
        status = "unknown"
        availability = {
            "status": "unknown",
            "statusSource": "UNKNOWN",
            "source": "UNKNOWN",
            "statusRaw": None,
            "observedAt": None,
            "conflict": False,
        }
    score_version = scoring_version(weights)
    base = {"playerId": player["id"], "gameId": game["id"], "week": game["week"], "date": game["date"],
            "opponent": game["away"] if player["team"] == game["home"] else game["home"],
            "tipoff": game.get("tipoff") or game.get("verifiedTipoff"),
            "weekAssignmentSource": game.get("weekAssignmentSource", "saved_schedule_week"),
            "weekAssignmentVerified": bool(game.get("weekAssignmentVerified", False)),
            "availability": availability}
    from . import lead_calibration as lead_model
    score_version = scoring_version(weights)
    pooled_cdf = calibration.get("cdf") if calibration else None
    pooled_version = lead_model.pooled_calibration_version(calibration)
    if lead_release is None and isinstance(lead_calibration, dict):
        lead_release = lead_calibration.get("_release")
    lead_selection = lead_model.select_calibration(
        lead_calibration,
        issued_at=issued_at or game.get("issuedAt") or game.get("issued"),
        tipoff=game.get("tipoff") or game.get("verifiedTipoff"),
        pooled_cdf=pooled_cdf,
        model_version=VERSION,
        scoring_version=score_version,
        timing=lead_timing,
        release=lead_release,
        pooled_version=pooled_version,
    )
    lead_metadata = dict(lead_selection["metadata"])
    lead_metadata["pooledCalibrationVersion"] = pooled_version
    artifact_version = lead_metadata.get("calibrationVersion")
    candidate_applied = bool(lead_metadata.get("candidateApplied"))
    effective_version = (artifact_version if candidate_applied and artifact_version
                         else pooled_version)
    lead_metadata["effectiveCalibrationVersion"] = effective_version
    lead_metadata["calibrationVersion"] = effective_version
    selected_cdf = lead_selection["cdf"]
    if "appliedMapSource" in lead_metadata:
        if candidate_applied:
            lead_metadata["appliedMapSource"] = "released_lead_specific"
            lead_metadata["appliedMapVersion"] = artifact_version
        elif selected_cdf is not None:
            lead_metadata["appliedMapSource"] = "released_pooled"
            lead_metadata["appliedMapVersion"] = pooled_version
        else:
            lead_metadata["appliedMapSource"] = "none"
            lead_metadata["appliedMapVersion"] = None

    def lead_fields(application_status):
        metadata = dict(lead_metadata)
        metadata["applicationStatus"] = application_status
        metadata["appliedToProjection"] = bool(application_status == "assumes_playing"
                                               and selected_cdf is not None)
        return {
            "calibrationVersion": metadata.get("calibrationVersion"),
            "leadBucket": metadata.get("leadBucket"),
            "leadHours": metadata.get("leadHours"),
            "calibrationSampleSizes": metadata.get("sampleSizes"),
            "calibrationFallbackStatus": metadata.get("fallbackStatus"),
            "calibrationFallbackReason": metadata.get("fallbackReason"),
            "leadCalibration": metadata,
        }

    def research_scenario_identity(identity_seed=None) -> str:
        option = research_export if isinstance(research_export, dict) else {}
        explicit = option.get("caseId") or option.get("scenarioPrefix")
        if explicit:
            return str(explicit)
        game_identity = game.get("id", game.get("gameId"))
        seed_value = seed if identity_seed is None else identity_seed
        return f"{player['id']}|{game_identity}|{game.get('date')}|{seed_value}"

    def research_export_seed():
        if seed is None:
            return int(hashlib.sha256(
                f"{player['id']}:{SIMULATION_SEED_VERSION}".encode()
            ).hexdigest()[:16], 16)
        try:
            return int(seed)
        except (TypeError, ValueError):
            return seed

    def research_artifact_context():
        artifact = (calibration.get("_artifact")
                    if isinstance(calibration, dict)
                    and isinstance(calibration.get("_artifact"), dict) else {})
        source = calibration.get("source") if isinstance(calibration, dict) else None
        return artifact, source

    def research_calibration_context(*, applied, status, version):
        artifact, source = research_artifact_context()
        lead_context = {
            "calibrationVersion": lead_metadata.get("calibrationVersion"),
            "pooledCalibrationVersion": lead_metadata.get("pooledCalibrationVersion"),
            "leadBucket": lead_metadata.get("leadBucket"),
            "fallbackStatus": lead_metadata.get("fallbackStatus"),
            "fallbackReason": lead_metadata.get("fallbackReason"),
            "candidateApplied": bool(lead_metadata.get("candidateApplied")),
        }
        if "appliedMapSource" in lead_metadata:
            lead_context.update({
                "effectiveCalibrationVersion": lead_metadata.get(
                    "effectiveCalibrationVersion"),
                "releaseVersion": lead_metadata.get("releaseVersion"),
                "appliedMapSource": lead_metadata.get("appliedMapSource"),
                "appliedMapVersion": lead_metadata.get("appliedMapVersion"),
            })
        return {
            "status": status,
            "version": version,
            "applied": bool(applied),
            "available": bool(selected_cdf is not None),
            "configured": calibration is not None,
            "source": source,
            "artifactKey": artifact.get("key"),
            "fitCutoff": artifact.get("fitCutoff"),
            "availableAt": artifact.get("availableAt"),
            "legacy": artifact.get("legacy"),
            "strictProspective": artifact.get("strictProspective"),
            "approximationLabels": _export_builtin(
                list(artifact.get("approximationLabels") or [])),
            "lead": lead_context,
        }

    def research_base_context(forecast_basis, *, calibration_applied,
                              calibration_version, reason):
        return {
            "forecastBasis": forecast_basis,
            "calibration": research_calibration_context(
                applied=calibration_applied, status=reason,
                version=calibration_version),
            "role": {
                "applied": False, "available": False,
                "version": None, "hmmVersion": None,
            },
            "matchup": {
                "applied": False, "available": bool(matchup),
            },
            "closing": {
                "applied": False, "available": False,
                "version": None, "reason": reason,
            },
            "joint": {
                "applied": False, "enabled": False,
                "mode": None, "reason": reason,
            },
            "historicalWeight": 0.0,
            "statsArm": "shared_scored_draws",
        }

    if status in {"out", "doubtful"}:
        result = {**base, **lead_fields("official_status_zero"),
                  "forecastBasis": "official_status_zero", "projectedFpts": quantiles([0]),
                  "minutesIfPlays": None,
                  "thresholdStats": thresholds.official_zero_statistics(
                      scoring_version=score_version, model_version=VERSION, issued_at=issued_at),
                  "jointSimulator": joint.metadata(applied=False, reason="OFFICIAL_STATUS_ZERO"),
                  "reasonCodes": [status.upper()]}
        if research_export:
            export_seed = research_export_seed()
            result["_research"] = _research_payload(
                forecast_basis="official_status_zero", seed=export_seed,
                score_version=score_version, weights=weights,
                scenario_identity=research_scenario_identity(export_seed),
                status_override=status,
                reason_codes=result["reasonCodes"],
                context=research_base_context(
                    "official_status_zero", calibration_applied=False,
                    calibration_version=effective_version,
                    reason="OFFICIAL_STATUS_ZERO"))
        return result
    profile = profile or make_profile(rows, player.get("nbaTeamId", player["team"]),
                                      date.fromisoformat(game["date"]), role_context=role_context)
    if profile is None:
        reason_code = "NO_PLAYED_HISTORY"
        diagnosis = None
        if rows:
            from . import profile_donors
            selection = profile_donors.select_profile_donors(
                rows, date.fromisoformat(game["date"]))
            candidate_coverage = selection["coverage"]
            if (candidate_coverage.get("excludedRows")
                    or candidate_coverage.get("preWindowExcludedReasons")):
                diagnosis = candidate_coverage
                if candidate_coverage.get("missingScoreFields"):
                    reason_code = "MISSING_REQUIRED_COUNT_EVIDENCE"
                elif candidate_coverage.get("excludedReasons"):
                    reason_code = "INVALID_DONOR_HISTORY"
        result = {**base, **lead_fields("unavailable"),
                  "forecastBasis": "unavailable", "projectedFpts": None,
                  "thresholdStats": thresholds.unavailable_statistics(
                      scoring_version=score_version, model_version=VERSION, issued_at=issued_at),

                  "jointSimulator": joint.metadata(applied=False, reason=reason_code),
                  "reasonCodes": [reason_code]}
        if diagnosis is not None:
            result["donorCoverage"] = diagnosis
        if research_export:
            export_seed = research_export_seed()
            result["_research"] = _research_payload(
                forecast_basis="unavailable", seed=export_seed,
                score_version=score_version, weights=weights,
                scenario_identity=research_scenario_identity(export_seed),
                unavailable_reason=reason_code,
                reason_codes=result["reasonCodes"],
                context=research_base_context(
                    "unavailable", calibration_applied=False,
                    calibration_version=effective_version,
                    reason="UNAVAILABLE"))
        return result
    if seed is None:
        seed = int(hashlib.sha256(f"{player['id']}:{SIMULATION_SEED_VERSION}".encode()).hexdigest()[:16], 16)
    else:
        if isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        seed = int(seed)

    applied_matchup = bool(matchup and calibration and calibration.get("matchupEnabled"))
    historical_weight = calibration.get("historicalWeight", 0) if calibration else 0
    count_stats = tuple(stat for stat in (calibration or {}).get("countStats", ())
                        if stat in profile.get("countParameters", {}))
    stat_selection = tuple(stat for stat in (calibration or {}).get("boxScoreCountStats", ())
                           if stat in profile.get("countParameters", {}))
    if joint_config is None:
        joint_config = (calibration or {}).get("jointSimulator")
    if joint_config is True:
        joint_config = {"enabled": True}
    elif joint_config is not None and joint_config is not False and not isinstance(joint_config, dict):
        raise ValueError("joint_config must be a mapping, true or none")
    joint_enabled = bool(isinstance(joint_config, dict) and joint_config.get("enabled"))
    joint_mode = None
    joint_weight = 1.0
    joint_effective_channels = ()
    joint_fallback_reason = None
    joint_blend_count = 0
    joint_mixture_share = 0.0
    joint_effective_mode = None
    if joint_enabled:
        joint_mode = joint_config.get("mode", "joint")
        if joint_mode not in {"joint", "blend"}:
            raise ValueError("joint mode must be joint or blend")
        configured_weight = joint_config.get("blendWeight")
        if configured_weight is None:
            joint_weight = 1.0 if joint_mode == "joint" else .5
        else:
            if isinstance(configured_weight, (bool, np.bool_)):
                raise ValueError("joint blendWeight must be between 0 and 1")
            try:
                joint_weight = float(configured_weight)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("joint blendWeight must be between 0 and 1") from None
        if not np.isfinite(joint_weight) or not 0.0 <= joint_weight <= 1.0:
            raise ValueError("joint blendWeight must be between 0 and 1")
        if joint_mode == "joint" and configured_weight is not None and joint_weight != 1.0:
            raise ValueError("joint mode requires blendWeight 1.0; use mode blend for fractional weights")
        requested_channels = joint_config.get("channels")
        if requested_channels is None:
            requested_channels = joint.REORDER_CHANNELS
        reorder_minutes = joint_config.get("reorderMinutes")
        if reorder_minutes is not None and not isinstance(reorder_minutes, bool):
            raise ValueError("joint reorderMinutes must be a boolean")
        joint_effective_channels = joint.normalize_channels(
            requested_channels, reorder_minutes=reorder_minutes)
    joint_count_stats = tuple(stat for stat in ((joint_config or {}).get("countStats") or stat_selection)
                              if stat in profile.get("countParameters", {}))
    n_history = n if historical_weight >= 1.0 else (round(n * historical_weight) if historical_weight else 0)
    structured_count = n - n_history
    joint_applied = bool(joint_enabled and "rates" in profile and joint_count_stats
                         and joint_weight > 0 and structured_count > 0)
    if joint_applied:
        try:
            joint.validate_donor_profile(profile, joint_effective_channels)
        except joint.JointDonorError:
            joint_fallback_reason = "JOINT_DONOR_HISTORY_UNAVAILABLE"
            joint_applied = False
    if joint_applied:
        if joint_mode == "joint" or joint_weight >= 1.0:
            joint_blend_count = structured_count
            joint_effective_mode = "joint"
        else:
            joint_blend_count = joint.blend_count(structured_count, joint_weight)
            if joint_blend_count <= 0:
                joint_fallback_reason = "JOINT_BLEND_ZERO_DRAWS"
                joint_applied = False
            elif joint_blend_count >= structured_count:
                joint_effective_mode = "joint"
            else:
                joint_effective_mode = "blend"
        if joint_applied:
            joint_mixture_share = joint_blend_count / float(n)
    if joint_applied:
        rng = np.random.default_rng(seed)
        picks = rng.choice(len(profile["rows"]), n_history, p=profile["weights"]) if n_history else []
        empirical = [profile["rows"][i] for i in picks]
        mode = "quarter" if "rates" in profile else "game_totals"
        # Reuse the same marginal-draw RNG stream as the count-only/current
        # arms so the joint candidate is compared on paired marginal draws.
        joint_base = structured_lines(profile, structured_count, rng, mode != "game_totals",
                                      matchup if applied_matchup else None, joint_count_stats,
                                      closing_probability)
        reordered = joint.rank_reorder_lines(joint_base, profile,
                                             np.random.default_rng([seed, 402]),
                                             channels=joint_effective_channels)
        if joint_effective_mode == "joint":
            structured_draws = reordered
        else:
            current_rng = np.random.default_rng(seed)
            if n_history:
                current_rng.choice(len(profile["rows"]), n_history, p=profile["weights"])
            current = structured_lines(profile, structured_count, current_rng, mode != "game_totals",
                                       matchup if applied_matchup else None, count_stats,
                                       closing_probability)
            structured_draws = joint.blend_lines(current, reordered, joint_weight, seed=seed + 404)
        draws = empirical + structured_draws
    else:
        draws = samples(profile, seed, n, mode="ensemble" if historical_weight else "quarter",
                        matchup=matchup if applied_matchup else None, historical_weight=historical_weight,
                        count_stats=count_stats, closing_probability=closing_probability)
    raw_fpts = [score(line, weights) for line in draws]
    cdf = selected_cdf
    calibration_indices = None
    if cdf is not None:
        from .calibration import weighted_draws
        indices = weighted_draws(raw_fpts, cdf)
        # Restore pseudorandom draw order after resampling by score rank.
        indices = np.random.default_rng(seed + 1).permutation(indices)
        draws = [draws[i] for i in indices]
        raw_fpts = [raw_fpts[i] for i in indices]
        calibration_indices = indices
    fpts = sorted(raw_fpts)
    q = quantiles(fpts)
    minutes_draws = [float(line["min"]) for line in draws]
    threshold_stats = thresholds.forecast_statistics(
        raw_fpts, minutes_draws, scoring_version=score_version,
        model_version=VERSION, issued_at=issued_at)
    # Per-stat validation uses the raw quarter model. Its marginal distributions
    # have their own release gate because fantasy scoring also depends on how
    # the box-score categories move together. Calibration selection is applied
    # to the same whole-line positions so minutes and box-score components stay
    # paired with the calibrated fantasy-score draws.
    box_lines = (draws if joint_applied else
                 (samples(profile, seed, n, mode="quarter", count_stats=stat_selection,
                          closing_probability=closing_probability)
                  if stat_selection else draws))
    if calibration_indices is not None and box_lines is not draws:
        box_lines = [box_lines[i] for i in calibration_indices]
    stat_draws = {key: np.array([line[key] for line in box_lines]) for key in ("pts", "fg3m", *PERIOD_COUNTS)}
    stat_draws["reb"] = stat_draws["oreb"] + stat_draws["dreb"]
    closing_model = profile.get("closingModel")
    # Closing scenarios reshape the structured quarter simulator. The
    # empirical component of a calibrated blend keeps its historical rows
    # unchanged, so an all-empirical projection does not apply them.
    structured_draw_share = max(0.0, min(1.0, 1.0 - float(historical_weight)))
    closing_applied = bool(closing_model and closing_model.get("available")
                           and closing_probability is not None and "rates" in profile
                           and structured_draw_share > 0.0)
    closing_output = None
    if closing_model and closing_model.get("available") and "rates" in profile:
        usage = closing_model.get("usageEstimate") or {}
        closing_output = {
            "version": closing_model.get("version"),
            "available": True,
            "appliedToProjection": closing_applied,
            "structuredDrawShare": round(structured_draw_share, 4),
            "applicationScope": ("structured quarter simulator; empirical blend rows are unchanged"
                                 if structured_draw_share < 1.0 else "structured quarter simulator"),
            "probabilityClose": (round(float(closing_probability), 5)
                                 if closing_probability is not None else None),
            "probabilityLopsided": (round(1.0 - float(closing_probability), 5)
                                    if closing_probability is not None else None),
            "closeDonorGames": closing_model.get("closeGames"),
            "lopsidedDonorGames": closing_model.get("lopsidedGames"),
            "overtimeProbabilityIfClose": closing_model.get("overtimeProbabilityIfClose"),
            "overtimeProbabilityIfLopsided": closing_model.get("overtimeProbabilityIfLopsided"),
            "overtimeHandling": "separate branch; exposure sampled independently from historical overtime games",
            "rule": "final 5:00 of Q4; close means |margin at window start| <= 8",
            "closingUsage": ({
                "definition": usage.get("definition"),
                "attemptsDefinition": usage.get("attemptsDefinition"),
                "halfLifeDays": usage.get("halfLifeDays"),
                "priorMinutes": usage.get("priorMinutes"),
                "overallRatePerMinute": (usage.get("all") or {}).get("ratePerMinute"),
                "closeRatePerMinute": (usage.get("close") or {}).get("ratePerMinute"),
                "lopsidedRatePerMinute": (usage.get("lopsided") or {}).get("ratePerMinute"),
                "closeGames": (usage.get("close") or {}).get("games"),
                "lopsidedGames": (usage.get("lopsided") or {}).get("games"),
                "clock": "elapsed_calendar_days",
            } if usage else None),
        }
    elif closing_model is not None:
        closing_output = {
            "available": False, "appliedToProjection": False,
            "reason": ("INSUFFICIENT_RECONCILED_CLOSING_GAMES"
                       if not closing_model.get("available") else "QUARTER_FEATURES_REQUIRED"),
        }
    if closing_applied:
        closing_reason = "CLOSING_SCENARIOS_APPLIED"
    elif closing_model is None or not closing_model.get("available") or "rates" not in profile:
        closing_reason = "CLOSING_HISTORY_UNAVAILABLE"
    elif closing_probability is None:
        closing_reason = "CLOSING_PROBABILITY_UNAVAILABLE"
    else:
        closing_reason = "CLOSING_EMPIRICAL_BLEND_ONLY"
    if joint_applied:
        joint_reason = ("JOINT_RANK_REORDER_APPLIED" if joint_effective_mode == "joint"
                        else "JOINT_CURRENT_BLEND_APPLIED")
    elif joint_enabled:
        if "rates" not in profile or not joint_count_stats:
            joint_reason = "INSUFFICIENT_QUARTER_COUNT_HISTORY"
        elif joint_weight <= 0:
            joint_reason = "JOINT_WEIGHT_ZERO"
        elif structured_count <= 0:
            joint_reason = "JOINT_EMPIRICAL_ONLY"
        elif joint_fallback_reason:
            joint_reason = joint_fallback_reason
        else:
            joint_reason = "JOINT_NOT_APPLICABLE"
    else:
        joint_reason = "OPTIONAL_CANDIDATE_NOT_ACTIVE"
    joint_output = {**joint.metadata(
        applied=joint_applied, mode=joint_effective_mode if joint_applied else None,
        blend_weight=((round(joint_blend_count / structured_count, 4))
                      if joint_applied and joint_effective_mode == "blend" else None),
        count_stats=joint_count_stats if joint_applied else (), reason=joint_reason,
        channels=(list(joint_effective_channels) if joint_enabled else None),
        minutes_reordered=(joint.MIN_CHANNEL in joint_effective_channels if joint_enabled else None),
        mixture_share=(joint_mixture_share if joint_enabled else None),
        requested_mode=(joint_mode if joint_enabled else None),
        configured_blend_weight=(joint_weight if joint_enabled else None)),
        "modelVersion": VERSION}
    result = {**base, **lead_fields("assumes_playing"),
            "forecastBasis": "assumes_playing", "projectedFpts": q,
            "iqrWidth": round(q["p75"] - q["p25"], 2),
            "minutesIfPlays": quantiles(minutes_draws),
            "thresholdStats": threshold_stats,
            "statsIfPlays": {key: quantiles(values) for key, values in stat_draws.items()},
            "rareEventOddsIfPlays": {stat: {"pAtLeastOne": round(float((stat_draws[stat] >= 1).mean()), 5),
                                           "pAtLeastTwo": round(float((stat_draws[stat] >= 2).mean()), 5)}
                                     for stat in ("blk", "stl")},
            "quarterModeledStats": list(stat_selection),
            "fantasyScoreQuarterModeledStats": list(count_stats),
            "verifiedQuarterCountGames": profile.get("countGames", {}),
            "sample": {"games": len(profile["rows"]), "quarterGames": profile["quarterGames"],
                       "fourthQuarterMinutes": profile["quarterMinutes"], "recentStarts": profile["recentStarts"],
                       "recentRoleGames": profile["roleGames"]},
            "calibrationStatus": "held_out_rank_adjustment" if cdf is not None else "preliminary",
            "historicalBlendWeight": historical_weight,
            "roleModel": profile.get("roleContext"),
            "closingScenarios": closing_output,
            "jointSimulator": joint_output,
            "matchup": ({k: matchup[k] for k in ("estimatedPace", "opponentDefensiveRating",
                                                 "opponentTurnoversPer100", "opponentMissedFGPer100",
                                                 "sampleGames", "through")} | {"appliedToProjection": applied_matchup})
                       if matchup else None,
            "reasonCodes": [
                "QUARTER_FEATURES" if "rates" in profile else "GAME_TOTALS_FALLBACK",
                "MATCHUP_CONTEXT_APPLIED" if applied_matchup else "MATCHUP_CONTEXT_NOT_APPLIED",
                *(["FAST_ROLE_STATE_APPLIED"] if profile.get("roleContext") else ["FAST_ROLE_STATE_NOT_SUPPLIED"]),
                closing_reason,
                *([joint_reason] if (joint_applied or joint_enabled) else []),
                *([] if len(profile["rows"]) >= 10 else ["THIN_HISTORY"]),
                *(["DISCIPLINE_PARTIALLY_VERIFIED"] if (weights.get("tf") or weights.get("ff"))
                  and any(not r.get("disciplineVerified") for r in profile["rows"]) else []),
            ],
            # The public API removes the samples. Keep their alignment intact
            # for the stored same-week simulation and exact score comparisons.
            "_draws": raw_fpts,
            "_minutesDraws": minutes_draws}
    # Expose explicit malformed-donor coverage without changing the schema or
    # digest of fully valid forecasts (where no invalid donor exists).
    donor_coverage = profile.get("donorCoverage")
    if isinstance(donor_coverage, dict) and donor_coverage.get("hasInvalidDonors"):
        result["donorCoverage"] = donor_coverage
    if research_export:
        role_context_value = profile.get("roleContext") or {}
        stats_arm = ("shared_scored_draws" if box_lines is draws
                     else "standalone_quarter_arm")
        closing_model_value = closing_model or {}
        closing_available = bool(closing_model_value.get("available"))
        context = {
            "forecastBasis": "assumes_playing",
            "calibration": research_calibration_context(
                applied=bool(cdf is not None),
                status=result.get("calibrationStatus"),
                version=(effective_version if selected_cdf is not None else None)),
            "role": {
                "applied": bool(profile.get("roleContext")),
                "available": bool(profile.get("roleContext")),
                "version": role_context_value.get("version"),
                "hmmVersion": role_context_value.get("hmmVersion"),
                "startModel": role_context_value.get("startModel"),
                "expectedMinutes": role_context_value.get("expectedMinutes"),
                "predictiveMinutes": role_context_value.get("predictiveMinutes"),
            },
            "matchup": {
                "applied": bool(applied_matchup),
                "available": bool(matchup),
                "estimatedPace": (matchup or {}).get("estimatedPace"),
                "opponentDefensiveRating": (matchup or {}).get(
                    "opponentDefensiveRating"),
                "sampleGames": (matchup or {}).get("sampleGames"),
                "through": (matchup or {}).get("through"),
            },
            "closing": {
                "applied": bool(closing_applied),
                "available": closing_available,
                "version": closing_model_value.get("version"),
                "reason": closing_reason,
                "probabilityClose": (
                    round(float(closing_probability), 5)
                    if closing_probability is not None else None),
            },
            "joint": {
                "applied": bool(joint_applied),
                "enabled": bool(joint_enabled),
                "mode": (joint_effective_mode if joint_applied else joint_mode),
                "reason": joint_reason,
                "countStats": list(joint_count_stats) if joint_applied else [],
                "channels": (list(joint_effective_channels)
                             if joint_enabled else []),
            },
            "historicalWeight": float(historical_weight or 0.0),
            "statsArm": stats_arm,
        }
        result["_research"] = _research_payload(
            forecast_basis="assumes_playing", seed=seed, score_version=score_version,
            draws=draws, raw_fpts=raw_fpts, minutes_draws=minutes_draws,
            scenario_identity=research_scenario_identity(), weights=weights,
            profile=profile,
            calibration_version=(effective_version if selected_cdf is not None
                                 else None),
            calibration_applied=bool(cdf is not None),
            calibration_indices=calibration_indices,
            role_applied=bool(profile.get("roleContext")),
            matchup_applied=applied_matchup, closing_applied=closing_applied,
            joint_applied=joint_applied, historical_weight=historical_weight,
            stats_arm=stats_arm,
            reason_codes=result["reasonCodes"],
            context=context)
    return result


def _comparison_week_value(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _comparison_known_weeks(games, context, raw_ids):
    input_by_id = {str(g.get("gameId")): g for g in games
                   if isinstance(g, dict) and g.get("gameId") is not None}
    player_by_id = {}
    for g in (context or {}).get("playerGames") or []:
        if isinstance(g, dict) and g.get("gameId") is not None:
            player_by_id[str(g.get("gameId"))] = g
    schedule_by_id = {
        str(gid): game
        for gid, game in ((context or {}).get("scheduleGamesById") or {}).items()
        if isinstance(game, dict)
    }
    known = {}
    for gid in raw_ids:
        week_value = None
        for source in (input_by_id.get(gid), player_by_id.get(gid),
                       schedule_by_id.get(gid)):
            if isinstance(source, dict):
                week_value = _comparison_week_value(source.get("week"))
                if week_value is not None:
                    break
        known[gid] = week_value
    return known


def _comparison_groups(games, week, selected_ids, context):
    if selected_ids is not None:
        raw_ids = game_sets.normalize_requested_ids(selected_ids)
        if not raw_ids:
            # Preserve the baseline contract for an explicitly empty request:
            # no comparison items are materialized.
            return []
        if week is not None:
            return [(week, raw_ids, True)]
        known = _comparison_known_weeks(games, context, raw_ids)
        weeks = sorted({value for value in known.values() if value is not None})
        if not weeks:
            return [(None, raw_ids, True)]
        groups = {value: [] for value in weeks}
        unresolved = []
        for gid in raw_ids:
            value = known.get(gid)
            if value is None:
                unresolved.append(gid)
            else:
                groups[value].append(gid)
        groups[weeks[0]].extend(unresolved)
        return [(value, groups[value], True) for value in weeks]
    universe = ((context or {}).get("playerGames")
                if (context or {}).get("playerGames") is not None else games)
    if week is not None:
        return [(week, None, False)]
    weeks = sorted({
        value for value in (_comparison_week_value(g.get("week"))
                            for g in games if isinstance(g, dict))
        if value is not None
    })
    return [(value, None, False) for value in weeks]


def comparisons(games, score_to_beat, week, selected_ids=None, *, path_model="independent",
                n_paths=weekly.DEFAULT_PATH_DRAWS,
                role_correlation=weekly.SHARED_ROLE_CORRELATION, seed=None,
                game_set_context=None):
    """Weekly Lock-In comparisons using played-game draw distributions.

    The default ``independent`` path uses the exact product empirical CDF of
    the eligible played-game draws (no Monte Carlo sampling): ``F_i(s) =
    count(draw <= s)/N`` gives strict ``P(max > s) = 1 - prod F_i(s)`` and
    weekly maximum quantiles on the sorted union support.  It also reports
    ``weeklyBestIfPlays``, ``pathModelVersion``, ``probabilityMethod`` and
    ``weeklyBestQuantileConvention``.  ``shared_role`` is the experimental
    challenger that couples each game's marginal conditional score
    distribution through one shared role/workload latent factor while
    preserving each game's marginal and seeded simulation.  Existing response
    keys are unchanged; additive game-set coverage fields report requested,
    usable and omitted game IDs with explicit reasons.
    """
    resolved_model = {
        "independent": "independent",
        "independent_played_game_draws": "independent",
        "shared_role": "shared_role",
        "shared_role_paths": "shared_role",
        "shared_role_weekly_paths": "shared_role",
    }.get(str(path_model))
    if resolved_model is None:
        raise ValueError("path_model must be independent or shared_role")
    games = list(games or [])
    context = game_set_context or {}
    context_player_games = {}
    for game in (context.get("playerGames") or []):
        if isinstance(game, dict) and game.get("gameId") is not None:
            context_player_games.setdefault(str(game.get("gameId")), game)
    groups = _comparison_groups(games, week, selected_ids, context)
    items = []
    for number, raw_ids, explicit in groups:
        resolution = game_sets.resolve_game_set(
            games, week=number, requested_ids=raw_ids, context=context)
        if not explicit and not resolution["requestedGameIds"]:
            continue
        requested_set = set(resolution["requestedGameIds"])
        candidate_pairs = []
        candidate_ids = set()
        for game in games:
            if not isinstance(game, dict):
                continue
            gid = str(game.get("gameId"))
            if number is not None:
                game_week = _comparison_week_value(game.get("week"))
                if game_week is None or game_week != int(number):
                    continue
            if explicit and gid not in requested_set:
                continue
            entry = resolution["entriesById"].get(gid)
            if entry is None or entry["reason"] not in game_sets.CANDIDATE_REASONS:
                continue
            candidate_pairs.append((game, entry))
            candidate_ids.add(gid)
        if explicit:
            # The full requested set is resolved even when the caller passes a
            # narrower forecast selection; use the context's full player
            # forecast rows for requested games already classified as
            # candidates (for example when roster/player views narrow games
            # independently of the date filter context).
            for gid in resolution["requestedGameIds"]:
                if gid in candidate_ids:
                    continue
                entry = resolution["entriesById"].get(gid)
                if entry is None or entry["reason"] not in game_sets.CANDIDATE_REASONS:
                    continue
                game = (context_player_games.get(gid)
                        or (entry.get("forecast")
                            if isinstance(entry.get("forecast"), dict) else None))
                if not isinstance(game, dict):
                    continue
                candidate_pairs.append((game, entry))
                candidate_ids.add(gid)
        eligible_pairs = [
            (game, entry) for game, entry in candidate_pairs
            if entry["reason"] == game_sets.REASON_USABLE
        ]
        path_games = [
            {"gameId": str(game.get("gameId")), "draws": entry["draws"]}
            for game, entry in eligible_pairs
        ]
        path_result = weekly.simulate_weekly_paths(
            path_games, score_to_beat, path_model=resolved_model, n_paths=n_paths,
            role_correlation=role_correlation, week=number, seed=seed)
        dependence = ("independent_played_game_draws" if resolved_model == "independent"
                      else "shared_role_weekly_paths")
        selected_ids_legacy = [str(game.get("gameId")) for game, _entry in eligible_pairs]
        coverage = resolution["coverage"]
        candidate_missing = [
            str(game.get("gameId")) for game, entry in candidate_pairs
            if entry["reason"] in game_sets.MISSING_REASONS
        ]
        missing_ids = list(candidate_missing)
        for entry in resolution["entries"]:
            if (entry["reason"] in game_sets.MISSING_REASONS
                    and entry["gameId"] not in missing_ids):
                missing_ids.append(entry["gameId"])
        coverage = dict(coverage)
        coverage["usableGameIds"] = list(selected_ids_legacy)
        coverage["selectedGameIds"] = list(selected_ids_legacy)
        coverage["distributionGameIds"] = list(selected_ids_legacy)
        coverage["probabilityGameIds"] = list(selected_ids_legacy)
        coverage["missingGameIds"] = list(missing_ids)
        coverage["counts"] = {
            **coverage.get("counts", {}),
            "usable": len(selected_ids_legacy),
            "selected": len(selected_ids_legacy),
            "distribution": len(selected_ids_legacy),
            "probability": len(selected_ids_legacy),
        }
        per_game = []
        for game, entry in candidate_pairs:
            if entry["reason"] == game_sets.REASON_OFFICIAL_STATUS_ZERO:
                probability = 0
            elif entry["reason"] == game_sets.REASON_USABLE:
                draws = entry["draws"]
                probability = round(
                    sum(value > score_to_beat for value in draws) / len(draws), 5)
            else:
                probability = None
            per_game.append({
                "gameId": str(game.get("gameId")),
                "pBeatsScoreIfPlays": probability,
            })
        item = {
            "week": number, "comparisonScore": score_to_beat,
            "scope": "assumed_eligible_if_plays",
            "dependence": dependence,
            "selectedGameIds": selected_ids_legacy,
            "pBeatsScoreIfPlaysSelectedGames": (
                round(float(path_result["pBeats"]), 5)
                if path_result["pBeats"] is not None else None),
            "weeklyBestIfPlays": path_result["weeklyBest"],
            "pathModelVersion": path_result["pathModelVersion"],
            "probabilityMethod": path_result.get(
                "probabilityMethod",
                "seeded_gaussian_copula_paths" if resolved_model == "shared_role"
                else weekly.INDEPENDENT_PROBABILITY_METHOD),
            "weeklyBestQuantileConvention": path_result.get(
                "quantileConvention",
                "seeded_paths_linear_type7" if resolved_model == "shared_role"
                else weekly.INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION),
            "missingGameIds": list(missing_ids),
            "games": per_game,
        }
        item.update(game_sets.response_coverage_fields(
            coverage, missing_game_ids=missing_ids))
        items.append(item)
    return items

def history(rows, weights, n, window, today, week_by_date, current_week=None, *,
            schedule=None, team=None, as_of=None, restrictions=None, role_events=None,
            role_priors=None, week_schedule=None, cutoff_date=None,
            week_info=None, resolver_schedule=None, resolver_coverage=None,
            resolved_row_weeks=None, game_times=None, team_game_rows=None,
            fpts_thresholds=None, minutes_thresholds=None, history_window=None,
            db=None, final_coverage=None):

    from . import history_aggregates as history_aggregates_module
    from . import history_window as history_window_module
    from . import player_outputs

    cutoff = cutoff_date if cutoff_date is not None else today - timedelta(days=1)
    today_limit = today - timedelta(days=1)
    effective_cutoff = cutoff
    try:
        cutoff_day = (effective_cutoff if isinstance(effective_cutoff, date) else
                      date.fromisoformat(str(effective_cutoff)[:10]))
        if cutoff_day > today_limit:
            effective_cutoff = today_limit
    except (TypeError, ValueError):
        effective_cutoff = today_limit
    cutoff_text = (effective_cutoff.isoformat()
                   if isinstance(effective_cutoff, date)
                   else str(effective_cutoff)[:10])
    sort = sorted(
        (r for r in rows
         if r["date"] < today.isoformat() and r["date"] <= cutoff_text),
        key=lambda r: (r["date"], r["game"]))
    # C15a guard for raw wider weekly/role summaries: C15b owns the wider
    # evidence-aware aggregation.  Here, rows are classified with the shared
    # participation/score evidence first so a partial box (for example a
    # missing fgm/required scoring field) never crashes raw scoring or gets
    # zero-filled.  Unscorable verified played rows remain in last-N/summary
    # and are explicitly recorded as excluded from the wider raw-score paths.
    wide_played = []
    wide_unscorable = []
    wide_non_participation = []
    for row in sort:
        evidence = history_window_module.classify_history_row(row, weights)
        if (history_window_module.entry_participation_status(evidence) !=
                history_window_module.PARTICIPATION_VERIFIED_PLAYED):
            wide_non_participation.append({
                "row": row, "evidence": evidence})
            continue
        if (history_window_module.entry_score_status(evidence) in {
                history_window_module.SCORE_AUTHORITATIVE,
                history_window_module.SCORE_PROVISIONAL}
                and evidence.get("fpts") is not None):
            wide_played.append(row)
        else:
            wide_unscorable.append({"row": row, "evidence": evidence})
    played = wide_played
    wide_score_gaps = {
        "scope": "wider_raw_score_summary_guard",
        "unscorablePlayedExcluded": len(wide_unscorable),
        "unscorableGameIds": [
            str(item["row"].get("game") or item["row"].get("gameId") or "")
            for item in wide_unscorable],
        "nonParticipationExcluded": len(wide_non_participation),
        "reason": ("SCORE_EVIDENCE_UNAVAILABLE"
                   if wide_unscorable else None),
        "note": ("C15a: unscorable verified played rows stay in the shared "
                 "last-N window and sample summary; wider weekly/role "
                 "aggregation evidence semantics are owned by C15b."),
    }

    weeks = defaultdict(list)
    row_weeks = {}
    resolved_row_weeks = resolved_row_weeks or {}
    # Wider weekly/role aggregates include every cutoff row (played, verified
    # DNP, pending or unknown) so evidence classification and incomplete-week
    # detection are not narrowed by the requested last-N window.
    for row in sort:
        game_id = str(row.get("game", row.get("gameId", "")))
        if game_id and game_id in resolved_row_weeks:
            week = str(resolved_row_weeks[game_id])
        else:
            # Historical seasons lack the live schedule's special week boundaries.
            day = date.fromisoformat(row["date"])
            monday = day - timedelta(days=day.weekday())
            week = (str(week_by_date[day.isoformat()])
                    if day.isoformat() in week_by_date else monday.isoformat())
        weeks[week].append(row)
        if game_id:
            row_weeks[game_id] = week
    weekly = []
    current_week = current_week if current_week is not None else week_by_date.get(
        today.isoformat(), (today - timedelta(days=today.weekday())).isoformat())
    # Documented, timestamped minutes restrictions are resolved at the
    # snapshot/case cutoff first (C17 additive availability metadata), then
    # normalized through the shared player_outputs rule.  Restrictions are
    # excluded from weekly high qualification and the prior-minutes floor.
    all_restriction_events = list(restrictions or ()) + list(role_events or ())
    selected_restrictions = history_aggregates_module.select_restrictions_at(
        all_restriction_events, as_of)
    normalized_restrictions = player_outputs.normalize_restrictions(
        selected_restrictions, as_of)
    week_items = sorted(weeks.items(), key=lambda item: (
        item[1][0].get("date", ""), str(item[0])))
    if final_coverage is None and db is not None and as_of is not None:
        final_coverage = history_aggregates_module.lookup_final_coverage(
            db, as_of, {str(row.get("game", row.get("gameId")))
                        for row in sort
                        if row.get("game", row.get("gameId")) is not None})
    normalized_schedule = {}
    schedule_metadata = {"available": False, "reason": "SCHEDULE_NOT_SUPPLIED"}
    if resolver_schedule is not None:
        for key, value in resolver_schedule.items():
            if isinstance(value, dict):
                normalized_schedule[str(key)] = dict(value)
        schedule_metadata = dict(resolver_coverage or {
            "available": False, "reason": "SCHEDULE_WEEK_COUNTS_NOT_SAVED"})
    elif week_schedule:
        for key, value in week_schedule.items():
            if isinstance(value, dict):
                normalized_schedule[str(key)] = {
                    "scheduledGames": value.get("scheduledGames", value.get("count")),
                    "verified": bool(value.get("verified", True)),
                    "source": value.get("source"),
                }
            else:
                normalized_schedule[str(key)] = {
                    "scheduledGames": int(value), "verified": True,
                    "source": (schedule or {}).get("source") if isinstance(schedule, dict) else None,
                }
        schedule_metadata = {"available": True, "source": "week_schedule",
                             "scheduleVersion": (schedule or {}).get("scheduleVersion")
                             if isinstance(schedule, dict) else None}
    elif schedule is not None:
        if isinstance(schedule, (str, Path)):
            schedule = player_outputs.load_schedule_fixture(schedule)
        cache = {}
        for week_key, games in week_items:
            team_ids = ({str(team)} if team is not None else
                        {str(row.get("team")) for row in games if row.get("team") is not None})
            cache_key = tuple(sorted(team_ids))
            if cache_key not in cache:
                cache[cache_key] = player_outputs.schedule_week_counts(schedule, team_ids, as_of=as_of)
            counts, metadata = cache[cache_key]
            if counts and str(week_key) in counts:
                normalized_schedule[str(week_key)] = counts[str(week_key)]
            if metadata.get("available"):
                schedule_metadata = metadata
            elif schedule_metadata.get("reason") == "SCHEDULE_NOT_SUPPLIED":
                schedule_metadata = metadata
    weekly_highs, sensitivity, excluded_restrictions = player_outputs.build_weekly_highs(
        week_items, weights, current_week, restrictions=normalized_restrictions,
        week_schedule=normalized_schedule, schedule_metadata=schedule_metadata,
        score_fn=score, as_of=as_of, week_info=week_info or {},
        played_rows=sort, game_times=game_times or {}, week_by_game=row_weeks,
        final_coverage=final_coverage)
    weekly = weekly_highs.pop("highs")
    weekly_highs["highs"] = weekly
    weekly_highs["rule"] = ("60% of previous typical minutes, bounded to 10–20; "
                            "single-game weeks tentative; authoritative complete-week "
                            "median only, diagnostic estimates reported separately")
    weekly_highs["byQualifyingGames"] = weekly_highs.pop("byQualifyingGames")
    weekly_highs["floorSensitivity"] = sensitivity
    weekly_highs["floorSensitivityVersion"] = "weekly-floor-sensitivity-1"
    weekly_highs["restrictionExclusions"] = excluded_restrictions
    weekly_highs["historyScope"] = "wider_all_cutoff_played_appearances"
    weekly_highs["asOf"] = as_of
    weekly_highs["cutoffDate"] = cutoff_text
    weekly_highs["scoreEvidenceGaps"] = dict(wide_score_gaps)
    weekly_highs["version"] = player_outputs.WEEKLY_HIGH_VERSION
    weekly_highs["evidenceContractVersion"] = (
        history_aggregates_module.HISTORY_AGGREGATES_VERSION)
    weekly_highs["incompleteEvidenceWeeks"] = [
        {"week": str(row.get("week")),
         "reasons": list(row.get("weeklyHighReasons") or ()),
         "gameIds": list(row.get("missingOrProvisionalGameIds") or ())}
        for row in weekly if row.get("weeklyHighComplete") is not True
    ]
    weekly_highs["scoreEvidence"] = {
        "basis": "verified_participation_and_authoritative_complete_weeks",
        "authoritativeCompleteWeeks": sum(
            1 for row in weekly if row.get("weeklyHighComplete") is True),
        "provisionalOrIncompleteWeeks": sum(
            1 for row in weekly if row.get("weeklyHighComplete") is not True),
        "diagnosticMedianAvailable": weekly_highs.get("diagnosticMedian") is not None,
        "authoritativeMedianAvailable": weekly_highs.get("median") is not None,
        "version": history_aggregates_module.HISTORY_AGGREGATES_VERSION,
    }
    if week_info:
        excluded_incomplete = []
        for week_key, games in week_items:
            if not games:
                continue
            info = week_info.get(str(week_key), week_info.get(week_key)) or {}
            is_current = str(current_week) == str(week_key)
            if not is_current and info.get("finalHighMayChange") is not True:
                continue
            reasons = list(info.get("incompleteReasons") or [])
            if is_current and "CURRENT_WEEK_INCOMPLETE" not in reasons:
                reasons.append("CURRENT_WEEK_INCOMPLETE")
            excluded_incomplete.append({"week": str(week_key),
                                        "reasons": reasons})
        weekly_highs["excludedIncompleteWeeks"] = excluded_incomplete
    if schedule_metadata:
        weekly_highs["scheduleCoverage"] = schedule_metadata

    if history_window is None:
        history_window = history_window_module.resolve_history_window(
            rows, n=n, window=window, weights=weights, score_fn=score,
            cutoff_date=effective_cutoff, as_of=as_of, team=team,
            team_game_rows=team_game_rows)
    resolution = history_window
    if window == "teamGames":
        selected_entries = list((resolution.get("teamGameWindow") or {}).get("_entries") or ())
    else:
        selected_entries = list((resolution.get("appearanceWindow") or {}).get("_entries") or ())
    appeared_entries = [
        entry for entry in selected_entries
        if history_window_module.entry_participation_status(entry) ==
        history_window_module.PARTICIPATION_VERIFIED_PLAYED]

    def _entry_score_status(entry):
        return history_window_module.entry_score_status(entry)

    def _entry_fpts(entry):
        value = entry.get("fpts")
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if number == number and abs(number) != float("inf") else None

    def _minutes_total(entries):
        total = 0.0
        for entry in entries:
            value = entry.get("minutes")
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if number == number and abs(number) != float("inf"):
                total += number
        return total

    authoritative_entries = [
        entry for entry in appeared_entries
        if _entry_score_status(entry) == history_window_module.SCORE_AUTHORITATIVE
        and _entry_fpts(entry) is not None]
    provisional_played_entries = [
        entry for entry in appeared_entries
        if _entry_score_status(entry) == history_window_module.SCORE_PROVISIONAL
        and _entry_fpts(entry) is not None]
    unscorable_entries = [
        entry for entry in appeared_entries
        if entry not in authoritative_entries
        and entry not in provisional_played_entries]
    authoritative_fpts = [_entry_fpts(entry) for entry in authoritative_entries]
    provisional_fpts_values = [
        _entry_fpts(entry) for entry in provisional_played_entries]
    combined_fpts = authoritative_fpts + provisional_fpts_values
    total_minutes = _minutes_total(appeared_entries)
    authoritative_minutes = _minutes_total(authoritative_entries)
    provisional_minutes = _minutes_total(provisional_played_entries)
    unscorable_minutes = _minutes_total(unscorable_entries)
    scored_minutes = round(authoritative_minutes + provisional_minutes, 2)
    total_attendance_minutes = round(total_minutes, 2)
    minutes_sample_size = sum(
        1 for entry in appeared_entries
        if entry.get("minutes") is not None and not isinstance(
            entry.get("minutes"), bool))
    authoritative_fpts_total = sum(authoritative_fpts)
    provisional_fpts_total = sum(provisional_fpts_values)
    combined_fpts_total = authoritative_fpts_total + provisional_fpts_total
    if not appeared_entries:
        score_coverage = "empty"
        score_coverage_reason = "NO_PLAYED_APPEARANCES"
    elif len(authoritative_entries) == len(appeared_entries):
        score_coverage = "available"
        score_coverage_reason = None
    elif authoritative_entries:
        score_coverage = "partial"
        score_coverage_reason = "SOME_PLAYED_APPEARANCES_NOT_AUTHORITATIVE"
    else:
        score_coverage = "unavailable"
        score_coverage_reason = "NO_AUTHORITATIVE_SCORED_APPEARANCES"
    if not appeared_entries:
        score_evidence_coverage = "empty"
        score_evidence_coverage_reason = "NO_PLAYED_APPEARANCES"
    elif not unscorable_entries:
        score_evidence_coverage = "available"
        score_evidence_coverage_reason = None
    elif authoritative_entries or provisional_played_entries:
        score_evidence_coverage = "partial"
        score_evidence_coverage_reason = "SOME_PLAYED_APPEARANCES_UNSCORABLE"
    else:
        score_evidence_coverage = "unavailable"
        score_evidence_coverage_reason = "NO_VALID_SCORED_APPEARANCES"
    counting = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov")
    game_rows = []
    for entry in reversed(selected_entries):
        restriction = player_outputs.restriction_for_day(
            normalized_restrictions, entry.get("date", ""))
        played_entry = (
            history_window_module.entry_participation_status(entry) ==
            history_window_module.PARTICIPATION_VERIFIED_PLAYED)
        entry_score_status = _entry_score_status(entry)
        item = {
            "gameId": entry.get("gameId"),
            "date": entry.get("date"),
            "minutes": entry.get("minutes") if played_entry else None,
            "fpts": entry.get("fpts") if played_entry else None,
            "authoritativeFpts": (entry.get("authoritativeFpts")
                                  if played_entry else None),
            "provisionalFpts": (entry.get("provisionalFpts")
                                if played_entry else None),
            "status": entry.get("status"),
            "outcome": entry.get("outcome"),
            "participationStatus": (
                entry.get("participationStatus")
                or history_window_module.entry_participation_status(entry)),
            "scoreStatus": entry_score_status,
            "scoreAvailable": bool(
                entry.get("scoreAvailable")
                if "scoreAvailable" in entry else
                (played_entry and _entry_fpts(entry) is not None)),
            "reason": entry.get("reason"),
            "reasons": list(entry.get("reasons") or ()),
            "starter": entry.get("starter") if played_entry else None,
            "boxScore": entry.get("boxScore") if played_entry else None,
            "boxScoreStatus": entry.get("boxScoreStatus"),
            "verifiedBoxFields": list(entry.get("verifiedBoxFields") or ()),
            "boxMissingFields": list(entry.get("boxMissingFields") or ()),
            "boxInvalidFields": list(entry.get("boxInvalidFields") or ()),
            "missingScoringInputs": list(
                entry.get("missingScoringInputs") or ()),
            "invalidScoringInputs": list(
                entry.get("invalidScoringInputs") or ()),
            "requiredScoringInputs": list(
                entry.get("requiredScoringInputs") or ()),
            "played": played_entry,
            "resultState": entry.get("resultState"),
            "scoringStatus": entry.get("scoringStatus"),
            "scoringEvidenceStatus": (
                entry.get("scoringEvidenceStatus")
                or entry.get("scoringStatus")),
            "scoringEvidenceReason": entry.get("scoringEvidenceReason"),
            "scoringVersion": entry.get("scoringVersion")
            or scoring_version(weights),
            "gradeAvailability": entry.get("gradeAvailability"),
            "fptsSource": entry.get("fptsSource"),
            "provisionalScore": bool(entry.get("provisionalScore")),
            "membershipVerified": entry.get("membershipVerified"),
            "membershipBasis": entry.get("membershipBasis"),
            "teamMembershipStatus": entry.get("teamMembershipStatus"),
            "timingVerified": entry.get("timingVerified"),
            "timingBasis": entry.get("timingBasis"),
            "provisional": bool(entry.get("provisional")),
            "source": entry.get("source"),
            "appearanceSource": entry.get("appearanceSource"),
            "statusSourceCanonical": entry.get("statusSourceCanonical"),
            "legacyStatusInferred": bool(entry.get("legacyStatusInferred")),
        }
        for key in ("completionState", "completionBlockKind",
                    "completionEligible", "completionReason",
                    "completionMismatch", "canonicalLineError"):
            if key in entry:
                item[key] = entry.get(key)
        if "finalCoverage" in entry:
            item["finalCoverage"] = entry.get("finalCoverage")
        if "playerFinalCoverage" in entry:
            item["playerFinalCoverage"] = entry.get("playerFinalCoverage")
        if entry.get("coverageGaps"):
            item["coverageGaps"] = list(entry.get("coverageGaps") or ())
        if restriction:
            item["restriction"] = {"types": [event["type"] for event in restriction],
                                   "notes": [event["note"] for event in restriction if event.get("note")]}
            item["minutesRestricted"] = True
        game_rows.append(item)

    role = player_outputs.role_comparison(
        sort, weights, as_of=as_of, cutoff_date=effective_cutoff,
        role_priors=role_priors, restrictions=normalized_restrictions,
        score_fn=score, final_coverage=final_coverage)
    if isinstance(role, dict):
        role["historyScope"] = "wider_all_cutoff_played_appearances"
        role["asOf"] = as_of
        role["cutoffDate"] = cutoff_text
        role["scoreEvidenceGaps"] = dict(wide_score_gaps)
    restricted_appearances = sum(
        1 for entry in appeared_entries
        if player_outputs.restriction_for_day(normalized_restrictions,
                                              entry.get("date", "")))
    threshold_stats = thresholds.history_statistics(
        rows, weights, n, window, cutoff_date=effective_cutoff, score_fn=score,
        scoring_version=scoring_version(weights),
        fpts_thresholds=fpts_thresholds, minutes_thresholds=minutes_thresholds,
        team_game_rows=team_game_rows, team=team, as_of=as_of,
        normalized_restrictions=normalized_restrictions,
        restriction_for_day=player_outputs.restriction_for_day,
        history_window=resolution)

    box_values = {}
    box_sample_counts = {}
    for key in counting:
        values = [entry["boxScore"].get(key) for entry in appeared_entries
                  if isinstance(entry.get("boxScore"), dict)
                  and entry["boxScore"].get(key) is not None]
        box_values[key] = quantiles(values)
        box_sample_counts[key] = len(values)
    team_res = resolution.get("teamGameWindow") or {}
    selected_counts = {
        "played": len(appeared_entries),
        "verifiedDnp": sum(1 for entry in selected_entries
                            if entry.get("outcome") == "verified_dnp"),
        "missingFinal": sum(1 for entry in selected_entries
                            if entry.get("outcome") == "missing_final"),
        "missingOutcome": sum(1 for entry in selected_entries
                              if entry.get("outcome") == "missing_outcome"),
        "unknownTeamMembership": sum(
            1 for entry in selected_entries
            if entry.get("outcome") == "unknown_team_membership"),
    }
    sample_counts = history_window_module.entry_sample_counts(selected_entries)
    score_denominators = {
        "attendanceAppearances": len(appeared_entries),
        "minutesSampleSize": minutes_sample_size,
        "totalMinutes": total_attendance_minutes,
        "authoritativeScoredAppearances": len(authoritative_entries),
        "provisionalScoredAppearances": len(provisional_played_entries),
        "unscorablePlayedAppearances": len(unscorable_entries),
        "scoredAppearances": len(combined_fpts),
        "authoritativeMinutes": round(authoritative_minutes, 2),
        "provisionalMinutes": round(provisional_minutes, 2),
        "unscorableMinutes": round(unscorable_minutes, 2),
        "scoredMinutes": scored_minutes,
    }
    summary = {
        "games": len(selected_entries),
        "appearances": len(appeared_entries),
        "totalMinutes": total_attendance_minutes,
        "minutesSampleSize": minutes_sample_size,
        "fpts": quantiles(authoritative_fpts),
        "provisionalFpts": quantiles(provisional_fpts_values),
        "combinedFpts": quantiles(combined_fpts),
        "boxScore": box_values,
        "boxScoreSampleCounts": box_sample_counts,
        "starts": sum(entry.get("starter") is True for entry in appeared_entries),
        "startStatusKnown": sum(isinstance(entry.get("starter"), bool)
                                for entry in appeared_entries),
        "missingStarterLabels": sum(not isinstance(entry.get("starter"), bool)
                                    for entry in appeared_entries),
        "restrictedAppearances": restricted_appearances,
        "fptsPer36": history_window_module.fpts_per36(
            authoritative_fpts_total, authoritative_minutes),
        "authoritativeFptsPer36": history_window_module.fpts_per36(
            authoritative_fpts_total, authoritative_minutes),
        "provisionalFptsPer36": history_window_module.fpts_per36(
            provisional_fpts_total, provisional_minutes),
        "combinedFptsPer36": history_window_module.fpts_per36(
            combined_fpts_total, scored_minutes),
        "fptsPer36Basis": "authoritative_scored_cohort_minutes",
        "authoritativeScoreSampleSize": len(authoritative_entries),
        "provisionalScoreSampleSize": len(provisional_played_entries),
        "unscorableAppearanceCount": len(unscorable_entries),
        "scoredSampleSize": len(combined_fpts),
        "authoritativeMinutes": round(authoritative_minutes, 2),
        "provisionalMinutes": round(provisional_minutes, 2),
        "unscorableMinutes": round(unscorable_minutes, 2),
        "scoredMinutes": scored_minutes,
        "playedZeroAppearances": sum(1 for value in combined_fpts if value == 0.0),
        "authoritativeZeroAppearances": sum(
            1 for value in authoritative_fpts if value == 0.0),
        "provisionalZeroAppearances": sum(
            1 for value in provisional_fpts_values if value == 0.0),
        "scoreCoverage": score_coverage,
        "scoreCoverageReason": score_coverage_reason,
        "scoreEvidenceCoverage": score_evidence_coverage,
        "scoreEvidenceCoverageReason": score_evidence_coverage_reason,
        "scoringVersion": scoring_version(weights),
        "selectedWindow": window,
        "selectedGameIds": list(resolution.get("selectedGameIds") or ()),
        "selectedGameIdsChronological": list(
            resolution.get("selectedGameIdsChronological") or ()),
        "selectedOutcomes": dict(resolution.get("selectedOutcomes") or ()),
        "windowCounts": selected_counts,
        "sampleCounts": sample_counts,
        "scoreDenominators": score_denominators,
        "denominators": {
            "selectedGames": len(selected_entries),
            "playedAppearances": len(appeared_entries),
            "playedZeroAppearances": sum(1 for value in combined_fpts if value == 0.0),
            "verifiedKnownOutcomeTeamGames": team_res.get("sampleSize"),
            "playedAppearancesInTeamGameWindow": team_res.get("appearanceSampleSize"),
            "teamGamesInWindow": team_res.get("windowGames"),
        },
        "asOf": as_of,
        "cutoffDate": cutoff_text,
        "coverage": (resolution.get("coverage") or {}).get("teamGameWindow",
                                                            {}).get("coverage"),
        "coverageReason": (resolution.get("coverage") or {}).get("teamGameWindow", {}).get(
            "coverageReason"),
        "teamGameCoverage": team_res.get("coverage"),
        "teamGameCoverageReason": team_res.get("coverageReason"),
        "provisional": bool(resolution.get("provisional")),
        "source": resolution.get("source"),
        "unknownCounts": dict(resolution.get("unknownCounts") or {}),
    }

    window_summary = history_window_module.public_window_summary(resolution)
    from collections import Counter as _Counter
    evidence_state_counts = _Counter(
        str(entry.get("resultState")) for entry in selected_entries)
    evidence_grade_counts = _Counter(
        str(entry.get("gradeAvailability")) for entry in selected_entries)
    provisional_entries = [
        entry for entry in selected_entries
        if history_window_module.entry_participation_status(entry) ==
        history_window_module.PARTICIPATION_VERIFIED_PLAYED
        and _entry_score_status(entry) == history_window_module.SCORE_PROVISIONAL
        and _entry_fpts(entry) is not None]
    authoritative_selected_entries = [
        entry for entry in selected_entries
        if history_window_module.entry_participation_status(entry) ==
        history_window_module.PARTICIPATION_VERIFIED_PLAYED
        and _entry_score_status(entry) == history_window_module.SCORE_AUTHORITATIVE
        and _entry_fpts(entry) is not None]
    unscorable_selected_entries = [
        entry for entry in selected_entries
        if history_window_module.entry_participation_status(entry) ==
        history_window_module.PARTICIPATION_VERIFIED_PLAYED
        and _entry_score_status(entry) not in {
            history_window_module.SCORE_AUTHORITATIVE,
            history_window_module.SCORE_PROVISIONAL}]

    def _cohort_block(entries):
        values = [_entry_fpts(entry) for entry in entries]
        values = [value for value in values if value is not None]
        minutes = _minutes_total(entries)
        return {
            "sampleSize": len(entries),
            "scoredSampleSize": len(values),
            "minutesSampleSize": sum(
                1 for entry in entries
                if entry.get("minutes") is not None and not isinstance(
                    entry.get("minutes"), bool)),
            "minutes": round(minutes, 2),
            "fptsTotal": round(sum(values), 2) if values else None,
            "fptsPer36": history_window_module.fpts_per36(
                sum(values), minutes) if values and minutes > 0 else None,
            "quantiles": quantiles(values),
        }

    return {"window": window, "lastN": n, "games": game_rows,
            "thresholdStats": threshold_stats,
            "summary": summary,
            "weeklyHighs": weekly_highs,
            "roleComparison": role,
            "historyWindow": window_summary,
            "finalCoverage": resolution.get("finalCoverage"),
            "selectedGameIds": list(resolution.get("selectedGameIds") or ()),
            "selectedGameIdsChronological": list(
                resolution.get("selectedGameIdsChronological") or ()),
            "selectedOutcomes": dict(resolution.get("selectedOutcomes") or ()),
            "cutoffDate": cutoff_text,
            "asOf": as_of,
            "scoringVersion": scoring_version(weights),
            "appearanceSource": "as_of_player_appearances",
            "sampleCounts": sample_counts,
            "scoreCohorts": {
                "attendance": _cohort_block(appeared_entries),
                "authoritative": _cohort_block(authoritative_selected_entries),
                "provisional": _cohort_block(provisional_entries),
                "unscorable": _cohort_block(unscorable_selected_entries),
                "combinedScored": _cohort_block(
                    authoritative_selected_entries + provisional_entries),
            },
            "historyCoverage": resolution.get("coverage"),
            "historySource": resolution.get("source"),
            "provisional": bool(resolution.get("provisional")),
            "unknownCounts": dict(resolution.get("unknownCounts") or ()),
            "evidenceCounts": {
                "byResultState": dict(sorted(evidence_state_counts.items())),
                "byGradeAvailability": dict(sorted(evidence_grade_counts.items())),
                "byParticipationStatus": {
                    str(status): sum(
                        1 for entry in selected_entries
                        if history_window_module.entry_participation_status(
                            entry) == status)
                    for status in sorted({
                        history_window_module.entry_participation_status(entry)
                        for entry in selected_entries})},
                "byScoreStatus": {
                    str(status): sum(
                        1 for entry in selected_entries
                        if _entry_score_status(entry) == status)
                    for status in sorted({
                        _entry_score_status(entry)
                        for entry in selected_entries})},
                "playedAppearances": len(appeared_entries),
                "authoritativePlayed": len(authoritative_selected_entries),
                "authoritativeScoredAppearances": len(
                    authoritative_selected_entries),
                "provisionalUnverifiedPlayed": len(provisional_entries),
                "provisionalScoredAppearances": len(provisional_entries),
                "unscorablePlayedAppearances": len(unscorable_selected_entries),
                "unscorablePlayed": len(unscorable_selected_entries),
                "scoredAppearances": len(
                    authoritative_selected_entries) + len(provisional_entries),
                "minutesSampleSize": minutes_sample_size,
                "authoritativeMinutes": round(authoritative_minutes, 2),
                "provisionalMinutes": round(provisional_minutes, 2),
                "unscorableMinutes": round(unscorable_minutes, 2),
                "verifiedDnp": sum(
                    1 for entry in selected_entries
                    if entry.get("outcome") == "verified_dnp"),
                "pendingUnknownIncomplete": sum(
                    1 for entry in selected_entries
                    if entry.get("resultState") in {
                        "unknown_incomplete", "corrupt_contradictory"}),
            },
            "provisionalSummary": {
                "recordType": "provisional_historical_summary",
                "authoritative": False,
                "diagnosticOnly": True,
                "provisionalOnly": True,
                "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
                "sampleSize": len(provisional_entries),
                "minutes": round(provisional_minutes, 2),
                "games": [{
                    "gameId": entry.get("gameId"),
                    "date": entry.get("date"),
                    "provisionalFpts": entry.get("fpts"),
                    "resultState": entry.get("resultState"),
                    "gradeAvailability": entry.get("gradeAvailability"),
                    "scoringStatus": entry.get("scoringStatus"),
                    "fptsSource": entry.get("fptsSource"),
                    "provisionalScore": True,
                } for entry in provisional_entries],
            },
            "widerHistoryFeatures": {
                "scope": "wider_all_cutoff_played_appearances",
                "asOf": as_of,
                "cutoffDate": cutoff_text,
                "features": ["weeklyHighs", "roleComparison"],
                "scoreEvidenceGaps": dict(wide_score_gaps),
            }}
