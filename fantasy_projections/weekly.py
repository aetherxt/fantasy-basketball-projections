"""Weekly Lock-In path models and contract-shaped task 4/5 fixture helpers.

The published weekly comparison keeps independent played-game draws as its
default.  Under that assumption each eligible game contributes its exact
empirical marginal draw distribution: with ``F_i(s) = count(draw <= s) / N``
the strict weekly beat probability is ``P(max draw > s) = 1 - prod_i F_i(s)``
and weekly maximum quantiles are derived from the exact product empirical CDF
on the sorted union of support values (no Monte Carlo sampling).  A one-game
week inherits the single-game marginal beat probability and the historical
linear type-7 quantiles.  The shared-role challenger keeps its seeded
Gaussian-copula simulation: it couples each game's conditional score
distribution through one latent role/workload factor while preserving every
game's marginal exactly, so individual game forecasts and per-game beat odds
do not change with the number of games.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

INDEPENDENT_PATH_VERSION = "weekly-lockin-independent-2"
SHARED_ROLE_PATH_VERSION = "weekly-lockin-shared-role-1"
INDEPENDENT_PROBABILITY_METHOD = "exact_empirical_cdf"
INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION = "linear_type7_marginal"
INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION = "max_empirical_cdf_left_inverse"
DEFAULT_PATH_DRAWS = 5000
SHARED_ROLE_CORRELATION = 0.40
QUANTILE_LEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)
QUANTILE_NAMES = ("p10", "p25", "p50", "p75", "p90")


def _seed(text):
    return int(hashlib.sha256(str(text).encode()).hexdigest()[:16], 16)


def _norm_cdf(values):
    """Vectorized standard normal CDF (Abramowitz & Stegun 7.1.26)."""
    x = np.asarray(values, dtype=float)
    p = 0.2316419
    b1, b2, b3, b4, b5 = 0.319381530, -0.356563782, 1.781477937, -1.821255978, 1.330274429
    ax = np.abs(x)
    t = 1.0 / (1.0 + p * ax)
    poly = t * (b1 + t * (b2 + t * (b3 + t * (b4 + t * b5))))
    cdf = 1.0 - (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * ax * ax) * poly
    return np.where(x >= 0, cdf, 1.0 - cdf)


def quantiles(values):
    if values is None or not len(values):
        return None
    q = np.quantile(np.asarray(values, dtype=float), QUANTILE_LEVELS)
    return {f"p{int(level * 100)}": round(float(value), 2) for level, value in zip(QUANTILE_LEVELS, q)}


def _finite_score(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("score_to_beat must be a finite number")
    try:
        score = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("score_to_beat must be a finite number") from error
    if not math.isfinite(score):
        raise ValueError("score_to_beat must be a finite number")
    return score


def _validated_game_draws(game):
    if not isinstance(game, dict):
        raise ValueError("each game must be a mapping with gameId and draws")
    raw_id = game.get("gameId")
    if raw_id is None or str(raw_id).strip() == "":
        raise ValueError("each game must have a non-empty gameId")
    game_id = str(raw_id)
    raw_draws = game.get("draws")
    if (raw_draws is None or isinstance(raw_draws, (str, bytes))
            or not isinstance(raw_draws, (list, tuple, np.ndarray))):
        raise ValueError(
            f"draws for game {game_id} must be a non-empty sequence of finite numbers")
    values = list(raw_draws)
    if not values:
        raise ValueError(
            f"draws for game {game_id} must be a non-empty sequence of finite numbers")
    draws = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"draws for game {game_id} must be a non-empty sequence of finite numbers")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"draws for game {game_id} must be a non-empty sequence of finite numbers"
            ) from error
        if not math.isfinite(number):
            raise ValueError(
                f"draws for game {game_id} must be a non-empty sequence of finite numbers")
        draws.append(number)
    raw_array = np.asarray(draws, dtype=float)
    return {
        "gameId": game_id,
        "rawDraws": raw_array,
        "draws": np.sort(raw_array),
        "drawCount": int(len(raw_array)),
    }


def _prepare_games(games):
    if games is None:
        return []
    if not isinstance(games, (list, tuple)):
        raise ValueError("games must be a sequence of game mappings")
    prepared = []
    seen = set()
    for game in games:
        entry = _validated_game_draws(game)
        if entry["gameId"] in seen:
            raise ValueError(f"duplicate gameId {entry['gameId']}")
        seen.add(entry["gameId"])
        prepared.append(entry)
    prepared.sort(key=lambda item: item["gameId"])
    return prepared


def _empty_distribution():
    return {
        "gameIds": [],
        "support": np.asarray([], dtype=float),
        "cdf": np.asarray([], dtype=float),
        "pmf": np.asarray([], dtype=float),
        "logCdf": np.asarray([], dtype=float),
        "drawCounts": {},
        "singleGame": False,
    }


def _exact_max_distribution(prepared):
    """Exact product empirical CDF of the maximum on sorted union support.

    The sweep merges per-game sorted unique draw events in ``O(n log n)``.
    Probabilities are accumulated as a log product of per-game empirical CDF
    fractions with explicit zero-count tracking so large game sets do not
    underflow before the endpoint is handled.
    """
    if not prepared:
        return _empty_distribution()
    game_count = len(prepared)
    events = []
    counts_by_game = []
    for index, entry in enumerate(prepared):
        draws = entry["draws"]
        counts_by_game.append(entry["drawCount"])
        values, counts = np.unique(draws, return_counts=True)
        cumulative = np.cumsum(counts)
        for value, cumulative_count in zip(values, cumulative):
            events.append((float(value), index, int(cumulative_count)))
    events.sort(key=lambda item: (item[0], item[1]))

    fractions = [0.0] * game_count
    zero_count = game_count
    log_sum = 0.0
    support = []
    cdf = []
    log_cdf = []
    position = 0
    event_total = len(events)
    while position < event_total:
        value = events[position][0]
        while position < event_total and events[position][0] == value:
            _value, game_index, cumulative_count = events[position]
            old = fractions[game_index]
            new = cumulative_count / counts_by_game[game_index]
            if old == 0.0:
                zero_count -= 1
                if new < 1.0:
                    log_sum += math.log(new)
            elif old < 1.0:
                if old > 0.0:
                    log_sum -= math.log(old)
                if new < 1.0:
                    log_sum += math.log(new)
            fractions[game_index] = new
            position += 1
        if zero_count > 0:
            current_log = -math.inf
            current_cdf = 0.0
        else:
            # Clamp tiny positive rounding residue; mathematically log_sum <= 0.
            current_log = min(0.0, log_sum)
            current_cdf = 1.0 if current_log >= 0.0 else math.exp(current_log)
        # Enforce monotonicity against tiny floating-point noise.
        if cdf and current_cdf < cdf[-1]:
            current_cdf = cdf[-1]
            current_log = log_cdf[-1]
        support.append(value)
        cdf.append(current_cdf)
        log_cdf.append(current_log)

    support_array = np.asarray(support, dtype=float)
    cdf_array = np.asarray(cdf, dtype=float)
    log_cdf_array = np.asarray(log_cdf, dtype=float)
    # Exact endpoint at the maximum of the union support: every game is <= max.
    cdf_array[-1] = 1.0
    log_cdf_array[-1] = 0.0
    pmf_array = np.diff(np.concatenate(([0.0], cdf_array)))
    result = {
        "gameIds": [entry["gameId"] for entry in prepared],
        "support": support_array,
        "cdf": cdf_array,
        "pmf": pmf_array,
        "logCdf": log_cdf_array,
        "drawCounts": {entry["gameId"]: entry["drawCount"] for entry in prepared},
        "singleGame": game_count == 1,
    }
    if game_count == 1:
        result["rawDraws"] = prepared[0]["rawDraws"].copy()
    return result


def _distribution_for(games):
    return _exact_max_distribution(_prepare_games(games))


def _strict_beat_from_prepared(prepared, score_to_beat):
    if not prepared:
        return None
    if len(prepared) == 1:
        entry = prepared[0]
        n = entry["drawCount"]
        count = int(np.searchsorted(entry["draws"], score_to_beat, side="right"))
        return float(n - count) / float(n)
    terms = []
    for entry in prepared:
        n = entry["drawCount"]
        count = int(np.searchsorted(entry["draws"], score_to_beat, side="right"))
        if count == 0:
            return 1.0
        if count < n:
            terms.append(math.log(count / n))
    if not terms:
        return 0.0
    return -math.expm1(math.fsum(terms))


def _strict_beat_from_distribution(distribution, score_to_beat, single_draws=None):
    support = np.asarray(distribution.get("support"), dtype=float)
    if not len(support):
        return None
    if single_draws is not None and distribution.get("singleGame"):
        n = int(len(single_draws))
        count = int(np.searchsorted(single_draws, score_to_beat, side="right"))
        return float(n - count) / float(n)
    index = int(np.searchsorted(support, score_to_beat, side="right")) - 1
    if index < 0:
        return 1.0
    if index >= len(support) - 1:
        return 0.0
    log_cdf = np.asarray(distribution.get("logCdf"), dtype=float)
    log_fraction = float(log_cdf[index])
    if log_fraction == -math.inf:
        return 1.0
    if log_fraction >= 0.0:
        return 0.0
    return -math.expm1(log_fraction)


def _cdf_at(distribution, score_to_beat):
    support = np.asarray(distribution.get("support"), dtype=float)
    if not len(support):
        return None
    index = int(np.searchsorted(support, score_to_beat, side="right")) - 1
    if index < 0:
        return 0.0
    if index >= len(support) - 1:
        return 1.0
    return float(np.asarray(distribution.get("cdf"), dtype=float)[index])


def max_distribution(games):
    """Return the exact weekly maximum distribution for independent games.

    ``F_i(s) = count(draw <= s) / N`` per eligible game; the returned
    distribution contains the sorted union ``support``, product CDF ``cdf``,
    discrete probability masses ``pmf`` and log-product ``logCdf``.  Empty
    ``games`` returns an empty distribution.
    """
    return _distribution_for(games)


def strict_beat_probability(games, score_to_beat):
    """Exact independent strict weekly probability ``P(max draw > s)``.

    Ties never beat (``F_i(s)`` counts draws ``<= s``).  Returns ``None`` when
    no eligible game draws are supplied.  Log-product accumulation and
    ``-expm1`` keep many-game results stable and exact at 0/1 endpoints.
    """
    score = _finite_score(score_to_beat)
    prepared = _prepare_games(games)
    if not prepared:
        return None
    return _strict_beat_from_prepared(prepared, score)


def strict_beat_probability_from_distribution(distribution, score_to_beat):
    """Exact strict beat probability from a precomputed max distribution."""
    score = _finite_score(score_to_beat)
    return _strict_beat_from_distribution(distribution or {}, score)


def maximum_cdf_at(games, score_to_beat):
    """Exact product empirical CDF ``F_max(s) = prod_i F_i(s)`` at ``s``."""
    score = _finite_score(score_to_beat)
    distribution = _distribution_for(games)
    return _cdf_at(distribution, score)


def max_distribution_quantiles(distribution, levels=QUANTILE_LEVELS):
    """Weekly maximum quantiles from the exact product empirical CDF.

    For multi-game weeks ``Q(p) = min { x in union support : F_max(x) >= p }``
    (``max_empirical_cdf_left_inverse``).  Single-game weeks preserve the
    historical ``np.quantile`` linear type-7 convention on the inherited
    marginal draws.
    """
    distribution = distribution or {}
    if (distribution.get("singleGame")
            and distribution.get("rawDraws") is not None):
        draws = np.asarray(distribution["rawDraws"], dtype=float)
        if len(draws):
            return [float(value) for value in np.quantile(draws, levels)]
    support = np.asarray(distribution.get("support"), dtype=float)
    cdf = np.asarray(distribution.get("cdf"), dtype=float)
    if not len(support) or not len(cdf):
        return None
    values = []
    for level in levels:
        index = int(np.searchsorted(cdf, float(level), side="left"))
        if index >= len(support):
            index = len(support) - 1
        values.append(float(support[index]))
    return values


def crps_max_distribution(distribution, actual):
    """Exact CRPS of a discrete weekly maximum distribution against ``actual``."""
    support = np.asarray((distribution or {}).get("support"), dtype=float)
    pmf = np.asarray((distribution or {}).get("pmf"), dtype=float)
    cdf = np.asarray((distribution or {}).get("cdf"), dtype=float)
    if not len(support) or not len(pmf):
        return None
    actual = _finite_score(actual)
    mean_absolute = float(np.sum(pmf * np.abs(support - actual)))
    cdf_previous = np.concatenate(([0.0], cdf[:-1]))
    weighted_previous = np.concatenate(([0.0], np.cumsum(pmf * support)[:-1]))
    gini_half = float(np.sum(pmf * (support * cdf_previous - weighted_previous)))
    value = mean_absolute - gini_half
    return max(0.0, value)


def _quantile_dict(values):
    if values is None:
        return None
    return {name: round(float(value), 2)
            for name, value in zip(QUANTILE_NAMES, values)}


def _seed_key(games, week=None, seed=None):
    if seed is not None:
        return str(seed)
    ids = ",".join(str(game["gameId"]) for game in games)
    return f"week:{week}:games:{ids}"


def _simulate_independent_exact(prepared, score_to_beat, n_paths):
    if not prepared:
        return {
            "pathModelVersion": INDEPENDENT_PATH_VERSION,
            "probabilityMethod": INDEPENDENT_PROBABILITY_METHOD,
            "quantileConvention": None,
            "pBeats": None,
            "weeklyBest": None,
            "weeklyBestQuantileValues": None,
            "samples": np.asarray([], dtype=float),
            "pathDraws": 0,
            "singleGame": False,
            "roleCorrelation": None,
            "maxDistribution": _empty_distribution(),
        }
    if len(prepared) == 1:
        entry = prepared[0]
        draws = entry["rawDraws"]
        distribution = _exact_max_distribution(prepared)
        probability = _strict_beat_from_prepared(prepared, score_to_beat)
        raw_quantiles = max_distribution_quantiles(distribution, QUANTILE_LEVELS)
        return {
            "pathModelVersion": INDEPENDENT_PATH_VERSION,
            "probabilityMethod": INDEPENDENT_PROBABILITY_METHOD,
            "quantileConvention": INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION,
            "pBeats": probability,
            "weeklyBest": _quantile_dict(raw_quantiles),
            "weeklyBestQuantileValues": raw_quantiles,
            "samples": draws,
            "pathDraws": int(len(draws)),
            "singleGame": True,
            "roleCorrelation": None,
            "maxDistribution": distribution,
        }
    n_paths = int(n_paths)
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")
    distribution = _exact_max_distribution(prepared)
    probability = _strict_beat_from_prepared(prepared, score_to_beat)
    raw_quantiles = max_distribution_quantiles(distribution, QUANTILE_LEVELS)
    return {
        "pathModelVersion": INDEPENDENT_PATH_VERSION,
        "probabilityMethod": INDEPENDENT_PROBABILITY_METHOD,
        "quantileConvention": INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION,
        "pBeats": probability,
        "weeklyBest": _quantile_dict(raw_quantiles),
        "weeklyBestQuantileValues": raw_quantiles,
        "samples": np.asarray([], dtype=float),
        "pathDraws": 0,
        "singleGame": False,
        "roleCorrelation": None,
        "maxDistribution": distribution,
    }


def simulate_weekly_paths(games, score_to_beat, *, path_model="independent",
                          n_paths=DEFAULT_PATH_DRAWS, role_correlation=SHARED_ROLE_CORRELATION,
                          week=None, seed=None):
    """Compute weekly played-game maximum distribution for one player and game set.

    ``games`` contains eligible games with non-empty finite ``draws``
    (conditional FPTS if the player plays).  The default ``independent`` path
    is exact (no Monte Carlo sampling): per-game ``F_i(s)=count(draw<=s)/N``
    gives strict ``P(max draw > s) = 1 - prod_i F_i(s)`` (stable log product)
    and weekly maximum quantiles from the product empirical CDF on the sorted
    union support.  One usable game inherits its marginal exact beat
    probability and historical linear type-7 quantiles.  The experimental
    ``shared_role`` challenger retains the seeded Gaussian-copula path
    simulation, applying one latent role/workload factor with rank
    correlation ``role_correlation`` before mapping each game's uniform
    through its own empirical forecast quantiles; its outputs are unchanged.
    """
    if path_model not in {"independent", "shared_role"}:
        raise ValueError("path_model must be independent or shared_role")
    if not 0.0 <= float(role_correlation) < 1.0:
        raise ValueError("role_correlation must be in [0, 1)")
    score_to_beat = _finite_score(score_to_beat)
    prepared = _prepare_games(games)
    if path_model == "independent":
        return _simulate_independent_exact(prepared, score_to_beat, n_paths)
    if not prepared:
        return {"pathModelVersion": SHARED_ROLE_PATH_VERSION, "pBeats": None,
                "weeklyBest": None, "samples": np.asarray([], dtype=float),
                "pathDraws": 0, "singleGame": False, "roleCorrelation": None}
    if len(prepared) == 1:
        draws = np.asarray(prepared[0]["rawDraws"], dtype=float)
        return {"pathModelVersion": SHARED_ROLE_PATH_VERSION,
                "pBeats": float(np.mean(draws > score_to_beat)),
                "weeklyBest": quantiles(draws),
                "samples": draws,
                "pathDraws": int(len(draws)),
                "singleGame": True,
                "roleCorrelation": None}
    n_paths = int(n_paths)
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")
    key = _seed_key(prepared, week=week, seed=seed)
    latent = np.random.default_rng(_seed(f"weekly-role:{key}")).standard_normal(n_paths)
    correlation = float(role_correlation)
    start = math.sqrt(correlation)
    residual = math.sqrt(max(0.0, 1.0 - correlation))
    best = None
    beat = None
    for index, entry in enumerate(prepared):
        draws = entry["draws"]
        eps = np.random.default_rng(
            _seed(f"weekly-eps:{key}:{index}:{entry['gameId']}")).standard_normal(n_paths)
        normal = start * latent + residual * eps
        uniform = _norm_cdf(normal)
        positions = np.minimum((uniform * len(draws)).astype(int), len(draws) - 1)
        scores = draws[positions]
        beat = ((scores > score_to_beat) if beat is None
                else (beat | (scores > score_to_beat)))
        best = scores if best is None else np.maximum(best, scores)
    return {"pathModelVersion": SHARED_ROLE_PATH_VERSION,
            "pBeats": float(np.mean(beat)),
            "weeklyBest": quantiles(best),
            "samples": best,
            "pathDraws": n_paths,
            "singleGame": False,
            "roleCorrelation": round(correlation, 4)}


def schedule_fixture(path):
    """Load and validate the contract-shaped task 6 schedule fixture."""
    value = json.loads(Path(path).read_text())
    validate_schedule_fixture(value)
    return value


def validate_schedule_fixture(value):
    for key in ("scheduleVersion", "knownFrom", "boundaries", "games"):
        if key not in value:
            raise ValueError(f"schedule fixture missing {key}")
    if not isinstance(value["boundaries"], list) or not isinstance(value["games"], list):
        raise ValueError("schedule fixture boundaries and games must be arrays")
    boundary_fields = ("leagueId", "season", "week", "startAt", "endAt", "source", "verified")
    game_fields = ("gameId", "week", "tipoff", "verifiedTipoff",
                   "weekAssignmentSource", "weekAssignmentVerified")
    seen_games = set()
    for boundary in value["boundaries"]:
        for field in boundary_fields:
            if field not in boundary:
                raise ValueError(f"schedule boundary missing {field}")
        if not isinstance(boundary["verified"], bool):
            raise ValueError("boundary verified must be boolean")
        if boundary["startAt"] is not None and boundary["endAt"] is not None:
            if not isinstance(boundary["startAt"], str) or not isinstance(boundary["endAt"], str):
                raise ValueError("boundary startAt and endAt must be ISO strings")
            if boundary["startAt"] >= boundary["endAt"]:
                raise ValueError("boundary startAt must precede endAt")
    for game in value["games"]:
        for field in game_fields:
            if field not in game:
                raise ValueError(f"schedule game missing {field}")
        if not isinstance(game["gameId"], str) or game["gameId"] in seen_games:
            raise ValueError("schedule gameIds must be unique strings")
        seen_games.add(game["gameId"])
        if not isinstance(game["week"], int) or game["week"] <= 0:
            raise ValueError("schedule game week must be a positive integer")
        if not isinstance(game["weekAssignmentVerified"], bool):
            raise ValueError("weekAssignmentVerified must be boolean")
        for field in ("tipoff", "verifiedTipoff"):
            if game[field] is not None and not isinstance(game[field], str):
                raise ValueError(f"{field} must be an ISO string or null")
    return value


def schedule_game(schedule, game_id):
    for game in schedule.get("games", []):
        if game["gameId"] == str(game_id):
            return game
    return None


def boundaries_for(schedule, league_id, season):
    return [boundary for boundary in schedule.get("boundaries", [])
            if str(boundary.get("leagueId")) == str(league_id)
            and str(boundary.get("season")) == str(season)]


def provisional_week_for(schedule, game_id):
    """Return the game's assignment only when the fixture marks it verified."""
    game = schedule_game(schedule, game_id)
    if game is None or not game.get("weekAssignmentVerified"):
        return None
    return game["week"]


def verified_schedule_counts(schedule, team_id):
    """Verified scheduled games per week for one team using fixture team IDs.

    The shared contract keeps team identity out of the required game fields;
    task 6 fixtures add optional ``homeTeamId``/``awayTeamId`` fields so the
    schedule can be joined to player history without inventing a second
    schedule representation.  Games from unverified assignments are omitted
    and reported as missing coverage by the caller.
    """
    counts = {}
    for game in schedule.get("games", []):
        if not game.get("weekAssignmentVerified"):
            continue
        if str(game.get("homeTeamId")) != str(team_id) and str(game.get("awayTeamId")) != str(team_id):
            continue
        week = str(game["week"])
        entry = counts.setdefault(week, {"scheduledGames": 0, "verified": True,
                                         "source": game.get("weekAssignmentSource")})
        entry["scheduledGames"] += 1
    return counts


def decisions_fixture(path):
    """Load the contract-shaped task 6 decision-log fixture.

    Accepts either a top-level array or an object with a ``decisions`` array.
    """
    value = json.loads(Path(path).read_text())
    decisions = value.get("decisions") if isinstance(value, dict) else value
    if not isinstance(decisions, list):
        raise ValueError("decisions fixture must be an array or contain decisions")
    for decision in decisions:
        for field in ("decisionId", "leagueId", "rosterId", "playerId", "week",
                      "decisionAt", "deadline", "scoreToBeat", "gameIds", "odds"):
            if field not in decision:
                raise ValueError(f"decision missing {field}")
        for field in ("issuedAt", "forecastIssuedAt", "modelVersion", "scoringVersion",
                      "gradeStatus", "result"):
            if field not in decision:
                raise ValueError(f"decision missing {field}")
        odds = decision["odds"]
        for field in ("selectedGameIds", "pBeatsScoreIfPlaysSelectedGames", "games"):
            if field not in odds:
                raise ValueError(f"decision odds missing {field}")
        for game in odds["games"]:
            for field in ("gameId", "forecastId", "forecastBasis", "pBeatsScoreIfPlays"):
                if field not in game:
                    raise ValueError(f"decision odds game missing {field}")
    return decisions
