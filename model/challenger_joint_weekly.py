"""Part II.6: joint weekly and matchup draw challenger (experimental, inactive).

This module compares the existing exact independent weekly path in
:mod:`model.weekly` with a joint draw variant that uses complete box-score
lines, common draw IDs and a rank-based coupling of whole player-game draws.
Five arms share the same per-player-game marginal draws and 320 aligned draw
IDs (``0..319``):

``independent``
    As-issued draws in as-issued order.  Per-player weekly high distributions,
    strict beat probabilities and CRPS are taken from the exact independent
    paths in :mod:`model.weekly` (product empirical CDF, no Monte Carlo for the
    multi-game independent path).  Matchup win/loss/tie distributions use the
    same 320 aligned rows (draws for different player-games are independent in
    the as-issued representation).
``joint_same_game``
    Dependence-only ablation for players in the same NBA game (teammates and
    shared opponents).  A shared Gaussian latent for every game drives each
    player-game's rank permutation; whole player-game draws are permuted, so
    every player-game marginal multiset is preserved exactly.
``joint_role_persistence``
    Dependence-only ablation for a player's games across the week.  A shared
    Gaussian latent for every player drives the rank permutation of each of
    that player's games; marginals are preserved exactly.
``joint_combined``
    Both factors at once (same-game and cross-game role persistence).
``feasible_team_combined``
    II.5 feasible team draws (joined by ``playerGameKey``; identity/independent
    stub until the real rotation fixture lands) with the same combined
    rank coupling.  The stub is never reported as real evidence.

Coupling details
----------------
For each player-game the as-issued marginal draws are sorted with a random
tie-break.  A latent score per (player-game, draw ID) is built from the active
factors::

    z = sqrt(v) * Z_game(team-game pair) + sqrt(v) * Z_player + sqrt(1 - sum)*eps

with ``v = FACTOR_CORRELATION`` (0.45) for each active factor.  The rank of
``z`` at draw ID ``d`` selects the sorted marginal value for that draw ID, so
the multiset of whole draws (FPTS, minutes and complete box line moved
together) is unchanged.  Because the permutation acts on whole player-game
draws, FPTS marginals are preserved exactly (bit-identical), minutes exactly,
and complete lines map one-to-one to the same canonical lines.

Lineups and gaming semantics
----------------------------
Legal lineups are selected from as-issued medians only, before any coupling or
outcome join: each supported player's projection is the median of the exact
independent weekly-high distribution built from the as-issued per-game
marginals.  A roster-wide maximum-weight bipartite assignment fills restrictive
slots (PG/SG/SF/PF/C), flex slots (G/F) and UTIL slots, each player at most
once, including eligible bench players in the open-slot pool.  Verified settled
slots are fixed at their verified final exact score and are removed from the
open pool.  A slot contributes one counted game per selected player: the
player's weekly high over their verified-played counted games (verified
schedule, schedule corrections applied, verified DNP excluded as
nonappearance).  The team total for a draw ID is the fixed settled score plus
the selected players' weekly highs at that draw ID; matchup win/loss/tie
distributions count a strict win for the larger total and report ties
separately.

Strict beat probabilities follow the shared rule ``FPTS > scoreToBeat``; draws
or actual scores equal to the score to beat never beat.  Complete lines are
validated and rescored with :func:`model.scoring_line.score_scoring_line` /
:func:`model.scoring_line.score_box_arrays` (exact ``model.score`` semantics,
including bonuses and Decimal half-up custom weights).  Real diagnostic
records built from this module are ``retrospective_diagnostic`` and the
fixture is a synthetic contract fixture; neither can qualify an arm for
release.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from . import model as model_module
from . import prospective_contract as pc
from . import scoring_line, weekly

MODULE_VERSION = "challenger-joint-weekly-1"
FIXTURE_VERSION = "prospective-2027-weekly-fixture-1"
ROTATION_STUB_VERSION = "rotation-fixture-stub-1"
DRAW_COUNT = 320
DEFAULT_SEED = "prospective-2027-part2-task6"
FACTOR_CORRELATION = 0.45
ARMS = (
    "independent",
    "joint_same_game",
    "joint_role_persistence",
    "joint_combined",
    "feasible_team_combined",
)
JOINT_ARMS = ARMS[1:]
EVIDENCE_SCOPE = "retrospective_diagnostic"

ROOT = Path(__file__).resolve().parents[1]
WEEKLY_FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/weekly"
WEEKLY_FIXTURE_PATH = WEEKLY_FIXTURE_DIR / "weekly-fixture.json"
DECISION_LOG_PATH = WEEKLY_FIXTURE_DIR / "decision-log.json"
ROTATION_STUB_PATH = WEEKLY_FIXTURE_DIR / "rotation-stub.json"
ROTATION_FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/rotation"

# Which latent factors are active in each arm, and whether the arm uses the
# II.5 feasible-team draw package as its marginal source.
ARM_FACTORS = {
    "independent": (),
    "joint_same_game": ("game",),
    "joint_role_persistence": ("player",),
    "joint_combined": ("game", "player"),
    "feasible_team_combined": ("game", "player"),
}
FEASIBLE_ARM = "feasible_team_combined"

COUNT_FIELDS = tuple(model_module.COUNTS)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _seed(text):
    return int(hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16], 16)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _round(value, digits=6):
    if value is None:
        return None
    return round(float(value), digits)


def _validate_weights(scoring):
    weights = dict(scoring["weights"])
    revision = scoring.get("scoringRevision")
    computed = pc.scoring_revision(weights)
    if revision != computed:
        raise ValueError(
            f"scoring revision mismatch: declared {revision!r} weights hash to {computed!r}")
    for key, value in weights.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"scoring weight {key!r} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"scoring weight {key!r} must be finite")
    return weights, revision


# ---------------------------------------------------------------------------
# Complete-line validation and exact scoring
# ---------------------------------------------------------------------------
def validate_complete_line(line, *, context="line"):
    """Validate one canonical box line (16 counts + fractional ``min``).

    Returns ``(counts, minutes, joint_line)``.  ``joint.validate_line`` is
    checked as an extra physical identity pass; the returned ``joint_line``
    carries derived ``reb``/``pts`` for the existing joint validator.
    """
    from . import joint

    if not isinstance(line, dict):
        raise ValueError(f"{context} must be a mapping")
    missing = [field for field in COUNT_FIELDS if field not in line]
    if missing:
        raise ValueError(f"{context} missing counts: {missing}")
    if "min" not in line:
        raise ValueError(f"{context} missing min")
    extra = sorted(set(line) - set(COUNT_FIELDS) - {"min"})
    if extra:
        raise ValueError(f"{context} has unsupported fields: {extra}")
    counts = {field: int(line[field]) for field in COUNT_FIELDS}
    minutes = float(line["min"])
    scoring_line.validate_minutes_value(minutes, label=f"{context}.min",
                                        allow_zero=True)
    canonical = scoring_line.validate_scoring_line(
        counts, require_complete=True, context=context)
    joint_line = dict(canonical)
    joint_line["min"] = minutes
    joint_line["reb"] = canonical["oreb"] + canonical["dreb"]
    joint.validate_line(joint_line)
    return canonical, minutes, joint_line


def score_counts_exact(counts, minutes, weights, *, context="line"):
    """Exact league rescoring of canonical counts with aligned minutes."""
    canonical = scoring_line.validate_scoring_line(
        counts, require_complete=True, context=context)
    return float(scoring_line.score_scoring_line(
        canonical, dict(weights), minutes=float(minutes), context=context))


def score_lines_exact(lines, weights, *, context="box draws"):
    """Exact rescoring of complete lines (dicts with counts + ``min``).

    Uses :func:`scoring_line.score_box_arrays` for the vectorized array path
    and verifies it equals per-line ``score_scoring_line`` per draw.
    """
    if not lines:
        return np.asarray([], dtype=float)
    canonical_counts = []
    minutes = []
    for index, line in enumerate(lines):
        counts, minute, _joint = validate_complete_line(
            line, context=f"{context}[{index}]")
        canonical_counts.append(counts)
        minutes.append(minute)
    arrays = {
        field: np.asarray([counts[field] for counts in canonical_counts],
                          dtype=np.int64)
        for field in COUNT_FIELDS
    }
    vectorized = scoring_line.score_box_arrays(
        arrays, dict(weights), minutes=np.asarray(minutes, dtype=float),
        context=context)
    per_line = np.asarray(
        [score_counts_exact(counts, minute, weights,
                            context=f"{context}[{index}]")
         for index, (counts, minute) in enumerate(zip(canonical_counts, minutes))],
        dtype=float)
    if not np.array_equal(vectorized, per_line):
        raise ValueError(f"{context}: vectorized scoring differs from exact rescoring")
    return per_line


# ---------------------------------------------------------------------------
# Marginal draw packages and empirical distributions
# ---------------------------------------------------------------------------
def player_game_package(*, player_game_key, player_id, game_id, team_id,
                        season=None, week=None, forecast_basis="assumes_playing",
                        fpts=None, minutes=None, lines=None, complete_lines=None,
                        as_issued_median_fpts=None, as_issued_median_minutes=None,
                        source="unknown"):
    """Build one normalized player-game draw package (320 aligned whole draws)."""
    fpts_array = np.asarray(fpts, dtype=float)
    if fpts_array.ndim != 1 or not len(fpts_array):
        raise ValueError(f"{player_game_key}: fpts draws must be a non-empty vector")
    if not np.all(np.isfinite(fpts_array)):
        raise ValueError(f"{player_game_key}: non-finite fpts draw")
    if minutes is not None:
        minutes_array = np.asarray(minutes, dtype=float)
        if minutes_array.shape != fpts_array.shape:
            raise ValueError(f"{player_game_key}: minutes/fpts draw length mismatch")
        if not np.all(np.isfinite(minutes_array)):
            raise ValueError(f"{player_game_key}: non-finite minutes draw")
    else:
        minutes_array = None
    if complete_lines is None:
        complete_lines = lines is not None
    if complete_lines:
        if lines is None or len(lines) != len(fpts_array):
            raise ValueError(f"{player_game_key}: complete line draws required")
        for index, line in enumerate(lines):
            validate_complete_line(line, context=f"{player_game_key}[{index}]")
    else:
        lines = None
    return {
        "playerGameKey": str(player_game_key),
        "playerId": str(player_id),
        "gameId": str(game_id),
        "teamId": str(team_id) if team_id is not None else None,
        "season": str(season) if season is not None else None,
        "week": int(week) if week is not None else None,
        "forecastBasis": str(forecast_basis),
        "drawCount": int(len(fpts_array)),
        "fpts": fpts_array,
        "minutes": minutes_array,
        "lines": lines,
        "completeLines": bool(complete_lines),
        "asIssuedMedianFpts": (float(as_issued_median_fpts)
                               if as_issued_median_fpts is not None else None),
        "asIssuedMedianMinutes": (float(as_issued_median_minutes)
                                  if as_issued_median_minutes is not None else None),
        "source": str(source),
    }


def expand_support_draws(*, player_game_key, support, weights, draw_count=DRAW_COUNT,
                         draw_seed=None, context="support"):
    """Expand a compact fixture support into 320 aligned complete-line draws.

    ``support`` is a list of ``{"line": <16 counts + min>, "draws": n}`` with
    counts summing to ``draw_count``.  Lines are validated exactly, scored with
    the active weights, replicated, then shuffled deterministically by
    ``draw_seed``.  The whole draw (counts, minutes, exact FPTS) stays aligned.
    """
    if not isinstance(support, list) or not support:
        raise ValueError(f"{context} must be a non-empty list")
    lines = []
    for index, entry in enumerate(support):
        if not isinstance(entry, dict) or "line" not in entry or "draws" not in entry:
            raise ValueError(f"{context}[{index}] must have line and draws")
        count = int(entry["draws"])
        if count <= 0:
            raise ValueError(f"{context}[{index}] draws must be positive")
        validate_complete_line(entry["line"], context=f"{context}[{index}]")
        lines.extend([dict(entry["line"]) for _ in range(count)])
    if len(lines) != int(draw_count):
        raise ValueError(
            f"{context}: support draws {len(lines)} != drawCount {draw_count}")
    fpts = score_lines_exact(lines, weights, context=context)
    seed = _seed(draw_seed if draw_seed is not None
                 else f"{player_game_key}|support-order")
    order = np.random.default_rng(seed).permutation(len(lines))
    ordered_lines = [lines[int(i)] for i in order]
    ordered_minutes = np.asarray([float(line["min"]) for line in ordered_lines],
                                 dtype=float)
    return {
        "fpts": fpts[order],
        "minutes": ordered_minutes,
        "lines": ordered_lines,
        "completeLines": True,
    }


def empirical_distribution(values):
    """Discrete empirical max distribution compatible with ``weekly`` helpers."""
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"support": np.asarray([], dtype=float),
                "cdf": np.asarray([], dtype=float),
                "pmf": np.asarray([], dtype=float),
                "drawCount": 0, "singleGame": False}
    support, counts = np.unique(array, return_counts=True)
    cdf = np.cumsum(counts) / float(len(array))
    pmf = counts / float(len(array))
    return {"support": support, "cdf": cdf, "pmf": pmf,
            "drawCount": int(len(array)), "singleGame": False}


def _fpts_games(packages):
    return [{"gameId": package["gameId"], "draws": package["fpts"]}
            for package in packages]


def _empirical_crps(max_draws, actual):
    return weekly.crps_max_distribution(empirical_distribution(max_draws), actual)


def _player_weekly_high_metrics(played_packages, coupled_packages, actual,
                                thresholds):
    """Per-arm weekly-high metrics for one supported player-week.

    ``played_packages`` are the as-issued packages in the player's verified
    counted game set; ``coupled_packages`` maps arm -> list of draw arrays
    aligned to the same game order.
    """
    as_issued_games = _fpts_games(played_packages)
    independent_distribution = weekly.max_distribution(as_issued_games)
    independent_quantiles = weekly.max_distribution_quantiles(
        independent_distribution, weekly.QUANTILE_LEVELS)
    result = {}
    for arm, draws in coupled_packages.items():
        if draws is None:
            result[arm] = {"available": False, "reason": "draws_unavailable"}
            continue
        max_draws = np.max(np.asarray(draws, dtype=float), axis=0)
        distribution = empirical_distribution(max_draws)
        quantiles = weekly.max_distribution_quantiles(
            distribution, weekly.QUANTILE_LEVELS)
        beat_by_threshold = {}
        brier_by_threshold = {}
        for threshold in thresholds:
            probability = float(np.mean(max_draws > float(threshold)))
            happened = 1.0 if actual > float(threshold) else 0.0
            beat_by_threshold[str(float(threshold))] = _round(probability, 8)
            brier_by_threshold[str(float(threshold))] = _round(
                (probability - happened) ** 2, 8)
        at_actual = float(np.mean(max_draws > actual))
        crps_320 = _empirical_crps(max_draws, actual)
        entry = {
            "available": True,
            "crps320": _round(crps_320, 6),
            "crpsExact": None,
            "pBeatsByThreshold": beat_by_threshold,
            "brierByThreshold": brier_by_threshold,
            "meanBrier": _round(float(np.mean(list(brier_by_threshold.values()))), 6),
            "pBeatsAtActual": _round(at_actual, 8),
            "realizedBeatAtActual": False,
            "tieAtActual": True,
            "brierAtActual": _round(at_actual * at_actual, 8),
            "weeklyBestQuantiles": {name: _round(value, 2) for name, value in
                                    zip(weekly.QUANTILE_NAMES, quantiles)},
        }
        if arm == "independent":
            exact_crps = weekly.crps_max_distribution(
                independent_distribution, actual)
            exact_beats = {
                str(float(threshold)): _round(float(
                    weekly.strict_beat_probability(as_issued_games,
                                                   float(threshold))), 8)
                for threshold in thresholds
            }
            exact_at_actual = float(
                weekly.strict_beat_probability(as_issued_games, actual))
            entry["crps"] = _round(exact_crps, 6)
            entry["crpsExact"] = _round(exact_crps, 6)
            entry["pBeatsExactByThreshold"] = exact_beats
            entry["meanBrierExact"] = _round(float(np.mean([
                (exact_beats[str(float(threshold))] - (
                    1.0 if actual > float(threshold) else 0.0)) ** 2
                for threshold in thresholds])), 6)
            entry["pBeatsExactAtActual"] = _round(exact_at_actual, 8)
            entry["weeklyBestQuantilesExact"] = {
                name: _round(value, 2) for name, value in
                zip(weekly.QUANTILE_NAMES, independent_quantiles)}
        else:
            single = len(played_packages) == 1
            entry["crps"] = entry["crps320"]
            entry["crpsExact"] = entry["crps320"] if single else None
            entry["pBeatsExactByThreshold"] = (
                dict(beat_by_threshold) if single else None)
            entry["pBeatsExactAtActual"] = (entry["pBeatsAtActual"]
                                            if single else None)
        result[arm] = entry
    return result


# ---------------------------------------------------------------------------
# Rank-based coupling
# ---------------------------------------------------------------------------
def _latent_for(player_game, active_factors, factor_correlation, seed, arm):
    key = player_game["playerGameKey"]
    n = player_game["drawCount"]
    variance = float(factor_correlation)
    if active_factors and variance * len(active_factors) >= 1.0:
        raise ValueError("factor correlation leaves no idiosyncratic variance")
    z = np.zeros(n, dtype=float)
    for factor in active_factors:
        if factor == "game":
            factor_key = player_game["gameId"]
        elif factor == "player":
            factor_key = player_game["playerId"]
        else:  # pragma: no cover - internal table only
            raise ValueError(f"unsupported coupling factor {factor!r}")
        latent = np.random.default_rng(
            _seed(f"joint-weekly:{seed}:{arm}:{factor}:{factor_key}")
        ).standard_normal(n)
        z += math.sqrt(variance) * latent
    residual = max(0.0, 1.0 - variance * len(active_factors))
    if residual > 0.0:
        eps = np.random.default_rng(
            _seed(f"joint-weekly:{seed}:{arm}:eps:{key}")).standard_normal(n)
        z += math.sqrt(residual) * eps
    return z


def couple_player_games(player_games, *, arm, factor_correlation=FACTOR_CORRELATION,
                        seed=DEFAULT_SEED):
    """Return ``(coupled_packages, permutations)`` for one arm.

    Whole player-game draws (FPTS, minutes, complete line) are moved together
    by a rank permutation driven by the arm's active latent factors.  The
    marginal multiset of every player-game is preserved exactly.
    """
    if arm not in ARM_FACTORS:
        raise ValueError(f"unsupported arm {arm!r}")
    active = ARM_FACTORS[arm]
    coupled = {}
    permutations = {}
    for package in player_games:
        n = package["drawCount"]
        if not active:
            permutation = np.arange(n, dtype=int)
        else:
            fpts = package["fpts"]
            tie_break = np.random.default_rng(
                _seed(f"joint-weekly:{seed}:{arm}:tie:{package['playerGameKey']}")
            ).random(n)
            ascending = np.lexsort((tie_break, fpts))
            z = _latent_for(package, active, factor_correlation, seed, arm)
            rank = np.empty(n, dtype=int)
            rank[np.argsort(z, kind="stable")] = np.arange(n)
            permutation = ascending[rank]
        permutations[package["playerGameKey"]] = permutation
        fpts = package["fpts"][permutation]
        minutes = (package["minutes"][permutation]
                   if package["minutes"] is not None else None)
        lines = ([package["lines"][int(index)] for index in permutation]
                 if package["completeLines"] else None)
        coupled[package["playerGameKey"]] = {
            "playerGameKey": package["playerGameKey"],
            "fpts": fpts,
            "minutes": minutes,
            "lines": lines,
            "completeLines": package["completeLines"],
        }
    return coupled, permutations


def marginal_preservation_report(baseline_by_key, coupled_by_arm, *,
                                 tolerance=1e-12):
    """Verify exact marginal preservation of every coupled arm.

    FPTS multisets must be identical within ``tolerance`` (rank coupling moves
    the values, so they are expected to be bit-identical), minutes multisets
    within tolerance, and complete-line draw multisets exactly (counts and
    minutes).  Also checks the empirical marginal CDF and mean.
    """
    report = {}
    for arm, coupled in coupled_by_arm.items():
        checked = 0
        mismatched = []
        max_fpts_diff = 0.0
        max_minutes_diff = 0.0
        line_mismatches = 0
        for key, baseline in baseline_by_key.items():
            entry = coupled.get(key)
            if entry is None:
                mismatched.append({"playerGameKey": key, "reason": "missing_coupled"})
                continue
            checked += 1
            base_sorted = np.sort(np.asarray(baseline["fpts"], dtype=float))
            arm_sorted = np.sort(np.asarray(entry["fpts"], dtype=float))
            fpts_diff = float(np.max(np.abs(base_sorted - arm_sorted))) \
                if len(base_sorted) else 0.0
            max_fpts_diff = max(max_fpts_diff, fpts_diff)
            minutes_diff = 0.0
            if baseline["minutes"] is not None and entry["minutes"] is not None:
                base_minutes = np.sort(np.asarray(baseline["minutes"], dtype=float))
                arm_minutes = np.sort(np.asarray(entry["minutes"], dtype=float))
                minutes_diff = float(np.max(np.abs(base_minutes - arm_minutes)))
                max_minutes_diff = max(max_minutes_diff, minutes_diff)
            line_ok = True
            if baseline["completeLines"]:
                base_lines = Counter(_line_key(line) for line in baseline["lines"])
                arm_lines = Counter(_line_key(line) for line in entry["lines"])
                if base_lines != arm_lines:
                    line_ok = False
                    line_mismatches += 1
            # Empirical marginal CDF equality at the pooled support.
            base_cdf = empirical_distribution(baseline["fpts"])["cdf"]
            arm_cdf = empirical_distribution(entry["fpts"])["cdf"]
            cdf_ok = len(base_cdf) == len(arm_cdf) and bool(
                np.allclose(base_cdf, arm_cdf, atol=1e-12, rtol=0.0))
            if fpts_diff > tolerance or minutes_diff > tolerance or not line_ok or not cdf_ok:
                mismatched.append({
                    "playerGameKey": key,
                    "fptsMaxAbsDiff": fpts_diff,
                    "minutesMaxAbsDiff": minutes_diff,
                    "lineMultisetEqual": line_ok,
                    "empiricalCdfEqual": cdf_ok,
                })
        report[arm] = {
            "playerGamesChecked": checked,
            "fptsMismatches": len(mismatched),
            "minutesMismatches": int(max_minutes_diff > tolerance),
            "lineMultisetMismatches": line_mismatches,
            "maxAbsFptsDiff": max_fpts_diff,
            "maxAbsMinutesDiff": max_minutes_diff,
            "marginalsPreserved": not mismatched,
            "details": mismatched[:20],
        }
    return report


def _line_key(line):
    counts = tuple(int(line[field]) for field in COUNT_FIELDS)
    return counts + (round(float(line["min"]), 9),)


def _spearman(left, right):
    import warnings

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if np.std(left) == 0.0 or np.std(right) == 0.0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = spearmanr(left, right).statistic
    if not math.isfinite(float(value)):
        return None
    return float(value)


def dependence_report(player_games, coupled_by_arm, *, arm_baseline=None):
    """Spearman dependence for same-game and cross-game pairs by arm.

    Same-game pairs are all pairs of distinct player-games in the same NBA
    game, split into teammates (same NBA team) and shared opponents (different
    NBA teams in the same game).  Cross-game pairs are pairs of games for the
    same player.
    """
    by_game = defaultdict(list)
    by_player = defaultdict(list)
    for package in player_games:
        by_game[package["gameId"]].append(package)
        by_player[package["playerId"]].append(package)
    categories = {
        "sameGameAll": [],
        "sameGameTeammates": [],
        "sameGameOpponents": [],
        "crossGameSamePlayer": [],
    }

    def _pairs():
        for game_id, packages in sorted(by_game.items()):
            for left, right in combinations(packages, 2):
                if left["playerId"] == right["playerId"]:
                    continue
                category = ("sameGameTeammates"
                            if str(left["teamId"]) == str(right["teamId"])
                            else "sameGameOpponents")
                yield category, left["playerGameKey"], right["playerGameKey"], "sameGameAll"
        for player_id, packages in sorted(by_player.items()):
            for left, right in combinations(packages, 2):
                if left["gameId"] == right["gameId"]:
                    continue
                yield "crossGameSamePlayer", left["playerGameKey"], right["playerGameKey"], None

    pair_plan = list(_pairs())
    baseline = arm_baseline or {}
    output = {}
    for arm in list(coupled_by_arm) + ["independent_baseline"]:
        source = baseline if arm == "independent_baseline" else coupled_by_arm[arm]
        buckets = {name: [] for name in categories}
        skipped = 0
        for category, left_key, right_key, also in pair_plan:
            left = source.get(left_key)
            right = source.get(right_key)
            if left is None or right is None:
                skipped += 1
                continue
            value = _spearman(left["fpts"], right["fpts"])
            if value is None:
                skipped += 1
                continue
            buckets[category].append(value)
            if also:
                buckets[also].append(value)
        summary = {}
        for name, values in buckets.items():
            values = np.asarray(values, dtype=float)
            summary[name] = {
                "pairs": int(len(values)),
                "skippedConstant": int(skipped),
                "meanSpearman": _round(float(np.mean(values)), 6) if len(values) else None,
                "medianSpearman": _round(float(np.median(values)), 6) if len(values) else None,
                "minSpearman": _round(float(np.min(values)), 6) if len(values) else None,
                "maxSpearman": _round(float(np.max(values)), 6) if len(values) else None,
                "positivePairs": int(np.sum(values > 0.1)) if len(values) else 0,
                "negativePairs": int(np.sum(values < -0.1)) if len(values) else 0,
            }
        output[arm] = summary
    return output


# ---------------------------------------------------------------------------
# Schedule / game-set resolution
# ---------------------------------------------------------------------------
def resolve_game_set(player_packages, schedule, week):
    """Resolve counted and excluded player-games for one player and week.

    Counted membership uses the verified schedule (``weekAssignmentVerified``
    and ``week``), never a player-game's provisional ``week``.  A game whose
    provisional assignment differed from the verified week is reported as a
    schedule correction (``moved_out`` when it is excluded, ``moved_in`` when
    it is counted).
    """
    counted = []
    excluded = []
    corrections = []
    for package in player_packages:
        key = package["playerGameKey"]
        game = weekly.schedule_game(schedule, package["gameId"])
        if game is None:
            excluded.append({"playerGameKey": key, "gameId": package["gameId"],
                             "reason": "game_not_in_schedule"})
            continue
        if not game.get("weekAssignmentVerified"):
            excluded.append({"playerGameKey": key, "gameId": package["gameId"],
                             "reason": "schedule_unverified"})
            continue
        verified_week = int(game["week"])
        provisional_week = package.get("week")
        if verified_week != int(week):
            reason = ("schedule_correction_out"
                      if provisional_week is not None
                      and int(provisional_week) == int(week)
                      else "wrong_week")
            excluded.append({"playerGameKey": key, "gameId": package["gameId"],
                             "reason": reason,
                             "verifiedWeek": verified_week})
            continue
        home = game.get("homeTeamId")
        away = game.get("awayTeamId")
        if home is not None and away is not None:
            if str(package.get("teamId")) not in (str(home), str(away)):
                excluded.append({"playerGameKey": key, "gameId": package["gameId"],
                                 "reason": "team_mismatch"})
                continue
        counted.append(key)
        if provisional_week is not None and int(provisional_week) != int(week):
            corrections.append({"playerGameKey": key, "gameId": package["gameId"],
                                "correction": "moved_in",
                                "provisionalWeek": int(provisional_week),
                                "verifiedWeek": int(week)})
        else:
            corrections.append({"playerGameKey": key, "gameId": package["gameId"],
                                "correction": "none",
                                "verifiedWeek": int(week)})
    return {"counted": counted, "excluded": excluded, "corrections": corrections}


def _normalize_finals(finals_raw, weights):
    """Validate finals and compute exact rescored FPTS under active weights."""
    if isinstance(finals_raw, list):
        finals = {str(item["playerGameKey"]): item for item in finals_raw}
    else:
        finals = {str(key): value for key, value in dict(finals_raw or {}).items()}
    normalized = {}
    for key, final in finals.items():
        state = str(final.get("outcomeState") or final.get("resultState") or "")
        entry = {
            "playerGameKey": key,
            "outcomeState": state,
            "finalRevision": final.get("finalRevision"),
            "verified": bool(final.get("verified", state.startswith("verified_"))),
        }
        if state == "verified_played":
            counts = {field: int(final["boxScore"][field]) for field in COUNT_FIELDS}
            scoring_line.validate_scoring_line(counts, require_complete=True,
                                               context=f"final[{key}]")
            minutes = float(final["minutes"])
            scoring_line.validate_minutes_value(minutes, label=f"final[{key}].minutes",
                                                allow_zero=True)
            exact = score_counts_exact(counts, minutes, weights,
                                       context=f"final[{key}]")
            declared = final.get("fpts")
            if declared is not None and abs(float(declared) - exact) > 1e-9:
                raise ValueError(
                    f"final[{key}] declared fpts {declared} != exact rescore {exact}")
            entry.update({"boxScore": counts, "minutes": minutes,
                          "fptsExact": exact})
        elif state == "verified_dnp":
            if final.get("boxScore") is not None:
                raise ValueError(f"final[{key}]: verified DNP must not carry a box score")
        else:
            entry["reason"] = final.get("reason") or "pending_final"
        normalized[key] = entry
    return normalized


def weekly_player_support(player_packages, schedule, week, finals, weights,
                          threshold_grid=pc.THRESHOLDS):
    """Resolve one player's verified game set and actual weekly high.

    A player-week is supported only when it has at least one verified-played
    game, every counted game has a verified final, and no counted game is
    pending/missing/unverified.  Verified DNPs are excluded nonappearance.
    """
    resolved = resolve_game_set(player_packages, schedule, week)
    played = []
    dnp = []
    pending = []
    for key in resolved["counted"]:
        final = finals.get(key)
        if final is None:
            pending.append({"playerGameKey": key, "reason": "pending_final"})
            continue
        if final["outcomeState"] == "verified_played":
            played.append({"playerGameKey": key, "fpts": float(final["fptsExact"]),
                           "minutes": float(final["minutes"])})
        elif final["outcomeState"] == "verified_dnp":
            dnp.append({"playerGameKey": key,
                        "reason": "verified_dnp_nonappearance"})
        else:
            pending.append({"playerGameKey": key,
                            "reason": final.get("reason") or "pending_final"})
    excluded = list(resolved["excluded"]) + dnp
    supported = not pending and len(played) >= 1
    if pending:
        reason = "pending_final"
    elif not played:
        reason = "all_verified_dnp" if dnp else "no_verified_counted_game"
    else:
        reason = None
    actual_high = max(item["fpts"] for item in played) if supported else None
    return {
        "week": int(week),
        "countedGameKeys": list(resolved["counted"]),
        "playedGameKeys": [item["playerGameKey"] for item in played],
        "playedGames": [{"playerGameKey": item["playerGameKey"],
                         "fpts": _round(item["fpts"], 6),
                         "minutes": _round(item["minutes"], 6)}
                        for item in played],
        "dnpExcluded": dnp,
        "excludedGames": excluded,
        "scheduleCorrections": resolved["corrections"],
        "pendingGames": pending,
        "supported": supported,
        "reason": reason,
        "oneGameWeek": bool(len(played) == 1),
        "playedGameCount": len(played),
        "actualWeeklyHigh": _round(actual_high, 6) if actual_high is not None else None,
    }


# ---------------------------------------------------------------------------
# Lineup selection
# ---------------------------------------------------------------------------
def expand_slots(slots):
    """Expand slot declarations into unique open-slot instances."""
    instances = []
    if not isinstance(slots, list) or not slots:
        raise ValueError("lineup slots must be a non-empty list")
    name_counts = Counter()
    for index, slot in enumerate(slots):
        if not isinstance(slot, dict):
            raise ValueError(f"slot[{index}] must be a mapping")
        name = str(slot.get("slotName") or "").strip()
        if not name:
            raise ValueError(f"slot[{index}] missing slotName")
        eligible = slot.get("eligiblePositions")
        if not isinstance(eligible, list) or not eligible:
            raise ValueError(f"slot[{index}] missing eligiblePositions")
        count = int(slot.get("count", 1))
        if count <= 0:
            raise ValueError(f"slot[{index}] count must be positive")
        for _ in range(count):
            occurrence = name_counts[name]
            name_counts[name] += 1
            slot_id = name if occurrence == 0 and count == 1 else f"{name}#{occurrence}"
            instances.append({
                "slotId": slot_id,
                "slotName": name,
                "eligiblePositions": [str(position) for position in eligible],
                "order": len(instances),
            })
    return instances


def _slot_eligible(player, slot):
    eligible = {position.upper() for position in slot["eligiblePositions"]}
    if "ANY" in eligible or "UTIL" in eligible:
        return True
    positions = {str(position).upper() for position in player.get("positions") or []}
    return bool(positions & eligible)


def select_lineup(players, slots, *, projections=None):
    """Maximum-weight legal assignment of players to open slots.

    ``players`` are eligible pool entries ``{playerId, positions, projection}``;
    each player is used at most once.  ``slots`` are expanded instances from
    :func:`expand_slots`.  A roster-wide assignment is solved with
    :func:`scipy.optimize.linear_sum_assignment`, so a flex slot never takes a
    player needed by a more restrictive slot.  Returns an explicit infeasible
    result instead of silently leaving a slot empty.
    """
    slots = list(slots)
    if not slots:
        return {"feasible": True, "assignment": {}, "totalProjected": 0.0,
                "filled": 0, "infeasibleSlots": [], "unassignedPlayers": [],
                "benchPlayers": [str(player["playerId"]) for player in players],
                "method": "empty"}
    player_list = list(players)
    if len(player_list) < len(slots):
        return {"feasible": False, "assignment": {},
                "totalProjected": None, "filled": 0,
                "infeasibleSlots": [slot["slotId"] for slot in slots],
                "unassignedPlayers": [], "benchPlayers": [],
                "reason": "not_enough_eligible_players",
                "method": "linear_sum_assignment"}
    if projections is None:
        projections = {str(player["playerId"]): float(player["projection"])
                       for player in player_list}
    weight = np.full((len(slots), len(player_list)), 1e9, dtype=float)
    for row, slot in enumerate(slots):
        for column, player in enumerate(player_list):
            if not _slot_eligible(player, slot):
                continue
            # Deterministic tie-break: prefer lower player index for equal
            # projections without overriding the real projection.
            weight[row, column] = -float(
                projections[str(player["playerId"])]) + 1e-9 * column
    rows, columns = linear_sum_assignment(weight)
    assignment = {}
    infeasible = []
    for row, column in zip(rows, columns):
        if weight[row, column] >= 1e8:
            infeasible.append(slots[row]["slotId"])
            continue
        assignment[slots[row]["slotId"]] = str(player_list[column]["playerId"])
    if infeasible or len(assignment) != len(slots):
        return {"feasible": False, "assignment": assignment,
                "totalProjected": None, "filled": len(assignment),
                "infeasibleSlots": infeasible or [slot["slotId"] for slot in slots
                                                  if slot["slotId"] not in assignment],
                "unassignedPlayers": [], "benchPlayers": [],
                "reason": "no_legal_assignment",
                "method": "linear_sum_assignment"}
    assigned_ids = set(assignment.values())
    bench = [str(player["playerId"]) for player in player_list
             if str(player["playerId"]) not in assigned_ids]
    total = float(sum(projections[player_id] for player_id in assignment.values()))
    return {
        "feasible": True,
        "assignment": assignment,
        "totalProjected": _round(total, 6),
        "filled": len(assignment),
        "infeasibleSlots": [],
        "unassignedPlayers": [],
        "benchPlayers": bench,
        "method": "linear_sum_assignment",
    }


def as_issued_lineup_projection(played_packages):
    """As-issued median of a player's weekly-high distribution.

    Built only from the as-issued per-game marginal draws (no coupling, no
    outcome join): one counted game uses the linear type-7 median of that
    game's draws; multiple games use the exact independent product empirical
    CDF median from :mod:`model.weekly`.
    """
    if not played_packages:
        return None
    distribution = weekly.max_distribution(_fpts_games(played_packages))
    quantiles = weekly.max_distribution_quantiles(distribution, [0.5])
    return float(quantiles[0])


# ---------------------------------------------------------------------------
# Fixture / rotation loading
# ---------------------------------------------------------------------------
def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_weekly_fixture(path=None, decision_log_path=None, *, expand=True):
    """Load and validate the weekly matchup/lineup fixture.

    Returns a normalized case-set mapping consumed by :func:`evaluate_cases`.
    Complete-line supports are expanded to 320 aligned draws with exact
    scoring; decisions are validated through :func:`weekly.decisions_fixture`.
    """
    path = Path(path or WEEKLY_FIXTURE_PATH)
    decision_path = Path(decision_log_path or DECISION_LOG_PATH)
    payload = _load_json(path)
    if payload.get("fixtureVersion") != FIXTURE_VERSION:
        raise ValueError(f"unexpected weekly fixture version {payload.get('fixtureVersion')!r}")
    scoring = dict(payload["scoring"])
    weights, revision = _validate_weights(scoring)
    if revision == pc.SCORING_REVISION and weights != pc.PRIMARY_WEIGHTS:
        raise ValueError("primary scoring revision does not match PRIMARY_WEIGHTS")
    schedule = payload["schedule"]
    weekly.validate_schedule_fixture(schedule)
    lineup_rules = payload["lineupRules"]
    expand_slots(lineup_rules.get("slots"))  # validates shape
    players = {str(player["playerId"]): player for player in payload["players"]}
    rosters = {}
    for roster_id, roster in payload["rosters"].items():
        entries = []
        for player_id in roster["players"]:
            player = players[str(player_id)]
            entries.append({
                "playerId": str(player_id),
                "positions": list(player["positions"]),
                "nbaTeamId": str(player.get("nbaTeamId")) if player.get("nbaTeamId") else None,
                "bench": bool(player.get("bench", False)),
                "name": player.get("name"),
            })
        rosters[str(roster_id)] = {
            "rosterId": str(roster_id),
            "teamName": roster.get("teamName"),
            "players": entries,
        }
    player_games = []
    for raw in payload["playerGames"]:
        key = str(raw["playerGameKey"])
        expected_key = f"{raw['season']}|{raw['gameId']}|{raw['playerId']}"
        if key != expected_key:
            raise ValueError(f"playerGameKey {key!r} != {expected_key!r}")
        draws = expand_support_draws(
            player_game_key=key, support=raw["support"], weights=weights,
            draw_count=int(raw.get("drawCount", DRAW_COUNT)),
            draw_seed=raw.get("drawSeed"),
            context=f"weekly-fixture[{key}]")
        package = player_game_package(
            player_game_key=key, player_id=raw["playerId"], game_id=raw["gameId"],
            team_id=raw.get("teamId"), season=raw.get("season"),
            week=raw.get("week"), forecast_basis=raw.get("forecastBasis", "assumes_playing"),
            fpts=draws["fpts"], minutes=draws["minutes"], lines=draws["lines"],
            complete_lines=True, source="weekly_fixture",
            as_issued_median_fpts=raw.get("asIssuedMedianFpts"),
            as_issued_median_minutes=raw.get("asIssuedMedianMinutes"))
        player_games.append(package)
    if not expand:
        player_games = payload["playerGames"]
    decisions = []
    if decision_path.exists():
        decisions = weekly.decisions_fixture(decision_path)
    cases = {
        "caseSetId": str(payload.get("fixtureId") or payload.get("caseSetId")),
        "caseSetVersion": payload.get("fixtureVersion"),
        "evidenceRole": "fixture",
        "diagnostic": True,
        "scoring": {"league": scoring.get("league", pc.PRIMARY_LEAGUE),
                    "scoringRevision": revision, "weights": weights},
        "lineupRules": lineup_rules,
        "schedule": schedule,
        "rosters": rosters,
        "matchups": payload["matchups"],
        "playerGames": player_games,
        "finals": payload.get("finals", []),
        "decisions": decisions,
        "thresholds": tuple(payload.get("thresholds", pc.THRESHOLDS)),
        "fixturePath": str(path),
        "fixtureSha256": sha256_file(path),
        "decisionLogPath": str(decision_path) if decision_path.exists() else None,
        "decisionLogSha256": (sha256_file(decision_path)
                              if decision_path.exists() else None),
        "rotationStubPath": str(ROTATION_STUB_PATH)
        if ROTATION_STUB_PATH.exists() else None,
        "rotationStubSha256": (sha256_file(ROTATION_STUB_PATH)
                               if ROTATION_STUB_PATH.exists() else None),
    }
    return cases


def _load_stub_package(path=None):
    path = Path(path or ROTATION_STUB_PATH)
    payload = _load_json(path)
    if payload.get("fixtureVersion") != ROTATION_STUB_VERSION:
        raise ValueError(f"unexpected rotation stub version {payload.get('fixtureVersion')!r}")
    player_games = {}
    for team_game in payload["teamGames"]:
        for player in team_game["players"]:
            key = str(player["playerGameKey"])
            player_games[key] = {
                "playerGameKey": key,
                "playerId": str(player["playerId"]),
                "gameId": str(team_game["gameId"]),
                "teamId": str(team_game["team"]),
                "season": str(team_game.get("season")),
                "targetDate": team_game.get("targetDate"),
                "fpts": np.asarray(player["fpts"], dtype=float),
                "minutes": np.asarray(player["minutes"], dtype=float),
                "lines": None,
                "completeLines": False,
                "asIssuedMedianFpts": player.get("asIssuedMedianFpts"),
                "asIssuedMedianMinutes": player.get("asIssuedMedianMinutes"),
                "eligible": bool(player.get("eligible", True)),
                "status": player.get("status"),
                "officialZero": bool(player.get("officialZero", False)),
                "source": "rotation_stub_identity_independent",
            }
    return {
        "source": "stub_identity_independent",
        "fixtureId": payload.get("fixtureId"),
        "fixtureVersion": payload.get("fixtureVersion"),
        "manifestSha256": sha256_file(path),
        "root": str(path.parent),
        "drawCount": int(payload.get("drawCount", DRAW_COUNT)),
        "playerGames": player_games,
        "teamGameIds": [team_game["teamGameId"] for team_game in payload["teamGames"]],
        "files": {"rotation-stub.json": sha256_file(path)},
    }


def _parse_rotation_dir(root):
    """Load a real II.5 rotation fixture (team-games.json + draws.jsonl)."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest = _load_json(manifest_path)
    team_games_payload = _load_json(root / "team-games.json")
    draws_by_team_game = {}
    draws_path = root / "draws.jsonl"
    if draws_path.exists():
        for line in draws_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            draws_by_team_game.setdefault(str(row["teamGameId"]), {})[
                int(row.get("drawIndex", len(draws_by_team_game.get(row["teamGameId"], {}))))
            ] = row
    player_games = {}
    for team_game in team_games_payload["teamGames"]:
        team_game_id = str(team_game["teamGameId"])
        draw_rows = draws_by_team_game.get(team_game_id, {})
        for player in team_game["players"]:
            key = str(player["playerGameKey"])
            fpts = np.asarray(player["fpts"], dtype=float)
            minutes = np.asarray(player["minutes"], dtype=float)
            lines = None
            if draw_rows and len(draw_rows) == len(fpts):
                candidate = [None] * len(fpts)
                for draw_index in range(len(fpts)):
                    row = draw_rows.get(draw_index)
                    if row is None:
                        candidate = None
                        break
                    match = next((entry for entry in row.get("players", [])
                                  if str(entry.get("playerId")) == str(player["playerId"])),
                                 None)
                    line = (match or {}).get("boxLine")
                    if line is None:
                        candidate = None
                        break
                    candidate[draw_index] = line
                if candidate is not None and all(line is not None for line in candidate):
                    lines = candidate
            player_games[key] = {
                "playerGameKey": key,
                "playerId": str(player["playerId"]),
                "gameId": str(team_game["gameId"]),
                "teamId": str(team_game["team"]),
                "season": str(team_game.get("season")),
                "targetDate": team_game.get("targetDate"),
                "fpts": fpts,
                "minutes": minutes,
                "lines": lines,
                "completeLines": lines is not None,
                "asIssuedMedianFpts": player.get("asIssuedMedianFpts"),
                "asIssuedMedianMinutes": player.get("asIssuedMedianMinutes"),
                "eligible": bool(player.get("eligible", True)),
                "status": player.get("status"),
                "officialZero": bool(player.get("officialZero", False)),
                "absence": player.get("absence"),
                "source": "real_rotation_fixture",
            }
    return {
        "source": "real_rotation_fixture",
        "fixtureId": manifest.get("fixtureId"),
        "fixtureVersion": manifest.get("fixtureVersion"),
        "manifestSha256": sha256_file(manifest_path),
        "root": str(root),
        "drawCount": int(manifest.get("drawCount", DRAW_COUNT)),
        "playerGames": player_games,
        "teamGameIds": list(manifest.get("teamGameIds") or []),
        "files": manifest.get("files") or {},
    }


def load_rotation_package(root=None):
    """Load the II.5 feasible-team fixture either from the real rotation dir
    or from the identity/independent stub.  Returns the package plus an
    explicit ``source`` label (never conflates stub with real evidence)."""
    root = Path(root or ROTATION_FIXTURE_DIR)
    if (root / "manifest.json").exists() and (root / "team-games.json").exists():
        try:
            from . import challenger_rotation

            fixture = challenger_rotation.load_rotation_fixture(root, verify=True)
            del fixture  # verify hashes/expected; parsing below is local
        except ImportError:  # pragma: no cover - rotation module always present
            pass
        return _parse_rotation_dir(root)
    return _load_stub_package()


def _resolve_feasible_baseline(cases, rotation, *, fixture_mode):
    """Map each case player-game to its feasible-team marginal draws.

    Real rotation draws are used where the fixture covers the player-game.
    In fixture mode uncovered player-games fall back to the identity stub (and
    are reported as fallback); in real-diagnostic mode they stay missing so
    the arm is only reported on covered matchups and a stub is never passed
    off as real evidence.
    """
    keys = [package["playerGameKey"] for package in cases["playerGames"]]
    rotation = rotation or load_rotation_package()
    stub = _load_stub_package()
    rotation_is_real = rotation.get("source") == "real_rotation_fixture"
    covered_real = [key for key in keys
                    if rotation_is_real and key in rotation["playerGames"]]
    stub_keys = [key for key in keys if key in stub["playerGames"]]
    baseline = {}
    fallback_stub = []
    missing = []
    for key in keys:
        if key in rotation["playerGames"]:
            baseline[key] = rotation["playerGames"][key]
        elif fixture_mode and key in stub["playerGames"]:
            baseline[key] = stub["playerGames"][key]
            fallback_stub.append(key)
        else:
            missing.append(key)
    if covered_real:
        source = "real_rotation_fixture"
    elif fallback_stub:
        source = "stub_identity_independent"
    else:
        source = None
    return {
        "baseline": baseline,
        "source": source,
        "rotationSource": rotation["source"],
        "rotationFixtureId": rotation.get("fixtureId"),
        "rotationManifestSha256": rotation.get("manifestSha256"),
        "realCoveredPlayerGames": len(covered_real),
        "stubFallbackPlayerGames": len(fallback_stub),
        "missingPlayerGames": missing,
        "coveredKeys": sorted(baseline),
        "stubPlayerGamesAvailable": len(stub_keys),
        "fixtureMode": fixture_mode,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_cases(cases, *, arms=ARMS, seed=DEFAULT_SEED,
                   factor_correlation=FACTOR_CORRELATION, rotation=None,
                   thresholds=None, include_totals=True):
    """Evaluate independent and joint weekly/matchup arms on one case set.

    ``cases`` is the normalized mapping produced by :func:`load_weekly_fixture`
    or the real-diagnostic loader (rosters, matchups, verified schedule,
    player-game draws, finals and optional Lock-In decision log).
    """
    arms = tuple(arms)
    for arm in arms:
        if arm not in ARM_FACTORS:
            raise ValueError(f"unsupported arm {arm!r}")
    weights, revision = _validate_weights(cases["scoring"])
    thresholds = tuple(thresholds or cases.get("thresholds") or pc.THRESHOLDS)
    fixture_mode = cases.get("evidenceRole") == "fixture"
    player_games = list(cases["playerGames"])
    packages_by_key = {package["playerGameKey"]: package for package in player_games}
    if len(packages_by_key) != len(player_games):
        raise ValueError("duplicate playerGameKey in case set")
    by_player = defaultdict(list)
    for package in player_games:
        by_player[package["playerId"]].append(package)
    finals = _normalize_finals(cases.get("finals", []), weights)
    decisions_raw = list(cases.get("decisions") or [])
    schedule = cases["schedule"]
    key_by_game_player = {(package["gameId"], package["playerId"]): package["playerGameKey"]
                          for package in player_games}
    weeks = sorted({int(matchup["week"]) for matchup in cases["matchups"]})
    rosters = {str(key): value for key, value in cases["rosters"].items()}
    lineup_rules = cases["lineupRules"]
    slot_instances = expand_slots(lineup_rules["slots"])

    # -- 1. Coupled draws for the four baseline-marginal arms -------------
    coupled = {}
    if "independent" in arms:
        coupled["independent"] = {
            package["playerGameKey"]: {
                "fpts": package["fpts"].copy(),
                "minutes": (package["minutes"].copy()
                            if package["minutes"] is not None else None),
                "lines": list(package["lines"]) if package["completeLines"] else None,
                "completeLines": package["completeLines"],
            }
            for package in player_games
        }
    for arm in arms:
        if arm == "independent" or arm == FEASIBLE_ARM:
            continue
        coupled[arm], _permutations = couple_player_games(
            player_games, arm=arm, factor_correlation=factor_correlation, seed=seed)

    # -- 2. Feasible-team marginal source and combined arm ----------------
    rotation_info = None
    feasible_coupled = None
    if FEASIBLE_ARM in arms:
        rotation_info = _resolve_feasible_baseline(cases, rotation,
                                                   fixture_mode=fixture_mode)
        feasible_baseline = rotation_info["baseline"]
        feasible_packages = [
            player_game_package(
                player_game_key=package["playerGameKey"],
                player_id=package["playerId"], game_id=package["gameId"],
                team_id=package["teamId"], season=package["season"],
                week=package["week"], forecast_basis=package["forecastBasis"],
                fpts=feasible_baseline[package["playerGameKey"]]["fpts"],
                minutes=feasible_baseline[package["playerGameKey"]]["minutes"],
                lines=feasible_baseline[package["playerGameKey"]].get("lines"),
                complete_lines=bool(feasible_baseline[package["playerGameKey"]].get("completeLines")),
                source=rotation_info["source"] or "unavailable")
            for package in player_games if package["playerGameKey"] in feasible_baseline
        ]
        feasible_coupled_full, _ = couple_player_games(
            feasible_packages, arm=FEASIBLE_ARM,
            factor_correlation=factor_correlation, seed=seed)
        feasible_coupled = {
            "full": feasible_coupled_full,
            "covered": set(feasible_baseline),
            "info": rotation_info,
        }
        # Expose the feasible coupled draws on the same key map (missing keys
        # are absent; matchup support decides availability).
        coupled[FEASIBLE_ARM] = feasible_coupled_full

    # -- 3. Player-week support and actual weekly highs -------------------
    player_support = {}
    for player_id, packages in sorted(by_player.items()):
        for week in weeks:
            entry = weekly_player_support(packages, schedule, week, finals, weights,
                                          thresholds)
            entry["playerId"] = player_id
            player_support[(player_id, week)] = entry

    # -- 4. Lineup selection from as-issued medians (per team-week) ------
    team_weeks = {}
    as_issued_projections = {}
    for roster_id, roster in sorted(rosters.items()):
        for week in weeks:
            entries = []
            eligible = []
            ineligible = []
            for player in roster["players"]:
                player_id = str(player["playerId"])
                support = player_support.get((player_id, week))
                if support is None:
                    ineligible.append({"playerId": player_id,
                                       "reason": "no_player_games_in_case_set"})
                    continue
                if not support["supported"]:
                    ineligible.append({"playerId": player_id,
                                       "reason": support["reason"]})
                    continue
                played_packages = [packages_by_key[key]
                                   for key in support["playedGameKeys"]]
                projection = as_issued_lineup_projection(played_packages)
                as_issued_projections[(player_id, week)] = projection
                eligible.append({
                    "playerId": player_id,
                    "positions": list(player["positions"]),
                    "bench": bool(player.get("bench", False)),
                    "projection": projection,
                })
            team_weeks[(roster_id, week)] = {
                "rosterId": roster_id, "week": week,
                "eligiblePool": eligible, "ineligiblePlayers": ineligible,
            }

    # -- 5. Matchups: settled slots, lineups, totals, W/L/T ---------------
    matchup_results = []
    for matchup in cases["matchups"]:
        week = int(matchup["week"])
        sides = {}
        matchup_supported = True
        unsupported_reasons = []
        settled_summary = {}
        for side_key, roster_key in (("home", matchup["homeRosterId"]),
                                     ("away", matchup["awayRosterId"])):
            roster_id = str(roster_key)
            roster = rosters[roster_id]
            roster_players = {str(player["playerId"]): player
                              for player in roster["players"]}
            settled_entries = list((matchup.get("settledSlots") or {}).get(side_key, []))
            settled_slot_ids = set()
            settled_fixed = 0.0
            settled_players = set()
            side_reasons = []
            for settled in settled_entries:
                player_id = str(settled["playerId"])
                game_id = str(settled["gameId"])
                if player_id not in roster_players:
                    raise ValueError(f"{matchup['matchupId']}: settled player {player_id} not on roster {roster_id}")
                if player_id in settled_players:
                    raise ValueError(f"{matchup['matchupId']}: duplicate settled player {player_id}")
                settled_players.add(player_id)
                slot_name = str(settled["slotName"])
                matches = [slot for slot in slot_instances
                           if slot["slotName"] == slot_name]
                if settled.get("slotId"):
                    matches = [slot for slot in slot_instances
                               if slot["slotId"] == settled["slotId"]]
                if len(matches) != 1:
                    raise ValueError(
                        f"{matchup['matchupId']}: settled slot {slot_name!r} ambiguous")
                settled_slot_ids.add(matches[0]["slotId"])
                final = finals.get(key_by_game_player.get((game_id, player_id)))
                if final is None or final["outcomeState"] != "verified_played":
                    side_reasons.append("settled_score_pending")
                    continue
                if abs(float(settled["settledScore"]) - float(final["fptsExact"])) > 1e-9:
                    side_reasons.append("settled_score_mismatch")
                    continue
                settled_fixed += float(settled["settledScore"])
                settled_summary.setdefault(side_key, []).append({
                    "slotId": matches[0]["slotId"],
                    "slotName": matches[0]["slotName"],
                    "playerId": player_id,
                    "gameId": game_id,
                    "settledScore": _round(float(settled["settledScore"]), 6),
                    "settledSource": settled.get("settledSource"),
                    "finalRevision": final.get("finalRevision"),
                })
            open_slots = [slot for slot in slot_instances
                          if slot["slotId"] not in settled_slot_ids]
            pool = [entry for entry in team_weeks[(roster_id, week)]["eligiblePool"]
                    if str(entry["playerId"]) not in settled_players]
            lineup = select_lineup(pool, open_slots)
            if not lineup["feasible"]:
                side_reasons.append("lineup_infeasible")
            if side_reasons:
                matchup_supported = False
                unsupported_reasons.extend(f"{side_key}:{reason}" for reason in side_reasons)
            sides[side_key] = {
                "rosterId": roster_id,
                "settledSlots": settled_summary.get(side_key, []),
                "settledScore": _round(settled_fixed, 6),
                "openSlots": [slot["slotId"] for slot in open_slots],
                "lineup": lineup,
                "infeasiblePlayers": [entry for entry in team_weeks[(roster_id, week)]["ineligiblePlayers"]],
            }
        # Realized matchup totals from verified actual weekly highs of the
        # selected open slots plus the fixed settled scores.
        actual_totals = {}
        for side_key in ("home", "away"):
            actual = float(sides[side_key]["settledScore"])
            for player_id in sides[side_key]["lineup"]["assignment"].values():
                actual += float(player_support[(player_id, week)]["actualWeeklyHigh"])
            actual_totals[side_key] = _round(actual, 6)
        realized_outcome = ("home" if actual_totals["home"] > actual_totals["away"]
                            else "away" if actual_totals["away"] > actual_totals["home"]
                            else "tie")
        arm_totals = {}
        arm_availability = {}
        for arm in arms:
            if arm == FEASIBLE_ARM and feasible_coupled is not None:
                info = feasible_coupled["info"]
                needed_games = []
                for side_key in ("home", "away"):
                    for slot_id, player_id in sides[side_key]["lineup"]["assignment"].items():
                        support = player_support[(player_id, week)]
                        needed_games.extend(support["playedGameKeys"])
                covered = set(feasible_coupled["covered"])
                missing = [key for key in needed_games if key not in covered]
                if missing:
                    arm_availability[arm] = {
                        "available": False,
                        "reason": "rotation_fixture_coverage",
                        "missingPlayerGames": sorted(set(missing)),
                        "rotationSource": info["source"] or info["rotationSource"],
                    }
                    arm_totals[arm] = {"available": False,
                                       "reason": "rotation_fixture_coverage"}
                    continue
                arm_availability[arm] = {
                    "available": True,
                    "rotationSource": info["source"] or info["rotationSource"],
                    "fixtureId": info["rotationFixtureId"],
                    "manifestSha256": info["rotationManifestSha256"],
                    "realCoveredPlayerGames": info["realCoveredPlayerGames"],
                    "stubFallbackPlayerGames": info["stubFallbackPlayerGames"],
                }
            else:
                arm_availability[arm] = {"available": True}
            totals = {}
            for side_key in ("home", "away"):
                fixed = float(sides[side_key]["settledScore"])
                selected = list(sides[side_key]["lineup"]["assignment"].values())
                total = np.full(DRAW_COUNT, fixed, dtype=float)
                for player_id in selected:
                    support = player_support[(player_id, week)]
                    arm_draws = coupled[arm]
                    high = np.full(DRAW_COUNT, -np.inf, dtype=float)
                    for game_key in support["playedGameKeys"]:
                        high = np.maximum(high, arm_draws[game_key]["fpts"])
                    total += high
                totals[side_key] = total
            home = totals["home"]
            away = totals["away"]
            home_wins = int(np.sum(home > away))
            away_wins = int(np.sum(away > home))
            ties = int(np.sum(home == away))
            arm_totals[arm] = {
                "home": [_round(value, 6) for value in home] if include_totals else None,
                "away": [_round(value, 6) for value in away] if include_totals else None,
                "homeWinCount": home_wins,
                "awayWinCount": away_wins,
                "tieCount": ties,
                "homeWin": _round(home_wins / DRAW_COUNT, 6),
                "awayWin": _round(away_wins / DRAW_COUNT, 6),
                "tie": _round(ties / DRAW_COUNT, 6),
                "meanHome": _round(float(np.mean(home)), 6),
                "meanAway": _round(float(np.mean(away)), 6),
                "stdHome": _round(float(np.std(home)), 6),
                "stdAway": _round(float(np.std(away)), 6),
                "homeQuantiles": {name: _round(value, 2) for name, value in
                                  zip(weekly.QUANTILE_NAMES, np.quantile(home, weekly.QUANTILE_LEVELS))},
                "awayQuantiles": {name: _round(value, 2) for name, value in
                                  zip(weekly.QUANTILE_NAMES, np.quantile(away, weekly.QUANTILE_LEVELS))},
            }
        matchup_results.append({
            "matchupId": str(matchup["matchupId"]),
            "week": week,
            "homeRosterId": str(matchup["homeRosterId"]),
            "awayRosterId": str(matchup["awayRosterId"]),
            "supported": bool(matchup_supported),
            "unsupportedReasons": sorted(set(unsupported_reasons)),
            "realizedTotals": actual_totals,
            "realizedOutcome": realized_outcome,
            "sides": sides,
            "armAvailability": arm_availability,
            "arms": arm_totals,
        })

    # -- 6. Matchup reliability / Brier per arm ---------------------------
    matchup_metrics = {}
    for arm in arms:
        rows = []
        for matchup in matchup_results:
            if not matchup["supported"]:
                continue
            availability = matchup["armAvailability"].get(arm, {})
            if not availability.get("available", False):
                continue
            result = matchup["arms"][arm]
            realized_outcome = matchup["realizedOutcome"]
            realized_home = 1.0 if realized_outcome == "home" else 0.0
            realized_away = 1.0 if realized_outcome == "away" else 0.0
            realized_tie = 1.0 if realized_outcome == "tie" else 0.0
            rows.append({
                "matchupId": matchup["matchupId"],
                "week": matchup["week"],
                "predictedHomeWin": result["homeWin"],
                "predictedAwayWin": result["awayWin"],
                "predictedTie": result["tie"],
                "realizedOutcome": realized_outcome,
                "realizedHomeWin": realized_home,
                "realizedAwayWin": realized_away,
                "realizedTie": realized_tie,
                "homeWinBrier": (result["homeWin"] - realized_home) ** 2,
                "awayWinBrier": (result["awayWin"] - realized_away) ** 2,
                "tieBrier": (result["tie"] - realized_tie) ** 2,
            })
        if rows:
            def _bins(rows, predicted_key, realized_key):
                bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0000001)]
                output = []
                for low, high in bins:
                    members = [row for row in rows
                               if low <= row[predicted_key] < high]
                    if not members:
                        continue
                    predicted = float(np.mean([row[predicted_key] for row in members]))
                    realized = float(np.mean([row[realized_key] for row in members]))
                    output.append({"bin": f"[{low:.1f},{min(high, 1.0):.1f})",
                                   "n": len(members),
                                   "meanPredicted": _round(predicted, 6),
                                   "realizedRate": _round(realized, 6),
                                   "absGap": _round(abs(predicted - realized), 6)})
                return output
            win_bins = _bins(rows, "predictedHomeWin", "realizedHomeWin")
            tie_bins = _bins(rows, "predictedTie", "realizedTie")
            matchup_metrics[arm] = {
                "n": len(rows),
                "homeWinBrier": _round(float(np.mean([row["homeWinBrier"] for row in rows])), 6),
                "awayWinBrier": _round(float(np.mean([row["awayWinBrier"] for row in rows])), 6),
                "tieBrier": _round(float(np.mean([row["tieBrier"] for row in rows])), 6),
                "meanPredictedHomeWin": _round(float(np.mean([row["predictedHomeWin"] for row in rows])), 6),
                "realizedHomeWinRate": _round(float(np.mean([row["realizedHomeWin"] for row in rows])), 6),
                "meanPredictedTie": _round(float(np.mean([row["predictedTie"] for row in rows])), 6),
                "realizedTieRate": _round(float(np.mean([row["realizedTie"] for row in rows])), 6),
                "meanPredictedAwayWin": _round(float(np.mean([row["predictedAwayWin"] for row in rows])), 6),
                "realizedAwayWinRate": _round(float(np.mean([row["realizedAwayWin"] for row in rows])), 6),
                "winReliability": win_bins,
                "tieReliability": tie_bins,
                "rows": rows,
            }
        else:
            matchup_metrics[arm] = {"n": 0, "available": False}

    # -- 7. Weekly-high CRPS and strict beat probabilities ----------------
    player_week_results = {}
    for (player_id, week), support in sorted(player_support.items()):
        roster_id = None
        for rid, roster in rosters.items():
            if any(str(player["playerId"]) == player_id for player in roster["players"]):
                roster_id = rid
                break
        entry = {
            "playerId": player_id,
            "week": week,
            "rosterId": roster_id,
            "supported": support["supported"],
            "reason": support["reason"],
            "oneGameWeek": support["oneGameWeek"],
            "playedGameCount": support["playedGameCount"],
            "gameIds": [key.split("|")[1] for key in support["playedGameKeys"]],
            "playedGameKeys": support["playedGameKeys"],
            "excludedGames": support["excludedGames"],
            "scheduleCorrections": support["scheduleCorrections"],
            "actualWeeklyHigh": support["actualWeeklyHigh"],
            "asIssuedProjection": (_round(as_issued_projections.get((player_id, week)), 6)
                                   if as_issued_projections.get((player_id, week)) is not None
                                   else None),
        }
        if support["supported"]:
            played_packages = [packages_by_key[key] for key in support["playedGameKeys"]]
            coupled_by_arm = {}
            for arm in arms:
                arm_draws = coupled[arm]
                if any(key not in arm_draws for key in support["playedGameKeys"]):
                    coupled_by_arm[arm] = None
                else:
                    coupled_by_arm[arm] = [arm_draws[key]["fpts"]
                                           for key in support["playedGameKeys"]]
            entry["arms"] = _player_weekly_high_metrics(
                played_packages, coupled_by_arm, float(support["actualWeeklyHigh"]),
                thresholds)
        player_week_results[f"{player_id}|{week}"] = entry

    # Which players were selected in any supported lineup?
    selected_players = set()
    for matchup in matchup_results:
        if not matchup["supported"]:
            continue
        for side_key in ("home", "away"):
            selected_players.update(
                matchup["sides"][side_key]["lineup"]["assignment"].values())
    for entry in player_week_results.values():
        entry["selectedInLineup"] = entry["playerId"] in selected_players

    weekly_high_metrics = {}
    for arm in arms:
        rows = [(key, entry["arms"][arm]) for key, entry in player_week_results.items()
                if entry["supported"] and entry["arms"].get(arm, {}).get("available")]

        def _aggregate(subset, control=False):
            if not subset:
                return {"n": 0, "available": False}
            crps = [item["crps"] for _key, item in subset]
            crps320 = [item["crps320"] for _key, item in subset]
            briers = [item["meanBrier"] for _key, item in subset]
            at_actual = [item["pBeatsAtActual"] for _key, item in subset]
            exact_briers = [item["meanBrierExact"] for _key, item in subset
                            if item.get("meanBrierExact") is not None]
            by_threshold = defaultdict(list)
            exact_by_threshold = defaultdict(list)
            for _key, item in subset:
                for threshold, value in item["brierByThreshold"].items():
                    by_threshold[threshold].append(value)
                for threshold, value in (item.get("pBeatsExactByThreshold") or {}).items():
                    exact_by_threshold[threshold].append(value)
            return {
                "n": len(subset),
                "crps": _round(float(np.mean(crps)), 6),
                "crps320": _round(float(np.mean(crps320)), 6),
                "meanBrier": _round(float(np.mean(briers)), 6),
                "meanBrierExact": (_round(float(np.mean(exact_briers)), 6)
                                   if exact_briers else None),
                "meanPBeatsAtActual": _round(float(np.mean(at_actual)), 6),
                "brierByThreshold": {
                    threshold: _round(float(np.mean(values)), 6)
                    for threshold, values in sorted(by_threshold.items())},
                "exactBrierByThreshold": {
                    threshold: _round(float(np.mean(values)), 6)
                    for threshold, values in sorted(exact_by_threshold.items())},
            }

        one_game = [(key, item) for key, item in rows if player_week_results[key]["oneGameWeek"]]
        multi_game = [(key, item) for key, item in rows if not player_week_results[key]["oneGameWeek"]]
        selected = [(key, item) for key, item in rows
                    if player_week_results[key]["selectedInLineup"]]
        weekly_high_metrics[arm] = {
            "all": _aggregate(rows),
            "oneGameWeek": _aggregate(one_game),
            "multiGameWeek": _aggregate(multi_game),
            "selectedLineup": _aggregate(selected),
        }

    # -- 8. Decision-log strict beat evaluations --------------------------
    decision_results = []
    for decision in decisions_raw:
        player_id = str(decision["playerId"])
        week = int(decision["week"])
        score_to_beat = float(decision["scoreToBeat"])
        support = player_support.get((player_id, week))
        requested_games = [str(game_id) for game_id in decision.get("gameIds", [])]
        entry = {
            "decisionId": str(decision["decisionId"]),
            "playerId": player_id,
            "week": week,
            "scoreToBeat": _round(score_to_beat, 6),
            "requestedGameIds": requested_games,
        }
        if support is None:
            entry.update({"supported": False, "reason": "no_player_games"})
            decision_results.append(entry)
            continue
        counted_played = {}
        for key in support["playedGameKeys"]:
            game_id = key.split("|")[1]
            counted_played[game_id] = key
        selected_keys = []
        excluded_requested = []
        for game_id in requested_games:
            if game_id in counted_played:
                selected_keys.append(counted_played[game_id])
                continue
            matching = next((item for item in support["excludedGames"]
                             if str(item.get("gameId")) == game_id), None)
            correction = next((item for item in support["scheduleCorrections"]
                               if str(item.get("gameId")) == game_id), None)
            reason = (matching or {}).get("reason")
            if reason is None and correction and correction.get("correction") == "none":
                reason = "not_counted"
            elif reason is None:
                reason = "not_in_player_verified_game_set"
            excluded_requested.append({"gameId": game_id, "reason": reason})
        if not selected_keys:
            entry.update({"supported": False, "reason": "no_verified_selected_games",
                          "excludedGameIds": excluded_requested})
            decision_results.append(entry)
            continue
        actual_values = [float(finals[key]["fptsExact"]) for key in selected_keys]
        actual_high = max(actual_values)
        selected_packages = [packages_by_key[key] for key in selected_keys]
        as_issued_games = _fpts_games(selected_packages)
        arm_results = {}
        for arm in arms:
            arm_draws = coupled[arm]
            if any(key not in arm_draws for key in selected_keys):
                arm_results[arm] = {"available": False,
                                    "reason": "draws_unavailable"}
                continue
            max_draws = np.max(np.asarray(
                [arm_draws[key]["fpts"] for key in selected_keys], dtype=float), axis=0)
            empirical_beat = float(np.mean(max_draws > score_to_beat))
            item = {
                "available": True,
                "pBeats": _round(empirical_beat, 8),
                "brier": _round((empirical_beat - (1.0 if actual_high > score_to_beat else 0.0)) ** 2, 8),
            }
            if arm == "independent":
                exact_probability = float(weekly.strict_beat_probability(
                    as_issued_games, score_to_beat))
                item["pBeatsExact"] = _round(exact_probability, 8)
                item["brierExact"] = _round(
                    (exact_probability - (1.0 if actual_high > score_to_beat else 0.0)) ** 2, 8)
            elif len(selected_keys) == 1:
                item["pBeatsExact"] = item["pBeats"]
                item["brierExact"] = item["brier"]
            else:
                item["pBeatsExact"] = None
            arm_results[arm] = item
        entry.update({
            "supported": True,
            "selectedGameIds": [key.split("|")[1] for key in selected_keys],
            "countedGameIds": [key.split("|")[1] for key in support["playedGameKeys"]],
            "excludedGameIds": excluded_requested,
            "actualWeeklyHigh": _round(actual_high, 6),
            "tieAtScoreToBeat": abs(actual_high - score_to_beat) <= 1e-12,
            "realizedBeat": bool(actual_high > score_to_beat),
            "arms": arm_results,
        })
        decision_results.append(entry)

    # -- 9. Marginal preservation and dependence diagnostics --------------
    coupled_for_marginals = {
        arm: coupled[arm] for arm in arms if arm != FEASIBLE_ARM
    }
    marginal_report = marginal_preservation_report(
        packages_by_key, coupled_for_marginals) if coupled_for_marginals else {}
    if FEASIBLE_ARM in arms and feasible_coupled is not None and feasible_coupled["covered"]:
        feasible_baseline = {
            key: {
                "fpts": rotation_info["baseline"][key]["fpts"],
                "minutes": rotation_info["baseline"][key]["minutes"],
                "lines": rotation_info["baseline"][key].get("lines"),
                "completeLines": bool(rotation_info["baseline"][key].get("completeLines")),
            }
            for key in feasible_coupled["covered"]
        }
        feasible_coupled_covered = {
            key: value for key, value in feasible_coupled["full"].items()
            if key in feasible_coupled["covered"]}
        report = marginal_preservation_report(feasible_baseline,
                                              {FEASIBLE_ARM: feasible_coupled_covered})
        report[FEASIBLE_ARM]["baselineSource"] = (rotation_info["source"]
                                                   or rotation_info["rotationSource"])
        marginal_report.update(report)
    for arm in marginal_report:
        marginal_report[arm]["baselineSource"] = (
            rotation_info["source"] if (arm == FEASIBLE_ARM and rotation_info)
            else "as_issued_marginals")
    if FEASIBLE_ARM in arms and FEASIBLE_ARM not in marginal_report:
        marginal_report[FEASIBLE_ARM] = {
            "playerGamesChecked": 0, "fptsMismatches": 0,
            "minutesMismatches": 0, "lineMultisetMismatches": 0,
            "maxAbsFptsDiff": 0.0, "maxAbsMinutesDiff": 0.0,
            "marginalsPreserved": None, "details": [],
            "baselineSource": None,
            "unavailable": True, "reason": "rotation_fixture_coverage"}

    dependence = dependence_report(
        player_games,
        {arm: coupled[arm] for arm in arms if arm != FEASIBLE_ARM},
        arm_baseline=packages_by_key)
    if FEASIBLE_ARM in arms and feasible_coupled is not None and feasible_coupled["covered"]:
        feasible_subset = [package for package in player_games
                           if package["playerGameKey"] in feasible_coupled["covered"]]
        feasible_report = dependence_report(
            feasible_subset,
            {FEASIBLE_ARM: {key: value for key, value in feasible_coupled["full"].items()
                            if key in feasible_coupled["covered"]}},
            arm_baseline=None)
        dependence[FEASIBLE_ARM] = feasible_report[FEASIBLE_ARM]
    elif FEASIBLE_ARM in arms:
        dependence[FEASIBLE_ARM] = {
            name: {"pairs": 0, "skippedConstant": 0, "meanSpearman": None,
                   "medianSpearman": None, "minSpearman": None,
                   "maxSpearman": None, "positivePairs": 0, "negativePairs": 0}
            for name in ("sameGameAll", "sameGameTeammates", "sameGameOpponents",
                         "crossGameSamePlayer")}
        dependence[FEASIBLE_ARM]["unavailable"] = True
        dependence[FEASIBLE_ARM]["reason"] = "rotation_fixture_coverage"

    supported_matchups = [matchup for matchup in matchup_results if matchup["supported"]]
    supported_player_weeks = [entry for entry in player_week_results.values()
                              if entry["supported"]]
    result = {
        "moduleVersion": MODULE_VERSION,
        "caseSetId": cases.get("caseSetId"),
        "caseSetVersion": cases.get("caseSetVersion"),
        "evidenceRole": cases.get("evidenceRole"),
        "diagnostic": True,
        "releaseEligible": False,
        "labels": {
            "activationAllowed": False,
            "authoritative": False,
            "retrospective": True,
            "gradingDeferred": "real locked-choice grading remains deferred",
        },
        "drawCount": DRAW_COUNT,
        "seed": seed,
        "factorCorrelation": float(factor_correlation),
        "scoring": {"league": cases["scoring"].get("league"),
                    "scoringRevision": revision,
                    "weights": {key: float(value) for key, value in weights.items()}},
        "arms": list(arms),
        "thresholds": list(float(value) for value in thresholds),
        "fixturePath": cases.get("fixturePath"),
        "fixtureSha256": cases.get("fixtureSha256"),
        "decisionLogPath": cases.get("decisionLogPath"),
        "decisionLogSha256": cases.get("decisionLogSha256"),
        "rotation": (None if rotation_info is None else {
            "source": rotation_info["source"],
            "rotationSource": rotation_info["rotationSource"],
            "fixtureId": rotation_info["rotationFixtureId"],
            "manifestSha256": rotation_info["rotationManifestSha256"],
            "realCoveredPlayerGames": rotation_info["realCoveredPlayerGames"],
            "stubFallbackPlayerGames": rotation_info["stubFallbackPlayerGames"],
            "missingPlayerGames": len(rotation_info["missingPlayerGames"]),
            "stubPlayerGamesAvailable": rotation_info["stubPlayerGamesAvailable"],
            "fixtureMode": rotation_info["fixtureMode"],
        }),
        "counts": {
            "playerGames": len(player_games),
            "players": len(by_player),
            "teams": len(rosters),
            "matchups": len(matchup_results),
            "supportedMatchups": len(supported_matchups),
            "playerWeeks": len(player_week_results),
            "supportedPlayerWeeks": len(supported_player_weeks),
            "oneGameWeeks": sum(1 for entry in supported_player_weeks if entry["oneGameWeek"]),
            "multiGameWeeks": sum(1 for entry in supported_player_weeks if not entry["oneGameWeek"]),
            "selectedPlayers": len(selected_players),
            "decisions": len(decision_results),
            "supportedDecisions": sum(1 for entry in decision_results if entry.get("supported")),
            "settledSlots": sum(len(matchup["sides"][side]["settledSlots"])
                                for matchup in matchup_results
                                for side in ("home", "away")),
        },
        "lineupRules": {
            "slots": [{"slotId": slot["slotId"], "slotName": slot["slotName"],
                       "eligiblePositions": slot["eligiblePositions"]}
                      for slot in slot_instances],
            "benchSlots": int(lineup_rules.get("benchSlots", 0)),
        },
        "matchups": matchup_results,
        "matchupMetrics": matchup_metrics,
        "playerWeeks": player_week_results,
        "weeklyHighMetrics": weekly_high_metrics,
        "decisions": decision_results,
        "dependence": dependence,
        "marginals": marginal_report,
        "unsupported": {
            "playerWeeks": [
                {"playerId": entry["playerId"], "week": entry["week"],
                 "reason": entry["reason"]}
                for entry in player_week_results.values() if not entry["supported"]],
            "matchups": [
                {"matchupId": matchup["matchupId"],
                 "reasons": matchup["unsupportedReasons"]}
                for matchup in matchup_results if not matchup["supported"]],
            "decisions": [
                {"decisionId": entry["decisionId"], "reason": entry.get("reason")}
                for entry in decision_results if not entry.get("supported")],
        },
    }
    return result


__all__ = [
    "ARMS", "JOINT_ARMS", "FEASIBLE_ARM", "ARM_FACTORS", "DRAW_COUNT",
    "DEFAULT_SEED", "FACTOR_CORRELATION", "MODULE_VERSION", "FIXTURE_VERSION",
    "WEEKLY_FIXTURE_PATH", "DECISION_LOG_PATH", "ROTATION_STUB_PATH",
    "ROTATION_FIXTURE_DIR",
    "as_issued_lineup_projection", "couple_player_games", "dependence_report",
    "empirical_distribution", "evaluate_cases", "expand_slots",
    "expand_support_draws", "load_rotation_package", "load_weekly_fixture",
    "marginal_preservation_report", "player_game_package",
    "resolve_game_set", "score_counts_exact", "score_lines_exact",
    "select_lineup", "sha256_file", "validate_complete_line",
    "weekly_player_support",
]
