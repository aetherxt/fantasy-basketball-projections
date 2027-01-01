"""Evaluation-only opportunity redistribution after confirmed teammate absences.

Part II Task 3.  This module is an experimental, evaluation-only adapter: it
never changes serving defaults, the dashboard, the frozen H24 protocol or the
main database, and every evidence record it produces is
``retrospective_diagnostic`` with ``activationAllowed=false``.

The module is deliberately usable without the raw SQLite/replay workspace:

* :func:`select_case_absence` turns a recipient player-game plus a manifest
  index built from Task 2 absence episodes/outcomes into an *origin-known*
  confirmed-absent teammate set with roles and role shares.  A teammate is
  never treated as absent from a report that starts after the origin day.
* :func:`fit_absence_model` fits partially pooled (recipient role x absent
  role) share-weighted effects on the earlier ``fit`` block only: minutes,
  per-minute FGA rate, per-minute box-derived AST rate and a secondary
  per-minute FTA rate.  Shooting conversion is never fitted or updated.
* :func:`arm_effect` and :func:`transform_case_draws` apply the fitted
  multipliers to coherent integer box-score draws, preserving each draw's
  realized shooting conversion and rebuilding points from made shots.  The
  identity path (no absence, fallback, raw arm or zero fitted effect) returns
  the retained base lines/minutes/scores unchanged bit-for-bit.
* :func:`case_metrics`, :func:`aggregate_case_metrics` and
  :func:`paired_cluster_bootstrap` / :func:`paired_week_bootstrap` provide the
  paired evaluation utilities.
* :func:`allocate_feasible_minutes` is a self-contained design/fixture-only
  team-minute budget helper for a *separate* feasible-rotation ablation.  It
  does not import ``model.challenger_rotation`` and is not applied to the
  retained individual-player slices.
* :func:`load_absence_fixture` verifies and loads the synthetic fixture under
  ``model/fixtures/prospective-2027/absence/``.

The module uses only stable helpers: ``online_role_eval.fast_score_lines`` /
``PRIMARY_WEIGHTS`` / ``THRESHOLDS`` / bootstrap constants,
``challenger_dispersion.full_metrics_for_draws`` / ``verify_rescoring`` and
``model.scoring_line.score_scoring_line``.  It never calls
``build_pooled_profile``, ``build_recent_profile``, ``run_hmm_common`` or
``challenger_rotation``.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import challenger_dispersion as cd
from . import online_role_eval as oe
from . import scoring_line as sl

MODEL_VERSION = "challenger-absence-1"
SCHEMA_VERSION = "prospective-2027-absence-1"
FIXTURE_ID = "prospective-2027-absence-fixture-1"
FIXTURE_VERSION = "absence-fixture-1"
FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "prospective-2027" / "absence"

DEFAULT_BOUNDS = (0.5, 58.0)
SMOOTH = 0.5
TRAILING_GAMES = 10
MIN_PRIOR_GAMES = 5
CONTROL_SHRINK_K = 20.0
MIN_CELL_EFFECTIVE_OUTCOMES = 5.0
MIN_POOLED_EFFECTIVE_OUTCOMES = 30.0
K_GRID = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
FOLD_SPLIT_DATE = "2026-03-24"
ROLE_ORDER = ("low", "mid", "high")
ROLE_LOW_BELOW = 20.0
ROLE_MID_BELOW = 28.0
EPISODE_COVERAGE = ("2025-10-21", "2026-12-28")

MULTIPLIER_CAPS = {
    "min": (0.7, 1.5),
    "fga": (0.7, 1.5),
    "ast": (0.65, 1.6),
    "fta": (0.7, 1.5),
}
COMPONENT_ORDER = ("min", "fga", "ast", "fta")
ARM_COMPONENTS = {
    "raw": (),
    "minutes": ("min",),
    "attempts": ("fga",),
    "assists": ("ast",),
    "combined": ("min", "fga", "ast"),
    "combined_with_fta_secondary": ("min", "fga", "ast", "fta"),
}
PRIMARY_ARMS = ("raw", "minutes", "attempts", "assists", "combined")
SECONDARY_ARMS = ("combined_with_fta_secondary",)
DEFAULT_ARMS = PRIMARY_ARMS + SECONDARY_ARMS

RESIDUAL_KEYS = ("y_min", "y_fga", "y_ast", "y_fta")
COMPONENT_TO_RESIDUAL = {"min": "y_min", "fga": "y_fga", "ast": "y_ast", "fta": "y_fta"}
RESIDUAL_TO_COMPONENT = {value: key for key, value in COMPONENT_TO_RESIDUAL.items()}

LINE_FIELDS = (
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast",
    "stl", "blk", "tov", "pf", "tf", "ff", "pts",
)
FIELD_INDEX = {field: index for index, field in enumerate(LINE_FIELDS)}
CALIBRATION_KEYS = ("min", "fga", "ast", "fta")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _date_text(value) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text[:10] if len(text) >= 10 else None


def iso_week(target_date) -> str:
    """ISO week label ``YYYY-Www`` for a target date."""
    day = date.fromisoformat(_date_text(target_date))
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def role_bin(minutes) -> str | None:
    """Role bin from minutes: ``<20`` low, ``20..<28`` mid, ``>=28`` high."""
    if minutes is None:
        return None
    try:
        value = float(minutes)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if value < ROLE_LOW_BELOW:
        return "low"
    if value < ROLE_MID_BELOW:
        return "mid"
    return "high"


def _weighted_mean(values, weights) -> float:
    values = np.asarray(list(values), dtype=np.float64)
    weights = np.asarray(list(weights), dtype=np.float64)
    total = float(weights.sum())
    if len(values) == 0 or total <= 0.0:
        return 0.0
    return float((values * weights).sum() / total)


def _round_half_up(values) -> np.ndarray:
    """Deterministic round-half-up for non-negative values."""
    array = np.asarray(values, dtype=np.float64)
    return np.floor(np.maximum(array, 0.0) + 0.5).astype(np.int64)


def _is_prior_played(row: Mapping[str, Any]) -> bool:
    if row.get("playedVerified") is False or row.get("positiveMinutes") is False:
        return False
    if row.get("resultState") in ("verified_dnp", "unverified"):
        return False
    minutes = row.get("minutes")
    if minutes is None:
        return False
    try:
        value = float(minutes)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > 0.0


def _outcome_target_date(row: Mapping[str, Any]) -> str | None:
    return _date_text(row.get("targetDate") if row.get("targetDate") is not None
                      else row.get("date"))


def _outcome_game_id(row: Mapping[str, Any]) -> str | None:
    game_id = row.get("gameId", row.get("game"))
    return None if game_id is None else str(game_id)


def _is_verified_played_positive(row: Mapping[str, Any]) -> bool:
    if row is None:
        return False
    if row.get("playedVerified") is False or row.get("positiveMinutes") is False:
        return False
    if row.get("resultState") in ("verified_dnp", "unverified"):
        return False
    minutes = row.get("minutes")
    if minutes is None:
        return False
    try:
        value = float(minutes)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > 0.0


# ---------------------------------------------------------------------------
# Manifest index and origin-known absence selection
# ---------------------------------------------------------------------------


def index_from_records(episodes: Iterable[Mapping[str, Any]],
                       outcomes: Iterable[Mapping[str, Any]],
                       *, coverage: Sequence[str] | None = None) -> dict:
    """Build fixture-friendly manifest indexes from parsed episode/outcome rows.

    Only ``recordType == 'absenceEpisode'`` (or rows without a recordType)
    participate in the absence index.  Outcomes supply target-game team
    membership and prior verified played histories.
    """
    episodes_by_game: dict[str, list[dict]] = collections.defaultdict(list)
    return_episodes_by_game: dict[str, list[dict]] = collections.defaultdict(list)
    episodes_by_player: dict[str, list[dict]] = collections.defaultdict(list)
    episode_count = 0
    for raw in episodes:
        record = dict(raw)
        if record.get("recordType") not in (None, "absenceEpisode"):
            continue
        games = record.get("runGameIds")
        if games is None:
            games = [item.get("gameId") for item in record.get("runGames") or []]
        games = [str(game) for game in games if game is not None]
        record["runGameIds"] = games
        player = str(record.get("playerId"))
        record["playerId"] = player
        record["team"] = None if record.get("team") is None else str(record.get("team"))
        episode_count += 1
        episodes_by_player[player].append(record)
        for game in games:
            episodes_by_game[game].append(record)
        return_game = record.get("returnGameId")
        if return_game is not None:
            return_episodes_by_game[str(return_game)].append(record)
    outcomes_by_game: dict[tuple[str, str], dict[str, dict]] = collections.defaultdict(dict)
    played_by_player: dict[str, list[dict]] = collections.defaultdict(list)
    for raw in outcomes:
        record = dict(raw)
        game = _outcome_game_id(record)
        day = _outcome_target_date(record)
        player = record.get("playerId")
        if game is None or day is None or player is None:
            continue
        player = str(player)
        record["playerId"] = player
        record["team"] = None if record.get("team") is None else str(record.get("team"))
        outcomes_by_game[(day, game)][player] = record
        if _is_verified_played_positive(record):
            played_by_player[player].append(record)
    for rows in played_by_player.values():
        rows.sort(key=lambda row: (_outcome_target_date(row) or "",
                                   _outcome_game_id(row) or ""))
    if coverage is None:
        coverage = EPISODE_COVERAGE
    return {
        "episodesByGame": {key: list(value) for key, value in episodes_by_game.items()},
        "returnEpisodesByGame": {key: list(value)
                                 for key, value in return_episodes_by_game.items()},
        "episodesByPlayer": {key: list(value)
                             for key, value in episodes_by_player.items()},
        "outcomesByGame": {key: dict(value) for key, value in outcomes_by_game.items()},
        "playedByPlayer": {key: list(value) for key, value in played_by_player.items()},
        "coverageRange": (str(coverage[0])[:10], str(coverage[1])[:10]),
        "episodeCount": episode_count,
        "gameCount": len(outcomes_by_game),
    }


def load_manifest_index(case_manifest_dir: str | Path, *,
                        coverage: Sequence[str] | None = None) -> dict:
    """Load the retained Task 2 manifest (.jsonl.gz) into an index."""
    import gzip

    directory = Path(case_manifest_dir)
    episodes = []
    with gzip.open(directory / "episodes.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                if row.get("recordType") == "absenceEpisode":
                    episodes.append(row)
    outcomes = []
    with gzip.open(directory / "outcomes.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                outcomes.append(json.loads(line))
    return index_from_records(episodes, outcomes, coverage=coverage)


def played_role_evidence(played_rows: Iterable[Mapping[str, Any]], origin_day: str, *,
                         trailing_games: int = TRAILING_GAMES,
                         min_prior_games: int = MIN_PRIOR_GAMES) -> dict:
    """Trailing-window role evidence strictly before the origin day."""
    origin = _date_text(origin_day)
    prior = [
        row for row in played_rows
        if _is_prior_played(row)
        and (_outcome_target_date(row) or "9999-12-31") < origin
    ]
    prior.sort(key=lambda row: (_outcome_target_date(row) or "",
                                _outcome_game_id(row) or ""))
    window = prior[-int(trailing_games):] if trailing_games else prior
    if len(window) < int(min_prior_games):
        return {"role": None, "priorGames": len(window), "priorMinutes": None}
    minutes = [float(row["minutes"]) for row in window]
    mean = float(sum(minutes) / len(minutes))
    return {"role": role_bin(mean), "priorGames": len(window), "priorMinutes": mean}


def _is_control_group(group) -> bool:
    return group in ("control", "no_absence_control")


def _empty_counts() -> dict:
    return {
        "recipientEpisodeExcluded": 0,
        "otherTeamEpisodeExcluded": 0,
        "duplicateEpisodeExcluded": 0,
        "lateReportExcluded": 0,
        "lateStartOnTargetDate": 0,
        "playedParticipantExcluded": 0,
        "teamChangeExcluded": 0,
        "returnToLineupTeammates": 0,
        "returnToLineupOnTargetTeammates": 0,
        "returnToLineupRecipient": 0,
        "priorAbsenceEndedBeforeTargetTeammates": 0,
    }


def select_case_absence(case: Mapping[str, Any], index: Mapping[str, Any], *,
                        trailing_games: int = TRAILING_GAMES,
                        min_prior_games: int = MIN_PRIOR_GAMES,
                        coverage: Sequence[str] | None = None,
                        report_cutoff_day: str | None = None) -> dict:
    """Origin-known confirmed-absent teammate set and roles for one case.

    ``case`` needs ``playerId``, ``team``, ``gameId``, ``targetDate`` and
    ``origin``; ``baseMedian`` is the origin-known recipient baseline P50
    minutes (fallback: recipient trailing minutes before the origin).
    ``index`` is produced by :func:`index_from_records` /
    :func:`load_manifest_index`.  Outcomes and episodes are used only for
    pre-origin / target-game team and role context, never for target outcomes
    of the recipient's forecast (the target outcome is not read here).
    """
    origin_day = _date_text(case.get("origin"))
    target_date = _date_text(case.get("targetDate"))
    # Report-known cutoff: noon-UTC R1/R3/R7 origins use the origin UTC date.  An
    # E1 origin at targetDate-1T23:45Z follows the targetDate-1T23:30Z report
    # edition, so the caller passes report_cutoff_day=targetDate there.
    cutoff_day = _date_text(report_cutoff_day) or origin_day
    game_id = str(case.get("gameId"))
    team = str(case.get("team"))
    recipient = str(case.get("playerId"))
    if origin_day is None or target_date is None:
        raise ValueError("case requires origin and targetDate")
    coverage_range = (tuple(coverage) if coverage is not None
                      else tuple(index.get("coverageRange") or EPISODE_COVERAGE))
    covered = coverage_range[0] <= target_date <= coverage_range[1]
    counts = _empty_counts()

    # Recipient role: baseline P50 minutes, falling back to trailing minutes.
    recipient_role = None
    recipient_role_source = None
    base_median = case.get("baseMedian")
    if base_median is not None:
        try:
            if math.isfinite(float(base_median)):
                recipient_role = role_bin(float(base_median))
                recipient_role_source = "baseMedian"
        except (TypeError, ValueError):
            pass
    if recipient_role is None and recipient_role_source is None:
        evidence = played_role_evidence(
            index.get("playedByPlayer", {}).get(recipient, []), origin_day,
            trailing_games=trailing_games, min_prior_games=min_prior_games)
        if evidence["role"] is not None:
            recipient_role = evidence["role"]
            recipient_role_source = "trailingMinutes"

    outcome_rows = index.get("outcomesByGame", {}).get((target_date, game_id), {})
    seen: set[str] = set()
    absent: list[dict] = []
    for episode in index.get("episodesByGame", {}).get(game_id, []):
        player = str(episode.get("playerId"))
        if player == recipient:
            counts["recipientEpisodeExcluded"] += 1
            continue
        if str(episode.get("team")) != team:
            counts["otherTeamEpisodeExcluded"] += 1
            continue
        if player in seen:
            counts["duplicateEpisodeExcluded"] += 1
            continue
        seen.add(player)
        first_missed = _date_text(episode.get("firstMissedDate"))
        if first_missed is None or first_missed > cutoff_day:
            counts["lateReportExcluded"] += 1
            if first_missed == target_date:
                counts["lateStartOnTargetDate"] += 1
            continue
        outcome = outcome_rows.get(player)
        if outcome is not None and _is_verified_played_positive(outcome):
            counts["playedParticipantExcluded"] += 1
            continue
        if (outcome is not None and outcome.get("team") is not None
                and str(outcome.get("team")) != team):
            counts["teamChangeExcluded"] += 1
            continue
        evidence = played_role_evidence(
            index.get("playedByPlayer", {}).get(player, []), origin_day,
            trailing_games=trailing_games, min_prior_games=min_prior_games)
        absent.append({
            "playerId": player,
            "role": evidence["role"],
            "priorGames": evidence["priorGames"],
            "priorMinutes": evidence["priorMinutes"],
            "episodeId": episode.get("episodeId"),
            "firstMissedDate": first_missed,
            "team": team,
        })

    # Return-to-lineup audit: teammates who had a prior run end on/before the
    # target and actually played the target game; never treated as absent.
    for player, outcome in outcome_rows.items():
        if player == recipient or not _is_verified_played_positive(outcome):
            continue
        if outcome.get("team") is not None and str(outcome.get("team")) != team:
            continue
        episodes = index.get("episodesByPlayer", {}).get(player, [])
        return_dates = [_date_text(ep.get("returnDate")) for ep in episodes
                        if ep.get("returnDate") is not None]
        if any(value is not None and value <= target_date for value in return_dates):
            counts["returnToLineupTeammates"] += 1
        if any(ep.get("returnGameId") == game_id
               or _date_text(ep.get("returnDate")) == target_date
               for ep in episodes):
            counts["returnToLineupOnTargetTeammates"] += 1
        end_dates = [_date_text(ep.get("lastMissedDate")) for ep in episodes
                     if ep.get("lastMissedDate") is not None]
        if any(value is not None and value < target_date for value in end_dates):
            counts["priorAbsenceEndedBeforeTargetTeammates"] += 1
    recipient_return = [
        ep for ep in index.get("episodesByPlayer", {}).get(recipient, [])
        if ep.get("returnDate") is not None
        and _date_text(ep.get("returnDate")) <= target_date
    ]
    counts["returnToLineupRecipient"] = 1 if recipient_return else 0

    known = [item for item in absent if item["role"] is not None]
    unknown = [item for item in absent if item["role"] is None]
    total_weight = float(sum(float(item["priorMinutes"]) for item in known))
    shares: dict[str, float] = {}
    if total_weight > 0.0:
        raw_shares = collections.defaultdict(float)
        for item in known:
            raw_shares[item["role"]] += float(item["priorMinutes"]) / total_weight
        for role in ROLE_ORDER:
            if raw_shares.get(role, 0.0) > 0.0:
                shares[role] = float(raw_shares[role])
    for item in absent:
        item["share"] = float(shares.get(item["role"], 0.0)) if item["role"] else 0.0

    if not absent:
        group, fallback_reason = "no_absence_control", None
    elif not shares:
        group, fallback_reason = "fallback_no_known_absent_role", "no_known_absent_role"
    elif recipient_role is None:
        group, fallback_reason = "fallback_recipient_role_unknown", "recipient_role_unknown"
    elif not covered:
        group, fallback_reason = "fallback_absence_evidence_missing", "episode_coverage_missing"
    else:
        group, fallback_reason = "adjusted", None
    if not covered and group != "adjusted" and group != "fallback_absence_evidence_missing":
        # Missing coverage is a fallback even when no absent teammate is known:
        # the absence source cannot certify a no-absence control.
        group, fallback_reason = "fallback_absence_evidence_missing", "episode_coverage_missing"

    return {
        "originDay": origin_day,
        "reportCutoffDay": cutoff_day,
        "targetDate": target_date,
        "gameId": game_id,
        "team": team,
        "recipient": recipient,
        "recipientRole": recipient_role,
        "recipientRoleSource": recipient_role_source,
        "episodeCoverage": bool(covered),
        "episodeCoverageRange": [coverage_range[0], coverage_range[1]],
        "absent": absent,
        "knownRoleAbsent": known,
        "unknownRoleAbsent": unknown,
        "unknownRoleCount": len(unknown),
        "shares": shares,
        "shareSum": float(sum(shares.values())),
        "shareWeightMinutes": total_weight,
        "group": group,
        "fallbackReason": fallback_reason,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Fit: residuals, controls, share-weighted cells, shrinkage, OOF selection
# ---------------------------------------------------------------------------


def baseline_expectations(counts: np.ndarray, line_minutes: np.ndarray) -> dict:
    """Origin-known baseline expectations from retained 320 base draws."""
    counts = np.asarray(counts, dtype=np.float64)
    minutes = np.asarray(line_minutes, dtype=np.float64)
    fga = counts[:, FIELD_INDEX["fga"]] if counts.ndim == 2 else np.asarray(counts[FIELD_INDEX["fga"]])
    ast = counts[:, FIELD_INDEX["ast"]] if counts.ndim == 2 else np.asarray(counts[FIELD_INDEX["ast"]])
    fta = counts[:, FIELD_INDEX["fta"]] if counts.ndim == 2 else np.asarray(counts[FIELD_INDEX["fta"]])
    return {
        "minutes": float(minutes.mean()) if len(minutes) else 0.0,
        "fga": float(np.mean(fga)) if len(fga) else 0.0,
        "ast": float(np.mean(ast)) if len(ast) else 0.0,
        "fta": float(np.mean(fta)) if len(fta) else 0.0,
    }


def case_residuals(actual_minutes: float, actual_fga: float, actual_ast: float,
                   actual_fta: float, expectations: Mapping[str, float],
                   *, smooth: float = SMOOTH) -> dict:
    """Log residuals of actual outcomes against the retained base draws."""
    m0 = max(0.0, float(expectations.get("minutes", 0.0)))
    fga0 = max(0.0, float(expectations.get("fga", 0.0)))
    ast0 = max(0.0, float(expectations.get("ast", 0.0)))
    fta0 = max(0.0, float(expectations.get("fta", 0.0)))
    am = max(0.0, float(actual_minutes))
    af = max(0.0, float(actual_fga))
    aa = max(0.0, float(actual_ast))
    aft = max(0.0, float(actual_fta))
    minutes_ratio = math.log((am + smooth) / (m0 + smooth))
    return {
        "y_min": minutes_ratio,
        "y_fga": math.log((af + smooth) / (fga0 + smooth)) - minutes_ratio,
        "y_ast": math.log((aa + smooth) / (ast0 + smooth)) - minutes_ratio,
        "y_fta": math.log((aft + smooth) / (fta0 + smooth)) - minutes_ratio,
    }


def _raw_fit_stats(records: Sequence[Mapping[str, Any]], keys: Sequence[str], *,
                   control_shrink_k: float,
                   min_cell: float) -> dict:
    controls = [r for r in records if _is_control_group(r.get("group"))]
    adjusted = [r for r in records if r.get("group") == "adjusted" and r.get("shares")]
    control_pooled: dict[str, float] = {}
    control_by_role: dict[str, dict[str, float]] = {}
    control_role_weight: dict[str, float] = {}
    for key in keys:
        pooled = _weighted_mean([r[key] for r in controls],
                                [r["w"] for r in controls]) if controls else 0.0
        control_pooled[key] = pooled
        for role in ROLE_ORDER:
            rows = [r for r in controls if r.get("recipientRole") == role]
            if rows:
                weight = float(sum(r["w"] for r in rows))
                raw = _weighted_mean([r[key] for r in rows], [r["w"] for r in rows])
                value = ((weight * raw + control_shrink_k * pooled)
                         / (weight + control_shrink_k))
            else:
                weight = 0.0
                value = pooled
            control_by_role.setdefault(role, {})[key] = value
            control_role_weight[role] = weight
    stats: dict[str, Any] = {
        "controlPooled": control_pooled,
        "controlByRole": control_by_role,
        "controlByRoleWeight": control_role_weight,
        "controlCases": len(controls),
        "controlWeight": float(sum(r["w"] for r in controls)) if controls else 0.0,
        "controlDistinctOutcomes": len({r.get("outcomeId") for r in controls
                                        if r.get("outcomeId") is not None}),
        "adjustedCases": len(adjusted),
        "adjustedWeight": float(sum(r["w"] for r in adjusted)) if adjusted else 0.0,
        "adjustedDistinctOutcomes": len({r.get("outcomeId") for r in adjusted
                                         if r.get("outcomeId") is not None}),
        "pooled": {},
        "raw": {key: {role: {} for role in ROLE_ORDER} for key in keys},
        "effective": {key: {role: {} for role in ROLE_ORDER} for key in keys},
    }
    for key in keys:
        z = [float(r[key]) - control_by_role[r["recipientRole"]][key] for r in adjusted]
        weights = [float(r["w"]) for r in adjusted]
        pooled = _weighted_mean(z, weights) if adjusted else 0.0
        stats["pooled"][key] = pooled
        for role in ROLE_ORDER:
            rows = [r for r in adjusted if r.get("recipientRole") == role]
            if not rows:
                for absent_role in ROLE_ORDER:
                    stats["raw"][key][role][absent_role] = pooled
                    stats["effective"][key][role][absent_role] = 0.0
                continue
            design = np.array([[float(r["shares"].get(a, 0.0)) for a in ROLE_ORDER]
                               for r in rows], dtype=np.float64)
            target = np.array([float(r[key]) - control_by_role[role][key]
                               for r in rows], dtype=np.float64)
            weight = np.array([float(r["w"]) for r in rows], dtype=np.float64)
            gram = design.T @ (design * weight[:, None])
            rhs = design.T @ (target * weight)
            try:
                raw_vector = np.linalg.solve(gram + 1e-9 * np.eye(3), rhs)
            except np.linalg.LinAlgError:
                raw_vector = np.linalg.lstsq(
                    design * np.sqrt(weight)[:, None],
                    target * np.sqrt(weight), rcond=None)[0]
            n_eff = weight @ design
            for index, absent_role in enumerate(ROLE_ORDER):
                value = float(n_eff[index])
                stats["effective"][key][role][absent_role] = value
                if value < min_cell:
                    stats["raw"][key][role][absent_role] = pooled
                else:
                    stats["raw"][key][role][absent_role] = float(raw_vector[index])
    return stats


def _shrunk_cells(stats: Mapping[str, Any], k_by_key: Mapping[str, float],
                  keys: Sequence[str]) -> dict:
    shrunk: dict[str, dict[str, dict[str, float]]] = {}
    for key in keys:
        rule = float(k_by_key[key])
        pooled = float(stats["pooled"][key])
        shrunk[key] = {}
        for role in ROLE_ORDER:
            shrunk[key][role] = {}
            for absent_role in ROLE_ORDER:
                value = float(stats["raw"][key][role][absent_role])
                n_eff = float(stats["effective"][key][role][absent_role])
                shrunk[key][role][absent_role] = (
                    (n_eff * value + rule * pooled) / (n_eff + rule)
                    if n_eff + rule > 0.0 else pooled)
    return shrunk


def shrunk_cell(params: Mapping[str, Any], recipient_role: str,
                absent_role: str, key: str) -> float:
    """Shrunk cell effect theta_{recipient role, absent role}(k) for one key."""
    pooled = float(params["pooled"][key])
    rule = float(params["k"][key])
    value = float(params["raw"][key].get(recipient_role, {}).get(absent_role, pooled))
    n_eff = float(params["effective"][key].get(recipient_role, {}).get(absent_role, 0.0))
    return (n_eff * value + rule * pooled) / (n_eff + rule) if n_eff + rule > 0.0 else pooled


def combined_log_effect(params: Mapping[str, Any], recipient_role: str,
                        shares: Mapping[str, float], key: str) -> float:
    """Share-weighted average cell effect (each absent teammate contributes once)."""
    total = 0.0
    for absent_role, share in shares.items():
        if share <= 0.0:
            continue
        total += float(share) * shrunk_cell(params, recipient_role, absent_role, key)
    return float(total)


def fit_absence_model(records: Sequence[Mapping[str, Any]], *,
                      keys: Sequence[str] | None = None,
                      k_grid: Sequence[float] = K_GRID,
                      fold_split_date: str = FOLD_SPLIT_DATE,
                      control_shrink_k: float = CONTROL_SHRINK_K,
                      min_cell: float = MIN_CELL_EFFECTIVE_OUTCOMES,
                      min_pooled: float = MIN_POOLED_EFFECTIVE_OUTCOMES) -> dict:
    """Fit controls, share-weighted cells and OOF shrinkage on fit records.

    Each record needs ``group`` (``adjusted``/``control``), ``w`` (case
    weight = 1/n_leads), ``recipientRole``, ``shares`` and the residual keys.
    ``targetDate``/``outcomeId`` are optional (used for chronological OOF
    folds and distinct-outcome counts).  Evaluation blocks are never passed
    here.
    """
    records = [dict(r) for r in records
               if r.get("group") == "adjusted" or _is_control_group(r.get("group"))]
    if keys is None:
        candidates = [key for key in RESIDUAL_KEYS
                      if records and all(key in r for r in records)]
        keys = candidates or ["y_min"]
    keys = [key for key in keys if key in RESIDUAL_TO_COMPONENT]
    if not records:
        return {
            "schemaVersion": SCHEMA_VERSION + "-fit",
            "modelVersion": MODEL_VERSION,
            "status": "insufficient_pooled_sample",
            "reason": "no_fit_records",
            "keys": keys,
            "k": {key: 0.0 for key in keys},
            "fitSummary": {"cases": 0, "adjustedWeight": 0.0,
                           "controlWeight": 0.0},
        }
    stats = _raw_fit_stats(records, keys, control_shrink_k=control_shrink_k,
                           min_cell=min_cell)
    oof: dict[str, Any] = {key: {"table": [], "selectedK": None,
                                 "selectedOofWeightedMse": None,
                                 "available": False} for key in keys}
    if stats["adjustedWeight"] < min_pooled:
        selected = {key: 0.0 for key in keys}
        status = "insufficient_pooled_sample"
        reason = "adjusted_weight_below_min_pooled"
    else:
        status = "fitted"
        reason = None
        fold_a = [r for r in records if str(r.get("targetDate", "")) <= fold_split_date]
        fold_b = [r for r in records if str(r.get("targetDate", "")) > fold_split_date]
        accum = {key: {float(k): 0.0 for k in k_grid} for key in keys}
        denom = {key: {float(k): 0.0 for k in k_grid} for key in keys}
        for train, test in ((fold_a, fold_b), (fold_b, fold_a)):
            train_stats = _raw_fit_stats(train, keys, control_shrink_k=control_shrink_k,
                                         min_cell=min_cell)
            for k in k_grid:
                kk = float(k)
                shrunk = _shrunk_cells(train_stats, {key: kk for key in keys}, keys)
                for record in test:
                    if record.get("group") != "adjusted" or not record.get("shares"):
                        continue
                    role = record.get("recipientRole")
                    if role not in ROLE_ORDER:
                        continue
                    weight = float(record["w"])
                    for key in keys:
                        prediction = 0.0
                        for absent_role, share in record["shares"].items():
                            if share > 0.0:
                                prediction += float(share) * shrunk[key][role][absent_role]
                        target = (float(record[key])
                                  - train_stats["controlByRole"][role][key])
                        accum[key][kk] += weight * (target - prediction) ** 2
                        denom[key][kk] += weight
        selected = {}
        for key in keys:
            rows = []
            for k in k_grid:
                kk = float(k)
                rows.append({"k": kk,
                             "oofWeightedMse": (accum[key][kk] / denom[key][kk]
                                                if denom[key][kk] > 0.0 else None)})
            valid = [row for row in rows if row["oofWeightedMse"] is not None]
            if valid:
                best = min(valid, key=lambda row: (row["oofWeightedMse"], row["k"]))
                selected[key] = float(best["k"])
                oof[key] = {"table": rows, "selectedK": float(best["k"]),
                            "selectedOofWeightedMse": best["oofWeightedMse"],
                            "available": True}
            else:
                selected[key] = 0.0
                oof[key] = {"table": rows, "selectedK": 0.0,
                            "selectedOofWeightedMse": None, "available": False}
    k_by_key = {key: float(selected[key]) for key in keys}
    shrunk = _shrunk_cells(stats, k_by_key, keys)
    fold_a = [r for r in records if str(r.get("targetDate", "")) <= fold_split_date]
    fold_b = [r for r in records if str(r.get("targetDate", "")) > fold_split_date]
    return {
        "schemaVersion": SCHEMA_VERSION + "-fit",
        "modelVersion": MODEL_VERSION,
        "status": status,
        "reason": reason,
        "keys": keys,
        "k": k_by_key,
        "kGrid": [float(k) for k in k_grid],
        "foldSplitDate": fold_split_date,
        "controlShrinkK": float(control_shrink_k),
        "minCellEffectiveOutcomes": float(min_cell),
        "minPooledEffectiveOutcomes": float(min_pooled),
        "bounds": list(DEFAULT_BOUNDS),
        "multiplierCaps": {key: list(value) for key, value in MULTIPLIER_CAPS.items()},
        "controlPooled": stats["controlPooled"],
        "controlByRole": stats["controlByRole"],
        "controlByRoleWeight": stats["controlByRoleWeight"],
        "pooled": stats["pooled"],
        "raw": stats["raw"],
        "effective": stats["effective"],
        "shrunk": shrunk,
        "oof": oof,
        "fitSummary": {
            "cases": len(records),
            "adjustedCases": stats["adjustedCases"],
            "adjustedWeight": stats["adjustedWeight"],
            "adjustedDistinctOutcomes": stats["adjustedDistinctOutcomes"],
            "controlCases": stats["controlCases"],
            "controlWeight": stats["controlWeight"],
            "controlDistinctOutcomes": stats["controlDistinctOutcomes"],
            "foldACases": len(fold_a),
            "foldBCases": len(fold_b),
        },
    }


# ---------------------------------------------------------------------------
# Per-case effects and coherent draw transformation
# ---------------------------------------------------------------------------


def arm_effect(params: Mapping[str, Any] | None, absence: Mapping[str, Any],
               arm: str = "combined", *,
               caps: Mapping[str, Sequence[float]] = MULTIPLIER_CAPS) -> dict:
    """Per-case multipliers for one arm from fitted parameters and absence."""
    if arm not in ARM_COMPONENTS:
        raise ValueError(f"unknown absence arm: {arm!r}")
    active = ARM_COMPONENTS[arm]
    log_effects = {component: 0.0 for component in COMPONENT_ORDER}
    multipliers = {component: 1.0 for component in COMPONENT_ORDER}
    capped = {component: False for component in COMPONENT_ORDER}
    result = {
        "arm": arm,
        "components": list(active),
        "applied": False,
        "identity": True,
        "reason": None,
        "multipliers": multipliers,
        "logEffects": log_effects,
        "capped": capped,
        "recipientRole": absence.get("recipientRole"),
        "shares": dict(absence.get("shares") or {}),
        "group": absence.get("group"),
    }
    if arm == "raw":
        result["reason"] = "raw_arm"
        return result
    if params is None or params.get("status") != "fitted":
        result["reason"] = "fallback_insufficient_pooled_sample"
        return result
    if absence.get("group") != "adjusted":
        group = absence.get("group")
        result["reason"] = (group if isinstance(group, str) and group.startswith("fallback_")
                            else (absence.get("fallbackReason") or group or "not_adjusted"))
        return result
    shares = absence.get("shares") or {}
    role = absence.get("recipientRole")
    if not shares:
        result["reason"] = "fallback_no_known_absent_role"
        return result
    if role not in ROLE_ORDER:
        result["reason"] = "fallback_recipient_role_unknown"
        return result
    for component in active:
        key = COMPONENT_TO_RESIDUAL[component]
        log_value = combined_log_effect(params, role, shares, key)
        low, high = (float(caps[component][0]), float(caps[component][1]))
        raw_multiplier = math.exp(log_value)
        multiplier = float(np.clip(raw_multiplier, low, high))
        if abs(multiplier - 1.0) <= 1e-12:
            multiplier = 1.0
        log_effects[component] = log_value
        multipliers[component] = multiplier
        capped[component] = bool(abs(raw_multiplier - multiplier) > 1e-12)
    result["applied"] = any(abs(multipliers[component] - 1.0) > 1e-12
                            for component in active)
    result["identity"] = not result["applied"]
    if result["identity"]:
        result["reason"] = "zero_effect"
    return result


def lines_from_arrays(counts: np.ndarray, minutes: np.ndarray) -> list[dict]:
    """Build coherent line dicts (16 counts + ``min``) from arrays."""
    counts = np.asarray(counts, dtype=np.int64)
    minutes = np.asarray(minutes, dtype=np.float64)
    lines: list[dict] = []
    for index in range(len(minutes)):
        line = {field: int(counts[index, FIELD_INDEX[field]]) for field in LINE_FIELDS}
        line["min"] = float(minutes[index])
        lines.append(line)
    return lines


def arrays_from_lines(lines: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`lines_from_arrays`."""
    counts = np.zeros((len(lines), len(LINE_FIELDS)), dtype=np.int64)
    minutes = np.zeros(len(lines), dtype=np.float64)
    for index, line in enumerate(lines):
        minutes[index] = float(line.get("min", 0.0) or 0.0)
        for field in LINE_FIELDS:
            counts[index, FIELD_INDEX[field]] = int(line.get(field, 0) or 0)
    return counts, minutes


def _profile_conversion(profile: Mapping[str, Any] | None) -> tuple[float, float, float]:
    """Mean profile conversion by shot type (never fitted/updated here)."""
    profile = profile or {}
    conversion = np.asarray(profile.get("conversion", np.zeros((5, 3))),
                            dtype=np.float64)
    if conversion.ndim == 1 and conversion.shape[0] == 3:
        means = conversion
    elif conversion.ndim == 2 and conversion.shape[0] >= 1 and conversion.shape[1] == 3:
        block = conversion[:4] if conversion.shape[0] >= 4 else conversion
        means = block.mean(axis=0)
    else:
        means = np.full(3, 0.45)
    return tuple(float(np.clip(value, 0.01, 0.99)) for value in means)


def fast_scores_from_arrays(counts: np.ndarray, minutes: np.ndarray,
                            weights: Mapping[str, float] = oe.PRIMARY_WEIGHTS) -> np.ndarray:
    """Scores of coherent lines via the unchanged ``fast_score_lines`` helper."""
    if len(minutes) == 0:
        return np.asarray([], dtype=np.float64)
    return oe.fast_score_lines(lines_from_arrays(counts, minutes), dict(weights))


def transform_case_draws(counts: np.ndarray, minutes: np.ndarray,
                         profile: Mapping[str, Any] | None,
                         multipliers: Mapping[str, float], *,
                         bounds: Sequence[float] = DEFAULT_BOUNDS,
                         base_scores: np.ndarray | None = None,
                         weights: Mapping[str, float] = oe.PRIMARY_WEIGHTS) -> dict:
    """Apply absence multipliers to one case's coherent draws.

    ``multipliers`` holds ``min``/``fga``/``ast``/``fta`` factors.  When all
    active factors are 1.0 the retained base draws are returned bit-for-bit
    (no clipping, no regeneration).  Otherwise minutes are scaled and clipped
    to ``bounds``; per-minute counts scale with the minutes ratio; shooting
    attempts scale with the minutes ratio times the FGA factor; each draw's
    realized conversion is preserved; assists scale with ``r_m * ast``; free
    throws with ``r_m * fta``; other counts with ``r_m``.
    """
    low, high = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(low) and math.isfinite(high) and high > low):
        raise ValueError(f"invalid absence bounds: {bounds!r}")
    base_counts = np.asarray(counts, dtype=np.int64)
    base_minutes = np.asarray(minutes, dtype=np.float64)
    n = len(base_minutes)
    if base_counts.shape[0] != n or base_counts.shape[1] != len(LINE_FIELDS):
        raise ValueError("counts and minutes must be aligned (n, 16) and (n,)")
    factors = {component: float(multipliers.get(component, 1.0))
               for component in COMPONENT_ORDER}
    for component, value in factors.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"invalid multiplier for {component}: {value!r}")
    minutes_active = abs(factors["min"] - 1.0) > 1e-12
    rates_active = any(abs(factors[component] - 1.0) > 1e-12
                       for component in ("fga", "ast", "fta"))
    base_line_minutes = base_minutes.copy()
    if not minutes_active and not rates_active:
        scores = (np.asarray(base_scores, dtype=np.float64).copy()
                  if base_scores is not None else
                  fast_scores_from_arrays(base_counts, base_minutes, weights))
        return {
            "counts": base_counts.copy(),
            "minutes": base_minutes.copy(),
            "scores": scores,
            "identity": True,
            "resimulated": False,
            "minutesActive": False,
            "ratesActive": False,
            "zeroMinuteDraws": int(np.sum(base_minutes <= 0.0)),
            "lowerClipDraws": 0,
            "upperClipDraws": 0,
            "bounds": [low, high],
            "factors": factors,
            "drawCount": int(n),
        }

    # Minutes: identity multiplier leaves minutes unclipped; an active minutes
    # multiplier applies the predeclared [0.5, 58.0] bounds.
    if minutes_active:
        raw_minutes = base_minutes * factors["min"]
        new_minutes = np.clip(raw_minutes, low, high)
        positive = base_minutes > 0.0
        minutes_ratio = np.where(positive, new_minutes / np.where(positive,
                                                                  base_minutes, 1.0), 1.0)
    else:
        new_minutes = base_minutes.copy()
        minutes_ratio = np.ones(n, dtype=np.float64)
    r_fga = minutes_ratio * factors["fga"]
    r_ast = minutes_ratio * factors["ast"]
    r_fta = minutes_ratio * factors["fta"]
    r_other = minutes_ratio

    index = FIELD_INDEX
    fgm = base_counts[:, index["fgm"]].astype(np.float64)
    fga = base_counts[:, index["fga"]].astype(np.float64)
    fg3m = base_counts[:, index["fg3m"]].astype(np.float64)
    fg3a = base_counts[:, index["fg3a"]].astype(np.float64)
    ftm = base_counts[:, index["ftm"]].astype(np.float64)
    fta = base_counts[:, index["fta"]].astype(np.float64)
    twos = np.maximum(fga - fg3a, 0.0)
    threes = fg3a
    profile_p2, profile_p3, profile_pft = _profile_conversion(profile)
    fg2m = fgm - fg3m
    p2 = np.where(twos > 0.0, fg2m / np.where(twos > 0.0, twos, 1.0), profile_p2)
    p3 = np.where(threes > 0.0, fg3m / np.where(threes > 0.0, threes, 1.0), profile_p3)
    pft = np.where(fta > 0.0, ftm / np.where(fta > 0.0, fta, 1.0), profile_pft)
    p2 = np.clip(p2, 0.0, 1.0)
    p3 = np.clip(p3, 0.0, 1.0)
    pft = np.clip(pft, 0.0, 1.0)

    twos_new = _round_half_up(twos * r_fga)
    threes_new = _round_half_up(threes * r_fga)
    fg2m_new = np.minimum(twos_new, _round_half_up(twos_new * p2))
    fg3m_new = np.minimum(threes_new, _round_half_up(threes_new * p3))
    fta_new = _round_half_up(fta * r_fta)
    ftm_new = np.minimum(fta_new, _round_half_up(fta_new * pft))
    fga_new = twos_new + threes_new
    fgm_new = fg2m_new + fg3m_new
    pts_new = 2 * fg2m_new + 3 * fg3m_new + ftm_new
    ast_new = _round_half_up(base_counts[:, index["ast"]] * r_ast)

    new_counts = base_counts.copy()
    new_counts[:, index["fgm"]] = fgm_new
    new_counts[:, index["fga"]] = fga_new
    new_counts[:, index["fg3m"]] = fg3m_new
    new_counts[:, index["fg3a"]] = threes_new
    new_counts[:, index["ftm"]] = ftm_new
    new_counts[:, index["fta"]] = fta_new
    new_counts[:, index["ast"]] = ast_new
    new_counts[:, index["pts"]] = pts_new
    for field in ("oreb", "dreb", "stl", "blk", "tov", "pf", "tf", "ff"):
        new_counts[:, index[field]] = _round_half_up(
            base_counts[:, index[field]] * r_other)

    lines = lines_from_arrays(new_counts, new_minutes)
    scores = oe.fast_score_lines(lines, dict(weights))
    return {
        "counts": new_counts,
        "minutes": new_minutes,
        "scores": scores,
        "identity": False,
        "resimulated": True,
        "minutesActive": bool(minutes_active),
        "ratesActive": bool(rates_active),
        "zeroMinuteDraws": int(np.sum(base_minutes <= 0.0)),
        "lowerClipDraws": int(np.sum(base_minutes * factors["min"] < low - 1e-12))
        if minutes_active else 0,
        "upperClipDraws": int(np.sum(base_minutes * factors["min"] > high + 1e-12))
        if minutes_active else 0,
        "bounds": [low, high],
        "factors": factors,
        "drawCount": int(n),
    }


def apply_absence_adjustment(base_lines: Sequence[Mapping[str, Any]],
                             base_minutes: Sequence[float] | None,
                             profile: Mapping[str, Any] | None,
                             params: Mapping[str, Any] | None,
                             absence: Mapping[str, Any], *,
                             arm: str = "combined",
                             bounds: Sequence[float] = DEFAULT_BOUNDS,
                             base_scores: Sequence[float] | None = None,
                             weights: Mapping[str, float] = oe.PRIMARY_WEIGHTS,
                             caps: Mapping[str, Sequence[float]] = MULTIPLIER_CAPS) -> dict:
    """Dict-in/dict-out adapter: apply one absence arm to one case's draws."""
    counts, line_minutes = arrays_from_lines(base_lines)
    if base_minutes is not None:
        minutes = np.asarray(base_minutes, dtype=np.float64)
        if len(minutes) != len(line_minutes):
            raise ValueError("base_minutes and base_lines must be aligned")
    else:
        minutes = line_minutes
    effect = arm_effect(params, absence, arm, caps=caps)
    result = transform_case_draws(
        counts, minutes, profile, effect["multipliers"], bounds=bounds,
        base_scores=None if base_scores is None else np.asarray(base_scores, dtype=np.float64),
        weights=weights)
    result["effect"] = effect
    result["lines"] = lines_from_arrays(result["counts"], result["minutes"])
    return result


# ---------------------------------------------------------------------------
# Per-case metrics, aggregation and paired uncertainty
# ---------------------------------------------------------------------------


def case_metrics(scores: Sequence[float], minutes: Sequence[float], *,
                 actual_fpts: float, actual_minutes: float,
                 fga_draws: Sequence[float], ast_draws: Sequence[float],
                 fta_draws: Sequence[float],
                 actual_fga: float, actual_ast: float, actual_fta: float,
                 thresholds: Sequence[float] = oe.THRESHOLDS,
                 smooth: float = SMOOTH) -> dict:
    """Per-case forecast metrics matching the retained Part II conventions."""
    scores = np.asarray(scores, dtype=np.float64)
    minutes = np.asarray(minutes, dtype=np.float64)
    fga_draws = np.asarray(fga_draws, dtype=np.float64)
    ast_draws = np.asarray(ast_draws, dtype=np.float64)
    fta_draws = np.asarray(fta_draws, dtype=np.float64)
    row = cd.full_metrics_for_draws(scores, minutes, float(actual_fpts),
                                    float(actual_minutes), thresholds=thresholds)
    mean_minutes = float(minutes.mean()) if len(minutes) else 0.0
    median_minutes = float(np.median(minutes)) if len(minutes) else 0.0
    mean_fga = float(fga_draws.mean()) if len(fga_draws) else 0.0
    mean_ast = float(ast_draws.mean()) if len(ast_draws) else 0.0
    mean_fta = float(fta_draws.mean()) if len(fta_draws) else 0.0
    minutes_ratio_actual = math.log((float(actual_minutes) + smooth)
                                    / (mean_minutes + smooth))
    minutes_ratio_median = math.log((float(actual_minutes) + smooth)
                                    / (median_minutes + smooth))
    row.update({
        "fptsMeanSignedError": float(actual_fpts) - float(scores.mean()),
        "fptsMedianSignedError": float(actual_fpts) - float(np.median(scores)),
        "minutesMeanSignedError": float(actual_minutes) - mean_minutes,
        "minutesMedianSignedError": float(actual_minutes) - median_minutes,
        "minutesAbsErrorMean": abs(float(actual_minutes) - mean_minutes),
        "minutesAbsErrorMedian": abs(float(actual_minutes) - median_minutes),
        "attemptsSignedError": float(actual_fga) - mean_fga,
        "attemptsAbsError": abs(float(actual_fga) - mean_fga),
        "attemptsRateSignedError": (math.log((float(actual_fga) + smooth)
                                             / (mean_fga + smooth))
                                    - minutes_ratio_actual),
        "attemptsRateAbsError": abs(math.log((float(actual_fga) + smooth)
                                             / (mean_fga + smooth))
                                    - minutes_ratio_actual),
        "assistsSignedError": float(actual_ast) - mean_ast,
        "assistsAbsError": abs(float(actual_ast) - mean_ast),
        "assistsRateSignedError": (math.log((float(actual_ast) + smooth)
                                            / (mean_ast + smooth))
                                   - minutes_ratio_actual),
        "assistsRateAbsError": abs(math.log((float(actual_ast) + smooth)
                                            / (mean_ast + smooth))
                                   - minutes_ratio_actual),
        "ftaSignedError": float(actual_fta) - mean_fta,
        "ftaAbsError": abs(float(actual_fta) - mean_fta),
        "ftaRateSignedError": (math.log((float(actual_fta) + smooth)
                                        / (mean_fta + smooth))
                               - minutes_ratio_actual),
        "ftaRateAbsError": abs(math.log((float(actual_fta) + smooth)
                                        / (mean_fta + smooth))
                               - minutes_ratio_actual),
        "minutesMeanForecast": mean_minutes,
        "minutesMedianForecast": median_minutes,
        "fptsMeanForecast": float(scores.mean()) if len(scores) else 0.0,
        "fptsMedianForecast": float(np.median(scores)) if len(scores) else 0.0,
        "attemptsMeanForecast": mean_fga,
        "assistsMeanForecast": mean_ast,
        "ftaMeanForecast": mean_fta,
        "actualMinutes": float(actual_minutes),
        "actualFpts": float(actual_fpts),
        "actualFga": float(actual_fga),
        "actualAst": float(actual_ast),
        "actualFta": float(actual_fta),
    })
    # median-ratio variants for attempts/assists are not reported; the mean
    # rate residual is the predeclared continuous opportunity metric.
    _ = minutes_ratio_median
    return row


METRIC_NAMES = (
    "fptsCrps", "minutesCrps", "fptsMedianMae", "minutesMedianMae",
    "fptsCoverage50", "fptsCoverage80", "fptsWidth50", "fptsWidth80",
    "minutesCoverage50", "minutesCoverage80", "minutesWidth50", "minutesWidth80",
    "meanBrier", "fptsBelow10", "fptsAbove90", "fptsBelow05", "fptsAbove95",
    "minutesBelow10", "minutesAbove90", "minutesBelow05", "minutesAbove95",
    "fptsMeanSignedError", "fptsMedianSignedError",
    "minutesMeanSignedError", "minutesMedianSignedError",
    "minutesAbsErrorMean", "minutesAbsErrorMedian",
    "attemptsSignedError", "attemptsAbsError",
    "attemptsRateSignedError", "attemptsRateAbsError",
    "assistsSignedError", "assistsAbsError",
    "assistsRateSignedError", "assistsRateAbsError",
    "ftaSignedError", "ftaAbsError", "ftaRateSignedError", "ftaRateAbsError",
)


def aggregate_case_metrics(rows: Sequence[Mapping[str, Any]],
                           weights: Sequence[float] | None = None, *,
                           names: Sequence[str] = METRIC_NAMES) -> dict:
    """Weighted metric aggregate for one arm over a set of cases."""
    if not rows:
        return {"cases": 0, "weightSum": 0.0}
    if weights is None:
        weights = [1.0] * len(rows)
    weight_array = np.asarray(weights, dtype=np.float64)
    total = float(weight_array.sum())
    result: dict[str, Any] = {"cases": len(rows), "weightSum": total}
    for name in names:
        values = [row.get(name) for row in rows]
        if any(value is None for value in values):
            continue
        array = np.asarray(values, dtype=np.float64)
        result[name] = (float((array * weight_array).sum() / total)
                        if total > 0.0 else float(array.mean()))
    return result


def paired_contrast(case_rows: Mapping[str, Mapping[str, Any]],
                    keys: Sequence[str], weights: Mapping[str, float],
                    metric: str) -> dict:
    """Weighted paired delta ``left - right`` for one metric over paired keys."""
    deltas, used_weights = [], []
    for key in keys:
        if key not in case_rows:
            continue
        values = case_rows[key]
        if metric not in values:
            continue
        deltas.append(float(values[metric]))
        used_weights.append(float(weights.get(key, 1.0)))
    if not deltas:
        return {"n": 0, "delta": None}
    weight_array = np.asarray(used_weights, dtype=np.float64)
    total = float(weight_array.sum())
    return {
        "n": len(deltas),
        "delta": float((np.asarray(deltas) * weight_array).sum() / total)
        if total > 0.0 else float(np.mean(deltas)),
        "weightSum": total,
    }


def paired_cluster_bootstrap(values: Sequence[float | None],
                             clusters: Sequence[str],
                             weights: Sequence[float] | None = None, *,
                             replicates: int = oe.BOOTSTRAP_REPLICATES,
                             seed: int = oe.BOOTSTRAP_SEED,
                             confidence: float = 0.95,
                             method: str = "paired_cluster_bootstrap") -> dict:
    """Paired cluster bootstrap of a weighted mean delta.

    Clusters (ISO weeks for the primary uncertainty, or outcome ids for the
    secondary uncertainty) are resampled with replacement.  Each replicate is
    the weighted mean over the selected clusters.  All inputs are aligned;
    ``None``/non-finite values are skipped and counted.
    """
    if weights is None:
        weights = [1.0] * len(values)
    by_cluster: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    skipped = 0
    for value, cluster, weight in zip(values, clusters, weights):
        if value is None or not math.isfinite(float(value)):
            skipped += 1
            continue
        by_cluster[str(cluster)].append((float(value), float(weight)))
    if not by_cluster:
        return {"available": False, "reason": "NO_VALID_VALUES",
                "method": method, "replicates": int(replicates),
                "seed": int(seed), "clusters": [], "cases": 0}
    numerator = {cluster: float(sum(v * w for v, w in rows))
                 for cluster, rows in by_cluster.items()}
    denominator = {cluster: float(sum(w for _, w in rows))
                   for cluster, rows in by_cluster.items()}
    available = sorted(by_cluster)
    total_num = float(sum(numerator.values()))
    total_den = float(sum(denominator.values()))
    point = total_num / total_den if total_den > 0.0 else float("nan")
    block_means = {cluster: numerator[cluster] / denominator[cluster]
                   if denominator[cluster] > 0.0 else float("nan")
                   for cluster in available}
    cases = int(sum(len(rows) for rows in by_cluster.values()))
    result = {
        "available": True,
        "method": method,
        "cases": cases,
        "skipped": skipped,
        "weightSum": total_den,
        "clusters": available,
        "clusterCount": len(available),
        "clusterCaseCounts": {cluster: len(by_cluster[cluster])
                              for cluster in available},
        "clusterMean": block_means,
        "point": float(point),
        "replicates": int(replicates),
        "seed": int(seed),
        "confidenceLevel": float(confidence),
    }
    if len(available) < 2:
        result["available"] = False
        result["reason"] = "FEWER_THAN_TWO_CLUSTERS"
        return result
    rng = np.random.default_rng(int(seed))
    num_array = np.asarray([numerator[c] for c in available], dtype=np.float64)
    den_array = np.asarray([denominator[c] for c in available], dtype=np.float64)
    draws = np.empty(int(replicates), dtype=np.float64)
    for index in range(int(replicates)):
        chosen = rng.choice(len(available), size=len(available), replace=True)
        den = float(den_array[chosen].sum())
        draws[index] = float(num_array[chosen].sum() / den) if den > 0.0 else float("nan")
    draws = draws[np.isfinite(draws)]
    alpha = (1.0 - float(confidence)) / 2.0
    if len(draws):
        result["lower"] = float(np.quantile(draws, alpha))
        result["upper"] = float(np.quantile(draws, 1.0 - alpha))
        result["lowerBound"] = result["lower"]
        result["upperBound"] = result["upper"]
        result["replicateMean"] = float(draws.mean())
    else:
        result["lower"] = result["upper"] = None
        result["available"] = False
        result["reason"] = "NO_FINITE_REPLICATES"
    return result


def paired_week_bootstrap(values: Sequence[float | None],
                          target_dates: Sequence[str],
                          weights: Sequence[float] | None = None, *,
                          replicates: int = oe.BOOTSTRAP_REPLICATES,
                          seed: int = oe.BOOTSTRAP_SEED,
                          confidence: float = 0.95) -> dict:
    """Paired ISO-week block bootstrap (primary uncertainty rule)."""
    weeks = [iso_week(day) for day in target_dates]
    result = paired_cluster_bootstrap(
        values, weeks, weights, replicates=replicates, seed=seed,
        confidence=confidence, method="paired_iso_week_block_bootstrap")
    result["clusterUnit"] = "iso_week"
    return result


def paired_outcome_bootstrap(values: Sequence[float | None],
                             outcome_ids: Sequence[str],
                             weights: Sequence[float] | None = None, *,
                             replicates: int = oe.BOOTSTRAP_REPLICATES,
                             seed: int = oe.BOOTSTRAP_SEED,
                             confidence: float = 0.95) -> dict:
    """Paired outcome-cluster bootstrap (secondary descriptive uncertainty)."""
    result = paired_cluster_bootstrap(
        values, [str(item) for item in outcome_ids], weights,
        replicates=replicates, seed=seed, confidence=confidence,
        method="paired_outcome_cluster_bootstrap")
    result["clusterUnit"] = "outcome"
    return result


# ---------------------------------------------------------------------------
# Audits
# ---------------------------------------------------------------------------


def audit_physical_identities(counts: np.ndarray) -> dict:
    """Vectorized physical box-score identity checks on integer counts."""
    counts = np.asarray(counts, dtype=np.int64)
    index = FIELD_INDEX
    fgm = counts[:, index["fgm"]]
    fga = counts[:, index["fga"]]
    fg3m = counts[:, index["fg3m"]]
    fg3a = counts[:, index["fg3a"]]
    ftm = counts[:, index["ftm"]]
    fta = counts[:, index["fta"]]
    pts = counts[:, index["pts"]]
    fg2m = fgm - fg3m
    twos = fga - fg3a
    violations = {
        "negativeCounts": int(np.sum(counts < 0)),
        "fgmGtFga": int(np.sum(fgm > fga)),
        "fg3mGtFg3a": int(np.sum(fg3m > fg3a)),
        "ftmGtFta": int(np.sum(ftm > fta)),
        "fgmGtFg3m": int(np.sum(fgm < fg3m)),
        "fg2mGtTwos": int(np.sum(fg2m > twos)),
        "pointsMismatch": int(np.sum(pts != 2 * fg2m + 3 * fg3m + ftm)),
    }
    return {
        "checkedDraws": int(counts.shape[0]),
        "violations": violations,
        "totalViolations": int(sum(violations.values())),
        "ok": bool(sum(violations.values()) == 0),
    }


def audit_minutes_bounds(minutes: Sequence[float],
                         bounds: Sequence[float] = DEFAULT_BOUNDS,
                         base_minutes: Sequence[float] | None = None) -> dict:
    """Minutes bounds audit.

    The minutes adjustment clips to ``bounds``.  Arms that do not touch minutes
    (raw, attempts, assists) preserve the retained base draws bit-for-bit, so a
    base draw already outside ``[0.5, 58.0]`` is *inherited*, not introduced by
    the adapter.  When ``base_minutes`` is given the audit separates
    ``inheritedFromBase`` from ``newOutOfBounds``; ``ok`` requires zero newly
    introduced out-of-bounds draws.
    """
    minutes = np.asarray(minutes, dtype=np.float64)
    low, high = float(bounds[0]), float(bounds[1])
    outside_mask = (minutes < low - 1e-9) | (minutes > high + 1e-9)
    outside = int(np.sum(outside_mask))
    non_finite = int(np.sum(~np.isfinite(minutes)))
    inherited = 0
    if base_minutes is not None:
        base = np.asarray(base_minutes, dtype=np.float64)
        if base.shape != minutes.shape:
            raise ValueError("minutes and base_minutes must be aligned")
        base_outside = (base < low - 1e-9) | (base > high + 1e-9)
        inherited = int(np.sum(outside_mask & base_outside))
    new_outside = int(outside - inherited)
    return {
        "checkedDraws": int(len(minutes)),
        "bounds": [low, high],
        "outOfBounds": outside,
        "inheritedFromBase": inherited,
        "newOutOfBounds": new_outside,
        "nonFinite": non_finite,
        "lowerBoundDraws": int(np.sum(minutes <= low + 1e-9)),
        "upperBoundDraws": int(np.sum(minutes >= high - 1e-9)),
        "min": float(minutes.min()) if len(minutes) else None,
        "max": float(minutes.max()) if len(minutes) else None,
        "ok": bool(new_outside == 0 and non_finite == 0),
    }


def audit_exact_rescoring(lines: Sequence[Mapping[str, Any]],
                          claimed_scores: Sequence[float], *,
                          weights: Mapping[str, float] = oe.PRIMARY_WEIGHTS,
                          minutes_bounds: Sequence[float] = (0.0, 72.0),
                          atol: float = 1e-9) -> dict:
    """Exact league rescoring audit through ``challenger_dispersion``."""
    return cd.verify_rescoring(lines, claimed_scores, weights=weights,
                               minutes_bounds=minutes_bounds, atol=atol)


def audit_share_vector(absence: Mapping[str, Any], *,
                       tolerance: float = 1e-9) -> dict:
    """No-double-count audit: shares sum to 1 and each teammate contributes once."""
    absent = list(absence.get("absent") or [])
    ids = [str(item.get("playerId")) for item in absent]
    shares = absence.get("shares") or {}
    share_sum = float(sum(float(value) for value in shares.values()))
    known = [item for item in absent if item.get("role") is not None]
    expected: dict[str, float] = collections.defaultdict(float)
    total = float(sum(float(item.get("priorMinutes") or 0.0) for item in known))
    if total > 0.0:
        for item in known:
            expected[item["role"]] += float(item.get("priorMinutes") or 0.0) / total
    share_ok = abs(share_sum - 1.0) <= tolerance if shares else share_sum == 0.0
    expected_ok = all(abs(float(shares.get(role, 0.0)) - expected.get(role, 0.0)) <= tolerance
                      for role in ROLE_ORDER)
    recipient = str(absence.get("recipient"))
    return {
        "absentCount": len(absent),
        "uniqueAbsentIds": len(set(ids)),
        "recipientInAbsent": any(pid == recipient for pid in ids),
        "duplicateAbsentIds": len(ids) - len(set(ids)),
        "unknownRoleCount": int(absence.get("unknownRoleCount") or 0),
        "shareSum": share_sum,
        "shareSumOk": bool(share_ok),
        "shareFormulaOk": bool(expected_ok),
        "eachTeammateContributesOnce": bool(len(ids) == len(set(ids))),
        "ok": bool(share_ok and expected_ok and len(ids) == len(set(ids))
                   and not any(pid == recipient for pid in ids)),
    }


# ---------------------------------------------------------------------------
# Self-contained feasible-rotation budget helper (design/fixture-only)
# ---------------------------------------------------------------------------


def allocate_feasible_minutes(projected, *, budget: float = 240.0,
                              lower=None, upper=None, weights=None,
                              tolerance: float = 1e-9,
                              max_iterations: int = 200) -> dict:
    """Self-contained team-minute budget projection (design/fixture-only).

    Scales player projected minutes by one common factor, clips each player to
    ``[lower, upper]`` and returns the team total; if the upper caps bind
    before ``budget`` is reached the remainder is returned as a residual bucket
    (unmodelled bench minutes).  This is the helper a *separate*
    feasible-rotation ablation would use; it does not import
    ``model.challenger_rotation`` and is **not** applied to the retained
    individual-player slices (which lack complete team rosters).
    """
    projected = np.asarray(projected, dtype=np.float64)
    n = len(projected)
    if n == 0:
        raise ValueError("projected minutes must be non-empty")
    if not math.isfinite(float(budget)) or float(budget) < 0.0:
        raise ValueError("budget must be a finite non-negative number")
    lower_arr = np.zeros(n, dtype=np.float64) if lower is None else np.asarray(lower, dtype=np.float64)
    upper_arr = np.full(n, 48.0, dtype=np.float64) if upper is None else np.asarray(upper, dtype=np.float64)
    weight_arr = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if lower_arr.shape != (n,) or upper_arr.shape != (n,) or weight_arr.shape != (n,):
        raise ValueError("lower/upper/weights must align with projected")
    if np.any(lower_arr < 0.0) or np.any(upper_arr < lower_arr):
        raise ValueError("invalid player minute bounds")
    if np.any(~np.isfinite(projected)) or np.any(projected < 0.0):
        raise ValueError("projected minutes must be finite and non-negative")
    base = projected * weight_arr
    floor_sum = float(lower_arr.sum())
    cap_sum = float(upper_arr.sum())
    if floor_sum > float(budget) + tolerance:
        return {"feasible": False, "reason": "FLOORS_ABOVE_BUDGET",
                "minutes": lower_arr.copy(), "residual": float(budget) - floor_sum,
                "budget": float(budget), "achievedSum": floor_sum,
                "iterations": 0, "scale": 0.0}
    if cap_sum <= float(budget) + tolerance:
        minutes = upper_arr.copy()
        return {"feasible": True, "reason": "UPPER_CAPS_BELOW_BUDGET",
                "minutes": minutes, "residual": float(budget) - cap_sum,
                "budget": float(budget), "achievedSum": cap_sum,
                "iterations": 0, "scale": float("inf")}

    def total(scale: float) -> float:
        return float(np.clip(base * scale, lower_arr, upper_arr).sum())

    low_scale, high_scale = 0.0, 1.0
    iterations = 0
    while total(high_scale) < float(budget) and iterations < 60:
        high_scale *= 2.0
        iterations += 1
    for _ in range(int(max_iterations)):
        iterations += 1
        middle = 0.5 * (low_scale + high_scale)
        if total(middle) < float(budget):
            low_scale = middle
        else:
            high_scale = middle
        if abs(high_scale - low_scale) <= 1e-15 * max(1.0, high_scale):
            break
    scale = 0.5 * (low_scale + high_scale)
    minutes = np.clip(base * scale, lower_arr, upper_arr)
    achieved = float(minutes.sum())
    return {
        "feasible": True,
        "reason": "PROJECTED_TO_BUDGET",
        "minutes": minutes,
        "residual": float(budget) - achieved,
        "budget": float(budget),
        "achievedSum": achieved,
        "iterations": iterations,
        "scale": float(scale),
        "lowerSum": floor_sum,
        "upperSum": cap_sum,
    }


# ---------------------------------------------------------------------------
# Fixture loading / hashing
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def _parse_sha256sums(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest, name = parts[0], parts[-1].lstrip("*")
        entries[name] = digest
    return entries


def verify_fixture_checksums(root: Path | None = None) -> dict:
    directory = Path(root) if root is not None else FIXTURE_ROOT
    checksum_path = directory / "SHA256SUMS"
    if not checksum_path.is_file():
        raise FileNotFoundError(f"fixture SHA256SUMS not found: {checksum_path}")
    entries = _parse_sha256sums(checksum_path)
    results = {}
    for name, expected in entries.items():
        target = directory / name
        actual = sha256_file(target) if target.is_file() else None
        results[name] = {"listed": expected, "computed": actual,
                         "ok": actual == expected}
    ok = all(row["ok"] for row in results.values())
    if not ok:
        bad = [name for name, row in results.items() if not row["ok"]]
        raise ValueError(f"fixture checksum mismatch: {bad}")
    return {"root": str(directory), "entries": results, "ok": True}


def load_absence_fixture(root: str | Path | None = None, *, verify: bool = True) -> dict:
    """Load and optionally checksum-verify the synthetic absence fixture."""
    directory = Path(root) if root is not None else FIXTURE_ROOT
    checksum_report = verify_fixture_checksums(directory) if verify else None
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    fit_example = json.loads((directory / "fit-example.json").read_text(encoding="utf-8"))
    apply_example = json.loads((directory / "apply-example.json").read_text(encoding="utf-8"))
    return {
        "root": str(directory),
        "manifest": manifest,
        "cases": cases,
        "fitExample": fit_example,
        "applyExample": apply_example,
        "checksums": checksum_report,
    }


__all__ = [
    "ARM_COMPONENTS", "CALIBRATION_KEYS", "COMPONENT_ORDER",
    "COMPONENT_TO_RESIDUAL", "CONTROL_SHRINK_K", "DEFAULT_ARMS",
    "DEFAULT_BOUNDS", "EPISODE_COVERAGE", "FIELD_INDEX", "FIXTURE_ID",
    "FIXTURE_ROOT", "FIXTURE_VERSION", "FOLD_SPLIT_DATE", "K_GRID",
    "LINE_FIELDS", "METRIC_NAMES", "MIN_CELL_EFFECTIVE_OUTCOMES",
    "MIN_POOLED_EFFECTIVE_OUTCOMES", "MIN_PRIOR_GAMES", "MODEL_VERSION",
    "MULTIPLIER_CAPS", "PRIMARY_ARMS", "RESIDUAL_KEYS", "ROLE_ORDER",
    "SCHEMA_VERSION", "SECONDARY_ARMS", "SMOOTH", "TRAILING_GAMES",
    "aggregate_case_metrics", "allocate_feasible_minutes",
    "apply_absence_adjustment", "arm_effect", "arrays_from_lines",
    "audit_exact_rescoring", "audit_minutes_bounds", "audit_physical_identities",
    "audit_share_vector", "baseline_expectations", "case_metrics",
    "case_residuals", "combined_log_effect", "fast_scores_from_arrays",
    "fit_absence_model", "index_from_records", "iso_week",
    "lines_from_arrays", "load_absence_fixture", "load_manifest_index",
    "paired_cluster_bootstrap", "paired_contrast", "paired_outcome_bootstrap",
    "paired_week_bootstrap", "played_role_evidence", "role_bin",
    "select_case_absence", "sha256_bytes", "sha256_file", "shrunk_cell",
    "transform_case_draws", "verify_fixture_checksums",
]
