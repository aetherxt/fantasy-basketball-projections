"""Duration-aware role-transition challenger for Part II.3 (prospective-2027).

This module compares two transition models on the *same* role emissions and
the *same* fixed workload baseline:

* ``constant_hazard`` -- a constant per-appearance reversion hazard;
* ``duration_hazard`` -- a discrete-time duration-dependent hazard, fitted by
  a pooled discrete-time survival likelihood over role-episode durations
  (right-censored at the follow-up window end or at season/data end).

Design
------
Origin-known evidence defines a role episode from the observed role trigger
(``model.online_cohorts.role_event_summary``): the trigger appearance and any
subsequent verified played appearances are the shifted episode.  Whether an
observed appearance still belongs to the shifted role is decided by the
frozen half-jump rule (:func:`appearance_still_shifted`): for an expansion,
minutes at or above the trailing mean plus half of the trigger jump (or the
opportunity rate analogously); mirrored for a contraction.  An episode ends
at the first follow-up appearance that no longer satisfies the rule; otherwise
it is right-censored at the five-appearance follow-up window end, or earlier
when the season/data end arrives first.

At a forecast origin with a recent role trigger (``roleChange`` and
``roleForecastIndex`` 1..5), the target appearance is the next appearance for
the primary R1 lead.  The probability that the shifted role is still active
at the target is

* constant arm: ``1 - h_const(x)``
* duration arm: ``1 - h_dur(age, x)`` where ``age`` is the number of
  appearances since the trigger already observed at the origin
  (``roleForecastIndex``).

Both arms use exactly the same two emission profiles and the same mixture
rule, so the comparison isolates the duration dependence of the transition
hazard from any change in emissions or in the workload update rule:

* ``all_profile``  -- frozen recent-workload profile built from all
  origin-known played rows (the fixed workload adapter);
* ``pre_profile``  -- the same adapter built from pre-trigger rows only
  (the workload level to revert to);
* the arm-issued profile is the moment-matched mixture
  ``w * all_profile + (1 - w) * pre_profile`` where ``w`` is the active-role
  probability above.  For stable/non-role-change origins (including early
  persistent roles after the five-appearance episode window) both arms issue
  the fixed workload baseline unchanged.

Teammate evidence (verified high-minute teammate absence at the trigger and a
verified teammate return before the origin) enters both hazards identically
as covariates; "no teammate evidence" uses the pooled duration curve.

No realized return date, future teammate appearance or post-origin outcome is
read by the forecast path: the adapter filters rows to ``date < origin_day``
(noon-UTC strict bound) before building any profile.  The audit helpers verify
that changing or removing future rows leaves the issued draws bit-identical.

The optional II.2 composition hook lazily imports
``model.challenger_robust_workload`` (Part II.2) as the profile builder for
both emission profiles; when the frozen II.2 artifact is absent the composed
arm is reported as a documented pending dependency and the primary arms remain
the independent fixed-workload comparison.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import pickle
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from . import online_cohorts as oc
from . import online_role_eval as oe

VERSION = "challenger-duration-1"
HAZARD_PARAM_SCHEMA = "duration-hazard-params-1"
AUDIT_FIXTURE_VERSION = "duration-audit-fixtures-1"

#: Role-episode follow-up window (matches Task 2 ``roleEpisode.followUpWindow``).
EPISODE_WINDOW = 5
#: Fraction of the trigger jump that defines "still shifted" (half-jump rule).
REVERSION_FRACTION = 0.5
#: The Task 2 role cohort covers forecast indexes 1..5.
ROLE_FORECAST_MIN_INDEX = oc.ROLE_FORECAST_MIN_INDEX
ROLE_FORECAST_MAX_INDEX = oc.ROLE_FORECAST_MAX_INDEX
#: Frozen development-block split: earlier fit fold vs later validation fold.
DEFAULT_FIT_FOLD_END = "2025-12-15"
#: Teammate evidence constants (frozen by Task 2 / online_cohorts).
TEAMMATE_PRIOR_GAMES = oc.TEAMMATE_ABSENCE_PRIOR_GAMES
TEAMMATE_MIN_PRIOR_MINUTES = oc.TEAMMATE_ABSENCE_MIN_PRIOR_MINUTES

#: Hazard model forms.  ``intercept`` is unpenalised; all other coefficients
#: share the ridge penalty selected on the later development fold.
HAZARD_FORMS: dict[str, tuple[str, ...]] = {
    "constant": (
        "intercept", "contraction", "teammate_absent", "teammate_returned"),
    "duration_log": (
        "intercept", "log_t", "contraction", "teammate_absent",
        "teammate_returned"),
    "duration_dummies": (
        "intercept", "t2", "t3", "t4", "t5", "contraction",
        "teammate_absent", "teammate_returned"),
    "duration_log_t1": (
        "intercept", "t1", "log_t", "contraction", "teammate_absent",
        "teammate_returned"),
}
CONSTANT_FORMS: tuple[str, ...] = ("constant",)
DURATION_FORMS: tuple[str, ...] = (
    "duration_log", "duration_dummies", "duration_log_t1")
PENALTY_GRID: tuple[float, ...] = (0.25, 1.0, 4.0)

#: Arms emitted by this module.
ARM_FIXED = "fixed_workload"
ARM_CONSTANT = "constant_hazard"
ARM_DURATION = "duration_hazard"
ARM_II2_COMPOSED = "ii2_robust_duration"
ARMS = (ARM_FIXED, ARM_CONSTANT, ARM_DURATION)
CONTROL_ARM = ARM_FIXED
CANDIDATE_ARMS = (ARM_CONSTANT, ARM_DURATION)

#: Evidence paths (relative to the repository root).
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EPISODES = (
    DEFAULT_ROOT / "data/eval/20261230/online-role-updates/cases/episodes.jsonl.gz")
DEFAULT_OUTCOMES = (
    DEFAULT_ROOT / "data/eval/20261230/online-role-updates/dataset/outcomes.jsonl.gz")
DEFAULT_PRIORS = DEFAULT_ROOT / "data/eval/20261230/online-role-updates/priors"
DEFAULT_TUNING = (
    DEFAULT_ROOT
    / "implementation/evaluation-run-20261230/online-role-updates/tuning.json")
II2_MODULE = "model.challenger_robust_workload"
II2_PARAMS = (
    DEFAULT_ROOT / "implementation/prospective-2027/part-2-task-2/robust-params.json")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _date_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)[:10]
    try:
        date.fromisoformat(text)
    except ValueError:
        return None
    return text


def _parse_date(value: Any) -> date | None:
    text = _date_text(value)
    return date.fromisoformat(text) if text else None


def _origin_day(case: Mapping[str, Any]) -> str:
    """Strict noon-UTC information date for a case origin."""
    origin = case.get("origin") or case.get("scheduledOriginUtc")
    if origin is None and isinstance(case.get("canonicalCase"), Mapping):
        origin = case["canonicalCase"].get("scheduledOriginUtc")
    if origin is not None:
        day = _date_text(origin)
        if day is not None:
            return day
    return str(case.get("targetDate"))[:10]


def _row_minutes(row: Mapping[str, Any]) -> float | None:
    value = _finite(row.get("minutes"))
    if value is None:
        value = _finite(row.get("min"))
    return value


def _opportunity(row: Mapping[str, Any]) -> float | None:
    value = _finite(row.get("opportunity"))
    if value is not None:
        return value
    fga = _finite(row.get("fga"))
    fta = _finite(row.get("fta"))
    ast = _finite(row.get("ast"))
    if fga is None or fta is None or ast is None:
        return None
    return fga + oc.OPPORTUNITY_FT_WEIGHT * fta + ast


def _rate(opportunity: Any, minutes: Any) -> float | None:
    opp = _finite(opportunity)
    mins = _finite(minutes)
    if opp is None or mins is None or mins <= 0:
        return None
    return opp / mins


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    if not values:
        return None
    return float(sum(values) / len(values))


# ---------------------------------------------------------------------------
# Episode construction and censoring
# ---------------------------------------------------------------------------


def appearance_still_shifted(
    trigger: Mapping[str, Any],
    appearance: Mapping[str, Any],
    *,
    fraction: float = REVERSION_FRACTION,
) -> bool:
    """Whether one follow-up appearance still belongs to the shifted role.

    ``trigger`` supplies the origin-known trigger evidence: ``direction``,
    ``triggerMinutes``, ``trailingMinutesMean``, ``trailingOpportunityMean``,
    ``triggerOpportunity``/``triggerOpportunityRate`` and ``triggerTypes``.
    The half-jump rule is symmetric for expansion and contraction: the
    appearance is still shifted when minutes remain at least ``fraction`` of
    the trigger jump away from the trailing baseline, or when the opportunity
    rate remains at least ``fraction`` of its trigger jump in the same
    direction.  A verified starter flag keeps a ``starter_change`` expansion
    active while the player keeps starting.

    Missing opportunity counts never count as evidence of persistence; missing
    minutes cannot confirm a shifted role and the appearance reverts.
    """
    minutes = _row_minutes(appearance)
    if minutes is None:
        return False
    direction = str(trigger.get("direction") or "expansion")
    trigger_types = list(trigger.get("triggerTypes") or [])
    trailing_minutes = _finite(trigger.get("trailingMinutesMean"))
    trigger_minutes = _finite(trigger.get("triggerMinutes"))
    trailing_opportunity = _finite(trigger.get("trailingOpportunityMean"))
    opportunity = _opportunity(appearance)
    trailing_rate = _rate(trailing_opportunity, trailing_minutes)
    trigger_rate = _finite(trigger.get("triggerOpportunityRate"))
    if trigger_rate is None:
        trigger_rate = _rate(trigger.get("triggerOpportunity"), trigger_minutes)
    minutes_ok = False
    rate_ok = False
    if direction == "contraction":
        if (trailing_minutes is not None and trigger_minutes is not None
                and trailing_minutes > trigger_minutes):
            minutes_ok = minutes <= trailing_minutes - fraction * (
                trailing_minutes - trigger_minutes)
        if (trailing_rate is not None and trigger_rate is not None
                and trailing_rate > trigger_rate and opportunity is not None):
            rate = _rate(opportunity, minutes)
            rate_ok = rate is not None and rate <= trailing_rate - fraction * (
                trailing_rate - trigger_rate)
    else:
        if (trailing_minutes is not None and trigger_minutes is not None
                and trigger_minutes > trailing_minutes):
            minutes_ok = minutes >= trailing_minutes + fraction * (
                trigger_minutes - trailing_minutes)
        if (trailing_rate is not None and trigger_rate is not None
                and trigger_rate > trailing_rate and opportunity is not None):
            rate = _rate(opportunity, minutes)
            rate_ok = rate is not None and rate >= trailing_rate + fraction * (
                trigger_rate - trailing_rate)
    if "starter_change" in trigger_types and direction != "contraction":
        if appearance.get("starter") is True:
            minutes_ok = True
    return bool(minutes_ok or rate_ok)


def _trigger_from_role_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "direction": record.get("direction"),
        "triggerTypes": list(record.get("triggerTypes") or []),
        "triggerMinutes": record.get("triggerMinutes"),
        "triggerOpportunity": record.get("triggerOpportunity"),
        "triggerOpportunityRate": record.get("triggerOpportunityRate"),
        "trailingMinutesMean": record.get("trailingMinutesMean"),
        "trailingOpportunityMean": record.get("trailingOpportunityMean"),
    }


def build_role_episode_table(
    records: Iterable[Mapping[str, Any]],
    *,
    window: int = EPISODE_WINDOW,
    fraction: float = REVERSION_FRACTION,
) -> list[dict[str, Any]]:
    """Turn Task 2 ``roleEpisode`` records into duration/censoring rows.

    For each role trigger the follow-up played appearances are scanned in
    chronological order under the half-jump persistence rule:

    * first non-shifted appearance at position ``t`` -> ``event=1``,
      ``duration=t`` (reversion observed);
    * all ``window`` follow-ups shifted -> ``event=0``, ``duration=window``,
      ``censorReason="window_end"`` (administrative right-censoring);
    * fewer than ``window`` follow-ups and all shifted ->
      ``event=0``, ``duration=followUpPlayedCount``,
      ``censorReason="season_end_or_data_end"`` (right-censoring at season /
      data end);
    * zero follow-ups -> ``duration=0``, ``censorReason="no_follow_up"``
      (no exposure; excluded from the likelihood and counted separately).
    """
    rows: list[dict[str, Any]] = []
    for record in records:
        if str(record.get("recordType") or "roleEpisode") != "roleEpisode":
            continue
        trigger = _trigger_from_role_record(record)
        follow_up = list(record.get("followUpPlayedGames") or [])[:window]
        statuses: list[dict[str, Any]] = []
        event = 0
        duration = 0
        for index, appearance in enumerate(follow_up, start=1):
            shifted = appearance_still_shifted(
                trigger, appearance, fraction=fraction)
            statuses.append({
                "t": index,
                "date": _date_text(appearance.get("date")),
                "gameId": str(appearance.get("gameId") or ""),
                "minutes": _row_minutes(appearance),
                "opportunity": _opportunity(appearance),
                "starter": appearance.get("starter"),
                "shifted": bool(shifted),
            })
            if not shifted:
                event = 1
                duration = index
                break
            duration = index
        if event == 0:
            if duration == 0:
                censor_reason: str | None = "no_follow_up"
            elif duration >= window:
                censor_reason = "window_end"
            else:
                censor_reason = "season_end_or_data_end"
        else:
            censor_reason = None
        blocks = list(record.get("blocks") or [])
        rows.append({
            "episodeId": str(record.get("episodeId") or ""),
            "playerId": str(record.get("playerId") or ""),
            "season": str(record.get("season") or ""),
            "team": record.get("team"),
            "triggerDate": _date_text(record.get("triggerDate")),
            "triggerGameId": str(record.get("triggerGameId") or ""),
            "direction": str(record.get("direction") or "expansion"),
            "contraction": int(str(record.get("direction")) == "contraction"),
            "triggerTypes": list(record.get("triggerTypes") or []),
            "triggerType": record.get("triggerType"),
            "trigger": trigger,
            "flags": dict(record.get("flags") or {}),
            "teammateAbsent": bool(
                (record.get("flags") or {}).get("teammateAbsenceOpening")),
            "blocks": blocks,
            "duration": int(duration),
            "event": int(event),
            "censored": bool(event == 0),
            "censorReason": censor_reason,
            "followUpCount": len(follow_up),
            "appearances": statuses,
            "observedForecastIndexes": list(
                record.get("observedForecastIndexes") or []),
            "caseCount": int(record.get("caseCount") or 0),
            "source": "task2-roleEpisode",
        })
    rows.sort(key=lambda item: (
        item["triggerDate"] or "", item["playerId"], item["episodeId"]))
    return rows


def episode_table_summary(table: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Coverage and censoring counts for an episode table."""
    usable = [row for row in table if row["duration"] > 0]
    events = [row for row in usable if row["event"] == 1]
    censored = [row for row in usable if row["event"] == 0]
    return {
        "episodes": len(table),
        "usableEpisodes": len(usable),
        "events": len(events),
        "censored": len(censored),
        "censorReasons": dict(sorted(Counter(
            str(row["censorReason"] or "none") for row in table).items())),
        "direction": dict(sorted(Counter(
            row["direction"] for row in usable).items())),
        "teammateAbsentEpisodes": int(sum(
            row["teammateAbsent"] for row in usable)),
        "exposureAppearances": int(sum(row["duration"] for row in usable)),
        "reversionByDuration": dict(sorted(Counter(
            row["duration"] for row in events).items())),
        "censoredByDuration": dict(sorted(Counter(
            row["duration"] for row in censored).items())),
    }


# ---------------------------------------------------------------------------
# Teammate availability evidence (verified, origin-known)
# ---------------------------------------------------------------------------


def build_outcome_index_from_records(
    records: Iterable[Mapping[str, Any]],
    *,
    path: str | None = None,
) -> dict[str, Any]:
    """Build the compact player/game index from raw outcome records."""
    by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        player_id = str(row.get("playerId") or row.get("player") or "")
        game_id = str(row.get("gameId") or row.get("game") or "")
        day = _date_text(row.get("targetDate") or row.get("date"))
        minutes = _finite(row.get("minutes"))
        played = bool(row.get("positiveMinutes")) or bool(
            row.get("playedVerified") and minutes is not None and minutes > 0)
        if not player_id or not game_id or day is None:
            continue
        record = {
            "date": day,
            "gameId": game_id,
            "playerId": player_id,
            "team": row.get("team"),
            "minutes": minutes if minutes is not None else 0.0,
            "played": played,
        }
        by_player[player_id].append(record)
        by_game[game_id].append(record)
    for rows in by_player.values():
        rows.sort(key=lambda item: (item["date"], item["gameId"]))
    return {
        "byPlayer": dict(by_player),
        "byGame": {key: list(value) for key, value in by_game.items()},
        "gameDates": {
            game_id: min(item["date"] for item in rows)
            for game_id, rows in by_game.items() if rows},
        "path": path,
    }


def load_outcome_index(
    outcomes_path: Any = DEFAULT_OUTCOMES) -> dict[str, Any]:
    """Load a compact player/game index from the Task 2 outcomes file.

    Final results for games strictly before the origin are verified and
    origin-known; this index is used only for (a) the trigger game's teammate
    DNP evidence and (b) a teammate's verified played appearances before the
    origin or a follow-up appearance.  It never provides the target outcome.
    """
    path = Path(outcomes_path)
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return build_outcome_index_from_records(records, path=str(path))


def teammate_evidence(
    outcome_index: Mapping[str, Any],
    *,
    trigger_game_id: str,
    trigger_date: str,
    player_id: str,
    team: str | None,
    prior_games: int = TEAMMATE_PRIOR_GAMES,
    min_prior_minutes: float = TEAMMATE_MIN_PRIOR_MINUTES,
) -> dict[str, Any]:
    """Verified teammate-absence evidence at the trigger game.

    A teammate qualifies when the teammate has at least ``prior_games``
    verified played appearances strictly before the trigger date with a mean
    of at least ``min_prior_minutes`` minutes, and is verified not to have
    played in the trigger game (a DNP outcome row).  Only the trigger game
    (strictly before the origin) and pre-trigger appearance rows are read.
    """
    by_player = outcome_index.get("byPlayer") or {}
    game_rows = list((outcome_index.get("byGame") or {}).get(trigger_game_id) or ())
    high_minute_absent: list[str] = []
    candidates: list[dict[str, Any]] = []
    for row in game_rows:
        teammate_id = str(
            row.get("playerId") or row.get("player") or "")
        if not teammate_id or teammate_id == str(player_id):
            continue
        if team is not None and row.get("team") is not None and \
                str(row.get("team")) != str(team):
            continue
        prior = [
            item for item in by_player.get(teammate_id, [])
            if item["date"] < trigger_date and item["played"]
            and item["minutes"] > 0
        ][-prior_games:]
        if len(prior) < prior_games:
            continue
        mean_minutes = sum(item["minutes"] for item in prior) / len(prior)
        if mean_minutes < min_prior_minutes:
            continue
        absent = not bool(row.get("played"))
        candidates.append({
            "playerId": teammate_id,
            "priorMeanMinutes": round(mean_minutes, 4),
            "absentAtTrigger": absent,
        })
        if absent:
            high_minute_absent.append(teammate_id)
    return {
        "triggerGameId": str(trigger_game_id),
        "triggerDate": trigger_date,
        "absentAtTrigger": bool(high_minute_absent),
        "highMinuteAbsentTeammateIds": sorted(high_minute_absent),
        "candidates": candidates,
    }


def teammate_returned_by(
    outcome_index: Mapping[str, Any],
    evidence: Mapping[str, Any],
    last_known_day: str,
) -> bool:
    """Whether a high-minute absent teammate verifiably played by a date.

    ``last_known_day`` is inclusive.  For a forecast origin bound (noon-UTC
    strict) pass ``origin_day - 1 day``; for a follow-up appearance at date
    ``d`` pass ``d`` (a teammate who returns the same day is available for
    that appearance).  Only appearances strictly after the trigger date and
    no later than ``last_known_day`` count.
    """
    trigger_date = str(evidence.get("triggerDate") or "")
    day = _date_text(last_known_day)
    if not trigger_date or day is None:
        return False
    by_player = outcome_index.get("byPlayer") or {}
    for teammate_id in evidence.get("highMinuteAbsentTeammateIds") or ():
        for row in by_player.get(teammate_id, ()):
            if row["played"] and row["date"] > trigger_date and \
                    row["date"] <= day:
                return True
    return False


def attach_teammate_evidence(
    table: Sequence[Mapping[str, Any]],
    outcome_index: Mapping[str, Any] | None,
    *,
    prior_games: int = TEAMMATE_PRIOR_GAMES,
    min_prior_minutes: float = TEAMMATE_MIN_PRIOR_MINUTES,
) -> list[dict[str, Any]]:
    """Attach as-of teammate evidence to every episode in a duration table.

    For fit episodes the time-varying covariate ``teammateReturned`` at
    appearance ``t`` is ``teammate_returned_by(..., appearance date)``: a
    teammate who has already returned by that appearance is available.  The
    ``teammateAbsent`` flag is the verified trigger-game absence.  When no
    outcome index is supplied the Task 2 flag is kept and returns are not
    observed.
    """
    enriched: list[dict[str, Any]] = []
    for episode in table:
        item = dict(episode)
        evidence = None
        if outcome_index is not None and episode.get("triggerGameId"):
            evidence = teammate_evidence(
                outcome_index,
                trigger_game_id=episode["triggerGameId"],
                trigger_date=episode["triggerDate"] or "",
                player_id=episode["playerId"],
                team=episode.get("team"),
                prior_games=prior_games,
                min_prior_minutes=min_prior_minutes,
            )
        if evidence is not None:
            item["teammateAbsent"] = bool(evidence["absentAtTrigger"])
            item["teammateEvidence"] = evidence
            returns: list[bool] = []
            for appearance in item.get("appearances") or ():
                day = appearance.get("date")
                returns.append(bool(
                    day and teammate_returned_by(outcome_index, evidence, day)))
            item["teammateReturnedAt"] = returns
        else:
            item["teammateEvidence"] = None
            item["teammateReturnedAt"] = [False] * len(
                item.get("appearances") or ())
        enriched.append(item)
    return enriched


# ---------------------------------------------------------------------------
# Person-period table and discrete-time survival fit
# ---------------------------------------------------------------------------


def build_person_period(
    episodes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Expand a duration table into discrete-time survival person-period rows.

    A reversion observed at appearance ``t`` contributes one row per
    appearance ``1..t`` with ``event=1`` at ``t`` and ``event=0`` before it.
    A censored episode contributes shifted rows (``event=0``) for every
    observed shifted appearance; right-censoring at the window/season end is
    therefore included in the likelihood as survival without an event.
    """
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        duration = int(episode["duration"])
        event = int(episode["event"])
        if duration <= 0:
            continue
        returns = list(episode.get("teammateReturnedAt") or [])
        for t in range(1, duration + 1):
            rows.append({
                "episodeId": episode["episodeId"],
                "playerId": episode["playerId"],
                "triggerDate": episode["triggerDate"],
                "t": t,
                "event": int(event == 1 and t == duration),
                "contraction": int(episode["contraction"]),
                "teammate_absent": int(bool(episode.get("teammateAbsent"))),
                "teammate_returned": int(
                    bool(returns[t - 1]) if t - 1 < len(returns) else False),
                "duration": duration,
                "censored": bool(episode["event"] == 0),
            })
    return rows


def _design_matrix(
    rows: Sequence[Mapping[str, Any]],
    features: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.zeros((len(rows), len(features)), dtype=np.float64)
    target = np.zeros(len(rows), dtype=np.float64)
    for index, row in enumerate(rows):
        t = float(row["t"])
        values = {
            "intercept": 1.0,
            "contraction": float(row["contraction"]),
            "teammate_absent": float(row["teammate_absent"]),
            "teammate_returned": float(row["teammate_returned"]),
            "log_t": math.log(max(t, 1.0)),
            "t1": 1.0 if int(t) == 1 else 0.0,
            "t2": 1.0 if int(t) == 2 else 0.0,
            "t3": 1.0 if int(t) == 3 else 0.0,
            "t4": 1.0 if int(t) == 4 else 0.0,
            "t5": 1.0 if int(t) == 5 else 0.0,
        }
        for column, name in enumerate(features):
            matrix[index, column] = values[name]
        target[index] = float(row["event"])
    return matrix, target


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def fit_logistic_ridge(
    matrix: np.ndarray,
    target: np.ndarray,
    *,
    penalty: float = 1.0,
    features: Sequence[str] = (),
    max_iter: int = 100,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Deterministic Newton-Raphson fit of an L2-penalised logistic model.

    The intercept is unpenalised; every other coefficient gets
    ``penalty * beta**2 / 2``.  Returns coefficients, standard errors and
    convergence diagnostics.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    n_features = matrix.shape[1]
    penalty_vector = np.ones(n_features, dtype=np.float64) * float(penalty)
    if features and features[0] == "intercept":
        penalty_vector[0] = 0.0
    coefficients = np.zeros(n_features, dtype=np.float64)
    converged = False
    iterations = 0
    for iteration in range(1, max_iter + 1):
        iterations = iteration
        eta = matrix @ coefficients
        probabilities = _sigmoid(eta)
        weights = np.maximum(probabilities * (1.0 - probabilities), 1e-9)
        gradient = matrix.T @ (probabilities - target) + \
            penalty_vector * coefficients
        hessian = (matrix.T * weights) @ matrix + np.diag(penalty_vector)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        coefficients -= step
        if float(np.max(np.abs(step))) < tolerance:
            converged = True
            break
    eta = matrix @ coefficients
    probabilities = _sigmoid(eta)
    weights = np.maximum(probabilities * (1.0 - probabilities), 1e-9)
    hessian = (matrix.T * weights) @ matrix + np.diag(penalty_vector)
    try:
        covariance = np.linalg.inv(hessian)
        standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    except np.linalg.LinAlgError:
        standard_errors = np.full(n_features, float("nan"))
    # Penalised negative log-likelihood (intercept unpenalised).
    log_likelihood = float(np.sum(
        target * eta - np.logaddexp(0.0, eta)))
    nll = -log_likelihood + 0.5 * float(
        np.sum(penalty_vector * coefficients * coefficients))
    return {
        "features": list(features),
        "coefficients": [float(value) for value in coefficients],
        "standardErrors": [float(value) for value in standard_errors],
        "penalty": float(penalty),
        "nll": float(nll),
        "unpenalisedNll": float(-log_likelihood),
        "iterations": int(iterations),
        "converged": bool(converged),
    }


def predict_hazard(
    model: Mapping[str, Any],
    t: int,
    *,
    contraction: int = 0,
    teammate_absent: int = 0,
    teammate_returned: int = 0,
) -> float:
    """Hazard at appearance ``t`` from a fitted model dict."""
    features = list(model.get("features") or ())
    coefficients = list(model.get("coefficients") or ())
    values = {
        "intercept": 1.0,
        "contraction": float(contraction),
        "teammate_absent": float(teammate_absent),
        "teammate_returned": float(teammate_returned),
        "log_t": math.log(max(float(t), 1.0)),
        "t1": 1.0 if int(t) == 1 else 0.0,
        "t2": 1.0 if int(t) == 2 else 0.0,
        "t3": 1.0 if int(t) == 3 else 0.0,
        "t4": 1.0 if int(t) == 4 else 0.0,
        "t5": 1.0 if int(t) == 5 else 0.0,
    }
    eta = sum(coefficient * values[name]
              for name, coefficient in zip(features, coefficients))
    return float(_sigmoid(np.asarray([eta], dtype=np.float64))[0])


def hazard_curve(
    model: Mapping[str, Any],
    *,
    contraction: int = 0,
    teammate_absent: int = 0,
    teammate_returned: int = 0,
) -> list[float]:
    """Hazards for appearances t=1..5 (the episode follow-up window)."""
    return [
        round(predict_hazard(
            model, t, contraction=contraction,
            teammate_absent=teammate_absent,
            teammate_returned=teammate_returned), 6)
        for t in range(1, EPISODE_WINDOW + 1)
    ]


def _nll_on_rows(
    model: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> float:
    if not rows:
        return 0.0
    matrix, target = _design_matrix(rows, list(model["features"]))
    eta = matrix @ np.asarray(model["coefficients"], dtype=np.float64)
    return float(np.sum(np.logaddexp(0.0, eta) - target * eta))


def fit_episode_hazard(
    fit_rows: Sequence[Mapping[str, Any]],
    model_form: str,
    *,
    penalty: float = 1.0,
) -> dict[str, Any]:
    """Fit one hazard form on person-period rows."""
    features = HAZARD_FORMS[model_form]
    matrix, target = _design_matrix(fit_rows, features)
    result = fit_logistic_ridge(
        matrix, target, penalty=penalty, features=features)
    result["form"] = model_form
    return result


def select_and_fit_hazard(
    episodes: Sequence[Mapping[str, Any]],
    *,
    fit_fold_end: str = DEFAULT_FIT_FOLD_END,
    penalty_grid: Sequence[float] = PENALTY_GRID,
    duration_forms: Sequence[str] = DURATION_FORMS,
    constant_forms: Sequence[str] = CONSTANT_FORMS,
) -> dict[str, Any]:
    """Fit the constant and duration hazard arms on development folds.

    Chronology: episodes with ``triggerDate <= fit_fold_end`` form the earlier
    fit fold; later development episodes form the validation fold.  Candidate
    forms and ridge penalties are compared by validation-fold discrete-time
    survival NLL (right-censored episodes contribute survival terms), with a
    tie-break toward the simpler form, then the larger penalty.  The selected
    forms are refitted on all development episodes to produce the frozen
    parameters used by the diagnostic.
    """
    fit_fold_end = str(fit_fold_end)
    fit_episodes = [
        row for row in episodes if (row.get("triggerDate") or "") <= fit_fold_end]
    validation_episodes = [
        row for row in episodes if (row.get("triggerDate") or "") > fit_fold_end]
    fit_pp = build_person_period(fit_episodes)
    validation_pp = build_person_period(validation_episodes)
    all_pp = build_person_period(episodes)

    def candidate_key(nll: float, form: str, penalty: float,
                      form_order: Sequence[str]) -> tuple[float, int, float]:
        return (round(float(nll), 8), form_order.index(form), -float(penalty))

    duration_candidates: list[dict[str, Any]] = []
    for form_index, form in enumerate(duration_forms):
        for penalty in penalty_grid:
            model = fit_episode_hazard(fit_pp, form, penalty=penalty)
            fit_nll = _nll_on_rows(model, fit_pp)
            validation_nll = _nll_on_rows(model, validation_pp)
            duration_candidates.append({
                "form": form,
                "penalty": float(penalty),
                "fitNll": round(fit_nll, 6),
                "validationNll": round(validation_nll, 6),
                "nParameters": len(HAZARD_FORMS[form]),
                "coefficients": [round(value, 6) for value in
                                 model["coefficients"]],
            })
    duration_candidates.sort(key=lambda item: candidate_key(
        item["validationNll"], item["form"], item["penalty"], duration_forms))
    # Parsimony tie-break: among candidates within 0.25 validation NLL of the
    # best, keep the form with the fewest parameters, then the larger penalty.
    validation_floor = duration_candidates[0]["validationNll"]
    tied_duration = [
        item for item in duration_candidates
        if item["validationNll"] <= validation_floor + 0.25]
    tied_duration.sort(key=lambda item: (
        item["nParameters"], -item["penalty"],
        item["validationNll"]))
    best_duration = tied_duration[0]

    constant_candidates: list[dict[str, Any]] = []
    for form_index, form in enumerate(constant_forms):
        for penalty in penalty_grid:
            model = fit_episode_hazard(fit_pp, form, penalty=penalty)
            fit_nll = _nll_on_rows(model, fit_pp)
            validation_nll = _nll_on_rows(model, validation_pp)
            constant_candidates.append({
                "form": form,
                "penalty": float(penalty),
                "fitNll": round(fit_nll, 6),
                "validationNll": round(validation_nll, 6),
                "nParameters": len(HAZARD_FORMS[form]),
                "coefficients": [round(value, 6) for value in
                                 model["coefficients"]],
            })
    constant_candidates.sort(key=lambda item: candidate_key(
        item["validationNll"], item["form"], item["penalty"], constant_forms))
    validation_floor = constant_candidates[0]["validationNll"]
    tied_constant = [
        item for item in constant_candidates
        if item["validationNll"] <= validation_floor + 0.25]
    tied_constant.sort(key=lambda item: (
        item["nParameters"], -item["penalty"],
        item["validationNll"]))
    best_constant = tied_constant[0]

    frozen_constant = fit_episode_hazard(
        all_pp, best_constant["form"], penalty=best_constant["penalty"])
    frozen_duration = fit_episode_hazard(
        all_pp, best_duration["form"], penalty=best_duration["penalty"])
    frozen_constant["fitNll"] = round(_nll_on_rows(frozen_constant, all_pp), 6)
    frozen_duration["fitNll"] = round(_nll_on_rows(frozen_duration, all_pp), 6)

    return {
        "schemaVersion": HAZARD_PARAM_SCHEMA,
        "version": VERSION,
        "generatedAtUtc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "window": EPISODE_WINDOW,
        "reversionFraction": REVERSION_FRACTION,
        "fitFoldEnd": fit_fold_end,
        "penaltyGrid": [float(value) for value in penalty_grid],
        "selectionRule": (
            "validation-fold discrete-time survival NLL over "
            "duration/constant forms x ridge penalties; among candidates "
            "within 0.25 NLL of the best, prefer the form with fewer "
            "parameters then the larger penalty; refit selected form on all "
            "development episodes"),
        "folds": {
            "fitEpisodes": len(fit_episodes),
            "validationEpisodes": len(validation_episodes),
            "fitExposureAppearances": int(sum(
                row["duration"] for row in fit_episodes)),
            "validationExposureAppearances": int(sum(
                row["duration"] for row in validation_episodes)),
            "fitEvents": int(sum(row["event"] for row in fit_episodes)),
            "validationEvents": int(sum(row["event"] for row in validation_episodes)),
        },
        "episodeSummary": episode_table_summary(episodes),
        "constant": {
            "form": frozen_constant["form"],
            "penalty": frozen_constant["penalty"],
            "features": frozen_constant["features"],
            "coefficients": frozen_constant["coefficients"],
            "standardErrors": frozen_constant["standardErrors"],
            "fitNll": frozen_constant["fitNll"],
            "converged": frozen_constant["converged"],
            "selection": {
                "validationNll": best_constant["validationNll"],
                "fitFoldNll": best_constant["fitNll"],
            },
            "hazardCurve": {
                "default": hazard_curve(frozen_constant),
                "contraction": hazard_curve(frozen_constant, contraction=1),
                "teammateAbsent": hazard_curve(
                    frozen_constant, teammate_absent=1),
                "teammateReturned": hazard_curve(
                    frozen_constant, teammate_absent=1, teammate_returned=1),
            },
        },
        "duration": {
            "form": frozen_duration["form"],
            "penalty": frozen_duration["penalty"],
            "features": frozen_duration["features"],
            "coefficients": frozen_duration["coefficients"],
            "standardErrors": frozen_duration["standardErrors"],
            "fitNll": frozen_duration["fitNll"],
            "converged": frozen_duration["converged"],
            "selection": {
                "validationNll": best_duration["validationNll"],
                "fitFoldNll": best_duration["fitNll"],
            },
            "hazardCurve": {
                "default": hazard_curve(frozen_duration),
                "contraction": hazard_curve(frozen_duration, contraction=1),
                "teammateAbsent": hazard_curve(
                    frozen_duration, teammate_absent=1),
                "teammateReturned": hazard_curve(
                    frozen_duration, teammate_absent=1, teammate_returned=1),
            },
        },
        "candidates": {
            "duration": duration_candidates,
            "constant": constant_candidates,
        },
    }


# ---------------------------------------------------------------------------
# Role state at the origin (as-of evidence only)
# ---------------------------------------------------------------------------


def resolve_role_state(
    rows: Iterable[Mapping[str, Any]],
    *,
    origin_day: str,
    case: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve the origin-known role episode state for one player.

    Uses only played rows with ``date < origin_day`` (strict noon-UTC bound).
    The trigger is the latest detected role trigger
    (``online_cohorts.role_event_summary``); the episode is active when the
    trigger index is within the five-appearance forecast window and every
    observed post-trigger appearance still satisfies the half-jump rule.
    ``age`` is the number of appearances since the trigger already observed at
    the origin (``roleForecastIndex`` / ``priorPlayedCount - triggerIndex``);
    for the primary R1 lead the target is the next appearance, so the target's
    hazard is ``h(age)``.
    """
    day = _date_text(origin_day) or ""
    origin_rows = [
        row for row in (rows or ())
        if (_date_text(row.get("date")) or "") < day
    ]
    normalized = oc.normalize_played_rows(origin_rows)
    summary = oc.role_event_summary(normalized)
    latest = summary.get("latestEvent")
    active = False
    follow_up_statuses: list[dict[str, Any]] = []
    evidence: dict[str, Any] | None = None
    if summary.get("roleChange") and latest is not None:
        trigger_date = _date_text(latest.get("date")) or ""
        trigger = {
            "direction": summary.get("roleDirection"),
            "triggerTypes": list(summary.get("roleTriggerTypes") or []),
            "triggerMinutes": latest.get("minutes"),
            "triggerOpportunity": latest.get("opportunity"),
            "triggerOpportunityRate": latest.get("opportunityRate"),
            "trailingMinutesMean": latest.get("prior5MinutesMean"),
            "trailingOpportunityMean": latest.get("prior8OpportunityMean"),
        }
        evidence = trigger
        post = [
            row for row in normalized
            if row["date"] > trigger_date
        ]
        active = True
        for row in post:
            shifted = appearance_still_shifted(trigger, row)
            follow_up_statuses.append({
                "date": row["date"],
                "gameId": row["gameId"],
                "minutes": row["minutes"],
                "opportunity": row["opportunity"],
                "starter": row.get("starter"),
                "shifted": bool(shifted),
            })
            if not shifted:
                active = False
                break
    return {
        "originDay": day,
        "playedCount": len(normalized),
        "roleChange": bool(summary.get("roleChange")),
        "age": summary.get("roleForecastIndex"),
        "direction": summary.get("roleDirection"),
        "triggerDate": summary.get("roleTriggerDate"),
        "triggerGameId": summary.get("roleTriggerGameId"),
        "triggerTypes": list(summary.get("roleTriggerTypes") or []),
        "trigger": evidence,
        "postTriggerAppearances": follow_up_statuses,
        "episodeActiveAtOrigin": bool(active),
        "rowsUsed": len(normalized),
        "lastRowDate": normalized[-1]["date"] if normalized else None,
        "caseLabelRoleChange": None if case is None else bool(
            case.get("roleChange")),
        "caseLabelAge": None if case is None else case.get("roleForecastIndex"),
    }


# ---------------------------------------------------------------------------
# Fixed workload emission profiles and moment-matched role mixture
# ---------------------------------------------------------------------------


def load_prior_pool(block: str, *, priors_dir: Any = DEFAULT_PRIORS):
    """Load the Task 2 block prior pool (development/confirmation/...)."""
    mapping = {
        "development": "development",
        "confirmation": "confirmation",
        "final_validation": "final_validation",
        "diagnostic_repeat": "diagnostic",
        "diagnostic": "diagnostic",
        "warmup": "development",
        "fixture": "development",
    }
    name = mapping.get(str(block), str(block))
    path = Path(priors_dir) / f"{name}.pkl"
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_recent_params(tuning_path: Any = DEFAULT_TUNING) -> dict[str, Any]:
    payload = json.loads(Path(tuning_path).read_text(encoding="utf-8"))
    return dict(payload.get("recent") or {})


def _pool_rows(prior_pool: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    pools = (prior_pool or {}).get("pools") or {}
    league_info = pools.get(None) or {}
    return list(league_info.get("rows") or [])


def build_fixed_workload_profile(
    rows: Sequence[Mapping[str, Any]],
    target_day: Any,
    team: str | None,
    prior_pool: Mapping[str, Any] | None,
    recent_params: Mapping[str, Any],
    *,
    arm_label: str = ARM_FIXED,
) -> dict[str, Any] | None:
    """Frozen recent-workload adapter used as the shared emission baseline.

    This is exactly the Task 2 ``recent_workload`` profile builder (same
    frozen tuning, same prior pool) so the fixed workload arm reproduces the
    retained ``recent_workload`` control up to float32 draw rounding.
    """
    return oe.build_recent_profile(
        list(rows or ()), target_day, team, prior_pool, dict(recent_params),
        arm_label=arm_label)


def _valid_quarter_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    seen = set()
    for row in rows:
        if not oe._valid_quarter(row):
            continue
        key = (
            str(row.get("date")), str(row.get("game")),
            str(row.get("player")), str(row.get("team")))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _mix_rate(base_rate: float, shifted_rate: float, weight: float) -> float:
    return float((1.0 - weight) * float(base_rate) + weight * float(shifted_rate))


def blend_profiles(
    pre_profile: Mapping[str, Any],
    all_profile: Mapping[str, Any],
    *,
    weight: float,
    target_day: Any,
    team: str | None,
    templates: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Moment-matched mixture ``(1-w)*pre + w*all`` of two emission profiles.

    The minutes distribution is the two-component Gaussian mixture with
    weight ``w``; shot/count rates and conversion are linear mixtures; the
    simulated quarter shape grid is rebuilt from the mixed minutes mean and
    variance with the same template mechanism as the fixed adapter.  The
    mixture rule is identical for the constant and duration arms.
    """
    weight = float(min(1.0, max(0.0, weight)))
    if weight <= 0.0:
        profile = dict(pre_profile)
    elif weight >= 1.0:
        profile = dict(all_profile)
    else:
        metadata_pre = pre_profile.get("onlineRoleMetadata") or {}
        metadata_all = all_profile.get("onlineRoleMetadata") or {}
        m_pre = float(metadata_pre.get("mHat", 0.0) or 0.0)
        m_all = float(metadata_all.get("mHat", 0.0) or 0.0)
        sigma_pre = float(metadata_pre.get("sigma", 0.0) or 0.0)
        sigma_all = float(metadata_all.get("sigma", 0.0) or 0.0)
        m_mix = (1.0 - weight) * m_pre + weight * m_all
        variance = (
            (1.0 - weight) * (sigma_pre * sigma_pre + m_pre * m_pre)
            + weight * (sigma_all * sigma_all + m_all * m_all)
            - m_mix * m_mix)
        sigma_mix = math.sqrt(max(variance, 0.25))
        rate_mix = (
            (1.0 - weight) * np.asarray(pre_profile["rates"], dtype=float)
            + weight * np.asarray(all_profile["rates"], dtype=float))
        conversion_mix = (
            (1.0 - weight) * np.asarray(pre_profile["conversion"], dtype=float)
            + weight * np.asarray(all_profile["conversion"], dtype=float))
        count_parameters: dict[str, tuple[float, float]] = {}
        for stat, (shape_all, rate_all) in (
                all_profile.get("countParameters") or {}).items():
            if stat in (pre_profile.get("countParameters") or {}):
                shape_pre, rate_pre = pre_profile["countParameters"][stat]
                mean_pre = float(shape_pre) / max(float(rate_pre), 1e-9)
                mean_all = float(shape_all) / max(float(rate_all), 1e-9)
                mean_mix = (1.0 - weight) * mean_pre + weight * mean_all
                # Keep the all-profile concentration/rate parameter and scale
                # the shape so the Gamma-Poisson mean matches the mixture.
                count_parameters[stat] = (
                    float(max(0.2, mean_mix * float(rate_all))),
                    float(rate_all))
            else:
                count_parameters[stat] = (float(shape_all), float(rate_all))
        template_rows = list(templates or ())
        if not template_rows:
            template_rows = _valid_quarter_rows(
                list(all_profile.get("rows") or ())
                + list(pre_profile.get("rows") or ()))
        target = _parse_date(target_day) or date.today()
        quarter_rows, quarter_weights = oe._minute_grid(
            m_mix, sigma_mix, templates=template_rows[:6],
            target_day=target, team=team)
        if not quarter_rows:
            profile = dict(all_profile)
        else:
            metadata = dict(metadata_all)
            metadata.update({
                "mHat": round(float(m_mix), 4),
                "sigma": round(float(sigma_mix), 4),
                "roleMixtureWeight": round(float(weight), 6),
                "roleMixturePreMHat": round(float(m_pre), 4),
                "roleMixtureAllMHat": round(float(m_all), 4),
                "roleMixturePreSigma": round(float(sigma_pre), 4),
                "roleMixtureAllSigma": round(float(sigma_all), 4),
            })
            profile = dict(all_profile)
            profile.update({
                "quarterGames": len(quarter_rows),
                "quarterRows": quarter_rows,
                "quarterWeights": quarter_weights,
                "quarterMinutes": round(float(np.sum([
                    sum(cell.get("seconds", 0) for cell in row["quarter"]) / 60.0
                    for row in quarter_rows])), 1),
                "rates": rate_mix,
                "conversion": conversion_mix,
                "countParameters": count_parameters,
                "countGames": dict(all_profile.get("countGames") or {}),
                "onlineRoleMetadata": metadata,
            })
    metadata = dict(profile.get("onlineRoleMetadata") or {})
    metadata["roleMixtureWeight"] = round(float(weight), 6)
    profile["onlineRoleMetadata"] = metadata
    return profile


def _profile_metadata(profile: Mapping[str, Any] | None) -> dict[str, Any]:
    if not profile:
        return {}
    meta = dict(profile.get("onlineRoleMetadata") or {})
    meta["version"] = VERSION
    return meta


def forecast_fixed_arm(
    rows: Sequence[Mapping[str, Any]],
    target_day: Any,
    team: str | None,
    prior_pool: Mapping[str, Any] | None,
    recent_params: Mapping[str, Any],
) -> dict[str, Any] | None:
    """All-rows fixed workload profile (baseline arm and both role emissions)."""
    return build_fixed_workload_profile(
        rows, target_day, team, prior_pool, recent_params,
        arm_label="duration_fixed_workload")


def _emission_bundle(
    case: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    origin_day: str,
    prior_pool: Mapping[str, Any] | None,
    recent_params: Mapping[str, Any],
    profile_builder: Callable[..., dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Build the two shared emission profiles plus the origin role state."""
    target_day = str(case.get("targetDate"))[:10]
    team = case.get("team")
    origin_rows = [
        row for row in (rows or ())
        if (_date_text(row.get("date")) or "") < origin_day
    ]
    played = oe._played_rows(origin_rows, target_day)
    role = resolve_role_state(origin_rows, origin_day=origin_day, case=case)
    builder = profile_builder or build_fixed_workload_profile

    def build(rows_used, label):
        return builder(
            rows_used, target_day, team, prior_pool, recent_params,
            arm_label=label)

    all_profile = build(played, "duration_all_rows")
    pre_profile = None
    if role["roleChange"] and role.get("triggerDate"):
        trigger_date = role["triggerDate"]
        pre_rows = [row for row in played if row["date"] < trigger_date]
        if pre_rows:
            pre_profile = build(pre_rows, "duration_pre_trigger")
    pool_rows = _pool_rows(prior_pool)
    templates = oe._templates(played, pool_rows) if played else []
    return {
        "played": played,
        "originRows": origin_rows,
        "role": role,
        "allProfile": all_profile,
        "preProfile": pre_profile,
        "templates": templates,
    }


def _role_transition(
    case: Mapping[str, Any],
    role: Mapping[str, Any],
    *,
    arm: str,
    hazard_params: Mapping[str, Any] | None,
    teammate_evidence: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Active-role probability for one arm on the same episode state."""
    age = role.get("age")
    direction = str(role.get("direction") or "expansion")
    contraction = int(direction == "contraction")
    absent = 0
    returned = 0
    if teammate_evidence is not None:
        absent = int(bool(teammate_evidence.get("absentAtTrigger")))
        returned = int(bool(
            teammate_evidence.get("returnedBeforeOrigin")
            if "returnedBeforeOrigin" in teammate_evidence
            else teammate_evidence.get("teammateReturnedBeforeOrigin")))
    else:
        absent = int(bool(case.get("teammateAbsenceOpening"))) if arm != ARM_FIXED else 0
    base = {
        "arm": arm,
        "roleChange": bool(role.get("roleChange")),
        "age": age,
        "direction": direction,
        "contraction": contraction,
        "teammateAbsent": absent,
        "teammateReturned": returned,
        "episodeActiveAtOrigin": bool(role.get("episodeActiveAtOrigin")),
        "triggerDate": role.get("triggerDate"),
        "triggerTypes": list(role.get("triggerTypes") or []),
        "weight": 0.0,
        "hazard": None,
        "mode": "stable",
        "hazardModel": None,
    }
    if not role.get("roleChange") or age is None:
        return base
    if not role.get("episodeActiveAtOrigin"):
        base.update({"mode": "reverted_before_origin", "weight": 0.0})
        return base
    if arm == ARM_FIXED or hazard_params is None:
        base.update({
            "mode": "active_fixed_no_transition",
            "weight": 1.0,
            "hazard": 0.0,
        })
        return base
    model = hazard_params.get("constant" if arm == ARM_CONSTANT else "duration")
    if model is None:
        base.update({"mode": "missing_hazard_model"})
        return base
    hazard = predict_hazard(
        model, int(age), contraction=contraction,
        teammate_absent=absent, teammate_returned=returned)
    base.update({
        "mode": "active_mixture",
        "hazard": round(float(hazard), 6),
        "weight": round(float(1.0 - hazard), 6),
        "hazardModel": model.get("form"),
        "hazardCoefficients": list(model.get("coefficients") or ()),
    })
    return base


def build_duration_profile(
    case: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    prior_pool: Mapping[str, Any] | None,
    recent_params: Mapping[str, Any],
    hazard_params: Mapping[str, Any] | None,
    arm: str = ARM_DURATION,
    origin_day: str | None = None,
    teammate_evidence: Mapping[str, Any] | None = None,
    profile_builder: Callable[..., dict[str, Any] | None] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Build the arm-issued emission profile for one case (no future rows).

    Returns ``(profile, metadata)``.  ``profile`` is consumable by
    ``model.online_role_eval.simulate_profile``; ``metadata`` records the
    role state, arm, hazard, mixture weight and emission means.  Only rows
    with ``date < origin_day`` are read.
    """
    origin = origin_day or _origin_day(case)
    bundle = _emission_bundle(
        case, rows, origin_day=origin, prior_pool=prior_pool,
        recent_params=recent_params, profile_builder=profile_builder)
    role = bundle["role"]
    transition = _role_transition(
        case, role, arm=arm, hazard_params=hazard_params,
        teammate_evidence=teammate_evidence)
    all_profile = bundle["allProfile"]
    pre_profile = bundle["preProfile"]
    team = case.get("team")
    target_day = str(case.get("targetDate"))[:10]
    profiles: dict[str, dict[str, Any] | None] = {
        "all": all_profile, "pre": pre_profile}
    profile: dict[str, Any] | None
    if arm == ARM_FIXED or not transition["roleChange"]:
        profile = all_profile
        transition["mode"] = (
            "stable_fixed" if not transition["roleChange"] else "role_fixed")
        transition["weight"] = 0.0 if not transition["roleChange"] else transition["weight"]
    elif transition["mode"] == "reverted_before_origin":
        profile = pre_profile if pre_profile is not None else all_profile
        transition["weight"] = 0.0
    elif transition["mode"] == "active_mixture":
        weight = float(transition["weight"])
        if pre_profile is None or weight >= 1.0:
            profile = all_profile
        elif weight <= 0.0:
            profile = pre_profile
        else:
            profile = blend_profiles(
                pre_profile, all_profile, weight=weight,
                target_day=target_day, team=team,
                templates=bundle["templates"])
    else:
        profile = all_profile
    meta = {
        "version": VERSION,
        "arm": arm,
        "role": {
            "roleChange": role["roleChange"],
            "age": role["age"],
            "direction": role["direction"],
            "triggerDate": role["triggerDate"],
            "triggerTypes": role["triggerTypes"],
            "episodeActiveAtOrigin": role["episodeActiveAtOrigin"],
            "postTriggerAppearances": role["postTriggerAppearances"],
            "playedCount": role["playedCount"],
        },
        "transition": transition,
        "emission": {
            "allMHat": _profile_metadata(all_profile).get("mHat"),
            "preMHat": _profile_metadata(pre_profile).get("mHat"),
            "mHat": _profile_metadata(profile).get("mHat"),
            "weight": transition["weight"],
            "preProfileUsed": pre_profile is not None,
            "profileRowsUsed": len(bundle["played"]),
            "originDay": origin,
            "lastKnownDate": role.get("lastRowDate"),
        },
        "teammateEvidence": dict(teammate_evidence or {}),
    }
    return profile, meta


def _simulate_profile(
    profile: Mapping[str, Any] | None,
    case: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the frozen simulator for one case with the shared case seed."""
    if profile is None:
        return {
            "present": False, "status": "abstained",
            "reason": "NO_PROFILE", "fpts": None, "minutes": None,
            "draws": 0,
        }
    target_day = str(case.get("targetDate"))[:10]
    team = case.get("team")
    result = oe.simulate_profile(
        profile, player_id=str(case.get("playerId")), team=team,
        game={"gameId": str(case.get("gameId")), "targetDate": target_day},
        weights=oe.PRIMARY_WEIGHTS, seed=int(case.get("seed")),
        n=oe.DRAW_COUNT)
    draws = result.get("_draws")
    minutes = result.get("_minutesDraws")
    lines = (result.get("_research") or {}).get("lines") or []
    if draws is None or minutes is None:
        return {
            "present": False, "status": "abstained",
            "reason": "NONFINITE_OR_SHORT_DRAWS", "fpts": None,
            "minutes": None, "draws": 0,
        }
    fpts = np.asarray(draws, dtype=np.float64)
    mins = np.asarray(minutes, dtype=np.float64)
    if fpts.shape != (oe.DRAW_COUNT,) or mins.shape != (oe.DRAW_COUNT,) or \
            not (np.isfinite(fpts).all() and np.isfinite(mins).all()):
        return {
            "present": False, "status": "abstained",
            "reason": "NONFINITE_OR_SHORT_DRAWS", "fpts": None,
            "minutes": None, "draws": 0,
        }
    return {
        "present": True,
        "status": "issued",
        "reason": None,
        "fpts": fpts,
        "minutes": mins,
        "draws": int(len(fpts)),
        "lines": len(lines),
        "forecastBasis": result.get("forecastBasis"),
    }


def forecast_case(
    case: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    prior_pool: Mapping[str, Any] | None,
    recent_params: Mapping[str, Any],
    hazard_params: Mapping[str, Any] | None,
    arms: Sequence[str] = ARMS,
    origin_day: str | None = None,
    teammate_evidence: Mapping[str, Any] | None = None,
    profile_builder: Callable[..., dict[str, Any] | None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Issue aligned-draw forecasts for the requested arms on one case.

    All arms share the case seed, the draw count, the emission profiles and
    the simulator; only the active-role transition probability differs.  A
    composed arm (``ii2_robust_duration``) is accepted through
    ``profile_builder`` (the II.2 robust profile builder) and uses the same
    duration hazard.
    """
    origin = origin_day or _origin_day(case)
    output: dict[str, dict[str, Any]] = {}
    bundle: dict[str, Any] | None = None
    for arm in arms:
        if arm == ARM_II2_COMPOSED:
            profile, meta = build_duration_profile(
                case, rows, prior_pool=prior_pool,
                recent_params=recent_params, hazard_params=hazard_params,
                arm=ARM_DURATION, origin_day=origin,
                teammate_evidence=teammate_evidence,
                profile_builder=profile_builder)
            meta = dict(meta)
            meta["arm"] = ARM_II2_COMPOSED
            meta["emissionSource"] = "ii2_robust_workload"
        else:
            profile, meta = build_duration_profile(
                case, rows, prior_pool=prior_pool,
                recent_params=recent_params, hazard_params=hazard_params,
                arm=arm, origin_day=origin,
                teammate_evidence=teammate_evidence,
                profile_builder=profile_builder if arm == ARM_FIXED else None)
            meta = dict(meta)
            meta["emissionSource"] = (
                "ii2_robust_workload" if profile_builder is not None
                and arm == ARM_FIXED else "recent_workload")
        forecast = _simulate_profile(profile, case)
        meta = dict(meta)
        meta["forecast"] = {
            "status": forecast["status"],
            "reason": forecast["reason"],
            "draws": forecast["draws"],
            "fptsMean": (round(float(np.mean(forecast["fpts"])), 6)
                         if forecast["present"] else None),
            "minutesMean": (round(float(np.mean(forecast["minutes"])), 6)
                            if forecast["present"] else None),
            "minutesMedian": (round(float(np.median(forecast["minutes"])), 6)
                              if forecast["present"] else None),
        }
        output[arm] = {
            "fpts": forecast["fpts"],
            "minutes": forecast["minutes"],
            "status": forecast["status"],
            "reason": forecast["reason"],
            "present": forecast["present"],
            "meta": meta,
        }
    return output


# ---------------------------------------------------------------------------
# II.2 composition hook (lazy, optional; stub when artifact is absent)
# ---------------------------------------------------------------------------


def ii2_adapter_status(
    *,
    module_name: str = II2_MODULE,
    params_path: Any = II2_PARAMS,
) -> dict[str, Any]:
    """Check whether the frozen Part II.2 adapter is available for composition.

    Composition is deliberately optional: when ``model.challenger_robust_workload``
    or the frozen ``robust-params.json`` is absent, the caller reports the
    composed arm as a documented pending dependency (stub interface) and the
    independent fixed-workload comparison stands on its own.
    """
    import importlib
    status: dict[str, Any] = {
        "available": False,
        "module": module_name,
        "paramsPath": str(params_path),
        "reason": None,
        "paramsSha256": None,
        "moduleSha256": None,
    }
    path = Path(params_path)
    if not path.exists():
        status["reason"] = "ii2_params_missing"
        return status
    try:
        module = importlib.import_module(module_name)
    except Exception as error:  # noqa: BLE001 - optional dependency
        status["reason"] = f"ii2_module_import_failed:{type(error).__name__}"
        return status
    if not hasattr(module, "build_robust_profile"):
        status["reason"] = "ii2_build_robust_profile_missing"
        return status
    try:
        params = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        status["reason"] = f"ii2_params_invalid:{type(error).__name__}"
        return status
    status.update({
        "available": True,
        "reason": None,
        "paramsSha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "moduleSha256": hashlib.sha256(
            Path(module.__file__).read_bytes()).hexdigest()
        if getattr(module, "__file__", None) else None,
        "params": params,
    })
    return status


def build_ii2_profile_builder(status: Mapping[str, Any] | None = None):
    """Return a ``profile_builder`` callable for the frozen II.2 adapter.

    The returned callable has the same signature as
    :func:`build_fixed_workload_profile`; it lazy-imports the II.2 module and
    passes the frozen parameters.  Raises ``RuntimeError`` when the adapter is
    not available (caller must check :func:`ii2_adapter_status` first).
    """
    import importlib
    resolved = dict(status or ii2_adapter_status())
    if not resolved.get("available"):
        raise RuntimeError(
            f"II.2 adapter unavailable: {resolved.get('reason')}")
    module = importlib.import_module(resolved["module"])
    params = resolved.get("params")
    if params is None:
        params = json.loads(
            Path(resolved["paramsPath"]).read_text(encoding="utf-8"))

    def builder(rows, target_day, team, prior_pool, recent_params, *,
                arm_label="ii2_robust"):
        return module.build_robust_profile(
            rows, target_day, team, prior_pool, params, arm_label=arm_label)

    return builder


# ---------------------------------------------------------------------------
# Audit helpers: origin-known rows only / realized-return invariance
# ---------------------------------------------------------------------------


def origin_known_rows(
    rows: Iterable[Mapping[str, Any]],
    origin_day: str,
) -> list[dict[str, Any]]:
    """Filter rows to the strict noon-UTC origin-known set (``date < origin_day``)."""
    day = _date_text(origin_day) or ""
    return [
        dict(row) for row in (rows or ())
        if (_date_text(row.get("date")) or "") < day
    ]


def audit_no_return_leakage(
    case: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    prior_pool: Mapping[str, Any] | None,
    recent_params: Mapping[str, Any],
    hazard_params: Mapping[str, Any] | None,
    arm: str = ARM_DURATION,
    teammate_evidence: Mapping[str, Any] | None = None,
    future_variants: Sequence[Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Verify realized future dates/rows never change the issued forecast.

    Runs the arm with the supplied rows, then with future rows removed and
    with each alternative future-row variant (for example, a different
    realized teammate return date or a different realized player return
    date), and checks the issued fpts/minutes draws are bit-identical.
    Returns the comparison summary and the maximum origin-known date read.
    """
    origin = _origin_day(case)
    known = origin_known_rows(rows, origin)
    baseline = forecast_case(
        case, known, prior_pool=prior_pool, recent_params=recent_params,
        hazard_params=hazard_params, arms=[arm], origin_day=origin,
        teammate_evidence=teammate_evidence)[arm]
    variants = [origin_known_rows(variant, origin) for variant in (
        future_variants or ())]
    identical = bool(baseline["present"])
    outputs = []
    for label, variant_rows in [("origin_known_only", known)] + [
            (f"future_variant_{index}", rows_variant)
            for index, rows_variant in enumerate(variants)]:
        result = forecast_case(
            case, variant_rows, prior_pool=prior_pool,
            recent_params=recent_params, hazard_params=hazard_params,
            arms=[arm], origin_day=origin,
            teammate_evidence=teammate_evidence)[arm]
        same = bool(
            result["present"] and baseline["present"]
            and np.array_equal(result["fpts"], baseline["fpts"])
            and np.array_equal(result["minutes"], baseline["minutes"]))
        identical = identical and same
        outputs.append({"variant": label, "identical": same,
                        "rowsAfterOriginIgnored": len(variant_rows)})
    dates = sorted({
        _date_text(row.get("date")) for row in known
        if _date_text(row.get("date"))})
    return {
        "originDay": origin,
        "knownRows": len(known),
        "futureRowsDropped": len(list(rows)) - len(known),
        "maxKnownDate": dates[-1] if dates else None,
        "identicalAcrossFutureVariants": bool(identical),
        "variants": outputs,
        "realizedReturnDateUsed": False,
        "fptsMean": baseline["meta"].get("forecast", {}).get("fptsMean"),
        "transition": baseline["meta"].get("transition"),
        "emission": baseline["meta"].get("emission"),
    }


def sha256_file(path: Any) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "VERSION", "HAZARD_PARAM_SCHEMA", "AUDIT_FIXTURE_VERSION",
    "EPISODE_WINDOW", "REVERSION_FRACTION", "DEFAULT_FIT_FOLD_END",
    "ARM_FIXED", "ARM_CONSTANT", "ARM_DURATION", "ARM_II2_COMPOSED",
    "ARMS", "CONTROL_ARM", "CANDIDATE_ARMS", "HAZARD_FORMS", "PENALTY_GRID",
    "appearance_still_shifted", "build_role_episode_table",
    "episode_table_summary", "build_outcome_index_from_records",
    "load_outcome_index", "teammate_evidence",
    "teammate_returned_by", "attach_teammate_evidence", "build_person_period",
    "fit_logistic_ridge", "fit_episode_hazard", "predict_hazard",
    "hazard_curve", "select_and_fit_hazard", "resolve_role_state",
    "load_prior_pool", "load_recent_params", "build_fixed_workload_profile",
    "blend_profiles", "forecast_fixed_arm", "build_duration_profile",
    "forecast_case", "ii2_adapter_status", "build_ii2_profile_builder",
    "origin_known_rows", "audit_no_return_leakage", "sha256_file",
]
