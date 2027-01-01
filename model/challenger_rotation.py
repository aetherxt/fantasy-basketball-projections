"""Part II.5: shared team rotation and feasible minutes challenger.

This module is an evaluation-only challenger.  It never changes serving
defaults, saved forecasts or the official Doubtful/Out status policy.  It
implements:

* a *team scenario* drawn once per team draw from origin-known evidence: the
  number of overtime periods (shared by both teams of a game), whether each
  modelled player is active, the residual ("unmodelled bench/unknown") minute
  target and optional declared competition winners for open rotation minutes;
* a *feasible projection* that maps independent per-player target exposures
  onto the team budget ``240 + 25 * otPeriods`` under per-player bounds and a
  residual rotation bucket (weighted least squares via water-filling);
* an *exposure-conditional line generator* that re-simulates shooting and
  count draws at the feasible exposure and derives points from made shots, so
  every draw is a coherent canonical box line whose fantasy score is exactly
  ``model.score(line, PRIMARY_WEIGHTS)``;
* a bounded fixture writer/loader used by Part II.6.

Main arms compared by the Part II.5 diagnostic (same origin-known inputs, same
seed base, 320 aligned draws):

``independent_exposure``
    The existing simulator (``online_role_eval.simulate_profile``) applied
    independently per player: no team budget, no shared scenario draw.
``feasible_rotation``
    The team scenario + feasible projection + exposure-conditional lines.

A realized-lineup simulation (actual participants / actual minutes / actual
OT periods, target equal to the realized exposure) is provided only as a
separate upper-bound diagnostic helper (:func:`realized_lineup_spec`); it is
never mixed into the main arms.  The realized oracle is a point mass at
``round(actual minutes, 6)``, so its minutes coverage is a strict-equality /
rounding artifact rather than interval calibration; report it only as a
diagnostic ceiling.

Serialized fixtures
-------------------
``write_rotation_fixture`` rounds minutes and residual minutes to 6 decimal
places in ``team-games.json`` / ``draws.jsonl``.  Re-summed serialized team
totals therefore deviate from ``240 + 25*OT`` by up to 5.0e-6; use a
serialized tolerance of 1e-5.  In-memory constraints are computed
pre-rounding at tolerance 1e-6 (max abs error ~1.4e-13).

Failure semantics
-----------------
Invalid or infeasible inputs raise :class:`RotationError` /
:class:`RotationInfeasibleError` with a structured ``code`` (see the
``REASON_*`` constants), a ``detail`` mapping, an optional ``drawIndex`` and
``teamGameId``.  ``on_infeasible="abstain"`` converts such failures into a
structured abstention result ``{"status": "abstained", "reason": code, ...}``
for callers that need to record an abstention row.

Evidence and no-look-ahead
--------------------------
The sampler itself only consumes the mapping passed in as ``spec``.  The
caller is responsible for building that mapping from origin-known evidence
(prior appearances, prior team-game OT history, official injury-report
statuses published at or before the origin, origin-known appearance rates).
No realized lineup, target-game box score or later injury information is read
by this module.  ``realized_lineup_spec`` exists solely for the separate
upper-bound diagnostic and is never called by the main arm.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import model
from . import online_role_eval as oe
from . import scoring_line

ROTATION_VERSION = "shared-team-rotation-1"
ROTATION_RESULT_SCHEMA = "part2-task5-team-rotation-result-1"
# Fix 5a (rotation OT counts): the generation defaults are version-2.  The
# archived version-1 package (fixtureId prospective-2027-rotation-fixture-1)
# stays readable/loadable by ``load_rotation_fixture`` (which validates bytes
# and manifest hashes, not these constants) and is pinned in its own archived
# manifest; a rerun with a restored replay DB emits version 2.
FIXTURE_VERSION = "rotation-fixture-2"
FIXTURE_ID = "prospective-2027-rotation-fixture-2"
# Archived version-1 identity (used to recognise the frozen package that the
# Part II.6 diagnostic currently pins; never silently reused for new runs).
ARCHIVED_FIXTURE_VERSION = "rotation-fixture-1"
ARCHIVED_FIXTURE_ID = "prospective-2027-rotation-fixture-1"
FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "model/fixtures/prospective-2027/rotation"

DRAW_COUNT = oe.DRAW_COUNT  # 320 aligned draws for the main comparison
PRIMARY_WEIGHTS = dict(oe.PRIMARY_WEIGHTS)
PRIMARY_LEAGUE = oe.PRIMARY_LEAGUE

REGULATION_MINUTES = 240.0
OT_MINUTES_PER_PERIOD = 25.0  # team player-minutes per OT period (5 players x 5 min)
OT_GAME_MINUTES_PER_PERIOD = 2.0 * OT_MINUTES_PER_PERIOD  # both teams: 50 player-minutes
OT_PERIOD_PLAYER_MINUTES = 5.0  # a single player can play at most 5 minutes of one OT period
REGULATION_PLAYER_MAX = 48.0
MAX_PLAYER_MINUTES = 72.0
MAX_OT_PERIODS = 6
TEAM_TOTAL_TOLERANCE = 1e-6
BOUNDS_TOLERANCE = 1e-6

# Fix 5a: DB-free overtime-period inference from appearance rows.
OT_INFERENCE_VERSION = "ot-period-inference-1"
OT_INFERENCE_POLICY = (
    "1) explicit verified game period evidence (row gamePeriods/gamePeriod or "
    "reconciled closing periods; max across played rows, OT = periods - 4); "
    "2) quarter OT exposure (quarter[:4] regulation, quarter[4:] overtime, "
    "periodEvidence.quarter.status verified/absent): when both teams' quarter "
    "data are complete, both teams' OT player-seconds divided by 50 "
    "player-minutes (3000 s) per period; when exactly one team is complete, "
    "that team's OT player-seconds divided by 25 player-minutes (1500 s) per "
    "period; 3) otherwise team total minutes round-half-up((teamMinutes - "
    "240) / 25), most common team candidate, ties to the larger count; "
    "4) unknown/absent data -> 0. A team's quarter data are complete only "
    "when it has >= 5 played rows, every active row carries valid nonnegative "
    "quarter cells, team regulation quarter player-minutes are within 2.0 of "
    "240, team OT player-seconds are within 0.02 periods of a 25-minute "
    "multiple, and each active row's quarter minutes are within 1.0 of min."
)
TEAM_MINUTES_TOLERANCE = 2.0  # team total tolerance (same as final_coverage D31)
QUARTER_TEAM_MINUTES_TOLERANCE = 2.0
QUARTER_ROW_MINUTES_TOLERANCE = 1.0
QUARTER_OT_MATCH_TOLERANCE_PERIODS = 0.02  # ~30 s per team; real boxes are exact to seconds

# Origin-known status policy: the official Doubtful/Out zero rule is unchanged.
OFFICIAL_ZERO_STATUSES = ("out", "doubtful")
# Predeclared status availability factors multiplied by the origin-known
# appearance rate for players who are listed but not ruled out.
STATUS_PLAY_FACTORS = {"questionable": 0.5, "probable": 0.85}
# Appearance-rate smoothing: (appearances + 1) / (team_games + 1).
PLAY_RATE_PRIOR_APPEARANCES = 1.0
PLAY_RATE_PRIOR_GAMES = 1.0

# Structured failure reasons.
REASON_MISSING_TEAM = "MISSING_TEAM"
REASON_MISSING_PLAYER = "MISSING_PLAYER"
REASON_DUPLICATE_PLAYER = "DUPLICATE_PLAYER"
REASON_NEGATIVE_BOUNDS = "NEGATIVE_BOUNDS"
REASON_BOUNDS_INVERTED = "BOUNDS_INVERTED"
REASON_INVALID_BOUNDS = "INVALID_BOUNDS"
REASON_INVALID_TARGET = "INVALID_TARGET"
REASON_NEGATIVE_TARGET = "NEGATIVE_TARGET"
REASON_INVALID_DRAW_COUNT = "INVALID_DRAW_COUNT"
REASON_INVALID_OT = "INVALID_OT_PERIODS"
REASON_INVALID_RESIDUAL = "INVALID_RESIDUAL"
REASON_INVALID_COMPETITION = "INVALID_COMPETITION"
REASON_CAPS_BELOW_BUDGET = "CAPS_BELOW_BUDGET"
REASON_FLOORS_ABOVE_BUDGET = "FLOORS_ABOVE_BUDGET"
REASON_FLOOR_ABOVE_CAP = "FLOOR_ABOVE_CAP"
REASON_MISSING_PROFILE = "MISSING_PROFILE"
REASON_ROSTER_EMPTY = "ROSTER_EMPTY"
REASON_INVALID_BUDGET = "INVALID_BUDGET"
REASON_INVALID_SPEC = "INVALID_SPEC"

ABSTAIN_STATUS = "abstained"
ISSUED_STATUS = "issued"


# ---------------------------------------------------------------------------
# Structured errors


class RotationError(ValueError):
    """Structured rotation-specification or feasibility failure."""

    def __init__(self, code: str, message: str, *, detail: Mapping[str, Any] | None = None,
                 draw_index: int | None = None, team_game_id: str | None = None):
        self.code = str(code)
        self.message = str(message)
        self.detail = dict(detail or {})
        self.draw_index = draw_index
        self.team_game_id = team_game_id
        super().__init__(f"{self.code}: {self.message}")

    def as_reason(self) -> dict:
        payload = {"code": self.code, "message": self.message,
                   "teamGameId": self.team_game_id}
        if self.draw_index is not None:
            payload["drawIndex"] = int(self.draw_index)
        if self.detail:
            payload["detail"] = dict(self.detail)
        return payload


class RotationInfeasibleError(RotationError):
    """The requested team budget cannot be met under the supplied bounds."""


# ---------------------------------------------------------------------------
# Small deterministic helpers


def stable_seed(*parts: Any) -> int:
    """Deterministic 63-bit seed from arbitrary stable parts."""
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) & ((1 << 63) - 1)


def _status_text(status: Any) -> str:
    return "" if status is None else str(status).strip().casefold()


def is_official_zero(status: Any) -> bool:
    """True when the unchanged official Doubtful/Out policy forces zeros."""
    return _status_text(status) in OFFICIAL_ZERO_STATUSES


def team_game_id(season: Any, game_id: Any, team: Any) -> str:
    return f"{season}|{game_id}|{team}"


def player_game_key(season: Any, game_id: Any, player_id: Any) -> str:
    return f"{season}|{game_id}|{player_id}"


def team_draw_id(team_game: str, draw_index: int) -> str:
    return f"{team_game}|d{int(draw_index):03d}"


def game_draw_id(season: Any, game_id: Any, draw_index: int) -> str:
    return f"{season}|{game_id}|d{int(draw_index):03d}"


def budget_for_ot(ot_periods: Any, *, regulation: float = REGULATION_MINUTES,
                  ot_per_period: float = OT_MINUTES_PER_PERIOD) -> float:
    """Team minute budget: 240 regulation minutes + 25 per overtime period."""
    ot = int(ot_periods)
    return float(regulation) + float(ot_per_period) * ot


def player_effective_cap(player_upper: float, ot_periods: int) -> float:
    """Physical per-player cap for a draw: regulation max + 5 minutes per OT."""
    physical = REGULATION_PLAYER_MAX + OT_PERIOD_PLAYER_MINUTES * int(ot_periods)
    return float(min(float(player_upper), physical, MAX_PLAYER_MINUTES))


# ---------------------------------------------------------------------------
# Overtime-period inference from replay appearance rows (DB-free, Fix 5a)
#
# Replay appearance bodies carry per-player box exposure: ``min`` (total
# minutes, including overtime) and ``quarter`` cells with ``quarter[:4]``
# regulation and ``quarter[4:]`` overtime (the same contract as
# ``challenger_robust_workload.minutes_parts`` and
# ``final_coverage._duration_from_rows``).  Each team always fields five
# players, so one OT period contributes 5 * 5 = 25 team player-minutes
# (1500 player-seconds) per team and 50 player-minutes (3000 player-seconds)
# across both teams.  The original ``build_diagnostic._game_ot_periods``
# summed both teams' OT seconds but divided by 25, double-counting periods.


def _appearance_is_played_default(row: Any) -> bool:
    """Default played test for appearance rows (mirrors replay builders)."""
    if not isinstance(row, Mapping):
        return False
    status = str(row.get("statusRaw") if row.get("statusRaw") is not None
                 else row.get("status") or "").strip().casefold()
    if status in ("played", "play"):
        return True
    if str(row.get("statusCanonical") or "").strip().casefold() == "played":
        return True
    if not any(key in row for key in ("statusRaw", "status", "statusCanonical")):
        try:
            return float(row.get("min", 0) or 0) > 0
        except (TypeError, ValueError):
            return False
    return False


def _appearance_minutes(row: Mapping[str, Any]) -> float | None:
    try:
        value = float(row.get("min", 0) or 0)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _appearance_quarter_seconds(row: Mapping[str, Any]) -> tuple[float, float] | None:
    """Return ``(regulation_seconds, overtime_seconds)`` or ``None`` if unusable.

    A non-verified ``periodEvidence.quarter.status`` marks the quarter cells
    unverified, so the row is excluded from quarter-based inference (same
    contract as ``challenger_robust_workload.minutes_parts``).
    """
    evidence = row.get("periodEvidence")
    if isinstance(evidence, Mapping):
        quarter_status = evidence.get("quarter")
        if isinstance(quarter_status, Mapping):
            status = str(quarter_status.get("status") or "").strip().casefold()
            if status and status != "verified":
                return None
    quarter = row.get("quarter")
    if not isinstance(quarter, (list, tuple)) or len(quarter) < 4:
        return None
    seconds: list[float] = []
    for cell in quarter:
        if not isinstance(cell, Mapping):
            return None
        try:
            value = float(cell.get("seconds", 0) or 0)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value < 0:
            return None
        seconds.append(value)
    return sum(seconds[:4]), sum(seconds[4:])


def _parse_explicit_period_count(value: Any) -> int | None:
    """Parse a verified game period count (>= 4) from rows/closing evidence."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        return None
    if isinstance(value, (int, np.integer)):
        period = int(value)
    elif isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)) or not float(value).is_integer():
            return None
        period = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text.isdigit():
            return None
        period = int(text)
    else:
        return None
    return period if period >= 4 else None


def _explicit_game_periods(rows: Iterable[Any]) -> int | None:
    """Verified game period count from row evidence, or ``None``.

    Recognises the fields ``final_coverage`` treats as verified duration
    evidence: ``gamePeriods``/``gamePeriod`` on rows, and
    ``closing.reconciled`` ``periods`` or ``overtimePeriods`` lists.  Never
    infers periods from totals.
    """
    periods: list[int] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        for key in ("gamePeriods", "gamePeriod"):
            parsed = _parse_explicit_period_count(row.get(key))
            if parsed is not None:
                periods.append(parsed)
        closing = row.get("closing")
        if isinstance(closing, Mapping) and closing.get("reconciled") is True:
            parsed = _parse_explicit_period_count(closing.get("periods"))
            if parsed is not None:
                periods.append(parsed)
            else:
                overtime = closing.get("overtimePeriods")
                if isinstance(overtime, (list, tuple)) and overtime and all(
                        isinstance(item, (int, np.integer))
                        and not isinstance(item, (bool, np.bool_))
                        and int(item) >= 0 for item in overtime):
                    periods.append(4 + len(overtime))
    return max(periods) if periods else None


def _round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def infer_ot_periods(
    appearances: Mapping[str, Mapping[str, Any]] | Iterable[Mapping[str, Any]] | None,
    *,
    played: Any = None,
    regulation_minutes: float = REGULATION_MINUTES,
    ot_minutes_per_period: float = OT_MINUTES_PER_PERIOD,
    team_minutes_tolerance: float = TEAM_MINUTES_TOLERANCE,
    quarter_minutes_tolerance: float = QUARTER_TEAM_MINUTES_TOLERANCE,
    quarter_row_minutes_tolerance: float = QUARTER_ROW_MINUTES_TOLERANCE,
    quarter_ot_tolerance_periods: float = QUARTER_OT_MATCH_TOLERANCE_PERIODS,
    max_periods: int | None = None,
) -> int:
    """Infer a game's overtime-period count from replay appearance rows.

    DB-free and deterministic; usable from diagnostics, fixture builds and
    tests.  ``appearances`` may be a mapping ``playerId -> row`` (as returned
    by the replay coverage DB accessor) or an iterable of rows.  ``played``
    is an optional callable predicate; by default rows with status
    ``played``/``play`` or ``statusCanonical == "played"`` count (rows with no
    status field at all count when ``min > 0``).

    Evidence priority (see :data:`OT_INFERENCE_POLICY`):

    1. **Explicit verified game period evidence** (``gamePeriods`` /
       ``gamePeriod`` / reconciled ``closing`` periods): ``OT = periods - 4``.
    2. **Quarter OT exposure**: a team is quarter-complete when it has at
       least five played rows, every active row has valid nonnegative
       ``quarter`` cells, the sum of regulation cells over the team is within
       ``quarter_minutes_tolerance`` of ``regulation_minutes``, the team's
       overtime seconds are within ``quarter_ot_tolerance_periods`` of a
       ``ot_minutes_per_period``-minute multiple, and each active row's
       quarter minutes are within ``quarter_row_minutes_tolerance`` of
       ``min`` (when ``min`` is present).
       * two or more complete teams that agree: both teams' combined OT
         player-seconds divided by **50 team-minutes** (3000 s) per period;
       * exactly one complete team: that team's OT player-seconds divided by
         **25 team-minutes** (1500 s) per period;
       * complete teams disagree: the maximum complete-team count.
    3. **Team total minutes fallback** (partial/absent quarter data): per
       team with usable ``min`` values, ``round-half-up((teamMinutes - 240) /
       25)``; the most common team candidate wins, ties resolve to the larger
       count.
    4. **Unknown**: ``0`` (also all-zero/regulation games).

    The result is clipped to ``[0, max_periods]``; ``max_periods`` defaults to
    :data:`MAX_OT_PERIODS`.  Callers that need the legacy support ``{0,1,2}``
    (for example :func:`estimate_ot_probabilities`) fold longer games there.
    """
    if isinstance(appearances, Mapping):
        raw_rows = list(appearances.values())
    else:
        raw_rows = list(appearances or ())
    is_played = played if callable(played) else _appearance_is_played_default
    played_rows = [row for row in raw_rows
                   if isinstance(row, Mapping) and is_played(row)]
    if not played_rows:
        return 0

    active: list[tuple[Mapping[str, Any], float | None, tuple[float, float] | None]] = []
    for row in played_rows:
        minutes = _appearance_minutes(row)
        quarter = _appearance_quarter_seconds(row)
        has_quarter_exposure = bool(
            quarter is not None and (quarter[0] + quarter[1]) > 0)
        if (minutes is not None and minutes > 0) or has_quarter_exposure:
            active.append((row, minutes, quarter))
    if not active:
        return 0

    cap = MAX_OT_PERIODS if max_periods is None else max(0, int(max_periods))

    explicit = _explicit_game_periods(row for row, _, _ in active)
    if explicit is not None:
        return int(max(0, min(explicit - 4, cap)))

    expected_regulation_seconds = float(regulation_minutes) * 60.0
    team_seconds_per_period = float(ot_minutes_per_period) * 60.0

    teams: dict[Any, list[tuple[Mapping[str, Any], float | None,
                                tuple[float, float] | None]]] = defaultdict(list)
    for item in active:
        teams[item[0].get("team")].append(item)

    team_info: dict[Any, dict[str, Any]] = {}
    for team, entries in teams.items():
        minutes_values = [minutes for _, minutes, _ in entries]
        minutes_known = all(value is not None for value in minutes_values)
        team_minutes = (float(sum(value for value in minutes_values
                                   if value is not None))
                        if minutes_known else None)
        minutes_periods: int | None = None
        if team_minutes is not None and team_minutes >= (
                float(regulation_minutes) - float(team_minutes_tolerance)):
            minutes_periods = max(0, _round_half_up(
                (team_minutes - float(regulation_minutes))
                / float(ot_minutes_per_period)))

        quarter_periods: int | None = None
        ot_seconds: float | None = None
        quarter_complete = bool(len(entries) >= 5
                                and all(quarter is not None
                                        for _, _, quarter in entries))
        if quarter_complete:
            regulation_seconds = math.fsum(
                quarter[0] for _, _, quarter in entries if quarter is not None)
            ot_seconds = math.fsum(
                quarter[1] for _, _, quarter in entries if quarter is not None)
            if abs(regulation_seconds - expected_regulation_seconds) / 60.0 > (
                    float(quarter_minutes_tolerance)):
                quarter_complete = False
            else:
                for (_, minutes, quarter) in entries:
                    if minutes is None or quarter is None:
                        continue
                    quarter_minutes = (quarter[0] + quarter[1]) / 60.0
                    if abs(quarter_minutes - minutes) > float(
                            quarter_row_minutes_tolerance):
                        quarter_complete = False
                        break
        if quarter_complete and ot_seconds is not None:
            periods_float = ot_seconds / team_seconds_per_period
            nearest = int(round(periods_float))
            if abs(periods_float - nearest) <= float(quarter_ot_tolerance_periods):
                quarter_periods = max(0, nearest)
            else:
                quarter_complete = False
        team_info[team] = {
            "quarterPeriods": quarter_periods,
            "otSeconds": ot_seconds if quarter_complete else None,
            "minutesPeriods": minutes_periods,
        }

    complete = {team: info for team, info in team_info.items()
                if info["quarterPeriods"] is not None}
    if len(complete) >= 2:
        candidates = {info["quarterPeriods"] for info in complete.values()}
        if len(candidates) == 1:
            agreed = next(iter(candidates))
            total_ot_seconds = math.fsum(
                info["otSeconds"] or 0.0 for info in complete.values())
            combined_periods = total_ot_seconds / (
                len(complete) * team_seconds_per_period)
            if abs(combined_periods - agreed) <= float(
                    quarter_ot_tolerance_periods):
                return int(max(0, min(agreed, cap)))
        # Complete-team evidence conflicts: take the largest complete count
        # (a team cannot play fewer OT periods than its complete box shows).
        return int(max(0, min(max(candidates), cap)))
    if len(complete) == 1:
        agreed = next(iter(complete.values()))["quarterPeriods"]
        return int(max(0, min(agreed, cap)))

    minute_candidates = [info["minutesPeriods"] for info in team_info.values()
                         if info["minutesPeriods"] is not None]
    if minute_candidates:
        counts = Counter(minute_candidates)
        chosen = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
        return int(max(0, min(chosen, cap)))
    return 0


def _finite_float(value: Any, label: str, *, code: str = REASON_INVALID_SPEC,
                  team_game: str | None = None) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise RotationError(code, f"{label} must be a number, not boolean",
                            team_game_id=team_game)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise RotationError(code, f"{label} must be a number",
                            team_game_id=team_game) from None
    if not math.isfinite(number):
        raise RotationError(code, f"{label} must be finite",
                            team_game_id=team_game)
    return number


def _validate_probabilities(values: Any, label: str, *, team_game: str | None = None,
                            length: int | None = None) -> np.ndarray:
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise RotationError(REASON_INVALID_OT if "ot" in label.lower() else REASON_INVALID_SPEC,
                            f"{label} must be a sequence", team_game_id=team_game)
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) == 0:
        raise RotationError(REASON_INVALID_OT if "ot" in label.lower() else REASON_INVALID_SPEC,
                            f"{label} must be a non-empty 1-D sequence", team_game_id=team_game)
    if length is not None and len(array) != length:
        raise RotationError(REASON_INVALID_SPEC,
                            f"{label} must have length {length}", team_game_id=team_game)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise RotationError(REASON_INVALID_OT if "ot" in label.lower() else REASON_INVALID_SPEC,
                            f"{label} must contain finite nonnegative values",
                            team_game_id=team_game)
    total = float(array.sum())
    if total <= 0:
        raise RotationError(REASON_INVALID_OT if "ot" in label.lower() else REASON_INVALID_SPEC,
                            f"{label} must have positive sum", team_game_id=team_game)
    return array / total


def estimate_ot_probabilities(
    team_histories: Sequence[Sequence[int]] | Iterable[int],
    *,
    league_histories: Sequence[int] | None = None,
    prior_strength: float = 8.0,
    max_periods: int = 2,
) -> list[float]:
    """Origin-known OT-period distribution for a team, shrunk to a league prior.

    ``team_histories`` is the list of prior team-game OT period counts (one
    entry per completed team game known before the origin); ``league_histories``
    is the same over an earlier league-wide set of completed games.  The
    returned probability vector covers ``0..max_periods`` (longer games are
    folded into ``max_periods``).  Team counts are combined with
    ``prior_strength`` pseudo-games drawn from the league distribution (or a
    predeclared default when no league history is supplied).
    """
    support = int(max_periods) + 1
    default_prior = np.asarray([0.93, 0.065, 0.005][:support], dtype=float)
    if len(default_prior) < support:
        default_prior = np.concatenate([
            default_prior, np.full(support - len(default_prior), 0.001)])
    default_prior = default_prior / default_prior.sum()

    def _counts(histories: Iterable[Any]) -> np.ndarray:
        counts = np.zeros(support, dtype=float)
        for value in histories or ():
            try:
                periods = int(value)
            except (TypeError, ValueError):
                continue
            if periods < 0:
                continue
            counts[min(periods, support - 1)] += 1.0
        return counts

    if league_histories is not None and len(list(league_histories)) > 0:
        league_counts = _counts(league_histories)
        if league_counts.sum() > 0:
            prior = league_counts / league_counts.sum()
        else:
            prior = default_prior
    else:
        prior = default_prior
    team_counts = _counts(team_histories)
    combined = team_counts + float(max(0.0, prior_strength)) * prior
    total = float(combined.sum())
    if total <= 0:
        return default_prior.tolist()
    return (combined / total).tolist()


def estimate_play_probability(
    appearances: int,
    team_games: int,
    *,
    status: Any = None,
    absence: bool = False,
) -> float:
    """Origin-known probability that a listed player appears in the target game.

    * official Out/Doubtful -> 0 (the official status policy is unchanged and
      handled as an official zero, not by the availability draw);
    * declared absence -> 0;
    * otherwise the Laplace-smoothed appearance rate
      ``(appearances + 1) / (team_games + 1)`` over the team's completed
      games known before the origin, multiplied by a predeclared factor for
      Questionable (0.5) / Probable (0.85).  Available or unreported players
      use the appearance rate unchanged.
    """
    if absence or is_official_zero(status):
        return 0.0
    games = max(0, int(team_games))
    played = max(0, min(int(appearances), games))
    base = (played + PLAY_RATE_PRIOR_APPEARANCES) / (games + PLAY_RATE_PRIOR_GAMES)
    base = float(np.clip(base, 0.0, 1.0))
    factor = STATUS_PLAY_FACTORS.get(_status_text(status), 1.0)
    return float(np.clip(base * factor, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Feasible projection


# ---------------------------------------------------------------------------
# Empirical availability model (fit on an earlier chronological fold)
# ---------------------------------------------------------------------------

AVAILABILITY_RATE_VERSION = "availability-rates-1"
AVAILABILITY_K_BUCKETS = ("0-2", "3-5", "6-7", "8-9", "10")
AVAILABILITY_DEFAULT_STATUS_RATES = {"questionable": 0.5, "probable": 0.85, "available": 0.97}


def appearance_bucket(appearances: int, team_games: int) -> str:
    """Bucket a player's origin-known appearance count over prior team games."""
    games = max(0, int(team_games))
    played = max(0, min(int(appearances), games))
    if played <= 2:
        return "0-2"
    if played <= 5:
        return "3-5"
    if played <= 7:
        return "6-7"
    if played <= 9:
        return "8-9"
    return "10"


def _smoothed_rate(played: int, total: int) -> float:
    return float((float(played) + 1.0) / (float(total) + 2.0))


def fit_availability_rates(observations: Iterable[Mapping[str, Any]]) -> dict:
    """Fit empirical appearance rates by status and prior-appearance bucket.

    ``observations`` are earlier-fold player-games with ``status`` (the
    origin-known report status: out/doubtful/questionable/probable/available
    or ``unknown`` when unreported), ``appearances`` / ``team_games`` over the
    team's prior completed games, and ``played`` (bool).  Doubtful/Out remain
    the official zero policy and are reported but not used as a play
    probability.  Rates use Beta(1, 1) smoothing and shrink sparse cells to the
    status-level pooled rate.  The resulting mapping is frozen and passed as
    ``playProbability`` to the sampler.
    """
    counts: dict[str, dict[str, list[int]]] = {
        status: defaultdict(lambda: [0, 0])
        for status in ("questionable", "probable", "available", "unknown")
    }
    raw: dict[str, int] = {}
    for item in observations:
        status = _status_text(item.get("status"))
        if not status or status not in counts:
            raw[status or "unknown"] = raw.get(status or "unknown", 0) + 1
            continue
        played = 1 if item.get("played") else 0
        bucket = appearance_bucket(int(item.get("appearances", 0)),
                                   int(item.get("teamGames", 0)))
        cell = counts[status][bucket]
        cell[0] += played
        cell[1] += 1
        raw[status] = raw.get(status, 0) + 1
    result: dict[str, Any] = {
        "version": AVAILABILITY_RATE_VERSION,
        "smoothing": "Beta(1,1) with pooled status-cell fallback",
        "unknown": {},
        "available": {},
        "status": {},
        "counts": {status: dict(cells) for status, cells in counts.items()},
        "rawObservations": dict(raw),
    }
    for status in ("questionable", "probable", "available", "unknown"):
        cells = counts[status]
        total_played = sum(cell[0] for cell in cells.values())
        total_n = sum(cell[1] for cell in cells.values())
        status_rate = _smoothed_rate(total_played, total_n)
        pooled: dict[str, float] = {}
        for bucket in AVAILABILITY_K_BUCKETS:
            played, total = cells.get(bucket, [0, 0])
            if total >= 5:
                rate = _smoothed_rate(played, total)
            else:
                rate = status_rate
            pooled[bucket] = round(float(np.clip(rate, 0.01, 1.0)), 6)
        if status in ("questionable", "probable"):
            result["status"][status] = pooled
            result["status"][status + "_pooled"] = round(
                float(np.clip(status_rate, 0.05, 0.99)), 6)
        else:
            result[status] = pooled
    result["defaults"] = dict(AVAILABILITY_DEFAULT_STATUS_RATES)
    return result


def availability_play_probability(
    rates: Mapping[str, Any] | None,
    appearances: int,
    team_games: int,
    *,
    status: Any = None,
    absence: bool = False,
) -> float:
    """Origin-known play probability from fitted rates (or the fallback rule).

    * Out/Doubtful/declared absence -> 0 (official zero policy unchanged);
    * Questionable/Probable -> fitted status rate for the prior-appearance
      bucket (or the pooled status rate, or the predeclared default);
    * Available / unreported -> fitted empirical appearance rate for the
      prior-appearance bucket, i.e. the DNP/rest risk among players not ruled
      out by the official report.
    """
    if absence or is_official_zero(status):
        return 0.0
    text = _status_text(status)
    if not rates:
        return estimate_play_probability(appearances, team_games, status=status,
                                         absence=absence)
    bucket = appearance_bucket(appearances, team_games)
    if text in ("questionable", "probable"):
        cells = (rates.get("status") or {}).get(text) or {}
        if bucket in cells:
            return float(cells[bucket])
        pooled = (rates.get("status") or {}).get(text + "_pooled")
        if pooled is not None:
            return float(pooled)
        return float(AVAILABILITY_DEFAULT_STATUS_RATES.get(text, 0.5))
    cells = rates.get("available" if text == "available" else "unknown") or {}
    if bucket in cells:
        return float(cells[bucket])
    return estimate_play_probability(appearances, team_games, status=text,
                                     absence=absence)


def project_exposures(
    targets: Sequence[float] | np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
    budget: float,
    weights: Sequence[float] | np.ndarray | None = None,
    *,
    tolerance: float = 1e-9,
    team_game: str | None = None,
    draw_index: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Project independent target exposures onto ``sum(x) = budget``.

    Solves the weighted least-squares problem

    ``minimize sum_i w_i * (x_i - target_i)^2``
    ``subject to lower_i <= x_i <= upper_i`` and ``sum_i x_i = budget``

    by water-filling: ``x_i(lambda) = clip(target_i + lambda / (2 w_i),
    lower_i, upper_i)`` and a monotone bisection on ``lambda``.  Raises
    :class:`RotationInfeasibleError` with ``FLOORS_ABOVE_BUDGET`` when
    ``sum(lower) > budget`` and ``CAPS_BELOW_BUDGET`` when
    ``sum(upper) < budget``.
    """
    target = np.asarray(targets, dtype=float).reshape(-1)
    lo = np.asarray(lower, dtype=float).reshape(-1)
    hi = np.asarray(upper, dtype=float).reshape(-1)
    if not (len(target) == len(lo) == len(hi)):
        raise RotationError(REASON_INVALID_TARGET,
                            "targets/lower/upper lengths differ",
                            team_game_id=team_game, draw_index=draw_index)
    if len(target) == 0:
        raise RotationError(REASON_ROSTER_EMPTY, "no buckets to allocate",
                            team_game_id=team_game, draw_index=draw_index)
    if not (np.all(np.isfinite(target)) and np.all(np.isfinite(lo))
            and np.all(np.isfinite(hi))):
        raise RotationError(REASON_INVALID_TARGET,
                            "targets and bounds must be finite",
                            team_game_id=team_game, draw_index=draw_index)
    if np.any(lo < -tolerance) or np.any(hi < -tolerance):
        raise RotationError(REASON_NEGATIVE_BOUNDS,
                            "negative player/bucket bound",
                            detail={"lower": lo.tolist(), "upper": hi.tolist()},
                            team_game_id=team_game, draw_index=draw_index)
    if np.any(lo > hi + tolerance):
        raise RotationError(REASON_BOUNDS_INVERTED,
                            "lower bound exceeds upper bound",
                            detail={"lower": lo.tolist(), "upper": hi.tolist()},
                            team_game_id=team_game, draw_index=draw_index)
    lo = np.maximum(lo, 0.0)
    hi = np.maximum(hi, 0.0)
    budget = _finite_float(budget, "budget", code=REASON_INVALID_BUDGET,
                           team_game=team_game)
    if budget < 0:
        raise RotationError(REASON_INVALID_BUDGET, "budget must be nonnegative",
                            team_game_id=team_game, draw_index=draw_index)
    if weights is None:
        w = np.ones(len(target), dtype=float)
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if len(w) != len(target):
            raise RotationError(REASON_INVALID_SPEC,
                                "weights length differs from buckets",
                                team_game_id=team_game, draw_index=draw_index)
        if not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise RotationError(REASON_INVALID_SPEC,
                                "projection weights must be finite and positive",
                                team_game_id=team_game, draw_index=draw_index)
    floor_sum = float(lo.sum())
    cap_sum = float(hi.sum())
    if floor_sum > budget + tolerance:
        raise RotationInfeasibleError(
            REASON_FLOORS_ABOVE_BUDGET,
            "sum of lower bounds exceeds the team minute budget",
            detail={"floorSum": floor_sum, "budget": budget,
                    "excess": floor_sum - budget},
            draw_index=draw_index, team_game_id=team_game)
    if cap_sum < budget - tolerance:
        raise RotationInfeasibleError(
            REASON_CAPS_BELOW_BUDGET,
            "sum of upper bounds is below the team minute budget",
            detail={"capSum": cap_sum, "budget": budget,
                    "shortfall": budget - cap_sum},
            draw_index=draw_index, team_game_id=team_game)

    # Water-filling: x_i(lambda) = clip(t_i + lambda/(2 w_i), lo_i, hi_i).
    def _total(lam: float) -> float:
        return float(np.clip(target + lam / (2.0 * w), lo, hi).sum())

    lam_lo = float(np.min(2.0 * w * (lo - target))) - 1.0
    lam_hi = float(np.max(2.0 * w * (hi - target))) + 1.0
    # Guard the bracket endpoints against round-off.
    while _total(lam_lo) > budget:
        lam_lo -= max(1.0, abs(lam_lo))
    while _total(lam_hi) < budget:
        lam_hi += max(1.0, abs(lam_hi))
    iterations = 0
    for iterations in range(1, 201):
        mid = 0.5 * (lam_lo + lam_hi)
        value = _total(mid)
        if abs(value - budget) <= tolerance * 0.01 or (lam_hi - lam_lo) <= 1e-15 * max(1.0, abs(mid)):
            break
        if value < budget:
            lam_lo = mid
        else:
            lam_hi = mid
    lam = 0.5 * (lam_lo + lam_hi)
    x = np.clip(target + lam / (2.0 * w), lo, hi)
    # Distribute the residual round-off on unclamped buckets so the team total
    # is exact within tolerance while bounds stay respected.
    error = budget - float(x.sum())
    if abs(error) > 1e-13:
        if error > 0:
            room = hi - x
            candidates = np.flatnonzero(room > 1e-12)
            if len(candidates):
                order = candidates[np.argsort(-room[candidates])]
                remaining = error
                for index in order:
                    add = min(remaining, float(room[index]))
                    x[index] += add
                    remaining -= add
                    if remaining <= 1e-13:
                        break
        else:
            room = x - lo
            candidates = np.flatnonzero(room > 1e-12)
            if len(candidates):
                order = candidates[np.argsort(-room[candidates])]
                remaining = -error
                for index in order:
                    take = min(remaining, float(room[index]))
                    x[index] -= take
                    remaining -= take
                    if remaining <= 1e-13:
                        break
    x = np.clip(x, lo, hi)
    info = {
        "lambda": float(lam),
        "iterations": int(iterations),
        "floorSum": floor_sum,
        "capSum": cap_sum,
        "budget": budget,
        "absTotalError": float(abs(x.sum() - budget)),
        "maxLowerViolation": float(max(0.0, (lo - x).max())),
        "maxUpperViolation": float(max(0.0, (x - hi).max())),
    }
    return x, info


# ---------------------------------------------------------------------------
# Exposure-conditional line regeneration


def _profile_components(profile: Mapping[str, Any]) -> dict:
    """Extract shot/count rate components from a ``model.make_profile`` mapping."""
    rows = list(profile.get("rows") or [])
    weights = np.asarray(profile.get("weights") if profile.get("weights") is not None
                         else np.ones(len(rows)), dtype=float)
    if len(rows) and len(weights) == len(rows) and weights.sum() > 0:
        weights = weights / weights.sum()
    minutes = np.asarray([float(r.get("min", 0) or 0) for r in rows], dtype=float)
    total_minutes = float(np.dot(weights, minutes)) if len(rows) else 0.0

    rates = profile.get("rates")
    conversion = profile.get("conversion")
    count_parameters = profile.get("countParameters") or {}
    per_period = (
        rates is not None and conversion is not None
        and np.asarray(rates).ndim == 2 and np.asarray(rates).shape == (5, 3)
        and np.asarray(conversion).ndim == 2 and np.asarray(conversion).shape == (5, 3)
    )
    if per_period:
        shot_rates = np.asarray(rates, dtype=float)
        shot_conversion = np.asarray(conversion, dtype=float)
    else:
        shot_rates = None
        shot_conversion = None
    # Whole-game fallback rates (two-point attempts, three-point attempts, FTA)
    # and conversion; used when the profile has no verified quarter model.
    if rows:
        attempts = np.asarray([
            [float(r.get("fga", 0) or 0) - float(r.get("fg3a", 0) or 0),
             float(r.get("fg3a", 0) or 0),
             float(r.get("fta", 0) or 0)] for r in rows], dtype=float)
        makes = np.asarray([
            [float(r.get("fgm", 0) or 0) - float(r.get("fg3m", 0) or 0),
             float(r.get("fg3m", 0) or 0),
             float(r.get("ftm", 0) or 0)] for r in rows], dtype=float)
        game_rates = (weights @ attempts) / max(total_minutes, 1e-9)
        pooled_attempts = (weights @ attempts).sum(axis=0)
        pooled_makes = (weights @ makes).sum(axis=0)
        game_conversion = (pooled_makes + np.array([5.0, 3.5, 7.5])) / (pooled_attempts + 10.0)
    else:
        game_rates = np.zeros(3, dtype=float)
        game_conversion = np.full(3, 0.45, dtype=float)
    if game_conversion.sum() <= 0:
        game_conversion = np.full(3, 0.45, dtype=float)

    # Count rates from donors, used for stats without verified period counts.
    count_rates: dict[str, float] = {}
    for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff"):
        if rows and total_minutes > 0:
            values = np.asarray([float(r.get(stat, 0) or 0) for r in rows], dtype=float)
            count_rates[stat] = float(np.dot(weights, values) / total_minutes)
        else:
            count_rates[stat] = 0.0
    # Shrink rare/absent rates to sensible league defaults so an all-zero donor
    # history does not create a structural zero in a single draw.
    fallback = {"oreb": 0.08, "dreb": 0.24, "ast": 0.16, "stl": 0.05,
                "blk": 0.03, "tov": 0.08, "pf": 0.10, "tf": 0.002, "ff": 0.0005}
    for stat, value in fallback.items():
        if count_rates.get(stat, 0.0) <= 0.0:
            count_rates[stat] = value
    return {
        "per_period": bool(per_period),
        "shot_rates": shot_rates,
        "shot_conversion": shot_conversion,
        "game_rates": game_rates,
        "game_conversion": game_conversion,
        "count_parameters": dict(count_parameters),
        "count_rates": count_rates,
    }


def _empty_line() -> dict:
    line = {key: 0 for key in model.COUNTS}
    line["min"] = 0.0
    return line


def _sample_one_line(rng: np.random.Generator, exposure: float, components: Mapping[str, Any],
                     weights: Mapping[str, float]) -> tuple[dict, float]:
    """Simulate one coherent box line at ``exposure`` minutes and score it."""
    x = max(0.0, float(exposure))
    if x <= 1e-9:
        line = _empty_line()
        return line, float(model.score(line, weights))
    pace = float(rng.lognormal(-0.02, 0.20))
    if components["per_period"]:
        regulation = min(x, REGULATION_PLAYER_MAX)
        overtime = max(x - REGULATION_PLAYER_MAX, 0.0)
        exposure_periods = np.asarray([regulation / 4.0] * 4 + [overtime], dtype=float)
        mean_attempts = pace * (exposure_periods @ components["shot_rates"])
        conversion = (exposure_periods @ components["shot_conversion"]) / x
    else:
        mean_attempts = pace * x * components["game_rates"]
        conversion = components["game_conversion"]
    attempts = rng.poisson(np.clip(mean_attempts, 0.0, 200.0))
    makes = rng.binomial(attempts, np.clip(conversion, 0.01, 0.99))
    twos, threes, free = (int(value) for value in attempts)
    two_m, three_m, free_m = (int(value) for value in makes)
    fgm = two_m + three_m
    fg3m = three_m
    fga = twos + threes
    fg3a = threes
    ftm = free_m
    fta = free

    line = {
        "pts": 2 * two_m + 3 * three_m + free_m,
        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta,
    }
    # Counts: verified per-period Gamma-Poisson parameters when available,
    # otherwise donor per-minute rates with a shared pace shock.
    for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
        parameters = components["count_parameters"].get(stat)
        if parameters is not None:
            shape, rate = parameters
            shape_arr = np.asarray(shape, dtype=float)
            rate_arr = np.asarray(rate, dtype=float)
            if shape_arr.ndim == 1 and shape_arr.shape[0] == 5:
                if rate_arr.ndim == 0:
                    rate_arr = np.full(5, float(rate_arr))
                exposure = np.zeros(5, dtype=float)
                exposure[:4] = min(x, REGULATION_PLAYER_MAX) / 4.0
                exposure[4] = max(x - REGULATION_PLAYER_MAX, 0.0)
                shape_b = np.broadcast_to(np.maximum(shape_arr, 0.05), (5,))
                rate_b = np.broadcast_to(np.maximum(rate_arr, 1e-9), (5,))
                stat_rate = rng.gamma(shape_b, 1.0 / rate_b)
                total = rng.poisson(np.clip(exposure * stat_rate * pace, 0.0, 200.0)).sum()
            else:
                shape_value = max(0.05, float(np.mean(shape_arr)))
                rate_value = max(1e-9, float(np.mean(rate_arr)))
                stat_rate = float(rng.gamma(shape_value, 1.0 / rate_value))
                total = rng.poisson(np.clip(x * stat_rate * pace, 0.0, 200.0))
            line[stat] = int(total)
        else:
            rate = components["count_rates"].get(stat, 0.0)
            line[stat] = int(rng.poisson(np.clip(x * rate * pace, 0.0, 200.0)))
    # Technical/flagrant fouls are rare events: Bernoulli with the donor mean.
    line["tf"] = int(rng.random() < float(np.clip(components["count_rates"].get("tf", 0.0), 0.0, 1.0)))
    line["ff"] = int(rng.random() < float(np.clip(components["count_rates"].get("ff", 0.0), 0.0, 1.0)))
    line["pf"] = int(rng.poisson(np.clip(x * components["count_rates"].get("pf", 0.0) * pace, 0.0, 10.0)))
    line["min"] = round(x, 6)
    return line, float(model.score(line, weights))


def validate_rotation_line(line: Mapping[str, Any], *,
                           weights: Mapping[str, float] | None = None) -> dict:
    """Validate a coherent canonical box line and return its exact score.

    Raises :class:`RotationError` with code ``INVALID_BOX_LINE`` when a stat
    identity fails (points not derived from made shots, makes above attempts,
    negative counts, ...).  The fantasy score is recomputed with
    ``model.score`` under the primary weights when ``weights`` is omitted.
    """
    weights = dict(PRIMARY_WEIGHTS if weights is None else weights)
    counts = {key: line.get(key) for key in model.COUNTS}
    try:
        validated = scoring_line.validate_scoring_line(counts, require_complete=True,
                                                       context="rotation box line")
    except scoring_line.ScoringLineError as error:
        raise RotationError("INVALID_BOX_LINE", str(error),
                            detail={"line": dict(line), "cause": error.code}) from None
    expected_pts = 2 * (validated["fgm"] - validated["fg3m"]) + 3 * validated["fg3m"] + validated["ftm"]
    if validated["pts"] != expected_pts:
        raise RotationError("INVALID_BOX_LINE",
                            "points are not derived from made shots",
                            detail={"line": dict(line), "expectedPts": expected_pts})
    return {"line": dict(line), "counts": validated,
            "fpts": float(model.score(dict(line), weights))}


def regenerate_lines(
    profile: Mapping[str, Any] | None,
    exposures: Sequence[float] | np.ndarray,
    *,
    player_id: Any = "",
    seed: int = 0,
    weights: Mapping[str, float] | None = None,
    validate: bool = True,
) -> tuple[list[dict], np.ndarray]:
    """Re-simulate coherent box lines conditional on feasible exposures.

    Every draw uses an independent deterministic sub-stream keyed by
    ``(seed, player_id, draw_index)`` so the regeneration is reproducible from
    the spec and aligned with the team draw index.  Points are derived from
    made shots; the returned scores are exact ``model.score`` values under the
    primary weights (or the supplied ``weights``).
    """
    scoring = dict(PRIMARY_WEIGHTS if weights is None else weights)
    exposure = np.asarray(exposures, dtype=float).reshape(-1)
    n = len(exposure)
    if not np.all(np.isfinite(exposure)) or np.any(exposure < 0):
        raise RotationError(REASON_INVALID_TARGET,
                            "exposures must be finite and nonnegative",
                            detail={"playerId": str(player_id)})
    if profile is None:
        if np.any(exposure > 1e-9):
            raise RotationError(REASON_MISSING_PROFILE,
                                "nonzero exposure requires a player profile",
                                detail={"playerId": str(player_id)})
        lines = [_empty_line() for _ in range(n)]
        return lines, np.zeros(n, dtype=float)
    components = _profile_components(profile)
    tag = stable_seed("rotation-line", str(player_id)) & 0x7FFFFFFF
    lines: list[dict] = []
    scores = np.zeros(n, dtype=float)
    for draw in range(n):
        rng = np.random.default_rng([int(seed), 731, tag, int(draw)])
        line, fpts = _sample_one_line(rng, float(exposure[draw]), components, scoring)
        if validate:
            expected = validate_rotation_line(line, weights=scoring)["fpts"]
            if abs(expected - fpts) > 1e-9:
                raise RotationError("INVALID_BOX_LINE",
                                    "exact rescoring mismatch",
                                    detail={"draw": draw, "expected": expected,
                                            "observed": fpts})
        lines.append(line)
        scores[draw] = fpts
    return lines, scores


# ---------------------------------------------------------------------------
# Spec normalization / validation


def _parse_bounds(bounds: Any, *, label: str, team_game: str | None) -> tuple[float, float]:
    if bounds is None:
        return 0.0, REGULATION_PLAYER_MAX
    if isinstance(bounds, Mapping):
        if "lo" not in bounds and "lower" not in bounds:
            raise RotationError(REASON_INVALID_BOUNDS, f"{label} missing lower bound",
                                team_game_id=team_game)
        if "hi" not in bounds and "upper" not in bounds:
            raise RotationError(REASON_INVALID_BOUNDS, f"{label} missing upper bound",
                                team_game_id=team_game)
        lo_raw = bounds.get("lo", bounds.get("lower"))
        hi_raw = bounds.get("hi", bounds.get("upper"))
    elif isinstance(bounds, (list, tuple, np.ndarray)) and len(bounds) == 2:
        lo_raw, hi_raw = bounds[0], bounds[1]
    else:
        raise RotationError(REASON_INVALID_BOUNDS,
                            f"{label} must be [lower, upper] or {{lo, hi}}",
                            team_game_id=team_game)
    lo = _finite_float(lo_raw, f"{label}.lower", code=REASON_INVALID_BOUNDS,
                       team_game=team_game)
    hi = _finite_float(hi_raw, f"{label}.upper", code=REASON_INVALID_BOUNDS,
                       team_game=team_game)
    if lo < 0.0 or hi < 0.0:
        raise RotationError(REASON_NEGATIVE_BOUNDS,
                            f"{label} has a negative bound",
                            detail={"lower": lo, "upper": hi},
                            team_game_id=team_game)
    if lo > hi:
        raise RotationError(REASON_BOUNDS_INVERTED,
                            f"{label} lower bound exceeds upper bound",
                            detail={"lower": lo, "upper": hi},
                            team_game_id=team_game)
    return float(lo), float(hi)


def _target_array(values: Any, n: int, *, label: str, team_game: str | None,
                  allow_negative: bool = False) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise RotationError(REASON_INVALID_TARGET, f"{label} must be numeric",
                            team_game_id=team_game) from None
    if len(array) != n:
        raise RotationError(REASON_INVALID_TARGET,
                            f"{label} must have length {n}, got {len(array)}",
                            team_game_id=team_game)
    if not np.all(np.isfinite(array)):
        raise RotationError(REASON_INVALID_TARGET, f"{label} contains non-finite values",
                            team_game_id=team_game)
    if not allow_negative and np.any(array < 0):
        raise RotationError(REASON_NEGATIVE_TARGET, f"{label} contains negative target exposure",
                            team_game_id=team_game)
    return array.astype(float)


def _normalize_spec(spec: Mapping[str, Any], *, n: int | None, profiles: Mapping[str, Any] | None) -> dict:
    if not isinstance(spec, Mapping):
        raise RotationError(REASON_INVALID_SPEC, "team spec must be a mapping")
    team = spec.get("team")
    if team is None or not str(team).strip():
        raise RotationError(REASON_MISSING_TEAM, "team is required")
    team = str(team).strip()
    game_id = spec.get("gameId", spec.get("game_id"))
    if game_id is None or not str(game_id).strip():
        raise RotationError(REASON_INVALID_SPEC, "gameId is required",
                            team_game_id=str(spec.get("teamGameId") or ""))
    game_id = str(game_id).strip()
    season = str(spec.get("season") or "")
    if not season:
        raise RotationError(REASON_INVALID_SPEC, "season is required",
                            team_game_id=str(spec.get("teamGameId") or ""))
    team_game = str(spec.get("teamGameId") or team_game_id(season, game_id, team))
    regulation = _finite_float(spec.get("regulationMinutes", REGULATION_MINUTES),
                               "regulationMinutes", team_game=team_game)
    ot_per_period = _finite_float(spec.get("otMinutesPerPeriod", OT_MINUTES_PER_PERIOD),
                                 "otMinutesPerPeriod", team_game=team_game)
    if regulation <= 0 or ot_per_period <= 0:
        raise RotationError(REASON_INVALID_BUDGET,
                            "regulationMinutes and otMinutesPerPeriod must be positive",
                            team_game_id=team_game)
    draw_count = int(spec.get("drawCount", n if n is not None else DRAW_COUNT))
    if n is not None and int(n) != draw_count:
        raise RotationError(REASON_INVALID_DRAW_COUNT,
                            f"drawCount {draw_count} differs from requested n {n}",
                            team_game_id=team_game)
    if draw_count < 1 or draw_count > 4000:
        raise RotationError(REASON_INVALID_DRAW_COUNT,
                            "drawCount must be between 1 and 4000",
                            team_game_id=team_game)

    raw_players = spec.get("players")
    if raw_players is None or not isinstance(raw_players, (list, tuple)) or len(raw_players) == 0:
        raise RotationError(REASON_ROSTER_EMPTY, "players must be a non-empty list",
                            team_game_id=team_game)
    players: list[dict] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_players):
        if not isinstance(raw, Mapping):
            raise RotationError(REASON_MISSING_PLAYER, f"players[{index}] must be a mapping",
                                team_game_id=team_game)
        player_id = raw.get("playerId", raw.get("player_id"))
        if player_id is None or not str(player_id).strip():
            raise RotationError(REASON_MISSING_PLAYER,
                                f"players[{index}] missing playerId",
                                team_game_id=team_game)
        player_id = str(player_id).strip()
        if player_id in seen:
            raise RotationError(REASON_DUPLICATE_PLAYER,
                                f"duplicate playerId {player_id}",
                                team_game_id=team_game)
        seen.add(player_id)
        status = _status_text(raw.get("status")) or "unknown"
        absence = bool(raw.get("absence", False))
        official_zero = is_official_zero(status) or bool(raw.get("officialZero", False))
        eligible = bool(raw.get("eligible", True)) and not official_zero and not absence
        lo, hi = _parse_bounds(raw.get("bounds", raw.get("minutesBounds")),
                               label=f"player {player_id} bounds", team_game=team_game)
        weight = _finite_float(raw.get("weight", raw.get("projectionWeight", 1.0)),
                               f"player {player_id} weight", code=REASON_INVALID_SPEC,
                               team_game=team_game)
        if weight <= 0:
            raise RotationError(REASON_INVALID_SPEC,
                                f"player {player_id} projection weight must be positive",
                                team_game_id=team_game)
        target = _target_array(raw.get("targetMinutes", raw.get("targets")),
                               draw_count,
                               label=f"player {player_id} targetMinutes",
                               team_game=team_game)
        if official_zero or absence:
            target = np.zeros(draw_count, dtype=float)
        play_probability_raw = raw.get("playProbability")
        if official_zero or absence:
            play_probability = 0.0
        elif play_probability_raw is None:
            play_probability = 1.0
        else:
            play_probability = _finite_float(play_probability_raw,
                                             f"player {player_id} playProbability",
                                             code=REASON_INVALID_SPEC,
                                             team_game=team_game)
            if not 0.0 <= play_probability <= 1.0:
                raise RotationError(REASON_INVALID_SPEC,
                                    f"player {player_id} playProbability must be in [0, 1]",
                                    team_game_id=team_game)
        if not eligible:
            play_probability = 0.0
        player_profile = None
        if profiles is not None:
            player_profile = profiles.get(player_id)
        players.append({
            "playerId": player_id,
            "playerGameKey": str(raw.get("playerGameKey")
                                 or player_game_key(season, game_id, player_id)),
            "status": status or "unknown",
            "absence": absence,
            "officialZero": bool(official_zero or absence),
            "eligible": bool(eligible),
            "lower": lo,
            "upper": hi,
            "weight": weight,
            "target": target,
            "playProbability": float(play_probability),
            "profile": player_profile,
            "competitionGroup": None,
        })
    if not any(player["eligible"] for player in players):
        raise RotationError(REASON_ROSTER_EMPTY,
                            "no eligible modelled players; every player is Out/Doubtful or absent",
                            detail={"players": [p["playerId"] for p in players]},
                            team_game_id=team_game)

    # --- overtime scenario -------------------------------------------------
    if "otPeriods" in spec and spec.get("otPeriods") is not None:
        raw_ot = spec["otPeriods"]
        if isinstance(raw_ot, (list, tuple, np.ndarray)):
            if len(raw_ot) != draw_count:
                raise RotationError(REASON_INVALID_OT,
                                    f"otPeriods must have length {draw_count}",
                                    team_game_id=team_game)
            try:
                ot = np.asarray([int(value) for value in raw_ot], dtype=int)
            except (TypeError, ValueError):
                raise RotationError(REASON_INVALID_OT,
                                    "otPeriods must contain integers",
                                    team_game_id=team_game) from None
            if np.any(ot < 0) or np.any(ot > MAX_OT_PERIODS):
                raise RotationError(REASON_INVALID_OT,
                                    f"otPeriods must be in [0, {MAX_OT_PERIODS}]",
                                    detail={"otPeriods": [int(v) for v in ot]},
                                    team_game_id=team_game)
            ot_source = "explicit"
            ot_probabilities = None
        else:
            raise RotationError(REASON_INVALID_OT, "otPeriods must be a sequence",
                                team_game_id=team_game)
    else:
        raw_probabilities = spec.get("otProbabilities")
        if raw_probabilities is None:
            raw_probabilities = [1.0, 0.0, 0.0]
        ot_probabilities = _validate_probabilities(raw_probabilities, "otProbabilities",
                                                   team_game=team_game)
        if len(ot_probabilities) > MAX_OT_PERIODS + 1:
            raise RotationError(REASON_INVALID_OT,
                                f"otProbabilities supports at most {MAX_OT_PERIODS + 1} outcomes",
                                team_game_id=team_game)
        ot = None
        ot_source = "drawn"

    # --- residual rotation bucket -----------------------------------------
    raw_residual = spec.get("residual")
    if raw_residual is None:
        raw_residual = {}
    if not isinstance(raw_residual, Mapping):
        raise RotationError(REASON_INVALID_RESIDUAL, "residual must be a mapping",
                            team_game_id=team_game)
    residual_id = str(raw_residual.get("id") or f"residual|{team_game}")
    raw_bounds = raw_residual.get("bounds")
    if raw_bounds is None:
        residual_lo, residual_hi = 0.0, None
    elif isinstance(raw_bounds, Mapping):
        residual_lo = _finite_float(raw_bounds.get("lo", raw_bounds.get("lower", 0.0)),
                                    "residual lower", code=REASON_INVALID_RESIDUAL,
                                    team_game=team_game)
        hi_raw = raw_bounds.get("hi", raw_bounds.get("upper"))
        residual_hi = None if hi_raw is None else _finite_float(
            hi_raw, "residual upper", code=REASON_INVALID_RESIDUAL, team_game=team_game)
    elif isinstance(raw_bounds, (list, tuple, np.ndarray)) and len(raw_bounds) == 2:
        residual_lo = _finite_float(raw_bounds[0], "residual lower",
                                    code=REASON_INVALID_RESIDUAL, team_game=team_game)
        residual_hi = None if raw_bounds[1] is None else _finite_float(
            raw_bounds[1], "residual upper", code=REASON_INVALID_RESIDUAL,
            team_game=team_game)
    else:
        raise RotationError(REASON_INVALID_RESIDUAL,
                            "residual bounds must be [lo, hi] or {lo, hi}",
                            team_game_id=team_game)
    if residual_lo < 0 or (residual_hi is not None and residual_hi < 0):
        raise RotationError(REASON_NEGATIVE_BOUNDS, "residual bounds must be nonnegative",
                            team_game_id=team_game)
    if residual_hi is not None and residual_lo > residual_hi:
        raise RotationError(REASON_BOUNDS_INVERTED,
                            "residual lower bound exceeds upper bound",
                            team_game_id=team_game)
    residual_weight = _finite_float(raw_residual.get("weight", 1.0), "residual weight",
                                    code=REASON_INVALID_RESIDUAL, team_game=team_game)
    if residual_weight <= 0:
        raise RotationError(REASON_INVALID_RESIDUAL,
                            "residual projection weight must be positive",
                            team_game_id=team_game)
    residual_target_given = raw_residual.get("targetMinutes") is not None
    if residual_target_given:
        residual_target = _target_array(raw_residual["targetMinutes"], draw_count,
                                        label="residual targetMinutes",
                                        team_game=team_game)
    else:
        residual_mean = _finite_float(raw_residual.get("mean", 0.0), "residual mean",
                                      code=REASON_INVALID_RESIDUAL, team_game=team_game)
        residual_sd = _finite_float(raw_residual.get("sd", 0.0), "residual sd",
                                    code=REASON_INVALID_RESIDUAL, team_game=team_game)
        if residual_sd < 0:
            raise RotationError(REASON_INVALID_RESIDUAL,
                                "residual sd must be nonnegative",
                                team_game_id=team_game)
        residual_target = None
    residual = {
        "id": residual_id,
        "lower": residual_lo,
        "upper": residual_hi,
        "weight": residual_weight,
        "target": residual_target,
        "mean": float(raw_residual.get("mean", 0.0) or 0.0) if not residual_target_given else None,
        "sd": float(raw_residual.get("sd", 0.0) or 0.0) if not residual_target_given else None,
    }

    # --- competition groups ------------------------------------------------
    raw_groups = spec.get("competitionGroups") or []
    if not isinstance(raw_groups, (list, tuple)):
        raise RotationError(REASON_INVALID_COMPETITION,
                            "competitionGroups must be a list",
                            team_game_id=team_game)
    by_id = {player["playerId"]: player for player in players}
    groups: list[dict] = []
    for group_index, raw_group in enumerate(raw_groups):
        if not isinstance(raw_group, Mapping):
            raise RotationError(REASON_INVALID_COMPETITION,
                                f"competitionGroups[{group_index}] must be a mapping",
                                team_game_id=team_game)
        members = raw_group.get("players")
        if not isinstance(members, (list, tuple)) or len(members) < 2:
            raise RotationError(REASON_INVALID_COMPETITION,
                                "competition group needs at least two players",
                                team_game_id=team_game)
        member_ids = [str(member) for member in members]
        for member in member_ids:
            if member not in by_id:
                raise RotationError(REASON_INVALID_COMPETITION,
                                    f"competition group references unknown player {member}",
                                    team_game_id=team_game)
            if by_id[member]["officialZero"] or not by_id[member]["eligible"]:
                raise RotationError(REASON_INVALID_COMPETITION,
                                    f"competition group member {member} is not eligible",
                                    team_game_id=team_game)
        if len(set(member_ids)) != len(member_ids):
            raise RotationError(REASON_INVALID_COMPETITION,
                                "competition group lists a player twice",
                                team_game_id=team_game)
        raw_weights = raw_group.get("weights")
        if raw_weights is None:
            group_weights = np.full(len(member_ids), 1.0 / len(member_ids), dtype=float)
        else:
            group_weights = _validate_probabilities(raw_weights,
                                                    "competition weights",
                                                    team_game=team_game,
                                                    length=len(member_ids))
        open_minutes = _finite_float(raw_group.get("openMinutes", 0.0), "openMinutes",
                                     code=REASON_INVALID_COMPETITION,
                                     team_game=team_game)
        if open_minutes < 0:
            raise RotationError(REASON_INVALID_COMPETITION,
                                "openMinutes must be nonnegative",
                                team_game_id=team_game)
        group_id = str(raw_group.get("id") or f"competition|{team_game}|{group_index}")
        groups.append({"id": group_id, "players": member_ids,
                       "weights": group_weights.tolist(),
                       "openMinutes": float(open_minutes)})
        for member in member_ids:
            by_id[member]["competitionGroup"] = group_id

    # --- competition groups must not target players pinned active by floors -
    for group in groups:
        for member in group["players"]:
            if by_id[member]["lower"] > 0 and by_id[member]["playProbability"] < 1.0:
                raise RotationError(
                    REASON_INVALID_BOUNDS,
                    f"player {member} has a positive lower bound and playProbability < 1; "
                    "a positive floor pins a player active, so the availability draw must be 1.0",
                    team_game_id=team_game)

    return {
        "teamGameId": team_game,
        "season": season,
        "gameId": game_id,
        "team": team,
        "opponent": None if spec.get("opponent") is None else str(spec.get("opponent")),
        "targetDate": None if spec.get("targetDate") is None else str(spec.get("targetDate"))[:10],
        "originSlot": None if spec.get("originSlot") is None else str(spec.get("originSlot")),
        "drawCount": draw_count,
        "seed": int(spec.get("seed", stable_seed(team_game, ROTATION_VERSION))) if spec.get("seed") is not None else None,
        "regulationMinutes": regulation,
        "otMinutesPerPeriod": ot_per_period,
        "ot": ot,
        "otProbabilities": ot_probabilities,
        "otSource": ot_source,
        "players": players,
        "residual": residual,
        "competitionGroups": groups,
    }


# ---------------------------------------------------------------------------
# Team scenario sampler


def _ot_support_bounds(norm: Mapping[str, Any]) -> tuple[int, int]:
    """Minimum and maximum supported OT periods for static feasibility checks."""
    if norm["ot"] is not None:
        return int(norm["ot"].min()), int(norm["ot"].max())
    support = [index for index, probability in enumerate(norm["otProbabilities"])
               if probability > 1e-12]
    return min(support), max(support)


def _static_feasibility(norm: Mapping[str, Any]) -> None:
    """Draw-independent feasibility checks (caps/floors across OT support)."""
    team_game = norm["teamGameId"]
    eligible = [player for player in norm["players"] if player["eligible"]]
    residual = norm["residual"]
    ot_min, ot_max = _ot_support_bounds(norm)
    for ot in range(ot_min, ot_max + 1):
        budget = budget_for_ot(ot, regulation=norm["regulationMinutes"],
                               ot_per_period=norm["otMinutesPerPeriod"])
        cap_sum = sum(player_effective_cap(player["upper"], ot) for player in eligible)
        residual_cap = budget if residual["upper"] is None else min(float(residual["upper"]), budget)
        if residual["lower"] > residual_cap + 1e-9:
            raise RotationInfeasibleError(
                REASON_FLOORS_ABOVE_BUDGET,
                "residual lower bound exceeds its feasible upper bound",
                detail={"otPeriods": ot, "residualLower": residual["lower"],
                        "residualCap": residual_cap, "budget": budget},
                team_game_id=team_game)
        cap_sum += residual_cap
        if cap_sum < budget - TEAM_TOTAL_TOLERANCE:
            raise RotationInfeasibleError(
                REASON_CAPS_BELOW_BUDGET,
                "sum of upper bounds is below the team minute budget",
                detail={"otPeriods": ot, "capSum": float(cap_sum), "budget": float(budget),
                        "shortfall": float(budget - cap_sum),
                        "playerCaps": {p["playerId"]: player_effective_cap(p["upper"], ot)
                                       for p in eligible},
                        "residualCap": float(residual_cap)},
                team_game_id=team_game)
        floor_sum = sum(player["lower"] for player in eligible) + residual["lower"]
        if floor_sum > budget + TEAM_TOTAL_TOLERANCE:
            raise RotationInfeasibleError(
                REASON_FLOORS_ABOVE_BUDGET,
                "sum of lower bounds exceeds the team minute budget",
                detail={"otPeriods": ot, "floorSum": float(floor_sum), "budget": float(budget),
                        "excess": float(floor_sum - budget)},
                team_game_id=team_game)
    for player in eligible:
        for ot in range(ot_min, ot_max + 1):
            cap = player_effective_cap(player["upper"], ot)
            if player["lower"] > cap + 1e-9:
                raise RotationInfeasibleError(
                    REASON_FLOOR_ABOVE_CAP,
                    f"player {player['playerId']} lower bound exceeds the physical per-draw cap",
                    detail={"otPeriods": ot, "lower": player["lower"], "cap": float(cap)},
                    team_game_id=team_game)


def _draw_ot(norm: Mapping[str, Any], seed: int) -> np.ndarray:
    n = norm["drawCount"]
    if norm["ot"] is not None:
        return np.asarray(norm["ot"], dtype=int)
    rng = np.random.default_rng([int(seed), 101, stable_seed(norm["teamGameId"]) & 0x7FFFFFFF])
    probabilities = np.asarray(norm["otProbabilities"], dtype=float)
    return rng.choice(len(probabilities), size=n, p=probabilities).astype(int)


def _draw_active(norm: Mapping[str, Any], seed: int) -> dict[str, np.ndarray]:
    n = norm["drawCount"]
    rng = np.random.default_rng([int(seed), 202, stable_seed(norm["teamGameId"]) & 0x7FFFFFFF])
    uniforms = rng.random((len(norm["players"]), n))
    active: dict[str, np.ndarray] = {}
    for index, player in enumerate(norm["players"]):
        if not player["eligible"]:
            active[player["playerId"]] = np.zeros(n, dtype=bool)
            continue
        probability = player["playProbability"]
        if player["lower"] > 0 or probability >= 1.0:
            values = np.ones(n, dtype=bool)
        elif probability <= 0.0:
            values = np.zeros(n, dtype=bool)
        else:
            values = uniforms[index] < probability
        active[player["playerId"]] = values
    return active


def _draw_residual_target(norm: Mapping[str, Any], seed: int,
                          ot_periods: np.ndarray) -> np.ndarray:
    residual = norm["residual"]
    n = norm["drawCount"]
    if residual["target"] is not None:
        target = residual["target"].copy()
    else:
        rng = np.random.default_rng([int(seed), 303, stable_seed(norm["teamGameId"]) & 0x7FFFFFFF])
        z = rng.standard_normal(n)
        target = residual["mean"] + residual["sd"] * z
    return target.astype(float)


def _draw_competition(norm: Mapping[str, Any], seed: int,
                      active: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = norm["drawCount"]
    boost = {player["playerId"]: np.zeros(n, dtype=float) for player in norm["players"]}
    if not norm["competitionGroups"]:
        return boost
    rng = np.random.default_rng([int(seed), 404, stable_seed(norm["teamGameId"]) & 0x7FFFFFFF])
    for group in norm["competitionGroups"]:
        members = group["players"]
        weights = np.asarray(group["weights"], dtype=float)
        uniforms = rng.random(n)
        for draw in range(n):
            active_members = [index for index, member in enumerate(members)
                              if active[member][draw]]
            if not active_members:
                continue
            member_weights = weights[active_members]
            total = float(member_weights.sum())
            if total <= 0:
                continue
            member_weights = member_weights / total
            cumulative = np.cumsum(member_weights)
            pick = int(np.searchsorted(cumulative, uniforms[draw], side="right"))
            pick = min(pick, len(active_members) - 1)
            winner = members[active_members[pick]]
            boost[winner][draw] += group["openMinutes"]
    return boost


def simulate_team_rotation(
    spec: Mapping[str, Any],
    *,
    profiles: Mapping[str, Any] | None = None,
    n: int | None = None,
    seed: int | None = None,
    keep_box_lines: bool | int = True,
    on_infeasible: str = "raise",
) -> dict:
    """Draw team scenarios and allocate feasible minutes for one team-game.

    Parameters
    ----------
    spec:
        Team-game specification (see module docstring and the fixture schema).
    profiles:
        Mapping ``playerId -> model.make_profile(...)`` used to regenerate
        coherent box lines at the feasible exposures.  A player with nonzero
        draws requires a profile; players with only zero draws may omit it.
    n / seed:
        Optional overrides of ``spec["drawCount"]`` / ``spec["seed"]``.
    keep_box_lines:
        ``True`` keeps all draws, an integer keeps the first ``k`` draws,
        ``False`` drops the lines from the result (scores are still computed).
    on_infeasible:
        ``"raise"`` (default) raises :class:`RotationInfeasibleError`;
        ``"abstain"`` returns a structured abstention result instead.
    """
    team_game_hint = None
    try:
        if not isinstance(spec, Mapping):
            raise RotationError(REASON_INVALID_SPEC, "team spec must be a mapping")
        team_game_hint = spec.get("teamGameId")
        normalized = _normalize_spec(spec, n=n, profiles=profiles)
        if seed is not None:
            normalized["seed"] = int(seed)
        base_seed = int(normalized["seed"]) if normalized["seed"] is not None else stable_seed(
            normalized["teamGameId"], ROTATION_VERSION)
        _static_feasibility(normalized)
        draw_count = normalized["drawCount"]
        ot_periods = _draw_ot(normalized, base_seed)
        active = _draw_active(normalized, base_seed)
        residual_target = _draw_residual_target(normalized, base_seed, ot_periods)
        boost = _draw_competition(normalized, base_seed, active)

        team_game = normalized["teamGameId"]
        regulation = normalized["regulationMinutes"]
        ot_per_period = normalized["otMinutesPerPeriod"]
        budgets = np.asarray([budget_for_ot(int(ot), regulation=regulation,
                                            ot_per_period=ot_per_period)
                              for ot in ot_periods], dtype=float)

        players = normalized["players"]
        residual = normalized["residual"]
        exposures = {player["playerId"]: np.zeros(draw_count, dtype=float) for player in players}
        residual_minutes = np.zeros(draw_count, dtype=float)
        projected_targets = {player["playerId"]: np.zeros(draw_count, dtype=float)
                             for player in players}
        projection_deltas = {player["playerId"]: np.zeros(draw_count, dtype=float)
                             for player in players}
        lambdas = np.zeros(draw_count, dtype=float)
        projection_info: list[dict] = []

        for draw in range(draw_count):
            ot = int(ot_periods[draw])
            budget = float(budgets[draw])
            residual_cap = budget if residual["upper"] is None else min(float(residual["upper"]), budget)
            bucket_ids: list[str] = []
            bucket_targets: list[float] = []
            bucket_lower: list[float] = []
            bucket_upper: list[float] = []
            bucket_weights: list[float] = []
            for player in players:
                pid = player["playerId"]
                if not player["eligible"]:
                    continue
                base_target = float(player["target"][draw])
                projected = base_target + float(boost[pid][draw])
                projected_targets[pid][draw] = projected
                if not active[pid][draw]:
                    continue
                cap = player_effective_cap(player["upper"], ot)
                if player["lower"] > cap + 1e-9:
                    raise RotationInfeasibleError(
                        REASON_FLOOR_ABOVE_CAP,
                        f"player {pid} lower bound exceeds the physical per-draw cap",
                        detail={"otPeriods": ot, "lower": player["lower"], "cap": float(cap)},
                        draw_index=draw, team_game_id=team_game)
                bucket_ids.append(pid)
                bucket_targets.append(projected)
                bucket_lower.append(float(player["lower"]))
                bucket_upper.append(float(cap))
                bucket_weights.append(float(player["weight"]))
            projected_residual = float(residual_target[draw])
            bucket_ids.append(residual["id"])
            bucket_targets.append(projected_residual)
            bucket_lower.append(float(residual["lower"]))
            bucket_upper.append(float(residual_cap))
            bucket_weights.append(float(residual["weight"]))
            try:
                x, info = project_exposures(
                    np.asarray(bucket_targets, dtype=float),
                    np.asarray(bucket_lower, dtype=float),
                    np.asarray(bucket_upper, dtype=float),
                    budget,
                    weights=np.asarray(bucket_weights, dtype=float),
                    team_game=team_game, draw_index=draw,
                )
            except RotationInfeasibleError as error:
                # An availability draw can retire enough cap to make a draw
                # infeasible even when the all-active static check passed.
                raise RotationInfeasibleError(
                    error.code, error.message,
                    detail={**error.detail, "availability": {
                        pid: bool(active[pid][draw]) for pid in active}},
                    draw_index=draw, team_game_id=team_game) from None
            lambdas[draw] = info["lambda"]
            projection_info.append(info)
            for bucket_id, value in zip(bucket_ids, x):
                if bucket_id == residual["id"]:
                    residual_minutes[draw] = float(value)
                else:
                    exposures[bucket_id][draw] = float(value)
                    projected = projected_targets[bucket_id][draw]
                    projection_deltas[bucket_id][draw] = float(value) - projected

        # --- regenerate coherent lines at the feasible exposure -------------
        keep_count = None
        if keep_box_lines is True:
            keep_count = draw_count
        elif isinstance(keep_box_lines, (int, np.integer)) and not isinstance(keep_box_lines, bool):
            keep_count = max(0, min(int(keep_box_lines), draw_count))
        lines_by_player: dict[str, list[dict] | None] = {}
        fpts_by_player: dict[str, np.ndarray] = {}
        for player in players:
            pid = player["playerId"]
            player_exposure = exposures[pid]
            if player["officialZero"]:
                blank = [_empty_line() for _ in range(draw_count)]
                lines_by_player[pid] = blank[:keep_count] if keep_count is not None else None
                fpts_by_player[pid] = np.zeros(draw_count, dtype=float)
                continue
            lines, scores = regenerate_lines(
                player["profile"], player_exposure, player_id=pid,
                seed=stable_seed(base_seed, "regenerate", team_game),
                weights=PRIMARY_WEIGHTS)
            lines_by_player[pid] = lines[:keep_count] if keep_count is not None else None
            fpts_by_player[pid] = scores

        # --- constraint hit rates and transfer diagnostics ------------------
        tolerance = TEAM_TOTAL_TOLERANCE
        totals = residual_minutes.copy()
        for player in players:
            totals += exposures[player["playerId"]]
        total_errors = np.abs(totals - budgets)
        bounds_ok = np.ones(draw_count, dtype=bool)
        nonnegative_ok = np.ones(draw_count, dtype=bool)
        residual_ok = np.ones(draw_count, dtype=bool)
        official_zero_ok = True
        for player in players:
            pid = player["playerId"]
            values = exposures[pid]
            nonnegative_ok &= values >= -1e-9
            if player["officialZero"] or not player["eligible"]:
                official_zero_ok = official_zero_ok and bool(np.all(values == 0.0))
                bounds_ok &= values == 0.0
                continue
            for draw in range(draw_count):
                if not active[pid][draw]:
                    bounds_ok[draw] = bounds_ok[draw] and abs(values[draw]) <= 1e-9
                else:
                    cap = player_effective_cap(player["upper"], int(ot_periods[draw]))
                    bounds_ok[draw] = bounds_ok[draw] and (
                        values[draw] >= player["lower"] - BOUNDS_TOLERANCE
                        and values[draw] <= cap + BOUNDS_TOLERANCE)
        for draw in range(draw_count):
            budget = float(budgets[draw])
            residual_cap = budget if residual["upper"] is None else min(float(residual["upper"]), budget)
            residual_ok[draw] = (residual_minutes[draw] >= residual["lower"] - BOUNDS_TOLERANCE
                                 and residual_minutes[draw] <= residual_cap + BOUNDS_TOLERANCE
                                 and residual_minutes[draw] >= -1e-9)
        constraints = {
            "draws": int(draw_count),
            "teamTotalEqualsBudgetWithinToleranceRate": float(
                np.mean(total_errors <= tolerance)) if draw_count else 1.0,
            "teamTotalTolerance": tolerance,
            "teamTotalMaxAbsError": float(total_errors.max()) if draw_count else 0.0,
            "teamTotalMean": float(totals.mean()) if draw_count else 0.0,
            "budgetMean": float(budgets.mean()) if draw_count else 0.0,
            "boundsRespectedRate": float(np.mean(bounds_ok)) if draw_count else 1.0,
            "residualBoundsRespectedRate": float(np.mean(residual_ok)) if draw_count else 1.0,
            "nonnegativeRate": float(np.mean(nonnegative_ok)) if draw_count else 1.0,
            "officialZeroPlayersExactlyZero": bool(official_zero_ok),
            "residentResidualMinutesMean": float(residual_minutes.mean()) if draw_count else 0.0,
            "activePlayersMean": float(np.mean(np.sum(
                [active[p["playerId"]].astype(float) for p in players
                 if p["eligible"]], axis=0))) if draw_count and any(
                    p["eligible"] for p in players) else 0.0,
            "otPeriodsMean": float(ot_periods.mean()) if draw_count else 0.0,
        }

        player_records: list[dict] = []
        active_transfers: list[float] = []
        all_transfers: list[float] = []
        for player in players:
            pid = player["playerId"]
            target = player["target"]
            feasible = exposures[pid]
            transfer = feasible - target
            is_active = active[pid]
            eligible_active = is_active & np.asarray([player["eligible"]] * draw_count)
            active_transfer = transfer[eligible_active]
            mean_abs = float(np.mean(np.abs(transfer))) if draw_count else 0.0
            mean_abs_active = float(np.mean(np.abs(active_transfer))) if len(active_transfer) else 0.0
            record = {
                "playerId": pid,
                "playerGameKey": player["playerGameKey"],
                "status": player["status"],
                "eligible": bool(player["eligible"]),
                "officialZero": bool(player["officialZero"]),
                "absence": bool(player["absence"]),
                "playProbability": float(player["playProbability"]),
                "bounds": [float(player["lower"]), float(player["upper"])],
                "projectionWeight": float(player["weight"]),
                "competitionGroup": player["competitionGroup"],
                "active": [int(value) for value in active[pid]],
                "independentMinutes": [round(float(value), 6) for value in target],
                "projectedTarget": [round(float(value), 6) for value in projected_targets[pid]],
                "projectionDelta": [round(float(value), 6) for value in projection_deltas[pid]],
                "minutes": [round(float(value), 6) for value in feasible],
                "fpts": [round(float(value), 6) for value in fpts_by_player[pid]],
                "transfers": {
                    "meanIndependentMinutes": float(target.mean()) if draw_count else 0.0,
                    "meanFeasibleMinutes": float(feasible.mean()) if draw_count else 0.0,
                    "meanSignedTransfer": float(transfer.mean()) if draw_count else 0.0,
                    "meanAbsTransfer": mean_abs,
                    "meanAbsTransferActive": mean_abs_active,
                    "maxAbsTransfer": float(np.abs(transfer).max()) if draw_count else 0.0,
                    "availabilityZeroRate": float(np.mean(~is_active)) if draw_count else 0.0,
                    "meanProjectionDeltaActive": (
                        float(projection_deltas[pid][eligible_active].mean())
                        if len(active_transfer) else 0.0),
                    "meanAbsProjectionDeltaActive": (
                        float(np.mean(np.abs(projection_deltas[pid][eligible_active])))
                        if len(active_transfer) else 0.0),
                    "meanTargetBoost": float(boost[pid].mean()) if draw_count else 0.0,
                },
            }
            if record["officialZero"]:
                record["transfers"]["meanAbsTransfer"] = 0.0
                record["transfers"]["meanAbsTransferActive"] = 0.0
            if player["eligible"]:
                all_transfers.extend(transfer.tolist())
                active_transfers.extend(active_transfer.tolist())
            lines = lines_by_player[pid]
            if lines is not None:
                record["boxLines"] = lines
            player_records.append(record)

        official_zero_ids = [p["playerId"] for p in players if p["officialZero"]]
        result = {
            "schemaVersion": ROTATION_RESULT_SCHEMA,
            "rotationVersion": ROTATION_VERSION,
            "status": ISSUED_STATUS,
            "reason": None,
            "teamGameId": team_game,
            "season": normalized["season"],
            "gameId": normalized["gameId"],
            "team": normalized["team"],
            "opponent": normalized["opponent"],
            "targetDate": normalized["targetDate"],
            "originSlot": normalized["originSlot"],
            "drawCount": int(draw_count),
            "seed": int(base_seed),
            "teamDrawIds": [team_draw_id(team_game, draw) for draw in range(draw_count)],
            "gameDrawIds": [game_draw_id(normalized["season"], normalized["gameId"], draw)
                            for draw in range(draw_count)],
            "regulationMinutes": float(regulation),
            "otMinutesPerPeriod": float(ot_per_period),
            "otPeriods": [int(value) for value in ot_periods],
            "otSource": normalized["otSource"],
            "otProbabilities": (None if normalized["otProbabilities"] is None
                                else [float(value) for value in normalized["otProbabilities"]]),
            "budgetByDraw": [round(float(value), 6) for value in budgets],
            "budgetMean": float(budgets.mean()),
            "residual": {
                "id": residual["id"],
                "bounds": [float(residual["lower"]),
                           None if residual["upper"] is None else float(residual["upper"])],
                "weight": float(residual["weight"]),
                "mean": residual["mean"],
                "sd": residual["sd"],
                "target": [round(float(value), 6) for value in residual_target],
                "minutes": [round(float(value), 6) for value in residual_minutes],
                "transfers": {
                    "meanTarget": float(residual_target.mean()) if draw_count else 0.0,
                    "meanFeasible": float(residual_minutes.mean()) if draw_count else 0.0,
                    "meanSignedTransfer": float((residual_minutes - residual_target).mean())
                    if draw_count else 0.0,
                    "meanAbsTransfer": float(np.mean(np.abs(residual_minutes - residual_target)))
                    if draw_count else 0.0,
                },
            },
            "players": player_records,
            "competitionGroups": normalized["competitionGroups"],
            "constraints": constraints,
            "transfers": {
                "meanAbsTransfer": float(np.mean(np.abs(all_transfers))) if all_transfers else 0.0,
                "meanSignedTransfer": float(np.mean(all_transfers)) if all_transfers else 0.0,
                "maxAbsTransfer": float(np.max(np.abs(all_transfers))) if all_transfers else 0.0,
                "meanAbsTransferActive": float(np.mean(np.abs(active_transfers)))
                if active_transfers else 0.0,
                "meanSignedTransferActive": float(np.mean(active_transfers))
                if active_transfers else 0.0,
                "totalAbsTransfer": float(np.sum(np.abs(all_transfers))) if all_transfers else 0.0,
            },
            "audit": {
                "officialZeroPlayers": official_zero_ids,
                "officialZeroPolicy": "Doubtful/Out -> zero minutes and zero FPTS draws (unchanged)",
                "projectionLambdaMean": float(lambdas.mean()) if draw_count else 0.0,
                "projectionIterationsMax": int(max(
                    (info["iterations"] for info in projection_info), default=0)),
                "draws": int(draw_count),
            },
        }
        return result
    except RotationError as error:
        if on_infeasible == "abstain":
            reason = error.as_reason()
            return {
                "schemaVersion": ROTATION_RESULT_SCHEMA,
                "rotationVersion": ROTATION_VERSION,
                "status": ABSTAIN_STATUS,
                "reason": reason["code"],
                "reasonDetail": reason,
                "teamGameId": error.team_game_id or (str(team_game_hint) if team_game_hint else None),
                "drawCount": 0,
                "players": [],
            }
        raise


# ---------------------------------------------------------------------------
# Game-level OT sharing helper


def simulate_game_rotation(
    home_spec: Mapping[str, Any],
    away_spec: Mapping[str, Any],
    *,
    profiles: Mapping[str, Any] | None = None,
    ot_periods: Sequence[int] | np.ndarray | None = None,
    ot_probabilities: Sequence[float] | None = None,
    seed: int | None = None,
    draw_count: int | None = None,
    keep_box_lines: bool | int = True,
    on_infeasible: str = "raise",
) -> dict:
    """Simulate both teams of a game with a shared game-level OT draw.

    A game's overtime periods are a property of the game, so the same
    ``otPeriods`` array is passed to both team samples.  The two teams'
    player minutes remain independent given the shared OT source.  If
    ``ot_periods`` is omitted, the OT periods are drawn once from
    ``ot_probabilities`` (default: the home spec's ``otProbabilities``) with a
    game-level seed, then shared.
    """
    home = dict(home_spec)
    away = dict(away_spec)
    n = int(draw_count if draw_count is not None else home.get("drawCount", DRAW_COUNT))
    if ot_periods is not None:
        shared_ot = [int(value) for value in ot_periods]
        if len(shared_ot) != n:
            raise RotationError(REASON_INVALID_OT,
                                f"shared otPeriods must have length {n}",
                                team_game_id=str(home.get("teamGameId")))
    else:
        probabilities = ot_probabilities
        if probabilities is None:
            probabilities = home.get("otProbabilities", away.get("otProbabilities"))
        if probabilities is None:
            probabilities = [1.0, 0.0, 0.0]
        probabilities = _validate_probabilities(probabilities, "otProbabilities")
        game_key = f"{home.get('season')}|{home.get('gameId')}"
        game_seed = int(seed) if seed is not None else stable_seed(game_key, ROTATION_VERSION, "ot")
        rng = np.random.default_rng([game_seed, 101, stable_seed(game_key) & 0x7FFFFFFF])
        shared_ot = rng.choice(len(probabilities), size=n, p=probabilities).astype(int).tolist()
    home["otPeriods"] = list(shared_ot)
    away["otPeriods"] = list(shared_ot)
    home["drawCount"] = n
    away["drawCount"] = n
    result_home = simulate_team_rotation(home, profiles=profiles, n=n, keep_box_lines=keep_box_lines,
                                         on_infeasible=on_infeasible)
    result_away = simulate_team_rotation(away, profiles=profiles, n=n, keep_box_lines=keep_box_lines,
                                         on_infeasible=on_infeasible)
    shared_source = "shared_game_draw" if ot_periods is None else "explicit_shared"
    for team_result in (result_home, result_away):
        if team_result.get("status") == ISSUED_STATUS:
            team_result["otSource"] = shared_source
            team_result["sharedOtSource"] = shared_source
            team_result["gameOtPeriods"] = list(shared_ot)
            if ot_periods is None:
                team_result["otProbabilities"] = [float(value) for value in probabilities]
    return {
        "schemaVersion": "part2-task5-game-rotation-result-1",
        "status": ISSUED_STATUS,
        "drawCount": n,
        "otPeriods": list(shared_ot),
        "otSource": shared_source,
        "home": result_home,
        "away": result_away,
    }


# ---------------------------------------------------------------------------
# Realized-lineup upper-bound diagnostic helper (separate diagnostic only)


def realized_lineup_spec(
    base_spec: Mapping[str, Any],
    *,
    realized_minutes: Mapping[str, float],
    realized_ot_periods: int | None = None,
    draw_count: int | None = None,
) -> dict:
    """Build a realized-lineup spec for the separate upper-bound diagnostic.

    This is a *diagnostic* helper: it consumes the realized box score (actual
    participants, actual minutes and actual OT periods) and is never used by
    the main arms.  Each actual participant becomes an eligible player with
    bounds ``[0, 48 + 5*ot]`` and target exposure equal to their realized
    minutes, so the feasible projection reproduces the realized team total
    exactly and the regenerated lines isolate shooting/count randomness from
    lineup and rotation uncertainty.  Unmodelled participants are included so
    the residual bucket is zero in this diagnostic.

    Diagnostic-ceiling caveat: the oracle is a point mass at
    ``round(realized minutes, 6)``, so its minutes ``coverage`` (share of
    actual minutes whose 6-dp value equals the oracle draw) is a
    strict-equality/rounding artifact, not interval calibration.  Do not read
    realized-oracle minutes coverage as a calibration metric.
    """
    draw_count = int(draw_count if draw_count is not None else base_spec.get("drawCount", DRAW_COUNT))
    season = base_spec.get("season")
    game_id = base_spec.get("gameId")
    team = base_spec.get("team")
    team_game = str(base_spec.get("teamGameId") or team_game_id(season, game_id, team))
    ot = int(realized_ot_periods if realized_ot_periods is not None else 0)
    players = []
    for player_id, minutes in sorted(realized_minutes.items(), key=lambda item: str(item[0])):
        value = float(minutes)
        players.append({
            "playerId": str(player_id),
            "playerGameKey": player_game_key(season, game_id, player_id),
            "status": "realized_participant",
            "eligible": True,
            "bounds": [0.0, REGULATION_PLAYER_MAX + OT_PERIOD_PLAYER_MINUTES * ot],
            "targetMinutes": [value] * draw_count,
            "playProbability": 1.0,
        })
    spec = {
        "teamGameId": team_game,
        "season": season,
        "gameId": game_id,
        "team": team,
        "opponent": base_spec.get("opponent"),
        "targetDate": base_spec.get("targetDate"),
        "originSlot": base_spec.get("originSlot"),
        "drawCount": draw_count,
        "otPeriods": [ot] * draw_count,
        "players": players,
        "residual": {"id": f"residual|{team_game}", "bounds": [0.0, 0.0],
                     "targetMinutes": [0.0] * draw_count},
        "competitionGroups": [],
    }
    return spec


# ---------------------------------------------------------------------------
# Fixture serialization / loading


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fixture_team_game_payload(result: Mapping[str, Any]) -> dict:
    """Compact per-team-game payload for ``team-games.json`` (aligned arrays)."""
    players = []
    for player in result["players"]:
        minutes = np.asarray(player["minutes"], dtype=float)
        fpts = np.asarray(player["fpts"], dtype=float)
        independent = np.asarray(player["independentMinutes"], dtype=float)
        players.append({
            "playerId": player["playerId"],
            "playerGameKey": player["playerGameKey"],
            "season": result["season"],
            "gameId": result["gameId"],
            "team": result["team"],
            "opponent": result["opponent"],
            "targetDate": result["targetDate"],
            "originSlot": result["originSlot"],
            "status": player["status"],
            "eligible": player["eligible"],
            "officialZero": player["officialZero"],
            "absence": player["absence"],
            "playProbability": player["playProbability"],
            "bounds": player["bounds"],
            "teamDrawIds": result["teamDrawIds"],
            "gameDrawIds": result["gameDrawIds"],
            "independentMinutes": [round(float(value), 6) for value in independent],
            "minutes": [round(float(value), 6) for value in minutes],
            "fpts": [round(float(value), 6) for value in fpts],
            "asIssuedMedianMinutes": round(float(np.median(minutes)), 6),
            "asIssuedMedianFpts": round(float(np.median(fpts)), 6),
            "independentMedianMinutes": round(float(np.median(independent)), 6),
        })
    return {
        "teamGameId": result["teamGameId"],
        "season": result["season"],
        "gameId": result["gameId"],
        "team": result["team"],
        "opponent": result["opponent"],
        "targetDate": result["targetDate"],
        "originSlot": result["originSlot"],
        "drawCount": result["drawCount"],
        "seed": result["seed"],
        "teamDrawIds": result["teamDrawIds"],
        "gameDrawIds": result["gameDrawIds"],
        "otPeriods": result["otPeriods"],
        "otSource": result["otSource"],
        "otProbabilities": result["otProbabilities"],
        "budgetByDraw": result["budgetByDraw"],
        "budgetMean": result["budgetMean"],
        "regulationMinutes": result["regulationMinutes"],
        "otMinutesPerPeriod": result["otMinutesPerPeriod"],
        "residualBucket": {
            "id": result["residual"]["id"],
            "bounds": result["residual"]["bounds"],
            "weight": result["residual"]["weight"],
            "mean": result["residual"]["mean"],
            "sd": result["residual"]["sd"],
            "target": result["residual"]["target"],
            "minutes": result["residual"]["minutes"],
        },
        "players": players,
        "competitionGroups": result["competitionGroups"],
        "constraints": result["constraints"],
        "transfers": result["transfers"],
    }


def _fixture_draw_row(result: Mapping[str, Any], draw: int) -> dict:
    players = []
    for player in result["players"]:
        entry = {
            "playerId": player["playerId"],
            "minutes": player["minutes"][draw],
            "fpts": player["fpts"][draw],
        }
        lines = player.get("boxLines")
        if lines is not None and draw < len(lines):
            entry["boxLine"] = lines[draw]
        players.append(entry)
    residual = result["residual"]
    return {
        "teamDrawId": result["teamDrawIds"][draw],
        "gameDrawId": result["gameDrawIds"][draw],
        "teamGameId": result["teamGameId"],
        "season": result["season"],
        "gameId": result["gameId"],
        "team": result["team"],
        "drawIndex": int(draw),
        "otPeriods": int(result["otPeriods"][draw]),
        "budgetTotal": result["budgetByDraw"][draw],
        "residualMinutes": residual["minutes"][draw],
        "residualTarget": residual["target"][draw],
        "players": players,
    }


def compute_fixture_checksums(root: str | Path | None = None) -> dict:
    """Return SHA-256 hashes for the fixture data files plus a fixture digest."""
    root = Path(root) if root is not None else FIXTURE_ROOT
    files = {}
    for name in ("team-games.json", "draws.jsonl"):
        path = root / name
        if path.exists():
            files[name] = {"sha256": _sha256_file(path), "bytes": path.stat().st_size}
    digest = hashlib.sha256(json.dumps(
        {name: payload["sha256"] for name, payload in sorted(files.items())},
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"files": files, "fixtureDataSha256": digest}


def write_rotation_fixture(
    root: str | Path,
    team_game_results: Sequence[Mapping[str, Any]],
    *,
    audit_cases: Mapping[str, Sequence[str]] | None = None,
    audit_probes: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    fixture_id: str = FIXTURE_ID,
    fixture_version: str = FIXTURE_VERSION,
) -> dict:
    """Write a feasible-rotation fixture (``team-games.json``, ``draws.jsonl``, ...).

    ``team_game_results`` are issued results from :func:`simulate_team_rotation`
    / :func:`simulate_game_rotation` with box lines retained (or at least the
    first 8 draws for the audit/line-integrity section: the fixture writes the
    full 320-draw minutes/fpts arrays from the result and lines for every draw
    when retained).

    Serialization: per-player minutes, residual minutes and box-line ``min``
    values are written at 6 decimal places, and the fixture contains no
    wall-clock fields (deterministic bytes across rebuilds).  Each minute
    bucket contributes at most 0.5e-6 rounding error, so re-summed serialized
    team totals can deviate from ``240 + 25*OT`` by up to
    ``bucketCount * 0.5e-6`` (version 1 observed 5.0e-6 over 18 buckets and
    documented 1e-5; version 2 diagnostics derive and record
    ``constraints.serializedFixture.serializedToleranceMinutes``).  In-memory
    constraints use 1e-6 with max abs error ~1.4e-13.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    team_games = []
    draw_rows = []
    audit_summary: dict[str, Any] = {}
    for result in team_game_results:
        if result.get("status") != ISSUED_STATUS:
            raise RotationError(REASON_INVALID_SPEC,
                                "fixture requires issued team-game results",
                                team_game_id=str(result.get("teamGameId")))
        team_games.append(_fixture_team_game_payload(result))
        for draw in range(int(result["drawCount"])):
            draw_rows.append(_fixture_draw_row(result, draw))
        audit_summary[result["teamGameId"]] = {
            "constraints": result["constraints"],
            "transfers": result["transfers"],
            "teamTotalBudget": result["budgetMean"],
            "residualMean": result["residual"]["transfers"]["meanFeasible"],
            "officialZeroPlayers": result["audit"]["officialZeroPlayers"],
        }
    team_games_path = root / "team-games.json"
    team_games_path.write_text(json.dumps({
        "fixtureVersion": fixture_version,
        "fixtureId": fixture_id,
        "drawCount": int(team_games[0]["drawCount"]) if team_games else DRAW_COUNT,
        "teamGames": team_games,
    }, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    draws_path = root / "draws.jsonl"
    with open(draws_path, "w", encoding="utf-8") as handle:
        for row in draw_rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    checksums = compute_fixture_checksums(root)
    manifest = {
        "fixtureVersion": fixture_version,
        "fixtureId": fixture_id,
        "description": (
            "Part II.5 shared-team-rotation feasible-minutes fixture: 320 "
            "aligned team draws per team-game with shared teamDrawId / "
            "gameDrawId IDs, per-player feasible minute and FPTS arrays, "
            "coherent box lines in draws.jsonl, bounds, OT periods, budget, "
            "and the residual rotation bucket."),
        "drawCount": int(team_games[0]["drawCount"]) if team_games else DRAW_COUNT,
        "rotationVersion": ROTATION_VERSION,
        "primaryLeague": PRIMARY_LEAGUE,
        "scoringRevision": _primary_scoring_revision(),
        "primaryWeights": PRIMARY_WEIGHTS,
        "budgetPolicy": {
            "regulationMinutes": REGULATION_MINUTES,
            "otMinutesPerPeriod": OT_MINUTES_PER_PERIOD,
            "teamTotal": "240 + 25 * otPeriods per team draw",
            "playerCap": "min(playerUpper, 48 + 5 * otPeriods)",
            "residualBucket": "unmodelled bench/unknown minutes",
            "officialStatusPolicy": "Doubtful/Out -> zero minutes and zero FPTS draws",
        },
        "otInference": {
            "version": OT_INFERENCE_VERSION,
            "policy": OT_INFERENCE_POLICY,
            "teamSecondsPerPeriod": OT_MINUTES_PER_PERIOD * 60.0,
            "gameSecondsPerPeriod": OT_GAME_MINUTES_PER_PERIOD * 60.0,
            "teamMinutesPerPeriod": OT_MINUTES_PER_PERIOD,
            "gameMinutesPerPeriod": OT_GAME_MINUTES_PER_PERIOD,
            "unknownFallback": "0 periods",
        },
        "idPolicy": {
            "teamGameId": "season|gameId|team",
            "playerGameKey": "season|gameId|playerId",
            "teamDrawId": "teamGameId|d{drawIndex:03d} (shared by all players on the team)",
            "gameDrawId": "season|gameId|d{drawIndex:03d} (shared by both teams of the game)",
            "drawIndex": "0..319 aligned position in every player array",
        },
        "teamGameIds": [item["teamGameId"] for item in team_games],
        "playerGameKeys": [player["playerGameKey"] for item in team_games
                           for player in item["players"]],
        "auditCaseTeamGames": dict(audit_cases or {}),
        "auditProbes": sorted((audit_probes or {}).keys()),
        "files": {name: checksums["files"][name] for name in sorted(checksums["files"])},
        "fixtureDataSha256": checksums["fixtureDataSha256"],
        "metadata": dict(metadata or {}),
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    expected = {
        "fixtureId": fixture_id,
        "fixtureVersion": fixture_version,
        "drawCount": manifest["drawCount"],
        "manifestSha256": _sha256_file(manifest_path),
        "fixtureDataSha256": checksums["fixtureDataSha256"],
        "files": manifest["files"],
        "teamGameIds": manifest["teamGameIds"],
        "playerGameCount": len(manifest["playerGameKeys"]),
        "teamGameCount": len(team_games),
        "auditCaseTeamGames": dict(audit_cases or {}),
        "auditProbes": dict(audit_probes or {}),
        "teamGames": audit_summary,
    }
    expected_path = root / "expected.json"
    expected_path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    return {"manifestPath": str(manifest_path), "manifest": manifest, "expected": expected}


def _primary_scoring_revision() -> str:
    try:
        from . import prospective_contract as pc  # local import to avoid a cycle
        return str(pc.SCORING_REVISION)
    except Exception:  # pragma: no cover - defensive fallback
        return "37f110a6426b573b"


def load_rotation_fixture(
    root: str | Path | None = None,
    *,
    include_draws: bool = True,
    verify: bool = True,
) -> dict:
    """Load the feasible-rotation fixture for Part II.6 consumers.

    Returns ``{"manifest", "teamGames", "drawsByTeamGame", "expected",
    "root"}``.  With ``verify=True`` every listed file hash and the manifest
    SHA-256 are checked against the on-disk bytes.  ``drawsByTeamGame`` maps
    ``teamGameId -> list of draw rows`` (containing box lines) when
    ``include_draws`` is true.

    Serialized budget tolerance: arrays are stored at 6 decimal places, so a
    re-sum of serialized player minutes + residual minutes differs from
    ``240 + 25*OT`` by at most half a rounding unit per minute bucket
    (players + residual).  Version 1's 18-bucket fixture observed 5.0e-6 and
    documented 1e-5; version 2 diagnostics record the derived tolerance in
    ``constraints.serializedFixture.serializedToleranceMinutes``.  The
    embedded ``constraints`` fields are pre-rounding at 1e-6.
    """
    root = Path(root) if root is not None else FIXTURE_ROOT
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"rotation fixture manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify:
        for name, payload in (manifest.get("files") or {}).items():
            path = root / name
            actual = _sha256_file(path)
            if actual != payload.get("sha256"):
                raise RotationError("FIXTURE_HASH_MISMATCH",
                                    f"{name} hash mismatch: expected {payload.get('sha256')} got {actual}")
    expected_path = root / "expected.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8")) if expected_path.exists() else None
    if verify and expected is not None:
        actual_manifest = _sha256_file(manifest_path)
        if expected.get("manifestSha256") not in (None, actual_manifest):
            raise RotationError("FIXTURE_HASH_MISMATCH",
                                "manifest.json hash differs from expected.json")
    team_games_payload = json.loads((root / "team-games.json").read_text(encoding="utf-8"))
    team_games = team_games_payload["teamGames"]
    draws_by_team_game: dict[str, list[dict]] = {}
    if include_draws:
        draws_path = root / "draws.jsonl"
        if draws_path.exists():
            for line in draws_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                draws_by_team_game.setdefault(row["teamGameId"], []).append(row)
    return {
        "root": str(root),
        "manifest": manifest,
        "expected": expected,
        "teamGames": team_games,
        "drawsByTeamGame": draws_by_team_game,
    }


def player_game_draws(fixture: Mapping[str, Any], player_game_key_value: str) -> dict:
    """Return aligned draw arrays for one ``season|gameId|playerId`` from a fixture.

    The result carries ``teamDrawIds`` / ``gameDrawIds``, ``minutes``, ``fpts``,
    ``bounds`` and metadata plus (when the fixture includes draws) the coherent
    ``boxLines``; players on the same team share ``teamDrawIds`` at the same
    draw index, and both teams of a game share ``gameDrawIds`` at the same draw
    index.
    """
    for team_game in fixture["teamGames"]:
        for player in team_game["players"]:
            if player["playerGameKey"] != player_game_key_value:
                continue
            result = {
                "playerId": player["playerId"],
                "playerGameKey": player["playerGameKey"],
                "teamGameId": team_game["teamGameId"],
                "season": team_game["season"],
                "gameId": team_game["gameId"],
                "team": team_game["team"],
                "opponent": team_game["opponent"],
                "targetDate": team_game["targetDate"],
                "originSlot": team_game["originSlot"],
                "teamDrawIds": list(team_game["teamDrawIds"]),
                "gameDrawIds": list(team_game["gameDrawIds"]),
                "drawIndex": list(range(team_game["drawCount"])),
                "otPeriods": list(team_game["otPeriods"]),
                "budgetByDraw": list(team_game["budgetByDraw"]),
                "status": player["status"],
                "eligible": player["eligible"],
                "officialZero": player["officialZero"],
                "bounds": list(player["bounds"]),
                "minutes": list(player["minutes"]),
                "fpts": list(player["fpts"]),
                "independentMinutes": list(player["independentMinutes"]),
                "asIssuedMedianMinutes": player["asIssuedMedianMinutes"],
                "asIssuedMedianFpts": player["asIssuedMedianFpts"],
            }
            draws = fixture.get("drawsByTeamGame", {}).get(team_game["teamGameId"], [])
            if draws:
                box_lines = []
                for draw in draws:
                    for entry in draw["players"]:
                        if entry["playerId"] == player["playerId"]:
                            box_lines.append(entry.get("boxLine"))
                            break
                result["boxLines"] = box_lines
            return result
    raise KeyError(f"playerGameKey not found in rotation fixture: {player_game_key_value}")


def team_game_flow(result: Mapping[str, Any]) -> dict:
    """Compact per-team-game flow summary used by diagnostics and reports.

    Returns team-total and transfer statistics derived from a team rotation
    result: budget compliance, mean/min/max team minutes, independent target
    total, residual share, availability zero rate and projection transfers.
    """
    if result.get("status") != ISSUED_STATUS:
        return {"status": result.get("status"), "reason": result.get("reason")}
    players = [player for player in result["players"] if player["eligible"]]
    draw_count = int(result["drawCount"])
    independent_total = np.zeros(draw_count, dtype=float)
    feasible_total = np.zeros(draw_count, dtype=float)
    for player in players:
        independent_total += np.asarray(player["independentMinutes"], dtype=float)
        feasible_total += np.asarray(player["minutes"], dtype=float)
    budget = np.asarray(result["budgetByDraw"], dtype=float)
    residual = np.asarray(result["residual"]["minutes"], dtype=float)
    return {
        "status": ISSUED_STATUS,
        "teamGameId": result["teamGameId"],
        "draws": draw_count,
        "budgetMean": float(budget.mean()),
        "otPeriodsMean": float(np.mean(result["otPeriods"])),
        "independentModeledMean": float(independent_total.mean()),
        "feasibleModeledMean": float(feasible_total.mean()),
        "residualMean": float(residual.mean()),
        "feasiblePlusResidualMean": float((feasible_total + residual).mean()),
        "teamTotalEqualsBudgetRate": result["constraints"]["teamTotalEqualsBudgetWithinToleranceRate"],
        "boundsRespectedRate": result["constraints"]["boundsRespectedRate"],
        "meanAbsTransfer": result["transfers"]["meanAbsTransfer"],
        "meanSignedTransfer": result["transfers"]["meanSignedTransfer"],
        "meanAbsTransferActive": result["transfers"]["meanAbsTransferActive"],
    }


__all__ = [
    "ABSTAIN_STATUS", "ARCHIVED_FIXTURE_ID", "ARCHIVED_FIXTURE_VERSION",
    "AVAILABILITY_DEFAULT_STATUS_RATES", "AVAILABILITY_K_BUCKETS",
    "AVAILABILITY_RATE_VERSION", "BOUNDS_TOLERANCE", "DRAW_COUNT", "FIXTURE_ID", "FIXTURE_ROOT",
    "FIXTURE_VERSION", "ISSUED_STATUS", "MAX_OT_PERIODS", "MAX_PLAYER_MINUTES",
    "OFFICIAL_ZERO_STATUSES", "OT_GAME_MINUTES_PER_PERIOD", "OT_INFERENCE_POLICY",
    "OT_INFERENCE_VERSION", "OT_MINUTES_PER_PERIOD", "OT_PERIOD_PLAYER_MINUTES",
    "PLAY_RATE_PRIOR_APPEARANCES", "PLAY_RATE_PRIOR_GAMES", "PRIMARY_LEAGUE",
    "PRIMARY_WEIGHTS", "REASON_BOUNDS_INVERTED", "REASON_CAPS_BELOW_BUDGET",
    "REASON_DUPLICATE_PLAYER", "REASON_FLOORS_ABOVE_BUDGET", "REASON_FLOOR_ABOVE_CAP",
    "REASON_INVALID_BOUNDS", "REASON_INVALID_BUDGET", "REASON_INVALID_COMPETITION",
    "REASON_INVALID_DRAW_COUNT", "REASON_INVALID_OT", "REASON_INVALID_RESIDUAL",
    "REASON_INVALID_SPEC", "REASON_INVALID_TARGET", "REASON_MISSING_PLAYER",
    "REASON_MISSING_PROFILE", "REASON_MISSING_TEAM", "REASON_NEGATIVE_BOUNDS",
    "REASON_NEGATIVE_TARGET", "REASON_ROSTER_EMPTY", "REGULATION_MINUTES",
    "REGULATION_PLAYER_MAX", "ROTATION_RESULT_SCHEMA", "ROTATION_VERSION",
    "RotationError", "RotationInfeasibleError", "STATUS_PLAY_FACTORS",
    "QUARTER_OT_MATCH_TOLERANCE_PERIODS", "QUARTER_ROW_MINUTES_TOLERANCE",
    "QUARTER_TEAM_MINUTES_TOLERANCE", "TEAM_MINUTES_TOLERANCE",
    "appearance_bucket", "availability_play_probability", "fit_availability_rates",
    "TEAM_TOTAL_TOLERANCE", "budget_for_ot", "compute_fixture_checksums",
    "estimate_ot_probabilities", "estimate_play_probability",
    "game_draw_id", "infer_ot_periods", "is_official_zero", "load_rotation_fixture",
    "player_effective_cap", "player_game_draws", "player_game_key",
    "project_exposures", "realized_lineup_spec", "regenerate_lines",
    "simulate_game_rotation", "simulate_team_rotation", "stable_seed",
    "team_draw_id", "team_game_flow", "team_game_id", "validate_rotation_line",
    "write_rotation_fixture",
]
