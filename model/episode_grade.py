"""Role-episode grading for Part I.2.

This module is a standalone, import-safe evaluation library (standard library +
NumPy only).  It implements two related but deliberately separate endpoints:

1. **Original next-game metric** (``grade_next_game_metric``): reproduces the
   Task 2 case-level upward-revision / false-breakout rates (``+3.0`` median
   forecast minutes or ``+2.0`` mean forecast opportunities trigger; ``+4.0``
   realised minutes or ``+2.0`` realised opportunities cutoff) restricted to
   the primary 1-day lead (the H24-equivalent proxy for the retained Task 2
   origins), plus the original role-expansion/contraction early-response table
   (``+2.0`` movement criterion over forecast-index horizons 1..5).

2. **Sustained-expansion episode endpoint** (``build_alerts`` +
   ``grade_episode_alerts``): one alert per player episode and arm, defined as
   the earliest qualifying upward (or symmetric downward) revision among the
   first five eligible H24-equivalent targets after the trigger is known.  The
   pre-trigger baseline is frozen from the trigger event and never recomputed
   from post-trigger outcomes.  Realised persistence is labelled from the next
   five verified played appearances after the trigger, using the frozen
   minutes and opportunity definitions separately, censoring episodes with
   fewer than three observed appearances and reporting 3-4 game follow-ups
   separately from complete five-game follow-ups.

Post-trigger outcomes are *grading labels only*.  Nothing in the alert-building
path reads outcome labels; forecasts are immutable inputs and no label is ever
joined into a forecast.  The label revision resolver lets callers grade against
a label snapshot (``as_of``) so late or corrected finals are handled explicitly
and repeated grading of the same revision is idempotent.

Canonical field definitions
---------------------------
Case / target row (input to ``grade_next_game_metric`` and
``build_episode_targets``)::

    caseId                  canonical case identifier (required for joins)
    playerId, targetDate, origin, originDate, gameId, outcomeId, season, block
    leadOffsetDays          Task 2 lead in days (1 = H24-equivalent primary)
    isH24 / primaryLead     optional explicit H24-equivalent flag (Part I.4)
    roleDirection           "expansion" / "contraction" (or "direction")
    roleTriggerDate, roleTriggerGameId, roleTriggerTypes, roleForecastIndex
    roleChange              bool; trigger is among the last five origin-known
                            appearances (Dec role-change index rule)
    roleTrailingMinutesMean prior-5 mean minutes at the trigger (frozen)
    roleTrailingOpportunityMean prior-8 mean `fga + 0.44*fta + ast` at trigger
    trailingMinutesMean, trailingOpportunityMean, controlTrailing*Mean
    oneGameSpike, overtimeTrigger, hotShootingTrigger, teammateAbsenceOpening
    stableRole, trueRookie, earlyBucket, injuryReturn, earlyRookie
    outcomeState / state    "authoritative_played", "provisional_played",
                            "verified_dnp", "pending", "missing", ...
    actualMinutes, actualFga, actualFta, actualAst, actualFpts,
    actualOpportunities, caseWeight
    labelRevisionId, labelKnownFrom  optional label-revision provenance

Forecast row (input to both endpoints)::

    caseId, arm
    usable                  bool; alternatively present/status/forecastBasis or
                            minutesDraws/scoreDraws are classified
    minutesMedian           median forecast minutes; alternatively minutesDraws
    meanOpportunity         mean forecast `fga + 0.44*fta + ast`; alternatively
                            fgaMean/ftaMean/astMean or opportunityDraws

Episode row (input to ``build_episode_targets`` / ``build_alerts``)::

    episodeKey (or episodeId / roleEpisodeKey, or built from playerId +
        triggerDate + direction; ``role_episode_key`` documents precedence)
    eventType / cohort      "roleExpansion", "roleContraction",
                            "oneGameSpike", "overtimeTrigger",
                            "hotShootingTrigger", "teammateAbsenceOpening",
                            "stableRole"; derived from direction for role rows
    playerId, triggerDate, triggerGameId, direction, triggerTypes
    triggerVerified         default True; set False to exclude
    triggerKnownAt          optional UTC timestamp when the trigger game's
                            verified final was known (Part I.4 H24)
    trailingMinutesMean     frozen prior-5 mean minutes at the trigger
    trailingOpportunityMean frozen prior-8 mean opportunities at the trigger
    trailingFptsMean        optional frozen prior-8 mean FPTS at the trigger
    block                   optional evaluation block label for grouping
    season                  optional; only used by season-scoped follow-up

Outcome label row (input to ``build_followup_label`` /
``grade_episode_alerts``)::

    outcomeId, playerId, gameId, targetDate, season
    state / outcomeState    authoritative_played | provisional_played |
                            verified_dnp | pending | missing | ...
    minutes, opportunities (or fga/fta/ast), fpts
    labelRevisionId, labelKnownFrom  optional label-revision provenance

H24 mapping (retained Task 2 proxy)
-----------------------------------
Retained Task 2 origins are 12:00 UTC at target-1, target-3 and target-7 days.
The primary 1-day lead (``leadOffsetDays == 1``) is used as the H24-equivalent
target for the retained diagnostic.  A Part I.4 capture with origin = tipoff -
24h (+/- 30 min publication) should pass either ``isH24=True`` or
``primaryLead=True`` on target rows, or set
``EpisodePolicy(primary_lead_offset_days=1)`` with ``leadOffsetDays=1``.
Trigger knowledge for retained data uses the verified leakage rule
``triggerDate < originDate`` (``trigger_known_rule="date"``); Part I.4 H24
should pass ``triggerKnownAt`` and use ``trigger_known_rule="auto"`` (or
``"timestamp"``) so eligibility is ``origin >= triggerKnownAt``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "role-episode-grade-1"

OPPORTUNITY_FT_WEIGHT = 0.44
TRAILING_MINUTES_WINDOW = 5
TRAILING_OPPORTUNITY_WINDOW = 8
TRAILING_FPTS_WINDOW = 8

PRIMARY_LEAD_OFFSET_DAYS = 1
DEFAULT_MAX_TARGETS = 5
DEFAULT_FOLLOWUP_WINDOW = 5
DEFAULT_MIN_FOLLOWUP_OBSERVED = 3

MINUTES_FORECAST_TRIGGER = 3.0
OPPORTUNITY_FORECAST_TRIGGER = 2.0
MINUTES_REALIZED_CUTOFF = 4.0
OPPORTUNITY_REALIZED_CUTOFF = 2.0
MINUTES_EARLY_MOVEMENT = 2.0
OPPORTUNITY_EARLY_MOVEMENT = 2.0

SUSTAINED_MINUTES_DELTA = 4.0
SUSTAINED_OPPORTUNITY_MULTIPLIER = 1.15
SUSTAINED_OPPORTUNITY_DELTA = 2.0

UNAVAILABLE_TOKENS = (
    "unavailable",
    "missing",
    "error",
    "fail",
    "absent",
    "excluded",
    "none",
)
AUTHORITATIVE_STATES = frozenset(
    ("authoritative_played", "authoritative", "played_authoritative")
)
PROVISIONAL_STATES = frozenset(
    ("provisional_played", "provisional", "verified_played_provisional")
)
DNP_STATES = frozenset(("verified_dnp", "dnp", "nonappearance", "did_not_play"))
PENDING_STATES = frozenset(
    ("pending", "in_progress", "not_final", "unverified", "unverified_played")
)
MISSING_STATES = frozenset(
    ("missing", "unavailable", "absent", "outcome_record_absent", "not_found")
)

ROLE_COHORT = "roleExpansion"
CONTROL_EVENT_TYPES = (
    "oneGameSpike",
    "overtimeTrigger",
    "hotShootingTrigger",
    "teammateAbsenceOpening",
)
DEFAULT_COHORTS = (
    (ROLE_COHORT,)
    + CONTROL_EVENT_TYPES
    + ("stableRole", "allEligible")
)

# Episode metadata copied onto every alert row so an alert table is
# self-contained for grading.
EPISODE_METADATA_FIELDS = (
    "episodeKey",
    "eventType",
    "playerId",
    "triggerDate",
    "triggerGameId",
    "direction",
    "triggerTypes",
    "triggerVerified",
    "triggerKnownAt",
    "trailingMinutesMean",
    "trailingOpportunityMean",
    "trailingFptsMean",
    "block",
    "season",
    "cohorts",
    "controlFlags",
    "team",
)


class EpisodeGradeError(ValueError):
    """Base error for invalid episode-grade inputs."""


class LabelRevisionConflict(EpisodeGradeError):
    """Two label rows claim the same revision id but disagree."""


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodePolicy:
    """Frozen thresholds and eligibility rules for role-episode grading.

    ``horizon_mode`` selects the eligible-target rule for the sustained
    endpoint:

    * ``"first_targets"`` (default): the first ``max_targets`` distinct target
      dates among primary H24-equivalent cases for the episode's player whose
      origin knows the trigger and whose target date is strictly after the
      trigger.  This is the literal "first five eligible H24-equivalent targets
      after the trigger is known" rule.
    * ``"forecast_index"``: the original Dec role-change rule
      (``roleForecastIndex`` in 1..``max_targets``); used as a sensitivity
      analysis for role episodes and as a fallback for controls when the index
      is absent.

    ``trigger_known_rule``: ``"auto"`` uses ``triggerKnownAt`` + origin
    timestamp when both are present (Part I.4 H24) and falls back to the Task 2
    verified rule ``triggerDate < originDate``; ``"date"``/``"timestamp"``
    force one rule.

    ``followup_requires_authoritative``: when False (default) the next five
    **verified played** appearances include both authoritative and provisional
    played outcomes (verified participation/minutes/box score, scoring
    evidence pending).  When True only authoritative played rows count; this
    reproduces the original Task 2 episode follow-up sensitivity.
    """

    primary_lead_offset_days: int = PRIMARY_LEAD_OFFSET_DAYS
    max_targets: int = DEFAULT_MAX_TARGETS
    horizon_mode: str = "first_targets"
    minutes_forecast_trigger: float = MINUTES_FORECAST_TRIGGER
    opportunity_forecast_trigger: float = OPPORTUNITY_FORECAST_TRIGGER
    minutes_realized_cutoff: float = MINUTES_REALIZED_CUTOFF
    opportunity_realized_cutoff: float = OPPORTUNITY_REALIZED_CUTOFF
    minutes_early_movement: float = MINUTES_EARLY_MOVEMENT
    opportunity_early_movement: float = OPPORTUNITY_EARLY_MOVEMENT
    sustained_minutes_delta: float = SUSTAINED_MINUTES_DELTA
    sustained_opportunity_multiplier: float = SUSTAINED_OPPORTUNITY_MULTIPLIER
    sustained_opportunity_delta: float = SUSTAINED_OPPORTUNITY_DELTA
    followup_window: int = DEFAULT_FOLLOWUP_WINDOW
    min_followup_observed: int = DEFAULT_MIN_FOLLOWUP_OBSERVED
    followup_requires_authoritative: bool = False
    followup_season_scope: str = "any"
    fpts_sustain_min_delta: float | None = None
    trigger_known_rule: str = "auto"
    label_as_of: str | None = None
    require_trigger_verified: bool = True

    def __post_init__(self) -> None:
        if self.horizon_mode not in ("first_targets", "forecast_index"):
            raise EpisodeGradeError(
                f"unsupported horizon_mode: {self.horizon_mode!r}"
            )
        if self.trigger_known_rule not in ("auto", "date", "timestamp"):
            raise EpisodeGradeError(
                f"unsupported trigger_known_rule: {self.trigger_known_rule!r}"
            )
        if self.followup_season_scope not in ("any", "target_season"):
            raise EpisodeGradeError(
                f"unsupported followup_season_scope: {self.followup_season_scope!r}"
            )
        if self.max_targets < 1:
            raise EpisodeGradeError("max_targets must be >= 1")
        if self.followup_window < 1:
            raise EpisodeGradeError("followup_window must be >= 1")
        if self.min_followup_observed < 1 or self.min_followup_observed > self.followup_window:
            raise EpisodeGradeError(
                "min_followup_observed must be in 1..followup_window"
            )

    def with_overrides(self, **changes: Any) -> "EpisodePolicy":
        return replace(self, **changes)


DEFAULT_POLICY = EpisodePolicy()


def policy_dict(policy: EpisodePolicy | None = None) -> dict[str, Any]:
    return asdict(policy or DEFAULT_POLICY)


# ---------------------------------------------------------------------------
# Small parsing / math helpers
# ---------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    if value is None or isinstance(value, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _first(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _first_finite(row: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in row:
            value = _as_float(row[key])
            if value is not None:
                return value
    return None


def _first_text(row: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return ""


def _truthy(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    text = str(value).strip().casefold()
    return text in ("true", "1", "yes", "y", "t")


def parse_date(value: Any) -> date | None:
    """Parse a date / timestamp-like value into a UTC calendar ``date``."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def parse_datetime(value: Any) -> datetime | None:
    """Parse an ISO timestamp / date into a timezone-aware UTC datetime."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            day = parse_date(text)
            if day is None:
                return None
            parsed = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _date_text(value: Any) -> str:
    parsed = parse_date(value)
    return parsed.isoformat() if parsed is not None else ""


def _json_float(value: Any) -> float | None:
    number = _as_float(value)
    return number


def _mean(values: Sequence[float]) -> float | None:
    values = [float(v) for v in values if _finite(v)]
    return sum(values) / len(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    clean = sorted(float(v) for v in values if _finite(v))
    if not clean:
        return None
    middle = len(clean) // 2
    if len(clean) % 2:
        return clean[middle]
    return (clean[middle - 1] + clean[middle]) / 2.0


def _quantile(values: Sequence[float], q: float) -> float | None:
    clean = sorted(float(v) for v in values if _finite(v))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    position = (len(clean) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return clean[lower]
    weight = position - lower
    return clean[lower] * (1.0 - weight) + clean[upper] * weight


def _describe(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if _finite(v)]
    if not clean:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(clean),
        "mean": sum(clean) / len(clean),
        "median": _median(clean),
        "p25": _quantile(clean, 0.25),
        "p75": _quantile(clean, 0.75),
        "min": min(clean),
        "max": max(clean),
    }


# ---------------------------------------------------------------------------
# Episode keys, trigger metadata, channels
# ---------------------------------------------------------------------------


def role_direction(row: Mapping[str, Any]) -> str:
    """Normalise ``roleDirection`` / ``direction`` to expansion/contraction."""
    value = str(
        _first(row, "roleDirection", "direction", "role_direction") or ""
    ).strip().casefold()
    if value in ("expansion", "expand", "expanded", "up") or "expan" in value:
        return "expansion"
    if value in ("contraction", "contract", "contracted", "down") or "contract" in value:
        return "contraction"
    return ""


def role_trigger_types(row: Mapping[str, Any]) -> list[str]:
    """Return normalised trigger type strings from a case/episode row."""
    raw = _first(row, "roleTriggerTypes", "triggerTypes", "roleTriggerType", "triggerType")
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                import json

                parsed = json.loads(text)
                if isinstance(parsed, list):
                    raw = parsed
                else:
                    raw = [text]
            except Exception:
                raw = [text]
        else:
            raw = [text]
    if not isinstance(raw, (list, tuple, set)):
        return []
    return [str(item).strip().casefold() for item in raw if item is not None and str(item).strip()]


def role_channels_for_types(
    types: Sequence[str] | None, direction: str | None
) -> list[str] | None:
    """Trigger channels for a role event (minutes vs opportunity).

    Returns ``None`` when no trigger types are available so callers fall back
    to both channels.  For expansion only up-triggers count and for contraction
    only down-triggers count; ``starter_change`` maps to the minutes channel.
    """
    if not types:
        return None
    minute = False
    opportunity = False
    for raw in types:
        text = str(raw).casefold()
        is_up = "up" in text or "expan" in text
        is_down = "down" in text or "contract" in text
        if direction == "expansion" and not is_up and is_down:
            continue
        if direction == "contraction" and not is_down and is_up:
            continue
        if "opportunity" in text:
            opportunity = True
        elif "minute" in text or "starter" in text:
            minute = True
        elif is_up or is_down:
            minute = True
    channels: list[str] = []
    if minute:
        channels.append("minutes")
    if opportunity:
        channels.append("opportunity")
    return channels or None


def role_episode_key(
    row: Mapping[str, Any],
    *,
    include_trigger_game: bool = False,
    prefer_explicit: bool = True,
) -> str:
    """Stable episode key for a case / episode row.

    Precedence when ``prefer_explicit`` is True: ``episodeKey``,
    ``roleEpisodeKey``, ``roleEpisodeId``, ``episodeId``.  The retained Task 2
    case labels carry ``roleEpisodeKey = player|triggerDate|direction`` (the
    original grade-script fallback), while the case manifest carries
    ``episodeId = role|player|triggerDate|triggerGameId``; explicit keys are
    therefore honoured first so both representations round-trip.

    Fallback construction: ``playerId|triggerDate|direction`` (or
    ``playerId|triggerDate`` when direction is empty).  With
    ``include_trigger_game=True`` the trigger game id is inserted after the
    trigger date: ``playerId|triggerDate|triggerGameId|direction``.
    Recommended for Part I.4 callers that build episodes from trigger events.
    """
    if prefer_explicit:
        for field in ("episodeKey", "roleEpisodeKey", "roleEpisodeId", "episodeId"):
            value = row.get(field)
            if value is not None and str(value).strip() != "":
                return str(value).strip()
    player = _first_text(row, "playerId", "player", "player_id")
    trigger = _date_text(_first(row, "triggerDate", "roleTriggerDate", "trigger_date"))
    direction = role_direction(row)
    game = _first_text(row, "triggerGameId", "roleTriggerGameId", "trigger_game_id")
    parts = [player, trigger]
    if include_trigger_game and game:
        parts.append(game)
    if direction:
        parts.append(direction)
    return "|".join(parts)


def episode_event_type(episode: Mapping[str, Any]) -> str:
    """Resolve event type: explicit ``eventType``/``cohort`` or direction."""
    explicit = _first_text(episode, "eventType", "event_type", "cohort")
    if explicit:
        return explicit
    direction = role_direction(episode)
    if direction == "contraction":
        return "roleContraction"
    if direction == "expansion":
        return ROLE_COHORT
    return "roleExpansion"


def _episode_baselines(episode: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    """Frozen pre-trigger baselines carried by an episode record."""
    minutes = _first_finite(
        episode,
        "trailingMinutesMean",
        "trailing_minutes_mean",
        "baselineMinutesMean",
        "roleTrailingMinutesMean",
    )
    opportunity = _first_finite(
        episode,
        "trailingOpportunityMean",
        "trailing_opportunity_mean",
        "baselineOpportunityMean",
        "roleTrailingOpportunityMean",
    )
    fpts = _first_finite(
        episode,
        "trailingFptsMean",
        "trailing_fpts_mean",
        "baselineFptsMean",
    )
    return minutes, opportunity, fpts


# ---------------------------------------------------------------------------
# Forecast summary and usability
# ---------------------------------------------------------------------------


def classify_forecast_row(
    present: Any,
    valid_draws: Any,
    status: Any = None,
    basis: Any = None,
) -> dict[str, Any]:
    """Classify a forecast row as usable / fallback / unavailable.

    Mirrors the frozen Task 2 rule: usable iff present, finite draws, and the
    combined status/basis text contains neither ``fallback`` nor an
    unavailable token.  A present row with fallback text is fallback; anything
    else (including absent rows, invalid draws or explicit unavailable/error
    text) is unavailable.
    """
    text = f"{status or ''} {basis or ''}".casefold()
    fallback = "fallback" in text
    unavailable = any(token in text for token in UNAVAILABLE_TOKENS)
    is_present = bool(present)
    draws_ok = bool(valid_draws)
    if is_present and draws_ok and not fallback and not unavailable:
        bucket = "usable"
    elif fallback and (is_present or draws_ok) and not unavailable:
        bucket = "fallback"
    else:
        bucket = "unavailable"
    return {
        "usable": bucket == "usable",
        "fallback": bucket == "fallback",
        "unavailable": bucket != "usable" and bucket != "fallback",
        "status": status,
        "basis": basis,
    }


def _draws_valid(row: Mapping[str, Any]) -> bool:
    for key in ("minutesDraws", "scoreDraws", "minutes_draws", "score_draws"):
        values = row.get(key)
        if values is None:
            continue
        try:
            array = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError):
            return False
        if array.size == 0 or not np.all(np.isfinite(array)):
            return False
    return True


def forecast_summary(row: Mapping[str, Any]) -> dict[str, Any]:
    """Extract ``(usable, minutesMedian, meanOpportunity)`` from a forecast row.

    Summary fields (``minutesMedian``, ``meanOpportunity``) are used when
    present, which is the normal path for retained Task 2 npz arrays and for
    compact Part I.4 capture records.  Raw draw arrays are accepted as a
    convenience: median for minutes draws, mean for opportunity draws or
    ``fgaMean + 0.44*ftaMean + astMean``.
    """
    explicit_usable = row.get("usable")
    if explicit_usable is not None and "usable" in row:
        usable = bool(explicit_usable)
        if usable:
            # Explicit usable still respects finite summary values; draws are
            # validated when present.
            usable = _draws_valid(row)
    else:
        present = row.get("present", row.get("forecastPresent", True))
        status = _first(row, "status", "forecastStatus")
        basis = _first(row, "forecastBasis", "basis")
        valid = _draws_valid(row)
        usable = classify_forecast_row(present, valid, status, basis)["usable"]

    minutes = _first_finite(row, "minutesMedian", "medianMinutes", "forecastMinutesMedian")
    if minutes is None:
        draws = row.get("minutesDraws", row.get("minutes_draws"))
        if draws is not None:
            array = np.asarray(draws, dtype=np.float64)
            if array.size and np.all(np.isfinite(array)):
                minutes = float(np.median(array))
        elif "minutes" in row and _finite(row.get("minutes")):
            minutes = float(row["minutes"])

    opportunity = _first_finite(
        row,
        "meanOpportunity",
        "opportunityMean",
        "mean_opportunity",
        "expectedOpportunity",
    )
    if opportunity is None:
        fga = _first_finite(row, "fgaMean", "meanFga")
        fta = _first_finite(row, "ftaMean", "meanFta")
        ast = _first_finite(row, "astMean", "meanAst")
        if fga is not None and fta is not None and ast is not None:
            opportunity = fga + OPPORTUNITY_FT_WEIGHT * fta + ast
        else:
            draws = row.get("opportunityDraws", row.get("opportunity_draws"))
            if draws is not None:
                array = np.asarray(draws, dtype=np.float64)
                if array.size and np.all(np.isfinite(array)):
                    opportunity = float(array.mean())
    if not usable:
        minutes = None
        opportunity = None
    return {
        "usable": bool(usable),
        "minutesMedian": minutes,
        "meanOpportunity": opportunity,
    }


def _forecast_case_id(row: Mapping[str, Any]) -> str:
    return _first_text(row, "caseId", "case_id", "id")


def _normalize_forecasts(
    forecasts: Any,
    arms: Sequence[str] | None = None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[str], dict[str, Any]]:
    """Normalise supported forecast containers into ``(arm, caseId)`` lookups.

    Accepted containers:

    * sequence of dict rows, each with ``arm`` and ``caseId``;
    * mapping ``arm -> {caseId: row}``;
    * mapping ``arm -> sequence[row]`` (each row with ``caseId``).
    """
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    seen_arms: set[str] = set()
    duplicates_identical = 0
    duplicates_conflicting = 0
    unmatched_rows = 0

    def add(arm: str, case_id: str, row: Mapping[str, Any]) -> None:
        nonlocal duplicates_identical, duplicates_conflicting
        summary = forecast_summary(row)
        key = (arm, case_id)
        if key in lookup:
            existing = lookup[key]
            if (
                existing["usable"] == summary["usable"]
                and _same_number(existing["minutesMedian"], summary["minutesMedian"])
                and _same_number(existing["meanOpportunity"], summary["meanOpportunity"])
            ):
                duplicates_identical += 1
                return
            duplicates_conflicting += 1
            if not summary["usable"] and existing["usable"]:
                return
        lookup[key] = summary

    if isinstance(forecasts, Mapping):
        for arm, payload in forecasts.items():
            arm_text = str(arm)
            seen_arms.add(arm_text)
            if isinstance(payload, Mapping):
                for case_id, row in payload.items():
                    if not isinstance(row, Mapping):
                        continue
                    add(arm_text, str(case_id), row)
            else:
                for row in payload:
                    if not isinstance(row, Mapping):
                        continue
                    case_id = _forecast_case_id(row)
                    if not case_id:
                        unmatched_rows += 1
                        continue
                    add(arm_text, case_id, row)
    else:
        for row in forecasts or ():
            if not isinstance(row, Mapping):
                continue
            arm = _first_text(row, "arm", "armId", "forecastArm")
            case_id = _forecast_case_id(row)
            if not arm or not case_id:
                unmatched_rows += 1
                continue
            seen_arms.add(arm)
            add(arm, case_id, row)

    arm_list = list(arms) if arms is not None else sorted(seen_arms)
    provenance = {
        "arms": arm_list,
        "duplicateIdenticalRows": duplicates_identical,
        "duplicateConflictingRows": duplicates_conflicting,
        "unkeyedRows": unmatched_rows,
    }
    return lookup, arm_list, provenance


def _same_number(first: float | None, second: float | None) -> bool:
    if first is None or second is None:
        return first is None and second is None
    return abs(first - second) <= 1e-9


# ---------------------------------------------------------------------------
# Label revision resolution and follow-up labelling
# ---------------------------------------------------------------------------


def _row_key(row: Mapping[str, Any], key_field: str | None) -> str:
    if key_field:
        value = row.get(key_field)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    for field in ("caseId", "outcomeId"):
        value = row.get(field)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    player = _first_text(row, "playerId", "player")
    target = _date_text(_first(row, "targetDate", "date"))
    game = _first_text(row, "gameId", "game")
    return f"{player}|{target}|{game}"


def _row_revision(row: Mapping[str, Any], fields: Sequence[str]) -> str:
    for field in fields:
        value = row.get(field)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return ""


def _row_known_from(row: Mapping[str, Any], fields: Sequence[str]) -> datetime | None:
    for field in fields:
        if field in row and row[field] is not None:
            parsed = parse_datetime(row[field])
            if parsed is not None:
                return parsed
    return None


def _row_payload(row: Mapping[str, Any]) -> str:
    """Stable content fingerprint used to detect identical duplicate rows."""
    items = []
    for key in sorted(row):
        if key.startswith("_"):
            continue
        value = row[key]
        if isinstance(value, (list, tuple, dict, set)):
            try:
                import json

                value = json.dumps(value, sort_keys=True, default=str)
            except Exception:
                value = str(value)
        items.append((str(key), value))
    return repr(items)


def resolve_label_revisions(
    rows: Iterable[Mapping[str, Any]],
    *,
    as_of: Any = None,
    key_field: str | None = None,
    revision_fields: Sequence[str] = (
        "labelRevisionId",
        "revisionId",
        "outcomeRevisionId",
        "outcomeVersion",
    ),
    known_from_fields: Sequence[str] = (
        "labelKnownFrom",
        "revisionKnownFrom",
        "knownFrom",
    ),
) -> dict[str, Any]:
    """Resolve late or corrected label rows to one effective row per key.

    * Rows are grouped by ``key_field`` (default: ``caseId`` when present, else
      ``outcomeId``, else player|target|game).
    * A revision id comes from the first non-empty of ``revision_fields``.
    * ``as_of`` filters out revisions whose known-from timestamp is later than
      the snapshot (rows without a timestamp are treated as always known).
      Remaining revisions are ordered by ``(known_from, input order)``; the
      latest wins, so a corrected final supersedes the earlier provisional row
      while the earlier row remains in the input for audit.
    * Rows with the same key and same explicit revision id are collapsed when
      identical; conflicting payloads for the same explicit revision id raise
      :class:`LabelRevisionConflict`.  Rows without any explicit revision id
      that disagree are treated as successive revisions ordered by their
      known-from timestamp / input order.
    * The chosen rows are shallow copies tagged with ``_effectiveRevisionId``
      and ``_effectiveKnownFrom``; provenance is returned separately.
    """
    as_of_dt = parse_datetime(as_of) if as_of is not None else None
    materialised = [dict(row) for row in rows if isinstance(row, Mapping)]
    provenance = {
        "inputRows": len(materialised),
        "asOf": as_of_dt.isoformat() if as_of_dt is not None else None,
        "uniqueKeys": 0,
        "chosenRevisions": 0,
        "supersededRevisions": 0,
        "duplicateRowsCollapsed": 0,
        "notYetKnownKeys": 0,
        "conflictingDuplicateRows": 0,
        "effectiveRevisionIds": {},
    }
    grouped: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(materialised):
        grouped[_row_key(row, key_field)].append((index, row))

    chosen: list[dict[str, Any]] = []
    for key in sorted(grouped):
        candidates = []
        for index, row in grouped[key]:
            rev = _row_revision(row, revision_fields)
            known = _row_known_from(row, known_from_fields)
            candidates.append(
                {
                    "index": index,
                    "row": row,
                    "revisionId": rev,
                    "knownFrom": known,
                    "payload": _row_payload(row),
                }
            )
        if as_of_dt is not None:
            known_candidates = [
                c for c in candidates if c["knownFrom"] is None or c["knownFrom"] <= as_of_dt
            ]
            not_yet = len(candidates) - len(known_candidates)
            if not known_candidates:
                provenance["notYetKnownKeys"] += 1
                continue
            candidates = known_candidates
        else:
            not_yet = 0
        # Collapse identical duplicate rows first (regardless of revision id).
        deduped: list[dict[str, Any]] = []
        payload_seen: dict[tuple[str, str], dict[str, Any]] = {}
        for candidate in candidates:
            explicit = bool(candidate["revisionId"])
            id_key = candidate["revisionId"] if explicit else ""
            signature = (id_key, candidate["payload"])
            existing = payload_seen.get(signature)
            if existing is not None and explicit:
                # Identical explicit-revision duplicate: collapse.
                provenance["duplicateRowsCollapsed"] += 1
                continue
            payload_seen[signature] = candidate
            deduped.append(candidate)
        # Detect conflicting payloads sharing an explicit revision id.
        by_revision: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for candidate in deduped:
            if candidate["revisionId"]:
                by_revision[candidate["revisionId"]].append(candidate)
        for rev_id, items in by_revision.items():
            payloads = {item["payload"] for item in items}
            if len(payloads) > 1:
                provenance["conflictingDuplicateRows"] += 1
                raise LabelRevisionConflict(
                    f"label key {key!r} has conflicting rows for revision {rev_id!r}"
                )
        # Assign implicit revisions to rows without an explicit id when they
        # disagree, ordered by (known_from, input order).
        no_id = [c for c in deduped if not c["revisionId"]]
        if no_id:
            no_id_payloads = {c["payload"] for c in no_id}
            for position, candidate in enumerate(
                sorted(no_id, key=lambda c: (c["knownFrom"] or datetime.min.replace(tzinfo=timezone.utc), c["index"]))
            ):
                if len(no_id_payloads) > 1:
                    candidate["revisionId"] = f"implicit-{position}"
                else:
                    candidate["revisionId"] = "base"
        # Collapse identical implicit revisions too (same content/order).
        final_candidates: list[dict[str, Any]] = []
        seen_implicit: set[tuple[str, str]] = set()
        for candidate in deduped:
            if candidate["revisionId"].startswith("implicit-") or candidate["revisionId"] == "base":
                signature = (candidate["revisionId"], candidate["payload"])
                # Implicit ids were assigned by position, so identical payloads
                # may carry different ids; collapse by payload family.
                if candidate["payload"] in {p for _, p in seen_implicit}:
                    provenance["duplicateRowsCollapsed"] += 1
                    continue
                seen_implicit.add(signature)
            final_candidates.append(candidate)
        # Select the latest revision: known_from, then input order.
        selected = max(
            final_candidates,
            key=lambda c: (
                c["knownFrom"] or datetime.min.replace(tzinfo=timezone.utc),
                c["index"],
            ),
        )
        provenance["uniqueKeys"] += 1
        provenance["chosenRevisions"] += 1
        provenance["supersededRevisions"] += max(0, len(final_candidates) - 1) + not_yet
        out_row = dict(selected["row"])
        out_row["_effectiveRevisionId"] = selected["revisionId"]
        out_row["_effectiveKnownFrom"] = (
            selected["knownFrom"].isoformat() if selected["knownFrom"] is not None else None
        )
        chosen.append(out_row)
        provenance["effectiveRevisionIds"][key] = selected["revisionId"]
    return {"rows": chosen, "provenance": provenance}


def _normalise_state(row: Mapping[str, Any]) -> str:
    text = _first_text(row, "outcomeState", "state", "resultState", "outcome_state").casefold()
    return text


def _classify_outcome(row: Mapping[str, Any]) -> str:
    """Return one of authoritative / provisional / dnp / pending / missing."""
    text = _normalise_state(row)
    if text in AUTHORITATIVE_STATES:
        return "authoritative"
    if text in PROVISIONAL_STATES:
        return "provisional"
    if text in DNP_STATES:
        return "dnp"
    if text in PENDING_STATES:
        return "pending"
    if text in MISSING_STATES:
        return "missing"
    if text == "verified_played":
        if _truthy(row.get("authoritative")):
            return "authoritative"
        return "provisional"
    if text in ("played", "played_authoritative"):
        return "authoritative"
    if _truthy(row.get("authoritative")) and _finite(_first(row, "minutes", "actualMinutes")):
        return "authoritative"
    return "other"


def _outcome_minutes(row: Mapping[str, Any]) -> float | None:
    return _first_finite(row, "minutes", "actualMinutes", "min")


def _outcome_opportunities(row: Mapping[str, Any]) -> float | None:
    explicit = _first_finite(
        row, "opportunities", "actualOpportunities", "actual_opportunity"
    )
    if explicit is not None:
        return explicit
    fga = _first_finite(row, "fga", "actualFga")
    fta = _first_finite(row, "fta", "actualFta")
    ast = _first_finite(row, "ast", "actualAst")
    if fga is not None and fta is not None and ast is not None:
        return fga + OPPORTUNITY_FT_WEIGHT * fta + ast
    return None


def _outcome_fpts(row: Mapping[str, Any]) -> float | None:
    return _first_finite(row, "fpts", "actualFpts", "fantasyPoints")


def _outcome_date(row: Mapping[str, Any]) -> date | None:
    return parse_date(_first(row, "targetDate", "date", "gameDate"))


def _outcome_game_id(row: Mapping[str, Any]) -> str:
    return _first_text(row, "gameId", "game", "game_id")


def _outcome_id(row: Mapping[str, Any], fallback_index: int = 0) -> str:
    return _first_text(row, "outcomeId", "outcome_id", "caseId") or f"row-{fallback_index}"


def _outcome_player(row: Mapping[str, Any]) -> str:
    return _first_text(row, "playerId", "player", "player_id")


def _outcome_state_bucket(row: Mapping[str, Any]) -> str:
    return _classify_outcome(row)


def freeze_trailing_baseline(
    rows: Iterable[Mapping[str, Any]],
    *,
    trigger_date: Any = None,
    trigger_game_id: Any = None,
    season: Any = None,
    policy: EpisodePolicy | None = None,
) -> dict[str, Any]:
    """Freeze pre-trigger baselines from origin-known played rows only.

    Defines the frozen baseline exactly as the Task 2 trigger event did:

    * ``trailingMinutesMean``: mean of the prior-5 played rows' minutes
      (requires 5 rows before the trigger);
    * ``trailingOpportunityMean``: mean of the prior-8 played rows'
      ``fga + 0.44*fta + ast`` (requires 8 rows, each with a usable opportunity
      count and positive minutes);
    * ``trailingFptsMean``: mean of the prior-8 played rows' FPTS (requires 8
      rows with finite FPTS); optional and not used by the binary sustained
      criterion unless a threshold is configured.

    ``rows`` must contain only played appearances (DNPs ignored); rows on or
    after the trigger date are excluded (or, when ``trigger_game_id`` is given,
    the trigger game itself and anything later).  Post-trigger outcomes must
    never be passed here; the diagnostic verifies the frozen baselines against
    the Task 2 trigger baselines.
    """
    trigger_day = parse_date(trigger_date) if trigger_date is not None else None
    trigger_game = str(trigger_game_id).strip() if trigger_game_id is not None else ""
    prepared: list[dict[str, Any]] = []
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        day = _outcome_date(row)
        if day is None:
            continue
        if trigger_day is not None:
            if day > trigger_day:
                continue
            if day == trigger_day and trigger_game:
                game = _outcome_game_id(row)
                if game and game >= trigger_game:
                    continue
        if season not in (None, ""):
            row_season = str(row.get("season") or "")
            if row_season and row_season != str(season):
                continue
        minutes = _outcome_minutes(row)
        if minutes is None or minutes <= 0:
            continue
        prepared.append(
            {
                "date": day,
                "gameId": _outcome_game_id(row),
                "minutes": float(minutes),
                "opportunity": _outcome_opportunities(row),
                "fpts": _outcome_fpts(row),
            }
        )
    prepared.sort(key=lambda item: (item["date"], item["gameId"]))
    if not prepared:
        return {
            "trailingMinutesMean": None,
            "trailingOpportunityMean": None,
            "trailingFptsMean": None,
            "priorPlayedRows": 0,
        }
    if trigger_day is not None and trigger_game:
        # Exclude any remaining same-day games sorted at or after the trigger.
        prepared = [
            item
            for item in prepared
            if not (item["date"] == trigger_day and item["gameId"] and item["gameId"] >= trigger_game)
        ]
    minutes_values = [item["minutes"] for item in prepared[-TRAILING_MINUTES_WINDOW:]]
    minutes_mean = (
        sum(minutes_values) / len(minutes_values)
        if len(prepared) >= TRAILING_MINUTES_WINDOW
        else None
    )
    opportunity_mean = None
    if len(prepared) >= TRAILING_OPPORTUNITY_WINDOW:
        window = prepared[-TRAILING_OPPORTUNITY_WINDOW:]
        if all(
            item["opportunity"] is not None
            and _finite(item["opportunity"])
            and item["minutes"] > 0
            for item in window
        ):
            values = [float(item["opportunity"]) for item in window]
            opportunity_mean = sum(values) / len(values)
    fpts_mean = None
    if len(prepared) >= TRAILING_FPTS_WINDOW:
        window = prepared[-TRAILING_FPTS_WINDOW:]
        if all(item["fpts"] is not None and _finite(item["fpts"]) for item in window):
            values = [float(item["fpts"]) for item in window]
            fpts_mean = sum(values) / len(values)
    return {
        "trailingMinutesMean": minutes_mean,
        "trailingOpportunityMean": opportunity_mean,
        "trailingFptsMean": fpts_mean,
        "priorPlayedRows": len(prepared),
    }


def _build_outcome_player_index(
    outcomes: Iterable[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for position, row in enumerate(outcomes):
        if not isinstance(row, Mapping):
            continue
        player = _outcome_player(row)
        if not player:
            continue
        day = _outcome_date(row)
        if day is None:
            continue
        index[player].append(
            {
                "row": dict(row),
                "date": day,
                "outcomeId": _outcome_id(row, position),
                "gameId": _outcome_game_id(row),
            }
        )
    for player, items in index.items():
        items.sort(key=lambda item: (item["date"], item["gameId"], item["outcomeId"]))
    return dict(index)


def build_followup_label(
    episode: Mapping[str, Any],
    outcomes: Iterable[Mapping[str, Any]] | Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    policy: EpisodePolicy | None = None,
) -> dict[str, Any]:
    """Label realised persistence for one episode from post-trigger outcomes.

    The follow-up window is the next ``followup_window`` (default five)
    **verified played appearances** strictly after the trigger date, scanned in
    chronological order.  DNP rows are skipped and counted; pending and missing
    rows are skipped and counted; only played rows with verified minutes are
    observed.  By default provisional played rows (verified participation,
    scoring evidence pending) count as observed; set
    ``followup_requires_authoritative=True`` for the original Task 2
    authoritative-only sensitivity.

    Persistence is evaluated against the frozen episode baseline on the two
    channels separately:

    * minutes: mean follow-up minutes >= trailing minutes + 4.0 (expansion) or
      <= trailing minutes - 4.0 (contraction);
    * opportunity: mean follow-up opportunities >= trailing opportunities *
      1.15 or <= trailing / 1.15 (relative, the Task 2 episode definition),
      and separately >= trailing + 2.0 / <= trailing - 2.0 (absolute);
    * FPTS: descriptive mean and delta; binary only when
      ``fpts_sustain_min_delta`` is configured.

    The primary ``sustained`` label is the conjunction of the available channel
    criteria (matching the frozen Task 2 episode-overreaction definition);
    ``sustainedEither`` is the OR sensitivity.  Episodes with fewer than
    ``min_followup_observed`` (3) observed appearances are censored: their
    sustained label is ``None`` and they are excluded from false-alert and
    missed-change rates.  Episodes with 3-4 observations are marked
    ``partial``; 5 observations are ``complete``.
    """
    policy = policy or DEFAULT_POLICY
    direction = role_direction(episode) or "expansion"
    trigger_day = parse_date(_first(episode, "triggerDate", "trigger_date"))
    player = _first_text(episode, "playerId", "player", "player_id")
    trailing_minutes, trailing_opportunity, trailing_fpts = _episode_baselines(episode)
    season_scope = policy.followup_season_scope
    episode_season = str(episode.get("season") or "")

    if isinstance(outcomes, Mapping):
        raw_rows = []
        for item in (outcomes.get(player, ()) if player else ()):
            if isinstance(item, Mapping) and isinstance(item.get("row"), Mapping):
                raw_rows.append(item["row"])
            elif isinstance(item, Mapping):
                raw_rows.append(item)
    else:
        raw_rows = [
            row
            for row in outcomes
            if isinstance(row, Mapping) and _outcome_player(row) == player
        ]
    rows = []
    for row in raw_rows:
        day = _outcome_date(row)
        if day is None:
            continue
        if episode_season and season_scope == "target_season":
            row_season = str(row.get("season") or "")
            if row_season and row_season != episode_season:
                continue
        rows.append((day, _outcome_game_id(row), _outcome_id(row), row))
    rows.sort(key=lambda item: (item[0], item[1], item[2]))

    observed: list[dict[str, Any]] = []
    counts = {
        "authoritativeObserved": 0,
        "provisionalObserved": 0,
        "dnpSkipped": 0,
        "pendingSkipped": 0,
        "missingSkipped": 0,
        "otherSkipped": 0,
        "preTriggerRows": 0,
    }
    if trigger_day is None:
        return {
            "episodeKey": role_episode_key(episode),
            "playerId": player,
            "direction": direction,
            "triggerDate": "",
            "followupObserved": 0,
            "followupComplete": False,
            "followupPartial": False,
            "followupCensored": True,
            "evaluable": False,
            "status": "missing_trigger_date",
            "followupDates": [],
            "followupOutcomeIds": [],
            "followupRevisionIds": [],
            "observedStateCounts": counts,
            "followupMeanMinutes": None,
            "followupMeanOpportunities": None,
            "followupMeanFpts": None,
            "minutesSustained": None,
            "opportunitySustained": None,
            "opportunitySustainedDelta": None,
            "fptsSustained": None,
            "sustained": None,
            "sustainedEither": None,
            "baselineMinutesFinite": trailing_minutes is not None,
            "baselineOpportunityFinite": trailing_opportunity is not None,
            "baselineFptsFinite": trailing_fpts is not None,
        }
    for day, game_id, outcome_id, row in rows:
        if day <= trigger_day:
            counts["preTriggerRows"] += 1
            continue
        bucket = _outcome_state_bucket(row)
        if bucket == "dnp":
            counts["dnpSkipped"] += 1
            continue
        if bucket == "pending":
            counts["pendingSkipped"] += 1
            continue
        if bucket == "missing":
            counts["missingSkipped"] += 1
            continue
        if bucket == "other":
            counts["otherSkipped"] += 1
            continue
        if bucket == "provisional" and policy.followup_requires_authoritative:
            counts["pendingSkipped"] += 1
            continue
        minutes = _outcome_minutes(row)
        if minutes is None or not _finite(minutes):
            # A played row without verified minutes cannot be observed.
            counts["pendingSkipped"] += 1
            continue
        opportunity = _outcome_opportunities(row)
        fpts = _outcome_fpts(row)
        observed.append(
            {
                "date": day.isoformat(),
                "gameId": game_id,
                "outcomeId": outcome_id,
                "revisionId": str(row.get("_effectiveRevisionId") or row.get("labelRevisionId") or ""),
                "state": bucket,
                "minutes": float(minutes),
                "opportunities": float(opportunity) if opportunity is not None else None,
                "fpts": float(fpts) if fpts is not None else None,
            }
        )
        if bucket == "authoritative":
            counts["authoritativeObserved"] += 1
        else:
            counts["provisionalObserved"] += 1
        if len(observed) >= policy.followup_window:
            break

    observed_count = len(observed)
    complete = observed_count >= policy.followup_window
    partial = policy.min_followup_observed <= observed_count < policy.followup_window
    censored = observed_count < policy.min_followup_observed
    evaluable = not censored
    if censored:
        status = "censored"
    elif complete:
        status = "complete"
    else:
        status = "partial"

    minutes_values = [item["minutes"] for item in observed]
    opp_values = [
        item["opportunities"] for item in observed if item["opportunities"] is not None
    ]
    fpts_values = [item["fpts"] for item in observed if item["fpts"] is not None]
    mean_minutes = _mean(minutes_values)
    mean_opportunities = (
        _mean(opp_values)
        if observed and len(opp_values) == observed_count
        else None
    )
    mean_fpts = _mean(fpts_values) if observed and len(fpts_values) == observed_count else None

    minutes_sustained = None
    opportunity_sustained = None
    opportunity_sustained_delta = None
    fpts_sustained = None
    if evaluable:
        if trailing_minutes is not None and mean_minutes is not None:
            if direction == "contraction":
                minutes_sustained = bool(
                    mean_minutes <= trailing_minutes - policy.sustained_minutes_delta
                )
            else:
                minutes_sustained = bool(
                    mean_minutes >= trailing_minutes + policy.sustained_minutes_delta
                )
        if trailing_opportunity is not None and mean_opportunities is not None:
            if direction == "contraction":
                relative_threshold = trailing_opportunity / policy.sustained_opportunity_multiplier
                delta_threshold = trailing_opportunity - policy.sustained_opportunity_delta
                opportunity_sustained = bool(mean_opportunities <= relative_threshold)
                opportunity_sustained_delta = bool(mean_opportunities <= delta_threshold)
            else:
                relative_threshold = trailing_opportunity * policy.sustained_opportunity_multiplier
                delta_threshold = trailing_opportunity + policy.sustained_opportunity_delta
                opportunity_sustained = bool(mean_opportunities >= relative_threshold)
                opportunity_sustained_delta = bool(mean_opportunities >= delta_threshold)
        if (
            policy.fpts_sustain_min_delta is not None
            and trailing_fpts is not None
            and mean_fpts is not None
        ):
            if direction == "contraction":
                fpts_sustained = bool(
                    mean_fpts <= trailing_fpts - policy.fpts_sustain_min_delta
                )
            else:
                fpts_sustained = bool(
                    mean_fpts >= trailing_fpts + policy.fpts_sustain_min_delta
                )

    channel_flags = [
        flag for flag in (minutes_sustained, opportunity_sustained) if flag is not None
    ]
    sustained = None
    sustained_either = None
    if evaluable and channel_flags:
        sustained = bool(all(channel_flags))
        sustained_either = bool(any(channel_flags))

    return {
        "episodeKey": role_episode_key(episode),
        "playerId": player,
        "direction": direction,
        "triggerDate": trigger_day.isoformat(),
        "followupObserved": observed_count,
        "followupComplete": bool(complete),
        "followupPartial": bool(partial),
        "followupCensored": bool(censored),
        "evaluable": bool(evaluable),
        "status": status,
        "followupDates": [item["date"] for item in observed],
        "followupOutcomeIds": [item["outcomeId"] for item in observed],
        "followupRevisionIds": [item["revisionId"] for item in observed],
        "observedStateCounts": counts,
        "followupMeanMinutes": mean_minutes,
        "followupMeanOpportunities": mean_opportunities,
        "followupMeanFpts": mean_fpts,
        "followupMinutesDelta": (
            mean_minutes - trailing_minutes
            if mean_minutes is not None and trailing_minutes is not None
            else None
        ),
        "followupOpportunityDelta": (
            mean_opportunities - trailing_opportunity
            if mean_opportunities is not None and trailing_opportunity is not None
            else None
        ),
        "followupFptsDelta": (
            mean_fpts - trailing_fpts
            if mean_fpts is not None and trailing_fpts is not None
            else None
        ),
        "trailingMinutesMean": trailing_minutes,
        "trailingOpportunityMean": trailing_opportunity,
        "trailingFptsMean": trailing_fpts,
        "minutesSustained": minutes_sustained,
        "opportunitySustained": opportunity_sustained,
        "opportunitySustainedDelta": opportunity_sustained_delta,
        "fptsSustained": fpts_sustained,
        "sustained": sustained,
        "sustainedEither": sustained_either,
        "baselineMinutesFinite": trailing_minutes is not None,
        "baselineOpportunityFinite": trailing_opportunity is not None,
        "baselineFptsFinite": trailing_fpts is not None,
    }


def label_followups(
    episodes: Iterable[Mapping[str, Any]],
    outcomes: Iterable[Mapping[str, Any]],
    *,
    policy: EpisodePolicy | None = None,
) -> dict[str, Any]:
    """Resolve outcome revisions and label follow-up persistence per episode.

    Returns ``{"labels": {episodeKey: label}, "resolvedOutcomes": n,
    "provenance": {...}}``.  Use this to inspect label denominators and the
    censoring distribution before grading alerts.
    """
    policy = policy or DEFAULT_POLICY
    resolution = resolve_label_revisions(outcomes, as_of=policy.label_as_of)
    resolved = resolution["rows"]
    by_player = _build_outcome_player_index(resolved)
    labels: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        key = role_episode_key(episode)
        labels[key] = build_followup_label(episode, by_player, policy=policy)
    return {
        "labels": labels,
        "resolvedOutcomes": len(resolved),
        "provenance": resolution["provenance"],
    }


# ---------------------------------------------------------------------------
# H24 target eligibility
# ---------------------------------------------------------------------------


def is_primary_lead_target(
    row: Mapping[str, Any], policy: EpisodePolicy | None = None
) -> bool:
    """True when a case/target row is the primary H24-equivalent lead.

    Explicit flags win: ``isH24``, ``h24``, ``h24Equivalent``,
    ``primaryLead``, ``primary_lead`` or ``leadWindow == "H24"``.  Otherwise
    ``leadOffsetDays`` must equal ``policy.primary_lead_offset_days`` (default
    1, the retained Task 2 H24 proxy).  Rows without any lead metadata are
    assumed to be already filtered to the primary lead.
    """
    policy = policy or DEFAULT_POLICY
    for field in ("isH24", "h24", "h24Equivalent", "primaryLead", "primary_lead"):
        if field in row and row[field] is not None:
            return _truthy(row[field])
    window = _first_text(row, "leadWindow", "lead_window").casefold()
    if window:
        return window in ("h24", "h24_equivalent", "h24-equivalent", "24h", "primary")
    lead = _first(row, "leadOffsetDays", "lead_offset_days", "leadDays")
    if lead is not None:
        value = _as_int(lead)
        return value is not None and value == policy.primary_lead_offset_days
    return True


def _target_origin_datetime(row: Mapping[str, Any]) -> datetime | None:
    return parse_datetime(
        _first(
            row,
            "origin",
            "forecastOrigin",
            "issueTime",
            "issuedAt",
            "originTimestamp",
        )
    )


def origin_knows_trigger(
    episode: Mapping[str, Any],
    target: Mapping[str, Any],
    policy: EpisodePolicy | None = None,
) -> bool:
    """True when the target origin knows the trigger game's verified result.

    The target date must be strictly after the trigger date.  Trigger
    verification may be vetoed with ``triggerVerified=False``.

    ``trigger_known_rule``:

    * ``"auto"`` (default): when both ``episode["triggerKnownAt"]`` and a
      target origin timestamp are present, require ``origin >= triggerKnownAt``
      (Part I.4 real H24); otherwise use the retained Task 2 verified rule
      ``triggerDate < originDate``.
    * ``"date"``: require ``triggerDate < originDate`` (calendar-date rule used
      by the Task 2 case manifest; the origin is 12:00 UTC on the day before
      the target).
    * ``"timestamp"``: require both timestamps and ``origin >= triggerKnownAt``.
    """
    policy = policy or DEFAULT_POLICY
    if policy.require_trigger_verified and episode.get("triggerVerified") is False:
        return False
    trigger_day = parse_date(_first(episode, "triggerDate", "trigger_date"))
    target_day = parse_date(_first(target, "targetDate", "date"))
    if trigger_day is None or target_day is None or target_day <= trigger_day:
        return False
    known_at = parse_datetime(
        _first(episode, "triggerKnownAt", "triggerResultKnownAt", "triggerFinalKnownAt")
    )
    origin_dt = _target_origin_datetime(target)
    origin_day = parse_date(
        _first(target, "originDate", "origin_date", "forecastOriginDate")
    )
    if origin_day is None and origin_dt is not None:
        origin_day = origin_dt.date()
    rule = policy.trigger_known_rule
    if rule == "timestamp":
        return bool(known_at is not None and origin_dt is not None and origin_dt >= known_at)
    if rule == "date":
        return bool(origin_day is not None and trigger_day < origin_day)
    if known_at is not None and origin_dt is not None:
        return origin_dt >= known_at
    return bool(origin_day is not None and trigger_day < origin_day)


def _target_origin_sort_key(row: Mapping[str, Any]) -> datetime:
    origin = _target_origin_datetime(row)
    if origin is not None:
        return origin
    day = parse_date(_first(row, "originDate", "origin_date", "targetDate", "date"))
    if day is not None:
        return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return datetime.min.replace(tzinfo=timezone.utc)


def _target_case_id(row: Mapping[str, Any], fallback: int = 0) -> str:
    return (
        _first_text(row, "caseId", "case_id", "forecastId", "targetCaseId")
        or f"target-{fallback}"
    )


def _target_player(row: Mapping[str, Any]) -> str:
    return _first_text(row, "playerId", "player", "player_id")


def build_episode_targets(
    episodes: Iterable[Mapping[str, Any]],
    targets: Iterable[Mapping[str, Any]],
    *,
    policy: EpisodePolicy | None = None,
) -> list[dict[str, Any]]:
    """Select the first five eligible H24-equivalent targets per episode.

    ``targets`` are candidate case rows carrying at least ``caseId``,
    ``targetDate``, and either ``playerId`` (the normal case) or an explicit
    episode key; they need not be pre-joined to an episode.  For each episode
    the eligible candidates are primary H24-equivalent targets for the same
    player whose origin knows the trigger and whose target date is strictly
    after the trigger date.  If a target row carries a playerId, matching is by
    player; playerless target rows must carry a matching explicit episode key.

    Multiple candidate rows for the same episode/target date are resolved to
    one representative: explicit ``selected``/``primaryTarget`` flags win, then
    the latest origin timestamp (the Part I.4 "latest common eligible origin in
    the slot" rule), then the lexicographically smallest case id.

    Target dates are ordered ascending and capped at ``policy.max_targets``
    (default 5).  With ``horizon_mode="forecast_index"`` the eligible set is
    additionally restricted to ``roleForecastIndex`` in
    1..``policy.max_targets`` (original Dec role-change rule), and controls
    without a forecast index fall back to the first-targets rule.
    """
    policy = policy or DEFAULT_POLICY
    episode_list = [ep for ep in episodes if isinstance(ep, Mapping)]
    target_list = [row for row in targets if isinstance(row, Mapping)]
    by_player: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    by_key: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(target_list):
        player = _target_player(row)
        if player:
            by_player[player].append((index, row))
        explicit = _target_episode_key(row)
        if explicit:
            by_key[explicit].append((index, row))

    output: list[dict[str, Any]] = []
    for episode in episode_list:
        key = role_episode_key(episode)
        event_type = episode_event_type(episode)
        player = _first_text(episode, "playerId", "player", "player_id")
        trigger_day = parse_date(_first(episode, "triggerDate", "trigger_date"))
        if trigger_day is None:
            continue
        if player:
            candidates = by_player.get(player, [])
        else:
            candidates = by_key.get(key, [])
        eligible: list[tuple[Mapping[str, Any], date]] = []
        for index, row in candidates:
            row_player = _target_player(row)
            row_key = _target_episode_key(row)
            if player and row_player:
                if row_player != player:
                    continue
            elif row_key != key:
                continue
            target_day = parse_date(_first(row, "targetDate", "date"))
            if target_day is None or target_day <= trigger_day:
                continue
            if not is_primary_lead_target(row, policy):
                continue
            if not origin_knows_trigger(episode, row, policy):
                continue
            if episode_event_type(episode) in ("roleExpansion", "roleContraction"):
                if policy.horizon_mode == "forecast_index":
                    fc = _as_int(_first(row, "roleForecastIndex", "forecastIndex"))
                    if fc is None or not (1 <= fc <= policy.max_targets):
                        continue
            elif policy.horizon_mode == "forecast_index":
                # Controls have no role forecast index; fall back to targets.
                if _first(row, "roleForecastIndex", "forecastIndex") is not None:
                    fc = _as_int(_first(row, "roleForecastIndex", "forecastIndex"))
                    if fc is None or not (1 <= fc <= policy.max_targets):
                        continue
            eligible.append((row, target_day))

        by_date: dict[date, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
        for row, target_day in eligible:
            by_date[target_day].append((len(by_date), row))
        selected: list[tuple[Mapping[str, Any], date]] = []
        for target_day in sorted(by_date):
            cands = by_date[target_day]
            flagged = [
                item for item in cands
                if _truthy(_first(item[1], "selected", "primaryTarget", "isSelected"))
            ]
            pool = flagged or cands
            latest_origin = max(_target_origin_sort_key(item[1]) for item in pool)
            tied = [
                item for item in pool
                if _target_origin_sort_key(item[1]) == latest_origin
            ]
            tied.sort(key=lambda item: (_target_case_id(item[1], item[0]), item[0]))
            selected.append((tied[0][1], target_day))
        eligible_dates = len(selected)
        for ordinal, (row, target_day) in enumerate(selected[: policy.max_targets], start=1):
            output.append(
                {
                    "episodeKey": key,
                    "eventType": event_type,
                    "playerId": player or _target_player(row),
                    "triggerDate": trigger_day.isoformat(),
                    "triggerGameId": _first_text(episode, "triggerGameId", "trigger_game_id"),
                    "direction": role_direction(episode) or role_direction(row),
                    "targetOrdinal": ordinal,
                    "targetDate": target_day.isoformat(),
                    "caseId": _target_case_id(row),
                    "origin": _first_text(
                        row, "origin", "forecastOrigin", "issueTime", "issuedAt", "originTimestamp"
                    ),
                    "originDate": _date_text(
                        _first(row, "originDate", "origin_date")
                    )
                    or _date_text(_target_origin_datetime(row)),
                    "roleForecastIndex": _as_int(
                        _first(row, "roleForecastIndex", "forecastIndex")
                    ),
                    "targetBlock": _first_text(row, "block", "targetBlock"),
                    "targetSeason": _first_text(row, "season", "targetSeason"),
                    "eligibleTargetDates": eligible_dates,
                    "selectedTargets": min(eligible_dates, policy.max_targets),
                }
            )
    output.sort(
        key=lambda row: (
            str(row.get("eventType") or ""),
            str(row.get("episodeKey") or ""),
            int(row.get("targetOrdinal") or 0),
        )
    )
    return output


def _target_episode_key(row: Mapping[str, Any]) -> str:
    for field in ("episodeKey", "roleEpisodeKey", "roleEpisodeId", "episodeId"):
        value = row.get(field)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return ""


def _episode_metadata(episode: Mapping[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "episodeKey": role_episode_key(episode),
        "eventType": episode_event_type(episode),
        "playerId": _first_text(episode, "playerId", "player", "player_id"),
        "triggerDate": _date_text(_first(episode, "triggerDate", "trigger_date")),
        "triggerGameId": _first_text(episode, "triggerGameId", "trigger_game_id"),
        "direction": role_direction(episode),
        "triggerTypes": list(role_trigger_types(episode)),
        "triggerVerified": episode.get("triggerVerified", True) is not False,
        "triggerKnownAt": (
            parse_datetime(_first(episode, "triggerKnownAt", "triggerResultKnownAt")).isoformat()
            if parse_datetime(_first(episode, "triggerKnownAt", "triggerResultKnownAt"))
            else None
        ),
    }
    minutes, opportunity, fpts = _episode_baselines(episode)
    meta["trailingMinutesMean"] = minutes
    meta["trailingOpportunityMean"] = opportunity
    meta["trailingFptsMean"] = fpts
    meta["block"] = _first_text(episode, "block")
    meta["season"] = _first_text(episode, "season")
    for field in ("cohorts", "controlFlags", "team"):
        if field in episode:
            meta[field] = episode[field]
    return meta


# ---------------------------------------------------------------------------
# Alert construction
# ---------------------------------------------------------------------------


def _channels_for_episode(episode: Mapping[str, Any]) -> list[str] | None:
    """Revision channels that qualify an alert for the episode.

    Role expansion/contraction uses the trigger channels (``None`` -> both).
    Controls, stable-role pseudo-events and rows without a direction use both
    channels (any upward revision), matching the original case-level rule for
    controls/stable/all.
    """
    event_type = episode_event_type(episode)
    direction = role_direction(episode)
    if event_type in ("roleExpansion", "roleContraction") and direction:
        return role_channels_for_types(role_trigger_types(episode), direction)
    return ["minutes", "opportunity"]


def _revision_flags(
    minutes_median: float | None,
    mean_opportunity: float | None,
    trailing_minutes: float | None,
    trailing_opportunity: float | None,
    direction: str,
    policy: EpisodePolicy,
) -> dict[str, Any]:
    """Qualifying revision flags for one H24 target forecast."""
    minutes_trigger = None
    opportunity_trigger = None
    if trailing_minutes is not None and minutes_median is not None:
        if direction == "contraction":
            minutes_trigger = bool(
                minutes_median <= trailing_minutes - policy.minutes_forecast_trigger
            )
        else:
            minutes_trigger = bool(
                minutes_median >= trailing_minutes + policy.minutes_forecast_trigger
            )
    if trailing_opportunity is not None and mean_opportunity is not None:
        if direction == "contraction":
            opportunity_trigger = bool(
                mean_opportunity <= trailing_opportunity - policy.opportunity_forecast_trigger
            )
        else:
            opportunity_trigger = bool(
                mean_opportunity >= trailing_opportunity + policy.opportunity_forecast_trigger
            )
    return {
        "minutes": minutes_trigger,
        "opportunity": opportunity_trigger,
        "minutesDelta": (
            minutes_median - trailing_minutes
            if minutes_median is not None and trailing_minutes is not None
            else None
        ),
        "opportunityDelta": (
            mean_opportunity - trailing_opportunity
            if mean_opportunity is not None and trailing_opportunity is not None
            else None
        ),
    }


def _alert_qualifies(
    channels: list[str] | None,
    flags: Mapping[str, Any],
    direction: str,
) -> list[str]:
    """Return the channel names that qualify this target, empty if none."""
    use = channels if channels else ["minutes", "opportunity"]
    qualified: list[str] = []
    for channel in ("minutes", "opportunity"):
        if channel in use and flags.get(channel) is True:
            qualified.append(channel)
    return qualified


def build_alerts(
    episodes: Iterable[Mapping[str, Any]],
    targets: Iterable[Mapping[str, Any]],
    forecasts: Any,
    *,
    policy: EpisodePolicy | None = None,
    arms: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build one alert row per episode and arm from forecast records.

    Returns a list containing one row for every ``(episode, arm)`` pair so the
    table doubles as the grading roster.  Each row carries the episode metadata
    and frozen baselines, target coverage counts, and one of these
    ``alertStatus`` values:

    * ``"alert"``: the earliest qualifying revision among the first five
      eligible H24-equivalent targets with a usable forecast;
    * ``"no_alert"``: at least one usable forecast was evaluated and none
      qualified;
    * ``"no_usable_forecast"``: eligible targets exist but the arm has no
      usable forecast among them (coverage gap; not counted as a missed change);
    * ``"no_eligible_targets"``: no eligible H24 target exists for the episode
      in the evaluation data (for example a trigger at the end of the data).

    Alert qualification uses the original next-game trigger (``+3.0`` median
    minutes, or ``+2.0`` mean opportunities for opportunity-trigger role
    episodes; symmetric for contraction).  For controls/stable-role events,
    either channel qualifies.  ``alertTargetOrdinal`` is the 1..5 target order,
    ``alertForecastIndex`` the original ``roleForecastIndex`` when available,
    ``alertElapsedDays`` the criterion origin date minus trigger date (the
    original early-response elapsed definition) and ``alertTargetElapsedDays``
    the alert target date minus trigger date.
    """
    policy = policy or DEFAULT_POLICY
    episode_list = [ep for ep in episodes if isinstance(ep, Mapping)]
    target_list = [row for row in targets if isinstance(row, Mapping)]
    lookup, arm_list, forecast_provenance = _normalize_forecasts(forecasts, arms)
    targets_by_episode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in target_list:
        targets_by_episode[str(row.get("episodeKey") or "")].append(dict(row))
    for rows in targets_by_episode.values():
        rows.sort(key=lambda item: int(item.get("targetOrdinal") or 0))

    alert_rows: list[dict[str, Any]] = []
    for episode in episode_list:
        meta = _episode_metadata(episode)
        key = meta["episodeKey"]
        direction = meta["direction"] or "expansion"
        channels = _channels_for_episode(episode)
        trailing_minutes = meta["trailingMinutesMean"]
        trailing_opportunity = meta["trailingOpportunityMean"]
        episode_targets = targets_by_episode.get(key, [])
        for arm in arm_list:
            row: dict[str, Any] = dict(meta)
            row["arm"] = arm
            row["direction"] = direction
            row["eligibleTargets"] = len(episode_targets)
            row["eligibleTargetDates"] = (
                int(episode_targets[0].get("eligibleTargetDates") or len(episode_targets))
                if episode_targets
                else 0
            )
            if not episode_targets:
                row.update(
                    {
                        "alert": False,
                        "alertStatus": "no_eligible_targets",
                        "usableTargets": 0,
                        "evaluatedTargets": 0,
                        "qualifyingTargets": 0,
                        "alertTargetOrdinal": None,
                        "alertTargetDate": None,
                        "alertTargetBlock": None,
                        "alertOrigin": None,
                        "alertOriginDate": None,
                        "alertForecastIndex": None,
                        "alertElapsedDays": None,
                        "alertTargetElapsedDays": None,
                        "alertChannels": [],
                        "alertMinutesMedian": None,
                        "alertMeanOpportunity": None,
                        "alertMinutesDelta": None,
                        "alertOpportunityDelta": None,
                    }
                )
                alert_rows.append(row)
                continue

            usable_targets = 0
            evaluated = 0
            qualifying_targets = 0
            alert_target: dict[str, Any] | None = None
            alert_flags: dict[str, Any] | None = None
            alert_qualified: list[str] = []
            alert_summary: dict[str, Any] | None = None
            for target in episode_targets:
                case_id = str(target.get("caseId") or "")
                summary = lookup.get((arm, case_id))
                if summary is None or not summary["usable"]:
                    continue
                usable_targets += 1
                evaluated += 1
                flags = _revision_flags(
                    summary["minutesMedian"],
                    summary["meanOpportunity"],
                    trailing_minutes,
                    trailing_opportunity,
                    direction,
                    policy,
                )
                qualified = _alert_qualifies(channels, flags, direction)
                if qualified:
                    qualifying_targets += 1
                if qualified and alert_target is None:
                    # Earliest qualifying target wins; later qualifying targets
                    # are counted but do not move the alert.
                    alert_target = target
                    alert_flags = flags
                    alert_qualified = qualified
                    alert_summary = summary
            row["usableTargets"] = usable_targets
            row["evaluatedTargets"] = evaluated
            row["qualifyingTargets"] = qualifying_targets
            if usable_targets == 0:
                row.update(
                    {
                        "alert": False,
                        "alertStatus": "no_usable_forecast",
                        "alertTargetOrdinal": None,
                        "alertTargetDate": None,
                        "alertTargetBlock": None,
                        "alertOrigin": None,
                        "alertOriginDate": None,
                        "alertForecastIndex": None,
                        "alertElapsedDays": None,
                        "alertTargetElapsedDays": None,
                        "alertChannels": [],
                        "alertMinutesMedian": None,
                        "alertMeanOpportunity": None,
                        "alertMinutesDelta": None,
                        "alertOpportunityDelta": None,
                    }
                )
                alert_rows.append(row)
                continue

            trigger_day = parse_date(meta["triggerDate"])
            target_day = (
                parse_date(alert_target.get("targetDate")) if alert_target else None
            )
            origin_day = (
                parse_date(alert_target.get("originDate")) if alert_target else None
            )
            if origin_day is None:
                origin_dt = _target_origin_datetime(alert_target) if alert_target else None
                origin_day = origin_dt.date() if origin_dt is not None else None
            elapsed = (
                (origin_day - trigger_day).days
                if origin_day is not None and trigger_day is not None
                else None
            )
            target_elapsed = (
                (target_day - trigger_day).days
                if target_day is not None and trigger_day is not None
                else None
            )
            if alert_target is not None:
                alert = True
                status = "alert"
            else:
                alert = False
                status = "no_alert"
            row.update(
                {
                    "alert": alert,
                    "alertStatus": status,
                    "alertTargetOrdinal": int(alert_target.get("targetOrdinal") or 0)
                    if alert
                    else None,
                    "alertTargetDate": alert_target.get("targetDate") if alert else None,
                    "alertTargetBlock": alert_target.get("targetBlock") if alert else None,
                    "alertOrigin": alert_target.get("origin") if alert else None,
                    "alertOriginDate": alert_target.get("originDate") if alert else None,
                    "alertForecastIndex": alert_target.get("roleForecastIndex")
                    if alert
                    else None,
                    "alertElapsedDays": elapsed if alert else None,
                    "alertTargetElapsedDays": target_elapsed if alert else None,
                    "alertChannels": alert_qualified if alert else [],
                    "alertMinutesMedian": alert_summary["minutesMedian"]
                    if alert and alert_summary
                    else None,
                    "alertMeanOpportunity": alert_summary["meanOpportunity"]
                    if alert and alert_summary
                    else None,
                    "alertMinutesDelta": alert_flags["minutesDelta"]
                    if alert and alert_flags
                    else None,
                    "alertOpportunityDelta": alert_flags["opportunityDelta"]
                    if alert and alert_flags
                    else None,
                }
            )
            alert_rows.append(row)
    alert_rows.sort(
        key=lambda row: (
            str(row.get("block") or ""),
            str(row.get("eventType") or ""),
            str(row.get("episodeKey") or ""),
            str(row.get("arm") or ""),
        )
    )
    # Attach provenance out-of-band via attribute-free convention: callers can
    # call _normalize_forecasts directly if they need forecast-row diagnostics.
    _ = forecast_provenance
    return alert_rows


def build_alerts_from_forecasts(
    episodes: Iterable[Mapping[str, Any]],
    forecast_rows: Iterable[Mapping[str, Any]],
    *,
    policy: EpisodePolicy | None = None,
    arms: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Convenience: build targets from forecast-row case metadata, then alerts.

    ``forecast_rows`` must carry case identity metadata (``caseId``,
    ``playerId``, ``targetDate``, ``origin``/``originDate``,
    ``leadOffsetDays``/``isH24``, optionally ``roleForecastIndex``, ``block``,
    ``season``, ``roleEpisodeKey``/``episodeKey`` for playerless rows) in
    addition to the forecast fields.  The union of unique caseIds across arms
    defines the target universe.  If an eligible target has no forecast row for
    a given arm, that arm simply sees it as unavailable.
    """
    rows = [row for row in forecast_rows if isinstance(row, Mapping)]
    cases: dict[str, dict[str, Any]] = {}
    for row in rows:
        case_id = _forecast_case_id(row)
        if not case_id:
            continue
        if case_id in cases:
            continue
        cases[case_id] = dict(row)
    targets = build_episode_targets(episodes, cases.values(), policy=policy)
    return build_alerts(episodes, targets, forecasts=rows, policy=policy, arms=arms)


# ---------------------------------------------------------------------------
# Original next-game metric: case-level false breakout + early response
# ---------------------------------------------------------------------------


def _label_row_field_finite(row: Mapping[str, Any], *keys: str) -> float | None:
    return _first_finite(row, *keys)


def _case_label_arrays(
    rows: Sequence[Mapping[str, Any]],
    policy: EpisodePolicy,
) -> dict[str, Any]:
    """Extract vectorised arrays from resolved case-label rows."""
    n = len(rows)
    out: dict[str, Any] = {"n": n}
    out["case_ids"] = np.array(
        [_first_text(row, "caseId", "case_id") for row in rows], dtype=object
    )
    out["blocks"] = np.array(
        [_first_text(row, "block") for row in rows], dtype=object
    )
    out["primary_lead"] = np.array(
        [is_primary_lead_target(row, policy) for row in rows], dtype=bool
    )
    out["eligible"] = np.array(
        [bool(row.get("eligible", True)) for row in rows], dtype=bool
    )
    states = np.array([_normalise_state(row) for row in rows], dtype=object)
    authoritative = np.zeros(n, dtype=bool)
    for i, row in enumerate(rows):
        state = states[i]
        if state in AUTHORITATIVE_STATES:
            authoritative[i] = True
        elif state in PROVISIONAL_STATES or state in DNP_STATES:
            authoritative[i] = False
        elif _truthy(row.get("authoritative")):
            authoritative[i] = True
        else:
            authoritative[i] = False
    out["authoritative"] = authoritative
    actual_minutes = np.array(
        [
            (
                _label_row_field_finite(row, "actualMinutes", "minutes")
                if _label_row_field_finite(row, "actualMinutes", "minutes") is not None
                else np.nan
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    actual_fpts = np.array(
        [
            (
                _label_row_field_finite(row, "actualFpts", "fpts")
                if _label_row_field_finite(row, "actualFpts", "fpts") is not None
                else np.nan
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    actual_opp = np.empty(n, dtype=np.float64)
    actual_opp[...] = np.nan
    for i, row in enumerate(rows):
        value = _first_finite(row, "actualOpportunities", "opportunities")
        if value is None:
            fga = _label_row_field_finite(row, "actualFga", "fga")
            fta = _label_row_field_finite(row, "actualFta", "fta")
            ast = _label_row_field_finite(row, "actualAst", "ast")
            if fga is not None and fta is not None and ast is not None:
                value = fga + OPPORTUNITY_FT_WEIGHT * fta + ast
        if value is not None:
            actual_opp[i] = value
    out["actual_minutes"] = actual_minutes
    out["actual_fpts"] = actual_fpts
    out["actual_opp"] = actual_opp

    def float_array(keys: str | Sequence[str]) -> np.ndarray:
        key_tuple = (keys,) if isinstance(keys, str) else tuple(keys)
        values: list[float] = []
        for row in rows:
            value = _label_row_field_finite(row, *key_tuple)
            values.append(float(value) if value is not None else float("nan"))
        return np.array(values, dtype=np.float64)

    out["trailing_min"] = float_array(("trailingMinutesMean", "trailing_minutes_mean"))
    out["trailing_opp"] = float_array(("trailingOpportunityMean", "trailing_opportunity_mean"))
    out["role_trailing_min"] = float_array(
        ("roleTrailingMinutesMean", "role_trailing_minutes_mean")
    )
    out["role_trailing_opp"] = float_array(
        ("roleTrailingOpportunityMean", "role_trailing_opportunity_mean")
    )
    out["control_trailing_min"] = float_array(
        ("controlTrailingMinutesMean", "control_trailing_minutes_mean")
    )
    out["control_trailing_opp"] = float_array(
        ("controlTrailingOpportunityMean", "control_trailing_opportunity_mean")
    )
    out["weights"] = np.array(
        [
            (
                _label_row_field_finite(row, "caseWeight", "case_weight")
                if _label_row_field_finite(row, "caseWeight", "case_weight") is not None
                else 1.0 / 3.0
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    out["role_direction"] = np.array([role_direction(row) for row in rows], dtype=object)
    out["role_fc_idx"] = np.array(
        [
            (
                _as_int(_first(row, "roleForecastIndex", "forecastIndex"))
                if _as_int(_first(row, "roleForecastIndex", "forecastIndex")) is not None
                else -1
            )
            for row in rows
        ],
        dtype=np.int64,
    )
    out["role_trigger_types"] = [role_trigger_types(row) for row in rows]
    out["role_change"] = np.array(
        [
            (
                _truthy(row.get("roleChange"))
                if "roleChange" in row and row.get("roleChange") is not None
                else bool(
                    role_direction(row)
                    or 1 <= (_as_int(_first(row, "roleForecastIndex", "forecastIndex")) or -1) <= 5
                )
            )
            for row in rows
        ],
        dtype=bool,
    )
    out["one_game_spike"] = np.array([_truthy(row.get("oneGameSpike")) for row in rows], dtype=bool)
    out["overtime_trigger"] = np.array([_truthy(row.get("overtimeTrigger")) for row in rows], dtype=bool)
    out["hot_shooting_trigger"] = np.array(
        [(_truthy(row.get("hotShootingTrigger"))) for row in rows], dtype=bool
    )
    out["teammate_absence_opening"] = np.array(
        [(_truthy(row.get("teammateAbsenceOpening"))) for row in rows], dtype=bool
    )
    early_rookie_values: list[bool] = []
    injury_return_values: list[bool] = []
    for row in rows:
        prior_count = _as_int(
            _first(row, "priorVerifiedAppearances", "priorAppearances")
        )
        if "earlyRookie" in row and row.get("earlyRookie") is not None:
            early_rookie_values.append(_truthy(row.get("earlyRookie")))
        else:
            early_rookie_values.append(
                bool(
                    _truthy(row.get("trueRookie"))
                    and prior_count is not None
                    and 0 <= prior_count <= 5
                )
            )
        if "injuryReturn" in row and row.get("injuryReturn") is not None:
            injury_return_values.append(_truthy(row.get("injuryReturn")))
        else:
            horizon = _as_int(_first(row, "returnHorizon", "return_horizon"))
            injury_return_values.append(bool(horizon is not None and horizon >= 0))
    early_rookie = np.array(early_rookie_values, dtype=bool)
    injury_return = np.array(injury_return_values, dtype=bool)
    stable_explicit = np.array(
        [("stableRole" in row and row.get("stableRole") is not None) for row in rows],
        dtype=bool,
    )
    stable_values = np.array([_truthy(row.get("stableRole")) for row in rows], dtype=bool)
    derived_stable = ~(
        early_rookie | injury_return | out["role_change"] | out["one_game_spike"]
    )
    out["stable_role"] = np.where(stable_explicit, stable_values, derived_stable)
    out["early_rookie"] = early_rookie
    out["injury_return"] = injury_return
    out["origin_dts"] = [parse_datetime(_first(row, "origin", "forecastOrigin")) for row in rows]
    out["origin_days"] = [
        (parse_date(_first(row, "originDate")) or (dt.date() if dt is not None else None))
        for row, dt in zip(rows, out["origin_dts"])
    ]
    out["target_days"] = [parse_date(_first(row, "targetDate", "date")) for row in rows]
    return out


def _case_level_stats(
    arrays: Mapping[str, Any],
    forecasts: Mapping[tuple[str, str], Mapping[str, Any]],
    arm: str,
    cohort: str,
    mask: np.ndarray,
    *,
    tmin: np.ndarray,
    topp: np.ndarray,
    policy: EpisodePolicy,
    role_channel_min: np.ndarray | None = None,
    role_channel_opp: np.ndarray | None = None,
) -> dict[str, Any]:
    """Original Task 2 case-level upward-revision / false-breakout statistics."""
    n = int(arrays["n"])
    case_ids = arrays["case_ids"]
    weights = arrays["weights"]
    couple = np.isfinite(tmin) | np.isfinite(topp)
    eligible_mask = mask & couple
    usable = np.zeros(n, dtype=bool)
    minutes_median = np.full(n, np.nan, dtype=np.float64)
    mean_opportunity = np.full(n, np.nan, dtype=np.float64)
    for index in np.flatnonzero(eligible_mask):
        summary = forecasts.get((arm, str(case_ids[index])))
        if summary is None or not summary["usable"]:
            continue
        usable[index] = True
        minutes_median[index] = (
            summary["minutesMedian"] if summary["minutesMedian"] is not None else np.nan
        )
        mean_opportunity[index] = (
            summary["meanOpportunity"] if summary["meanOpportunity"] is not None else np.nan
        )
    usable_mask = eligible_mask & usable
    minutes_up = (
        np.isfinite(tmin)
        & np.isfinite(minutes_median)
        & (minutes_median >= tmin + policy.minutes_forecast_trigger)
    )
    opportunity_up = (
        np.isfinite(topp)
        & np.isfinite(mean_opportunity)
        & (mean_opportunity >= topp + policy.opportunity_forecast_trigger)
    )
    if cohort == "roleExpansion":
        if role_channel_min is not None and role_channel_opp is not None:
            upward = np.where(
                ~(role_channel_min | role_channel_opp),
                minutes_up | opportunity_up,
                (role_channel_min & minutes_up) | (role_channel_opp & opportunity_up),
            )
        else:
            upward = minutes_up | opportunity_up
    else:
        upward = minutes_up | opportunity_up
    upward_full = upward & usable_mask
    actual_minutes = arrays["actual_minutes"]
    actual_opp = arrays["actual_opp"]
    minutes_fail = (
        upward_full
        & np.isfinite(tmin)
        & np.isfinite(actual_minutes)
        & (actual_minutes < tmin + policy.minutes_realized_cutoff)
    )
    opportunity_fail = (
        upward_full
        & np.isfinite(topp)
        & np.isfinite(actual_opp)
        & (actual_opp < topp + policy.opportunity_realized_cutoff)
    )
    false_mask = (minutes_fail | opportunity_fail) & upward_full
    upward_mask = upward_full & usable_mask

    def weighted_rate(numerator_mask: np.ndarray, denominator_mask: np.ndarray) -> float | None:
        denom = float(weights[denominator_mask].sum())
        if denom <= 0 or not denominator_mask.any():
            return None
        return float(weights[numerator_mask].sum() / denom)

    def raw_rate(numerator_mask: np.ndarray, denominator_mask: np.ndarray) -> float | None:
        denom = int(denominator_mask.sum())
        if denom == 0:
            return None
        return float((numerator_mask & denominator_mask).sum() / denom)

    return {
        "eligibleCases": int(eligible_mask.sum()),
        "eligibleWeightSum": float(weights[eligible_mask].sum()),
        "usableCases": int(usable_mask.sum()),
        "usableWeightSum": float(weights[usable_mask].sum()),
        "upwardRevisionCases": int(upward_mask.sum()),
        "upwardRevisionWeightSum": float(weights[upward_mask].sum()),
        "falseBreakoutCases": int(false_mask.sum()),
        "falseBreakoutWeightSum": float(weights[false_mask].sum()),
        "upwardRevisionRateAmongUsable": weighted_rate(upward_mask, usable_mask),
        "falseBreakoutRateAmongUpward": weighted_rate(false_mask, upward_mask),
        "falseBreakoutRateAmongUsable": weighted_rate(false_mask, usable_mask),
        "falseBreakoutRatePerEligible": weighted_rate(false_mask, eligible_mask),
        "unweightedUpwardRevisionRateAmongUsable": raw_rate(upward_mask, usable_mask),
        "unweightedFalseBreakoutRateAmongUpward": raw_rate(false_mask, upward_mask),
        "unweightedFalseBreakoutRatePerEligible": raw_rate(false_mask, eligible_mask),
        "minutesUpwardCases": int((minutes_up & usable_mask).sum()),
        "opportunityUpwardCases": int((opportunity_up & usable_mask).sum()),
        "minutesBreakoutCases": int((minutes_fail & usable_mask).sum()),
        "opportunityBreakoutCases": int((opportunity_fail & usable_mask).sum()),
        "upwardRevisionDefinition": (
            "role expansion: arm median minutes >= role trailing minutes + 3.0, "
            "or for opportunity-trigger cases arm mean opportunities >= role "
            "trailing opportunities + 2.0; controls/stable/all: either channel"
        ),
        "falseBreakoutDefinition": (
            "upward revision AND (verified played minutes < trailing minutes "
            "+ 4.0 OR verified opportunities < trailing opportunities + 2.0)"
        ),
    }


def _case_level_cohorts(arrays: Mapping[str, Any], cohorts: Sequence[str], block_mask: np.ndarray) -> dict[str, Any]:
    """Build the scorecard-shaped ``caseLevel`` mapping for one block."""
    role_direction_arr = arrays["role_direction"]
    masks = {
        "oneGameSpike": arrays["one_game_spike"],
        "overtimeTrigger": arrays["overtime_trigger"],
        "hotShootingTrigger": arrays["hot_shooting_trigger"],
        "teammateAbsenceOpening": arrays["teammate_absence_opening"],
        "stableRole": arrays["stable_role"],
        "allEligible": np.ones(int(arrays["n"]), dtype=bool),
    }
    role_trailing_min = arrays["role_trailing_min"]
    role_trailing_opp = arrays["role_trailing_opp"]
    trailing_min = arrays["trailing_min"]
    trailing_opp = arrays["trailing_opp"]
    control_trailing_min = arrays["control_trailing_min"]
    control_trailing_opp = arrays["control_trailing_opp"]
    role_tmin = np.where(np.isfinite(role_trailing_min), role_trailing_min, trailing_min)
    role_topp = np.where(np.isfinite(role_trailing_opp), role_trailing_opp, trailing_opp)
    generic_tmin = np.where(np.isfinite(trailing_min), trailing_min, control_trailing_min)
    generic_topp = np.where(np.isfinite(trailing_opp), trailing_opp, control_trailing_opp)
    result: dict[str, Any] = {}
    for cohort in cohorts:
        if cohort == "roleExpansion":
            tmin, topp = role_tmin, role_topp
            cohort_mask = block_mask & (role_direction_arr == "expansion")
        elif cohort in masks:
            tmin, topp = generic_tmin, generic_topp
            cohort_mask = block_mask & masks[cohort]
        else:
            raise EpisodeGradeError(f"unknown cohort: {cohort!r}")
        baseline_mask = np.isfinite(tmin) | np.isfinite(topp)
        eligible_all = arrays["authoritative"] & arrays["eligible"]
        eligible_all = eligible_all & np.isfinite(arrays["actual_fpts"]) & np.isfinite(arrays["actual_minutes"])
        eligible_all = eligible_all & cohort_mask & baseline_mask
        no_role_change = eligible_all & ~arrays["role_change"]
        result[cohort] = {
            "primaryLead": {
                "all": {"arms": {}},
                **(
                    {"noRoleChange": {"arms": {}}}
                    if cohort != "roleExpansion"
                    else {}
                ),
            }
        }
    return result


def _role_channel_arrays(arrays: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-case role-expansion channels: (channel_minutes, channel_opp, channel_none)."""
    n = int(arrays["n"])
    ch_min = np.zeros(n, dtype=bool)
    ch_opp = np.zeros(n, dtype=bool)
    ch_none = np.zeros(n, dtype=bool)
    for i, types in enumerate(arrays["role_trigger_types"]):
        channels = role_channels_for_types(types, "expansion")
        if channels is None:
            ch_none[i] = True
        else:
            ch_min[i] = "minutes" in channels
            ch_opp[i] = "opportunity" in channels
    return ch_min, ch_opp, ch_none


def grade_early_response(
    resolved_labels: Sequence[Mapping[str, Any]],
    forecasts: dict[tuple[str, str], Mapping[str, Any]],
    arrays: Mapping[str, Any],
    *,
    arms: Sequence[str],
    blocks: Sequence[str],
    policy: EpisodePolicy,
) -> dict[str, Any]:
    """Original role-expansion/contraction early-response table (parity form)."""
    n = int(arrays["n"])
    eligible = arrays["eligible"]
    primary = arrays["primary_lead"]
    blocks_arr = arrays["blocks"]
    role_direction_arr = arrays["role_direction"]
    role_fc_idx = arrays["role_fc_idx"]
    role_trailing_min = arrays["role_trailing_min"]
    role_trailing_opp = arrays["role_trailing_opp"]
    trailing_min = arrays["trailing_min"]
    trailing_opp = arrays["trailing_opp"]
    role_tmin = np.where(np.isfinite(role_trailing_min), role_trailing_min, trailing_min)
    role_topp = np.where(np.isfinite(role_trailing_opp), role_trailing_opp, trailing_opp)
    origin_days = arrays["origin_days"]
    target_days = arrays["target_days"]
    case_ids = arrays["case_ids"]
    weights_unused = arrays["weights"]  # noqa: F841

    def mean_finite(values: Iterable[float]) -> float:
        vals = [float(v) for v in values if _finite(v)]
        return sum(vals) / len(vals) if vals else math.nan

    def movement_met(
        direction: str,
        channels: list[str] | None,
        minutes_value: float,
        opportunity_value: float,
        trailing_minutes: float,
        trailing_opportunity: float,
    ) -> bool | None:
        checks: list[bool] = []
        use_channels = channels if channels else ["minutes", "opportunity"]
        if (
            "minutes" in use_channels
            and _finite(trailing_minutes)
            and _finite(minutes_value)
        ):
            if direction == "expansion":
                checks.append(minutes_value >= trailing_minutes + policy.minutes_early_movement)
            else:
                checks.append(minutes_value <= trailing_minutes - policy.minutes_early_movement)
        if (
            "opportunity" in use_channels
            and _finite(trailing_opportunity)
            and _finite(opportunity_value)
        ):
            if direction == "expansion":
                checks.append(
                    opportunity_value >= trailing_opportunity + policy.opportunity_early_movement
                )
            else:
                checks.append(
                    opportunity_value <= trailing_opportunity - policy.opportunity_early_movement
                )
        if not checks:
            return None
        return any(checks)

    by_block: dict[str, Any] = {}
    for block in blocks:
        block_mask = blocks_arr == block
        role_out: dict[str, Any] = {}
        for direction in ("expansion", "contraction"):
            base_mask = (
                eligible
                & block_mask
                & primary
                & (role_direction_arr == direction)
                & (role_fc_idx >= 1)
                & (role_fc_idx <= policy.max_targets)
            )
            base_indices = np.flatnonzero(base_mask)
            episode_groups: dict[str, list[int]] = defaultdict(list)
            for index in base_indices:
                episode_groups[role_episode_key(resolved_labels[int(index)])].append(int(index))
            arm_summaries: dict[str, Any] = {}
            for arm in arms:
                summary: dict[str, Any] = {
                    "direction": direction,
                    "episodesDefined": len(episode_groups),
                    "episodesWithUsableForecast": 0,
                    "episodesMissingBaseline": 0,
                    "metWithin5": 0,
                    "censoredByH5": 0,
                    "censoredInsufficientForecasts": 0,
                    "updatesDistribution": {str(h): 0 for h in range(1, policy.max_targets + 1)},
                    "medianUpdatesToCriterion": None,
                    "medianElapsedDays": None,
                    "metWithin5Rate": None,
                    "metWithin5RateAmongCompleteEpisodes": None,
                    "elapsedDaysDefinition": (
                        "UTC date of the first criterion-meeting forecast origin minus "
                        "the role trigger date"
                    ),
                }
                updates_list: list[int] = []
                elapsed_list: list[float] = []
                for episode_indices in episode_groups.values():
                    trigger_text = ""
                    trailing_minutes = math.nan
                    trailing_opportunity = math.nan
                    channels: list[str] | None = None
                    for index in episode_indices:
                        row = resolved_labels[index]
                        if not trigger_text:
                            trigger_text = _date_text(
                                _first(row, "roleTriggerDate", "triggerDate")
                            )
                        if not _finite(trailing_minutes) and _finite(role_tmin[index]):
                            trailing_minutes = float(role_tmin[index])
                        if not _finite(trailing_opportunity) and _finite(role_topp[index]):
                            trailing_opportunity = float(role_topp[index])
                        if channels is None:
                            channels = role_channels_for_types(
                                arrays["role_trigger_types"][index], direction
                            )
                    usable = []
                    for index in episode_indices:
                        cid = str(case_ids[index])
                        record = forecasts.get((arm, cid))
                        if record is not None and record["usable"]:
                            usable.append(index)
                    if not usable:
                        continue
                    if not (_finite(trailing_minutes) or _finite(trailing_opportunity)):
                        summary["episodesMissingBaseline"] += 1
                        continue
                    summary["episodesWithUsableForecast"] += 1
                    by_horizon: dict[int, list[int]] = defaultdict(list)
                    for index in usable:
                        by_horizon[int(role_fc_idx[index])].append(index)
                    horizon_count = len(by_horizon)
                    first_met: int | None = None
                    criterion_origin: date | None = None
                    for horizon in sorted(by_horizon):
                        indexes = by_horizon[horizon]
                        minutes_value = mean_finite(
                            [
                                forecasts[(arm, str(case_ids[i]))]["minutesMedian"]
                                for i in indexes
                                if forecasts.get((arm, str(case_ids[i]))) is not None
                            ]
                        )
                        opportunity_value = mean_finite(
                            [
                                forecasts[(arm, str(case_ids[i]))]["meanOpportunity"]
                                for i in indexes
                                if forecasts.get((arm, str(case_ids[i]))) is not None
                            ]
                        )
                        met = movement_met(
                            direction,
                            channels,
                            minutes_value,
                            opportunity_value,
                            trailing_minutes,
                            trailing_opportunity,
                        )
                        if met:
                            first_met = horizon
                            origins = [
                                origin_days[i]
                                for i in indexes
                                if origin_days[i] is not None
                            ]
                            if origins:
                                criterion_origin = min(origins)
                            break
                    if first_met is not None:
                        summary["metWithin5"] += 1
                        summary["updatesDistribution"][str(first_met)] += 1
                        updates_list.append(first_met)
                        trigger_day = parse_date(trigger_text)
                        if trigger_day is not None and criterion_origin is not None:
                            elapsed_list.append(float((criterion_origin - trigger_day).days))
                    else:
                        if horizon_count >= policy.max_targets:
                            summary["censoredByH5"] += 1
                        else:
                            summary["censoredInsufficientForecasts"] += 1
                eligible_episodes = summary["episodesWithUsableForecast"]
                if eligible_episodes:
                    summary["metWithin5Rate"] = summary["metWithin5"] / eligible_episodes
                assessed_complete = summary["metWithin5"] + summary["censoredByH5"]
                if assessed_complete:
                    summary["metWithin5RateAmongCompleteEpisodes"] = (
                        summary["metWithin5"] / assessed_complete
                    )
                if updates_list:
                    summary["medianUpdatesToCriterion"] = float(np.median(updates_list))
                if elapsed_list:
                    summary["medianElapsedDays"] = float(np.median(elapsed_list))
                arm_summaries[arm] = summary
            role_out[direction] = {"arms": arm_summaries}
        by_block[block] = {"role": role_out}
    return {
        "primaryLeadOnly": True,
        "definitions": {
            "role": (
                "primary 1-day lead cases with roleForecastIndex 1..5; "
                "expansion movement: arm median minutes >= role trailing "
                "minutes + 2.0, or for opportunity triggers mean forecast "
                "opportunities >= trailing opportunities + 2.0; contraction "
                "is symmetric. updatesToCriterion is the first horizon 1..5 "
                "meeting the criterion. Episodes not meeting it by horizon 5 "
                "(5 eligible horizons) are censoredByH5; episodes with fewer "
                "than five eligible horizons are censoredInsufficientForecasts."
            ),
            "denominator": (
                "metWithin5Rate = met episodes / episodes with a usable "
                "forecast for that arm and an evaluable baseline; censored "
                "episodes are counted separately (never labelled failures) and "
                "episodes without any usable forecast are excluded (usable "
                "coverage is reported separately)."
            ),
            "meanOpportunities": "fga + 0.44 * fta + ast, using arm forecast means",
        },
        "byBlock": by_block,
    }


def grade_next_game_metric(
    labels: Iterable[Mapping[str, Any]],
    forecasts: Any,
    *,
    policy: EpisodePolicy | None = None,
    blocks: Sequence[str] | None = None,
    arms: Sequence[str] | None = None,
    cohorts: Sequence[str] | None = None,
    include_all_leads: bool = False,
    include_early_response: bool = True,
) -> dict[str, Any]:
    """Reproduce the original Task 2 next-game metric and early response.

    ``labels`` are case-level label rows (with outcome labels and cohort
    fields); label revisions are resolved to the latest effective row per
    ``caseId`` (with ``policy.label_as_of`` optionally pinning a snapshot).
    ``forecasts`` is any container accepted by ``_normalize_forecasts``.

    Returns scorecard-shaped output::

        {"byBlock": {block: {
            "caseLevel": {cohort: {"primaryLead": {
                "all": {"arms": {arm: stats}},
                "noRoleChange": {"arms": {arm: stats}}}}},
            "earlyResponse": {"role": {...}}}}}

    Case-level cohorts are the original role-expansion cohort plus the four
    control event groups, stable-role and all-eligible, restricted to the
    primary H24-equivalent lead.  Per-arm stats keys match the frozen Task 2
    ``falseBreakout.shared...`` output (eligible/usable/upward/false counts,
    weighted and unweighted rates, per-channel counts).
    """
    policy = policy or DEFAULT_POLICY
    resolution = resolve_label_revisions(
        labels,
        as_of=policy.label_as_of,
        key_field="caseId",
        revision_fields=(
            "labelRevisionId",
            "revisionId",
            "outcomeRevisionId",
            "caseLabelRevisionId",
        ),
    )
    resolved_labels = resolution["rows"]
    arrays = _case_label_arrays(resolved_labels, policy)
    forecast_lookup, arm_list, forecast_provenance = _normalize_forecasts(forecasts, arms)
    if not arm_list:
        arm_list = sorted(
            {
                row.get("arm")
                for row in (forecasts if not isinstance(forecasts, Mapping) else ())
                if isinstance(row, Mapping) and row.get("arm")
            }
        )
    all_blocks = sorted(
        {str(block) for block in arrays["blocks"] if str(block) not in ("", "None")}
    )
    block_list = list(blocks) if blocks is not None else all_blocks
    if not block_list:
        block_list = ["all"]
    cohort_list = list(cohorts) if cohorts is not None else list(DEFAULT_COHORTS)
    role_ch_min, role_ch_opp, role_ch_none = _role_channel_arrays(arrays)

    by_block: dict[str, Any] = {}
    for block in block_list:
        block_mask = (
            arrays["blocks"] == block
            if block != "all"
            else np.ones(int(arrays["n"]), dtype=bool)
        )
        case_level = _case_level_cohorts(arrays, cohort_list, block_mask)
        role_direction_arr = arrays["role_direction"]
        role_trailing_min = arrays["role_trailing_min"]
        role_trailing_opp = arrays["role_trailing_opp"]
        trailing_min = arrays["trailing_min"]
        trailing_opp = arrays["trailing_opp"]
        control_trailing_min = arrays["control_trailing_min"]
        control_trailing_opp = arrays["control_trailing_opp"]
        role_tmin = np.where(np.isfinite(role_trailing_min), role_trailing_min, trailing_min)
        role_topp = np.where(np.isfinite(role_trailing_opp), role_trailing_opp, trailing_opp)
        generic_tmin = np.where(np.isfinite(trailing_min), trailing_min, control_trailing_min)
        generic_topp = np.where(np.isfinite(trailing_opp), trailing_opp, control_trailing_opp)
        cohort_masks = {
            "roleExpansion": block_mask & (role_direction_arr == "expansion"),
            "oneGameSpike": block_mask & arrays["one_game_spike"],
            "overtimeTrigger": block_mask & arrays["overtime_trigger"],
            "hotShootingTrigger": block_mask & arrays["hot_shooting_trigger"],
            "teammateAbsenceOpening": block_mask & arrays["teammate_absence_opening"],
            "stableRole": block_mask & arrays["stable_role"],
            "allEligible": block_mask,
        }
        primary_mask = arrays["primary_lead"]
        base_common = (
            block_mask
            & arrays["eligible"]
            & arrays["authoritative"]
            & np.isfinite(arrays["actual_fpts"])
            & np.isfinite(arrays["actual_minutes"])
        )
        lead_scopes = [("primaryLead", primary_mask)]
        if include_all_leads:
            lead_scopes.insert(0, ("allLeads", np.ones(int(arrays["n"]), dtype=bool)))
        case_level_out: dict[str, Any] = {}
        for cohort in cohort_list:
            if cohort not in cohort_masks:
                raise EpisodeGradeError(f"unknown cohort: {cohort!r}")
            cohort_mask = cohort_masks[cohort]
            if cohort == "roleExpansion":
                tmin, topp = role_tmin, role_topp
            else:
                tmin, topp = generic_tmin, generic_topp
            baseline_mask = np.isfinite(tmin) | np.isfinite(topp)
            eligible_all = base_common & cohort_mask & baseline_mask
            no_role_change = eligible_all & ~arrays["role_change"]
            entry: dict[str, Any] = {}
            for lead_name, lead_mask in lead_scopes:
                all_stats: dict[str, Any] = {}
                no_role_stats: dict[str, Any] = {}
                for arm in arm_list:
                    all_stats[arm] = _case_level_stats(
                        arrays,
                        forecast_lookup,
                        arm,
                        cohort,
                        eligible_all & lead_mask,
                        tmin=tmin,
                        topp=topp,
                        policy=policy,
                        role_channel_min=role_ch_min if cohort == "roleExpansion" else None,
                        role_channel_opp=role_ch_opp if cohort == "roleExpansion" else None,
                    )
                    if cohort != "roleExpansion":
                        no_role_stats[arm] = _case_level_stats(
                            arrays,
                            forecast_lookup,
                            arm,
                            cohort,
                            no_role_change & lead_mask,
                            tmin=tmin,
                            topp=topp,
                            policy=policy,
                        )
                entry[lead_name] = {"all": {"arms": all_stats}}
                if cohort != "roleExpansion":
                    entry[lead_name]["noRoleChange"] = {"arms": no_role_stats}
            case_level_out[cohort] = entry
        block_entry: dict[str, Any] = {"caseLevel": case_level_out}
        if include_early_response:
            block_entry["earlyResponse"] = grade_early_response(
                resolved_labels,
                forecast_lookup,
                arrays,
                arms=arm_list,
                blocks=[block],
                policy=policy,
            )["byBlock"][block]
        by_block[block] = block_entry
    return {
        "schemaVersion": SCHEMA_VERSION,
        "policy": policy_dict(policy),
        "labelDenominators": resolution["provenance"],
        "forecastDenominators": forecast_provenance,
        "definitions": {
            "caseLevel": (
                "Role-expansion case-level upward revision uses arm median "
                "minutes >= trailing minutes + 3.0 (or arm mean opportunities "
                ">= trailing opportunities + 2.0 for opportunity triggers). "
                "A false breakout is an upward-revised verified played target "
                "outcome with minutes < trailing minutes + 4.0 or "
                "opportunities < trailing opportunities + 2.0. Rates are "
                "case-weighted; unweighted counts are also recorded."
            ),
            "controls": (
                "controls report the same upward-revision and false-breakout "
                "rates. The noRoleChange subset (roleChange=false) is the "
                "control rate per eligible no-change event; the all subset is "
                "reported as well. stableRole reports the stable-role "
                "regression view."
            ),
            "denominators": (
                "eligible = authoritative played target outcome with finite "
                "trailing baseline; usable = eligible and usable forecast; "
                "falseBreakoutRateAmongUpward = weighted false cases / "
                "weighted upward cases; falseBreakoutRatePerEligible = "
                "weighted false cases / weighted eligible cases."
            ),
            "h24Proxy": (
                "Primary 1-day lead cases (leadOffsetDays=1; origins 12:00 UTC "
                "at target-1) are the H24-equivalent targets for the retained "
                "Task 2 evidence. Part I.4 real H24 capture passes isH24=True "
                "or primaryLead=True."
            ),
        },
        "byBlock": by_block,
    }


# ---------------------------------------------------------------------------
# Episode alert grading
# ---------------------------------------------------------------------------


def _episode_meta_from_alert(row: Mapping[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for field in EPISODE_METADATA_FIELDS:
        if field in row:
            meta[field] = row[field]
    if "episodeKey" not in meta:
        meta["episodeKey"] = role_episode_key(row)
    if "eventType" not in meta:
        meta["eventType"] = episode_event_type(row)
    if "playerId" not in meta:
        meta["playerId"] = _first_text(row, "playerId", "player")
    if "triggerDate" not in meta:
        meta["triggerDate"] = _date_text(_first(row, "triggerDate", "trigger_date"))
    direction = role_direction(meta) or role_direction(row)
    meta["direction"] = direction
    minutes, opportunity, fpts = _episode_baselines(row)
    if meta.get("trailingMinutesMean") is None:
        meta["trailingMinutesMean"] = minutes
    if meta.get("trailingOpportunityMean") is None:
        meta["trailingOpportunityMean"] = opportunity
    if meta.get("trailingFptsMean") is None:
        meta["trailingFptsMean"] = fpts
    if "triggerTypes" not in meta:
        meta["triggerTypes"] = role_trigger_types(row)
    if "triggerVerified" not in meta:
        meta["triggerVerified"] = row.get("triggerVerified", True) is not False
    return meta


def _followup_episode_from_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "episodeKey": meta.get("episodeKey"),
        "playerId": meta.get("playerId"),
        "triggerDate": meta.get("triggerDate"),
        "direction": meta.get("direction"),
        "trailingMinutesMean": meta.get("trailingMinutesMean"),
        "trailingOpportunityMean": meta.get("trailingOpportunityMean"),
        "trailingFptsMean": meta.get("trailingFptsMean"),
        "season": meta.get("season"),
    }


def _empty_arm_metrics() -> dict[str, Any]:
    return {}


def _grade_episode_group(
    episodes_meta: Sequence[Mapping[str, Any]],
    followups: Mapping[str, Mapping[str, Any]],
    alert_rows: Mapping[tuple[str, str], Mapping[str, Any]],
    arms: Sequence[str],
) -> dict[str, Any]:
    """Compute denominators and per-arm sustained-episode metrics for a group."""
    states: dict[str, dict[str, Any]] = {}
    for meta in episodes_meta:
        key = str(meta["episodeKey"])
        label = followups[key]
        states[key] = label
    followup_dist: dict[str, int] = {str(i): 0 for i in range(0, 6)}
    for label in states.values():
        observed = min(5, max(0, int(label.get("followupObserved") or 0)))
        followup_dist[str(observed)] += 1
    complete = sum(1 for label in states.values() if label.get("followupComplete"))
    partial = sum(1 for label in states.values() if label.get("followupPartial"))
    censored = sum(1 for label in states.values() if label.get("followupCensored"))
    evaluable = sum(1 for label in states.values() if label.get("evaluable"))
    baseline_min = sum(1 for label in states.values() if label.get("baselineMinutesFinite"))
    baseline_opp = sum(1 for label in states.values() if label.get("baselineOpportunityFinite"))
    baseline_fpts = sum(1 for label in states.values() if label.get("baselineFptsFinite"))
    baseline_none = sum(
        1
        for label in states.values()
        if not label.get("baselineMinutesFinite")
        and not label.get("baselineOpportunityFinite")
    )

    def sustained_breakdown(labels: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
        labels = list(labels)
        sat = [label for label in labels if label.get("sustained") is not None]
        both = sum(
            1
            for label in sat
            if label.get("minutesSustained") is True
            and label.get("opportunitySustained") is True
        )
        minutes_only = sum(
            1
            for label in sat
            if label.get("minutesSustained") is True
            and label.get("opportunitySustained") is not True
        )
        opp_only = sum(
            1
            for label in sat
            if label.get("opportunitySustained") is True
            and label.get("minutesSustained") is not True
        )
        neither = sum(
            1
            for label in sat
            if label.get("minutesSustained") is not True
            and label.get("opportunitySustained") is not True
        )
        sustained_count = sum(1 for label in labels if label.get("sustained") is True)
        either_count = sum(1 for label in labels if label.get("sustainedEither") is True)
        return {
            "sustained": sustained_count,
            "notSustained": sum(1 for label in labels if label.get("sustained") is False),
            "sustainedEither": either_count,
            "sustainedMinutes": sum(
                1 for label in labels if label.get("minutesSustained") is True
            ),
            "sustainedOpportunity": sum(
                1 for label in labels if label.get("opportunitySustained") is True
            ),
            "sustainedOpportunityDelta": sum(
                1 for label in labels if label.get("opportunitySustainedDelta") is True
            ),
            "sustainedBoth": both,
            "sustainedMinutesOnly": minutes_only,
            "sustainedOpportunityOnly": opp_only,
            "notSustainedBothChannels": neither,
            "evaluable": len(sat),
        }

    all_labels = list(states.values())
    evaluable_labels = [label for label in all_labels if label.get("evaluable")]
    complete_keys = [key for key, label in states.items() if label.get("followupComplete")]
    partial_keys = [key for key, label in states.items() if label.get("followupPartial")]
    complete_labels = [states[key] for key in complete_keys]
    partial_labels = [states[key] for key in partial_keys]
    sustained_total = sum(1 for label in all_labels if label.get("sustained") is True)
    sustained_notes: dict[str, Any] = {
        "episodes": len(episodes_meta),
        "followupObservedDistribution": followup_dist,
        "complete5": complete,
        "partial3to4": partial,
        "censoredLt3": censored,
        "evaluable": evaluable,
        "baselineMinutesFinite": baseline_min,
        "baselineOpportunityFinite": baseline_opp,
        "baselineFptsFinite": baseline_fpts,
        "baselineNone": baseline_none,
        "sustainedAll": sustained_breakdown(all_labels),
        "sustainedComplete5": sustained_breakdown(complete_labels),
        "sustainedPartial3to4": sustained_breakdown(partial_labels),
    }
    state_counts = {
        "authoritativeObserved": 0,
        "provisionalObserved": 0,
        "dnpSkipped": 0,
        "pendingSkipped": 0,
        "missingSkipped": 0,
        "otherSkipped": 0,
    }
    episodes_with_dnp_skips = 0
    for label in all_labels:
        counts = label.get("observedStateCounts") or {}
        for field in state_counts:
            state_counts[field] += int(counts.get(field) or 0)
        if int(counts.get("dnpSkipped") or 0) > 0:
            episodes_with_dnp_skips += 1
    sustained_notes["followupStateCounts"] = state_counts
    sustained_notes["episodesWithDnpSkips"] = episodes_with_dnp_skips

    arms_out: dict[str, Any] = {}
    for arm in arms:
        rows_for_arm: dict[str, Mapping[str, Any]] = {}
        for meta in episodes_meta:
            key = str(meta["episodeKey"])
            row = alert_rows.get((key, arm))
            if row is None:
                row = {
                    "alert": False,
                    "alertStatus": "no_usable_forecast",
                    "eligibleTargets": 0,
                    "usableTargets": 0,
                    "evaluatedTargets": 0,
                }
            rows_for_arm[key] = row

        alerts = [key for key, row in rows_for_arm.items() if row.get("alert") is True]
        usable_forecast = [
            key for key, row in rows_for_arm.items() if int(row.get("usableTargets") or 0) > 0
        ]
        with_eligible_targets = [
            key
            for key, row in rows_for_arm.items()
            if int(row.get("eligibleTargets") or 0) > 0
        ]
        episodes_evaluable_arm = [
            key
            for key in usable_forecast
            if states[key].get("evaluable")
        ]
        alerts_evaluable = [key for key in alerts if states[key].get("evaluable")]
        alerts_censored = [key for key in alerts if not states[key].get("evaluable")]
        alerts_on_no_baseline = [
            key
            for key in alerts_evaluable
            if states[key].get("sustained") is None
        ]
        false_alerts = [
            key for key in alerts_evaluable if states[key].get("sustained") is False
        ]
        true_alerts = [
            key for key in alerts_evaluable if states[key].get("sustained") is True
        ]
        false_alerts_either = [
            key for key in alerts_evaluable if states[key].get("sustainedEither") is False
        ]
        true_alerts_either = [
            key for key in alerts_evaluable if states[key].get("sustainedEither") is True
        ]
        # Alert-channel-consistent false alerts: an alert is false when none of
        # the channels that triggered the alert persisted over the follow-up.
        false_alerts_alert_channel: list[str] = []
        true_alerts_alert_channel: list[str] = []
        for key in alerts_evaluable:
            label = states[key]
            channels = rows_for_arm[key].get("alertChannels") or []
            channel_flags = []
            if "minutes" in channels:
                channel_flags.append(label.get("minutesSustained"))
            if "opportunity" in channels:
                channel_flags.append(label.get("opportunitySustained"))
            flags = [flag for flag in channel_flags if flag is not None]
            if not flags:
                continue
            if any(flags):
                true_alerts_alert_channel.append(key)
            else:
                false_alerts_alert_channel.append(key)
        sustained_keys = [
            key for key, label in states.items() if label.get("sustained") is True
        ]
        sustained_either_keys = [
            key for key, label in states.items() if label.get("sustainedEither") is True
        ]
        sustained_with_usable = [key for key in sustained_keys if key in usable_forecast]
        sustained_either_with_usable = [
            key for key in sustained_either_keys if key in usable_forecast
        ]
        missed = [key for key in sustained_with_usable if key not in alerts]
        missed_either = [key for key in sustained_either_with_usable if key not in alerts]
        sustained_no_usable = [key for key in sustained_keys if key not in usable_forecast]

        def rate(numerator: int, denominator: int) -> float | None:
            return float(numerator) / denominator if denominator else None

        def completeness_block(label_keys: Sequence[str]) -> dict[str, Any]:
            keys = list(label_keys)
            key_set = set(keys)
            sub_alerts = [key for key in alerts if key in key_set]
            sub_usable = [key for key in usable_forecast if key in key_set]
            sub_evaluable_arm = [key for key in episodes_evaluable_arm if key in key_set]
            sub_sustained = [key for key in sustained_keys if key in key_set]
            sub_sustained_usable = [key for key in sustained_with_usable if key in key_set]
            sub_false = [key for key in false_alerts if key in key_set]
            sub_missed = [key for key in missed if key in key_set]
            return {
                "episodes": len(keys),
                "episodesWithUsableForecast": len(sub_usable),
                "alerts": len(sub_alerts),
                "falseAlerts": len(sub_false),
                "falseAlertRateAmongEvaluableAlerts": rate(len(sub_false), len(sub_alerts)),
                "sustained": len(sub_sustained),
                "sustainedWithUsableForecast": len(sub_sustained_usable),
                "missedSustained": len(sub_missed),
                "missedRateAmongSustained": rate(len(sub_missed), len(sub_sustained_usable)),
            }

        # Response delay statistics over alerts.
        target_ordinals: list[float] = []
        forecast_indexes: list[float] = []
        elapsed_days: list[float] = []
        target_elapsed_days: list[float] = []
        true_elapsed: list[float] = []
        false_elapsed: list[float] = []
        ordinal_dist: dict[str, int] = {str(i): 0 for i in range(1, 6)}
        alert_channel_counts = {"minutesOnly": 0, "opportunityOnly": 0, "both": 0}
        cross_block_alerts = 0
        for key in alerts:
            row = rows_for_arm[key]
            ordinal = _as_int(row.get("alertTargetOrdinal"))
            if ordinal is not None:
                target_ordinals.append(float(ordinal))
                if str(ordinal) in ordinal_dist:
                    ordinal_dist[str(ordinal)] += 1
            forecast_index = _as_int(row.get("alertForecastIndex"))
            if forecast_index is not None:
                forecast_indexes.append(float(forecast_index))
            elapsed = _as_float(row.get("alertElapsedDays"))
            if elapsed is not None:
                elapsed_days.append(elapsed)
                if key in false_alerts:
                    false_elapsed.append(elapsed)
                elif key in true_alerts:
                    true_elapsed.append(elapsed)
            target_elapsed = _as_float(row.get("alertTargetElapsedDays"))
            if target_elapsed is not None:
                target_elapsed_days.append(target_elapsed)
            channels = list(row.get("alertChannels") or [])
            if "minutes" in channels and "opportunity" in channels:
                alert_channel_counts["both"] += 1
            elif "minutes" in channels:
                alert_channel_counts["minutesOnly"] += 1
            elif "opportunity" in channels:
                alert_channel_counts["opportunityOnly"] += 1
            target_block = row.get("alertTargetBlock")
            if target_block and row.get("block") and str(target_block) != str(row.get("block")):
                cross_block_alerts += 1
        elapsed_stats = _describe(elapsed_days)

        arms_out[arm] = {
            "forecastCoverage": {
                "episodesWithEligibleTargets": len(with_eligible_targets),
                "episodesWithUsableForecast": len(usable_forecast),
                "episodesNoUsableForecast": len(with_eligible_targets) - len(usable_forecast),
                "episodesEvaluableWithUsableForecast": len(episodes_evaluable_arm),
                "eligibleTargetRows": sum(
                    int(row.get("eligibleTargets") or 0) for row in rows_for_arm.values()
                ),
                "usableTargetRows": sum(
                    int(row.get("usableTargets") or 0) for row in rows_for_arm.values()
                ),
            },
            "alerts": {
                "alerts": len(alerts),
                "alertsWithEvaluableFollowup": len(alerts_evaluable),
                "alertsOnCensoredFollowup": len(alerts_censored),
                "alertsOnMissingBaseline": len(alerts_on_no_baseline),
                "alertRateAmongEpisodesWithUsableForecast": rate(
                    len(alerts), len(usable_forecast)
                ),
                "alertRateAmongEvaluableEpisodesWithUsableForecast": rate(
                    len([key for key in alerts if key in episodes_evaluable_arm]),
                    len(episodes_evaluable_arm),
                ),
            },
            "sustainedDetection": {
                "sustainedEpisodes": len(sustained_keys),
                "sustainedEpisodesWithUsableForecast": len(sustained_with_usable),
                "sustainedEpisodesNoUsableForecast": len(sustained_no_usable),
                "missedSustained": len(missed),
                "missedRateAmongSustained": rate(len(missed), len(sustained_with_usable)),
                "detectedSustained": len(sustained_with_usable) - len(missed),
                "sustainedEitherEpisodes": len(sustained_either_keys),
                "sustainedEitherWithUsableForecast": len(sustained_either_with_usable),
                "missedSustainedEither": len(missed_either),
                "missedRateAmongSustainedEither": rate(
                    len(missed_either), len(sustained_either_with_usable)
                ),
            },
            "falseAlerts": {
                "falseAlerts": len(false_alerts),
                "trueSustainedAlerts": len(true_alerts),
                "evaluableAlerts": len(alerts_evaluable),
                "falseAlertRateAmongEvaluableAlerts": rate(
                    len(false_alerts), len(alerts_evaluable)
                ),
                "falseAlertRateAmongAllAlerts": rate(len(false_alerts), len(alerts)),
                "sensitivityEitherChannel": {
                    "falseAlerts": len(false_alerts_either),
                    "trueSustainedAlerts": len(true_alerts_either),
                    "falseAlertRateAmongEvaluableAlerts": rate(
                        len(false_alerts_either), len(alerts_evaluable)
                    ),
                },
                "sensitivityAlertChannel": {
                    "falseAlerts": len(false_alerts_alert_channel),
                    "trueSustainedAlerts": len(true_alerts_alert_channel),
                    "falseAlertRateAmongEvaluableAlerts": rate(
                        len(false_alerts_alert_channel),
                        len(false_alerts_alert_channel) + len(true_alerts_alert_channel),
                    ),
                },
            },
            "byFollowupCompleteness": {
                "complete5": completeness_block(complete_keys),
                "partial3to4": completeness_block(partial_keys),
            },
            "responseDelay": {
                "targetOrdinal": _describe(target_ordinals),
                "forecastIndex": _describe(forecast_indexes),
                "elapsedDays": elapsed_stats,
                "targetElapsedDays": _describe(target_elapsed_days),
                "elapsedOver30Days": sum(1 for value in elapsed_days if value > 30),
                "ordinalDistribution": ordinal_dist,
                "medianElapsedDaysTrueAlerts": _median(true_elapsed),
                "medianElapsedDaysFalseAlerts": _median(false_elapsed),
                "crossBlockAlerts": cross_block_alerts,
                "alertChannels": alert_channel_counts,
            },
        }
    return {"episodes": sustained_notes, "arms": arms_out}


def grade_episode_alerts(
    alerts: Iterable[Mapping[str, Any]],
    outcomes: Iterable[Mapping[str, Any]],
    *,
    episodes: Iterable[Mapping[str, Any]] | None = None,
    policy: EpisodePolicy | None = None,
    arms: Sequence[str] | None = None,
    event_types: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Grade an episode/alert table against held-out outcome labels.

    ``alerts`` is the table returned by ``build_alerts`` (one row per episode
    and arm; a table containing only alert rows is accepted but missing rows
    are then treated as no alert / no usable forecast).  ``outcomes`` are
    post-trigger outcome label rows; revisions are resolved to the latest
    effective row (``policy.label_as_of`` pins a snapshot).  Outcomes are used
    **only** to label follow-up persistence and are never joined into any
    forecast or alert decision.

    ``episodes`` optionally supplies the full episode roster and authoritative
    episode metadata/baselines (useful when ``alerts`` is a subset or when the
    caller wants the gold episode table to win over alert-row metadata).

    Returns ``byBlock`` and ``allBlocks`` groups, each keyed by ``eventType``
    with episode/follow-up denominators and per-arm sustained-expansion
    metrics: alert counts, false alerts among evaluable alerts, missed changes
    among sustained episodes with a usable forecast, 3-4 vs complete follow-up
    breakdown, response delay, channel breakdown and sensitivity variants.
    """
    policy = policy or DEFAULT_POLICY
    alert_list = [row for row in alerts if isinstance(row, Mapping)]
    resolution = resolve_label_revisions(outcomes, as_of=policy.label_as_of)
    resolved_outcomes = resolution["rows"]
    by_player = _build_outcome_player_index(resolved_outcomes)

    episode_meta: dict[str, dict[str, Any]] = {}
    if episodes is not None:
        for episode in episodes:
            if not isinstance(episode, Mapping):
                continue
            meta = _episode_metadata(episode)
            episode_meta[meta["episodeKey"]] = meta
    for row in alert_list:
        key = str(row.get("episodeKey") or role_episode_key(row))
        if key not in episode_meta:
            meta = _episode_meta_from_alert(row)
            meta["eventType"] = episode_event_type(row) if "eventType" not in row else row["eventType"]
            episode_meta[key] = meta

    alert_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in alert_list:
        key = str(row.get("episodeKey") or role_episode_key(row))
        arm = _first_text(row, "arm", "armId")
        if not arm:
            continue
        alert_by_key[(key, arm)] = row
    arm_list = list(arms) if arms is not None else sorted(
        {arm for (_, arm) in alert_by_key}
        | {_first_text(row, "arm", "armId") for row in alert_list if _first_text(row, "arm", "armId")}
    )

    event_filter = set(str(item) for item in event_types) if event_types else None
    followups: dict[str, dict[str, Any]] = {}
    for key, meta in episode_meta.items():
        followups[key] = build_followup_label(
            _followup_episode_from_meta(meta), by_player, policy=policy
        )

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for meta in episode_meta.values():
        event_type = str(meta.get("eventType") or episode_event_type(meta))
        if event_filter is not None and event_type not in event_filter:
            continue
        grouped[event_type].append(meta)

    def build_groups(block_filter: Callable[[Mapping[str, Any]], bool] | None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for event_type in sorted(grouped):
            metas = [
                meta
                for meta in grouped[event_type]
                if block_filter is None or block_filter(meta)
            ]
            if not metas:
                continue
            out[event_type] = _grade_episode_group(metas, followups, alert_by_key, arm_list)
        return out

    block_keys = sorted(
        {
            str(meta.get("block") or "all")
            for meta in episode_meta.values()
            if event_filter is None
            or str(meta.get("eventType") or episode_event_type(meta)) in event_filter
        }
    )
    by_block: dict[str, Any] = {}
    for block in block_keys:
        by_block[block] = build_groups(
            lambda meta, block=block: str(meta.get("block") or "all") == block
        )
    return {
        "schemaVersion": SCHEMA_VERSION,
        "policy": policy_dict(policy),
        "labelDenominators": {
            **resolution["provenance"],
            "followupEpisodes": len(followups),
            "followupObservedDistribution": {
                str(i): sum(
                    1
                    for label in followups.values()
                    if label.get("followupObserved") == i
                )
                for i in range(0, 6)
            },
            "followupCensoredEpisodes": sum(
                1 for label in followups.values() if label.get("followupCensored")
            ),
        },
        "byBlock": by_block,
        "allBlocks": build_groups(None),
        "definitions": {
            "alert": (
                "One alert per episode and arm: earliest qualifying revision "
                "among the first five eligible H24-equivalent targets after the "
                "trigger is known. Upward revision trigger: forecast median "
                "minutes >= frozen trailing minutes + 3.0 (or, on opportunity "
                "trigger channels, mean forecast opportunities >= frozen "
                "trailing opportunities + 2.0); contraction is symmetric. "
                "Controls, stable-role events and rows without a direction use "
                "either channel."
            ),
            "targets": (
                "Eligible H24 target = primary lead case (leadOffsetDays=1 for "
                "retained Task 2; isH24/primaryLead for Part I.4) for the same "
                "player whose origin knows the trigger game's verified result "
                "(triggerDate < originDate in Task 2; origin >= triggerKnownAt "
                "for Part I.4) and whose target date is strictly after the "
                "trigger. First five distinct target dates, one representative "
                "case each (latest origin, then smallest case id)."
            ),
            "baseline": (
                "Frozen at the trigger from origin-known pre-trigger history: "
                "prior-5 mean minutes; prior-8 mean opportunities "
                "(fga + 0.44*fta + ast); optional prior-8 mean FPTS. Never "
                "recomputed from post-trigger outcomes."
            ),
            "persistence": (
                "Labelled from the next five verified played appearances after "
                "the trigger (authoritative + provisional played by default; "
                "authoritative-only sensitivity). DNP rows are skipped and "
                "counted; pending and missing rows are skipped and counted; "
                "fewer than 3 observed appearances is censored and excluded "
                "from false-alert / missed-change rates; 3-4 observations are "
                "reported separately as partial follow-up, 5 as complete. "
                "Primary sustained = minutes >= trailing + 4.0 AND (when the "
                "opportunity baseline exists) mean opportunities >= trailing * "
                "1.15 (Task 2 episode definition). sustainedEither = OR "
                "sensitivity; opportunity +2.0 delta is reported separately."
            ),
            "falseAlerts": (
                "False alerts among evaluable alerts = alerts whose follow-up "
                "is evaluable (>=3 observed appearances and a finite baseline) "
                "and not sustained. Alerts on censored follow-up are reported "
                "separately and never counted as false. Sensitivity variants: "
                "either-channel persistence and alert-channel persistence."
            ),
            "missedChanges": (
                "Missed changes among sustained episodes = evaluable episodes "
                "with sustained=True and at least one usable forecast among the "
                "first five eligible targets, but no alert. Sustained episodes "
                "with no usable forecast are reported separately as coverage "
                "gaps, not misses."
            ),
            "responseDelay": (
                "alertTargetOrdinal = 1..5 target order; alertForecastIndex = "
                "original roleForecastIndex when available; alertElapsedDays = "
                "alert origin date minus trigger date (original early-response "
                "elapsed definition); alertTargetElapsedDays = alert target "
                "date minus trigger date."
            ),
        },
    }


def grade_episode_endpoint(
    episodes: Iterable[Mapping[str, Any]],
    targets: Iterable[Mapping[str, Any]],
    forecasts: Any,
    outcomes: Iterable[Mapping[str, Any]],
    *,
    policy: EpisodePolicy | None = None,
    arms: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convenience orchestration: build alerts from forecasts, then grade them."""
    policy = policy or DEFAULT_POLICY
    episode_list = list(episodes)
    target_list = list(targets)
    alerts = build_alerts(episode_list, target_list, forecasts, policy=policy, arms=arms)
    metrics = grade_episode_alerts(alerts, outcomes, episodes=episode_list, policy=policy)
    return {"alerts": alerts, "metrics": metrics}


__all__ = [
    "SCHEMA_VERSION",
    "EpisodeGradeError",
    "LabelRevisionConflict",
    "EpisodePolicy",
    "DEFAULT_POLICY",
    "policy_dict",
    "parse_date",
    "parse_datetime",
    "role_direction",
    "role_trigger_types",
    "role_channels_for_types",
    "role_episode_key",
    "episode_event_type",
    "classify_forecast_row",
    "forecast_summary",
    "resolve_label_revisions",
    "freeze_trailing_baseline",
    "build_followup_label",
    "label_followups",
    "is_primary_lead_target",
    "origin_knows_trigger",
    "build_episode_targets",
    "build_alerts",
    "build_alerts_from_forecasts",
    "grade_early_response",
    "grade_next_game_metric",
    "grade_episode_alerts",
    "grade_episode_endpoint",
]
