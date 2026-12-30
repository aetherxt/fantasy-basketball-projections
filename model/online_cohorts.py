"""Origin-aware cohort labels for the Task 2 online-update backtest.

This module is deliberately side-effect free on import.  It contains the
reusable, testable pieces of the frozen cohort definitions in
``implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md``
(role triggers, state-dependent controls, injury-absence episodes, anchors,
rookie/debut buckets) plus thin read-only loaders for the replay database.

Nothing here feeds a forecast arm's numeric state directly.  Role triggers,
prior appearance counts and the block/career/role anchors are computed from
origin-known histories; only post-hoc grading labels use final outcomes
(``sustainedOpeningStart``, absence episode horizon membership and the
teammate-DNP control for a trigger game that is strictly before the origin).

Terminology used consistently below:

* ``played row`` -- an origin-known appearance row with status ``played`` and
  strictly positive minutes.
* ``opportunity`` / ``opp`` -- ``fga + 0.44*fta + ast`` (a count, not a rate).
* ``rate`` -- ``opp / minutes`` for one played game.
* ``prior-5`` / ``prior-8`` means the five/eight played rows immediately
  *before* a trigger row, never including the trigger row itself.
* ``role event`` -- the latest played row matching any role trigger.  It must
  be 1..5 player-games before the target (``forecast index``) and the player
  needs at least 8 prior verified played appearances at the origin.
* ``control trigger`` -- the most recent completed played game in the
  origin-known history.  All four control flags are evaluated on that game.
* ``absence event`` -- an injury-report-confirmed absence run that is either
  active before the origin or whose return is within the last five origin-
  known verified played appearances.  This origin-known gate keeps every
  anchor's ``fixedThroughDate`` strictly before the origin.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Frozen thresholds and buckets
# ---------------------------------------------------------------------------

SEASON_START_MONTH = 7

OPPORTUNITY_FT_WEIGHT = 0.44

ROLE_MIN_PRIOR_PLAYED = 8
ROLE_FORECAST_MIN_INDEX = 1
ROLE_FORECAST_MAX_INDEX = 5
ROLE_TRAILING_MINUTES_WINDOW = 5
ROLE_TRAILING_OPPORTUNITY_WINDOW = 8

MINUTES_JUMP_UP_PRIOR5_MIN = 12.0
MINUTES_JUMP_UP_MINUTES = 24.0
MINUTES_JUMP_UP_DELTA = 10.0
MINUTES_JUMP_DOWN_PRIOR5_MIN = 24.0
MINUTES_JUMP_DOWN_MINUTES = 18.0
MINUTES_JUMP_DOWN_DELTA = 10.0
OPPORTUNITY_JUMP_UP_PRIOR8_OPP_MIN = 6.0
OPPORTUNITY_JUMP_UP_MIN_MINUTES = 15.0
OPPORTUNITY_JUMP_UP_RATE_MULTIPLIER = 1.50
OPPORTUNITY_JUMP_UP_ABS_GUARD = 3.0
OPPORTUNITY_JUMP_DOWN_PRIOR8_OPP_MIN = 8.0
OPPORTUNITY_JUMP_DOWN_MIN_MINUTES = 10.0
OPPORTUNITY_JUMP_DOWN_RATE_MULTIPLIER = 0.60
OPPORTUNITY_JUMP_DOWN_ABS_GUARD = 3.0
STARTER_CHANGE_MIN_PRIOR = 8
STARTER_CHANGE_PRIOR_START_RATE_MAX = 0.25

ROLE_TRIGGER_TYPES = (
    "minutes_jump_up",
    "minutes_jump_down",
    "opportunity_jump_up",
    "opportunity_jump_down",
    "starter_change",
)
ROLE_EXPANSION_TYPES = frozenset(
    {"minutes_jump_up", "opportunity_jump_up", "starter_change"}
)
ROLE_CONTRACTION_TYPES = frozenset(
    {"minutes_jump_down", "opportunity_jump_down"}
)

CONTROL_SPIKE_MIN_MINUTES = 24.0
CONTROL_SPIKE_DELTA = 8.0
CONTROL_HOT_FG3M = 4.0
CONTROL_HOT_FGA = 10.0
CONTROL_HOT_FG_PCT = 0.65
TEAMMATE_ABSENCE_MIN_PRIOR_MINUTES = 28.0
TEAMMATE_ABSENCE_PRIOR_GAMES = 5

CONTROL_TRIGGER_TYPES = (
    "oneGameSpike",
    "overtimeTrigger",
    "hotShootingTrigger",
    "teammateAbsenceOpening",
)

ABSENT_STATUSES = frozenset({"out", "doubtful"})
RETURN_WINDOW_TEAM_GAMES = 10
HORIZON_GAME_COUNT = 6  # h0 (return game) + h1..h5
EARLY_ROOKIE_MAX_PRIOR = 5
SUSTAINED_START_MIN = 3
SUSTAINED_FIRST_N = 5
SUSTAINED_MIN_CAREER_ROWS = 3

ABSENCE_BUCKETS: tuple[tuple[int, int | None, str], ...] = (
    (1, 1, "1"),
    (2, 3, "2-3"),
    (4, 7, "4-7"),
    (8, None, "8+"),
)

# Chronological blocks from the frozen plan.  ``priorFitOrigin`` is the
# block's prior-pool fit cutoff (the earliest origin in the block);
# ``priorFitDate`` is that origin's UTC date.  A block_start anchor is frozen
# through the day before the prior-pool cutoff, which is the last date a
# strict noon-UTC origin at the cutoff can see.
BLOCKS: dict[str, dict[str, Any]] = {
    "warmup": {
        "start": "2025-10-21",
        "end": "2025-11-21",
        "priorFitOrigin": None,
        "priorFitDate": None,
        "scored": False,
        "purpose": "seed histories and donor pools only; never scored",
    },
    "development": {
        "start": "2025-11-22",
        "end": "2026-01-15",
        "priorFitOrigin": "2025-11-15T12:00:00+00:00",
        "priorFitDate": "2025-11-15",
        "scored": True,
        "purpose": "tune candidate settings and dispersion factor",
    },
    "confirmation": {
        "start": "2026-01-16",
        "end": "2026-04-15",
        "priorFitOrigin": "2026-01-09T12:00:00+00:00",
        "priorFitDate": "2026-01-09",
        "scored": True,
        "purpose": "frozen paired comparison",
    },
    "final_validation": {
        "start": "2026-10-21",
        "end": "2026-12-15",
        "priorFitOrigin": "2026-10-14T12:00:00+00:00",
        "priorFitDate": "2026-10-14",
        "scored": True,
        "purpose": "frozen paired comparison, later season",
    },
    "diagnostic": {
        "start": "2026-12-16",
        "end": "2026-12-28",
        "priorFitOrigin": "2026-12-09T12:00:00+00:00",
        "priorFitDate": "2026-12-09",
        "scored": True,
        "purpose": "previously inspected December window; diagnostic only",
    },
}
SCORED_BLOCKS: tuple[str, ...] = (
    "development",
    "confirmation",
    "final_validation",
    "diagnostic",
)
ALL_BLOCKS: tuple[str, ...] = ("warmup",) + SCORED_BLOCKS

ANCHOR_KINDS = ("career_start", "block_start", "role_change", "injury_return")
PRIMARY_SCORING_WEIGHTS: dict[str, float] = {
    "ast": 0.75,
    "blk": 1.5,
    "bonus_ast_15p": 3.0,
    "bonus_pt_40p": 2.5,
    "bonus_pt_50p": 5.0,
    "bonus_reb_20p": 3.0,
    "dd": 1.25,
    "dreb": 0.5,
    "ff": -1.0,
    "fga": 0.15,
    "fgmi": -0.2,
    "oreb": 0.7,
    "pts": 0.5,
    "reb": 0.0,
    "stl": 1.5,
    "td": 2.5,
    "tf": -0.5,
    "to": -0.5,
    "tpm": 0.4,
}

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIOS_DIR = (
    DEFAULT_PROJECT_ROOT
    / "data"
    / "eval"
    / "20261230"
    / "online-role-updates"
    / "player-bios"
)


# ---------------------------------------------------------------------------
# Small value / date helpers
# ---------------------------------------------------------------------------


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"[+-]?\d+", text):
            return int(text)
    return None


def _date_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "T" in text:
        text = text.split("T", 1)[0]
    elif " " in text:
        text = text.split(" ", 1)[0]
    return text[:10]


def _parse_date(value: Any) -> date | None:
    text = _date_text(value)
    if text is None:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _parse_utc_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def season_year_for_date(day: Any) -> str:
    """Return the season start-year label (``"2025"`` etc.) for a date.

    Delegates to :func:`model.ml_features.season_for_date` when
    available, which is the same July-1 cutoff used throughout the dataset.
    """
    try:
        from . import ml_features as _ml_features

        return str(_ml_features.season_for_date(day))
    except Exception:
        parsed = _parse_date(day)
        if parsed is None:
            raise ValueError(f"invalid date: {day!r}")
        start_year = parsed.year if parsed.month >= SEASON_START_MONTH else parsed.year - 1
        return str(start_year)


def block_for_date(day: Any) -> str | None:
    """Return the frozen block name for a target date, or ``None`` outside."""
    text = _date_text(day)
    if text is None:
        return None
    for name in ALL_BLOCKS:
        block = BLOCKS[name]
        if block["start"] <= text <= block["end"]:
            return name
    return None


def block_prior_fit_date(block: str) -> str | None:
    """The prior-pool cutoff UTC date for a scored block."""
    entry = BLOCKS.get(block) or {}
    return entry.get("priorFitDate")


def absence_length_bucket(length: int | None) -> str | None:
    """Bucket an absence run length: 1, 2-3, 4-7, 8+."""
    if length is None or isinstance(length, bool):
        return None
    try:
        n = int(length)
    except (TypeError, ValueError):
        return None
    if n < 1:
        return None
    for lower, upper, label in ABSENCE_BUCKETS:
        if n >= lower and (upper is None or n <= upper):
            return label
    return None


# ---------------------------------------------------------------------------
# Bios and rookie labels
# ---------------------------------------------------------------------------


def _resolve_bios_paths(path: Any = None) -> tuple[Path | None, Path | None]:
    """Return ``(bios_jsonl_gz, manifest_json)`` for a flexible input path."""
    if path is None:
        candidate = DEFAULT_BIOS_DIR
    else:
        candidate = Path(path)
    if candidate.is_dir():
        return candidate / "bios.jsonl.gz", candidate / "manifest.json"
    # A direct file: support gz/jsonl; keep sibling manifest when present.
    return candidate, candidate.parent / "manifest.json"


def load_bios(path: Any = None) -> tuple[dict[str, dict], dict | None, dict]:
    """Load NBA.com player-bio evidence; degrade to an empty map if absent.

    Returns ``(bios_by_player, manifest, coverage)``.  ``coverage`` records
    whether the file was found and readable so callers can report
    ``bioAvailable=false`` without inventing evidence.
    """
    bios_path, manifest_path = _resolve_bios_paths(path)
    coverage: dict[str, Any] = {
        "biosPath": str(bios_path) if bios_path else None,
        "manifestPath": str(manifest_path) if manifest_path else None,
        "biosFound": False,
        "manifestFound": False,
        "records": 0,
        "loadError": None,
    }
    bios: dict[str, dict] = {}
    manifest: dict | None = None
    if manifest_path is not None and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            coverage["manifestFound"] = True
        except Exception as error:  # pragma: no cover - defensive
            coverage["loadError"] = f"manifest: {error}"
    if bios_path is not None and bios_path.is_file():
        try:
            opener = gzip.open if str(bios_path).endswith(".gz") else open
            with opener(bios_path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    player_id = str(record.get("playerId"))
                    if player_id:
                        bios[player_id] = record
            coverage["biosFound"] = True
            coverage["records"] = len(bios)
        except Exception as error:  # pragma: no cover - defensive
            coverage["loadError"] = f"bios: {error}"
    return bios, manifest, coverage


def resolve_first_season_year(bio: Mapping[str, Any] | None) -> tuple[int | None, str | None]:
    """Resolve ``firstSeasonYear`` with the documented ``fromYear`` fallback.

    The fetch manifest notes that some 2026 draftees have an empty SEASONS
    list so ``firstSeasonYear`` is null while ``fromYear`` is still recorded.
    Records with an error/no parsed profile (e.g. the G League redirect
    player 1631131) resolve to unavailable; nothing is fabricated.
    """
    if not isinstance(bio, Mapping):
        return None, None
    if bio.get("error"):
        return None, None
    year = _as_int(bio.get("firstSeasonYear"))
    if year is not None:
        return year, "firstSeasonYear"
    year = _as_int(bio.get("fromYear"))
    if year is not None:
        return year, "fromYear"
    return None, None


def bio_labels(
    bios: Mapping[str, Mapping[str, Any]],
    player_id: Any,
    target_date: Any,
) -> dict[str, Any]:
    """Rookie/debut bio labels for one case.

    ``trueRookie`` is always a bool: a missing or unparsable bio degrades to
    ``bioAvailable=false`` and ``trueRookie=false``.  ``trueRookie`` is true
    when the resolved ``firstSeasonYear`` equals the season year of the
    target date.
    """
    season_year = season_year_for_date(target_date)
    bio = bios.get(str(player_id)) if bios else None
    first_year, source = resolve_first_season_year(bio)
    bio_available = first_year is not None
    true_rookie = bool(bio_available and first_year == int(season_year))
    return {
        "bioAvailable": bool(bio_available),
        "firstSeasonYear": first_year,
        "firstSeasonYearSource": source,
        "seasonYear": season_year,
        "trueRookie": true_rookie,
    }


def bios_coverage(
    bios: Mapping[str, Mapping[str, Any]],
    manifest: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Summarize bio availability and the documented fallbacks."""
    fallback_ids = []
    unavailable_ids = []
    resolved = 0
    for player_id, record in sorted(bios.items()):
        year, source = resolve_first_season_year(record)
        if year is None:
            unavailable_ids.append(player_id)
        else:
            resolved += 1
            if source == "fromYear":
                fallback_ids.append(player_id)
    failed: list[dict[str, Any]] = []
    if isinstance(manifest, Mapping):
        for entry in manifest.get("failedPlayers") or []:
            if isinstance(entry, Mapping):
                failed.append(
                    {
                        "playerId": str(entry.get("playerId")),
                        "errorKind": entry.get("errorKind"),
                        "error": entry.get("error"),
                    }
                )
    return {
        "records": len(bios),
        "resolved": resolved,
        "unavailable": len(unavailable_ids),
        "unavailablePlayerIds": unavailable_ids,
        "fromYearFallback": len(fallback_ids),
        "fromYearFallbackPlayerIds": fallback_ids,
        "failedPlayers": failed,
        "manifestCounts": (manifest or {}).get("counts") if isinstance(manifest, Mapping) else None,
        "manifestNotes": (manifest or {}).get("notes") if isinstance(manifest, Mapping) else None,
    }


def early_bucket(true_rookie: bool, prior_verified_appearances: int | None) -> int | None:
    """0 for a true-rookie debut, 1..5 for early buckets, otherwise ``None``."""
    if not true_rookie or prior_verified_appearances is None:
        return None
    try:
        prior = int(prior_verified_appearances)
    except (TypeError, ValueError):
        return None
    if 0 <= prior <= EARLY_ROOKIE_MAX_PRIOR:
        return prior
    return None


def sustained_opening_start(career_played_rows: Sequence[Mapping[str, Any]]) -> bool | None:
    """Analysis-only: at least 3 starts in the first 5 verified played games.

    ``career_played_rows`` is the player's chronologically sorted final
    played-outcome rows.  Returns ``None`` for fewer than 3 career rows.
    """
    rows = list(career_played_rows or [])
    if len(rows) < SUSTAINED_MIN_CAREER_ROWS:
        return None
    first = rows[:SUSTAINED_FIRST_N]
    starts = sum(1 for row in first if row.get("starter") is True)
    return starts >= SUSTAINED_START_MIN


# ---------------------------------------------------------------------------
# Origin-known played histories and role triggers
# ---------------------------------------------------------------------------


def row_minutes(row: Mapping[str, Any]) -> float | None:
    for key in ("min", "minutes"):
        value = _finite_number(row.get(key))
        if value is not None:
            return value
    return None


def is_played_row(row: Any) -> bool:
    """True for a verified played row with strictly positive minutes."""
    if not isinstance(row, Mapping):
        return False
    if str(row.get("status", "")).strip().casefold() != "played":
        return False
    minutes = row_minutes(row)
    return minutes is not None and minutes > 0


def normalize_played_rows(history_rows: Iterable[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Filter an origin-known history to played rows and normalize fields.

    Rows are sorted chronologically by ``(date, gameId)``; the input order is
    not trusted.  Missing shooting/count fields stay ``None`` (and make the
    opportunity rate unavailable for that row) rather than being zero-filled.
    """
    normalized: list[dict[str, Any]] = []
    for row in history_rows or ():
        if not is_played_row(row):
            continue
        minutes = row_minutes(row)
        if minutes is None:
            continue
        fga = _finite_number(row.get("fga"))
        fgm = _finite_number(row.get("fgm"))
        fg3m = _finite_number(row.get("fg3m"))
        fg3a = _finite_number(row.get("fg3a"))
        fta = _finite_number(row.get("fta"))
        ast = _finite_number(row.get("ast"))
        opportunity = None
        if fga is not None and fta is not None and ast is not None:
            opportunity = fga + OPPORTUNITY_FT_WEIGHT * fta + ast
        starter_value = row.get("starter")
        starter = starter_value if isinstance(starter_value, bool) else None
        normalized.append(
            {
                "playerId": str(row.get("player") or row.get("playerId") or ""),
                "gameId": str(row.get("game") or row.get("gameId") or ""),
                "date": _date_text(row.get("date") or row.get("targetDate")) or "",
                "team": str(row.get("team")) if row.get("team") is not None else None,
                "minutes": minutes,
                "fga": fga,
                "fgm": fgm,
                "fg3m": fg3m,
                "fg3a": fg3a,
                "fta": fta,
                "ast": ast,
                "opportunity": opportunity,
                "starter": starter,
            }
        )
    normalized.sort(key=lambda item: (item["date"], item["gameId"], item["playerId"]))
    return normalized


def _prior5_minutes_mean(rows: Sequence[Mapping[str, Any]], index: int) -> float | None:
    if index < ROLE_TRAILING_MINUTES_WINDOW:
        return None
    window = rows[index - ROLE_TRAILING_MINUTES_WINDOW:index]
    values = [row["minutes"] for row in window]
    return _mean(values)


def _prior8_opportunity_stats(
    rows: Sequence[Mapping[str, Any]], index: int
) -> tuple[float | None, float | None]:
    """Return ``(mean_rate, mean_opportunity)`` for the prior-8 played rows.

    Both are ``None`` unless there are eight prior rows, each with a usable
    opportunity count and positive minutes.
    """
    if index < ROLE_TRAILING_OPPORTUNITY_WINDOW:
        return None, None
    window = rows[index - ROLE_TRAILING_OPPORTUNITY_WINDOW:index]
    rates: list[float] = []
    opportunities: list[float] = []
    for row in window:
        if row.get("opportunity") is None or row["minutes"] <= 0:
            return None, None
        rates.append(row["opportunity"] / row["minutes"])
        opportunities.append(row["opportunity"])
    return _mean(rates), _mean(opportunities)


def role_trigger_events(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Detect all role trigger events in chronological played rows.

    Implements the tightened frozen thresholds (plan updated 2026-12-30),
    including prior-5/prior-8 baseline floors and the relative *and* absolute
    opportunity guard:

    * ``minutes_jump_up``: prior-5 mean minutes >= 12, minutes >= 24 and
      >= prior-5 mean + 10
    * ``minutes_jump_down``: prior-5 mean minutes >= 24, minutes <= 18 and
      <= prior-5 mean - 10
    * ``opportunity_jump_up``: prior-8 mean opportunity >= 6, minutes >= 15,
      rate >= prior-8 mean * 1.50, and ``opp >= prior-8 mean opportunity + 3``
    * ``opportunity_jump_down``: prior-8 mean opportunity >= 8, minutes >= 10,
      rate <= prior-8 mean * 0.60, and
      ``opp <= prior-8 mean opportunity - 3``
    * ``starter_change``: current starter is True and the prior-8 start rate
      is below 0.25, only when the current row and all prior-8 rows carry a
      boolean starter value.
    """
    events: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        minutes = row["minutes"]
        types: list[str] = []
        prior5_minutes = _prior5_minutes_mean(rows, index)
        if prior5_minutes is not None:
            if (
                prior5_minutes >= MINUTES_JUMP_UP_PRIOR5_MIN
                and
                minutes >= MINUTES_JUMP_UP_MINUTES
                and minutes >= prior5_minutes + MINUTES_JUMP_UP_DELTA
            ):
                types.append("minutes_jump_up")
            if (
                prior5_minutes >= MINUTES_JUMP_DOWN_PRIOR5_MIN
                and
                minutes <= MINUTES_JUMP_DOWN_MINUTES
                and minutes <= prior5_minutes - MINUTES_JUMP_DOWN_DELTA
            ):
                types.append("minutes_jump_down")
        prior8_rate, prior8_opp = _prior8_opportunity_stats(rows, index)
        opportunity = row.get("opportunity")
        if (
            prior8_rate is not None
            and prior8_opp is not None
            and opportunity is not None
            and minutes > 0
        ):
            rate = opportunity / minutes
            if (
                prior8_opp >= OPPORTUNITY_JUMP_UP_PRIOR8_OPP_MIN
                and
                minutes >= OPPORTUNITY_JUMP_UP_MIN_MINUTES
                and rate >= prior8_rate * OPPORTUNITY_JUMP_UP_RATE_MULTIPLIER
                and opportunity >= prior8_opp + OPPORTUNITY_JUMP_UP_ABS_GUARD
            ):
                types.append("opportunity_jump_up")
            if (
                prior8_opp >= OPPORTUNITY_JUMP_DOWN_PRIOR8_OPP_MIN
                and
                minutes >= OPPORTUNITY_JUMP_DOWN_MIN_MINUTES
                and rate <= prior8_rate * OPPORTUNITY_JUMP_DOWN_RATE_MULTIPLIER
                and opportunity <= prior8_opp - OPPORTUNITY_JUMP_DOWN_ABS_GUARD
            ):
                types.append("opportunity_jump_down")
        if index >= STARTER_CHANGE_MIN_PRIOR:
            prior8_starters = [item.get("starter") for item in rows[index - 8:index]]
            if (
                isinstance(row.get("starter"), bool)
                and all(isinstance(value, bool) for value in prior8_starters)
            ):
                start_rate = sum(1 for value in prior8_starters if value) / 8.0
                if row["starter"] is True and start_rate < STARTER_CHANGE_PRIOR_START_RATE_MAX:
                    types.append("starter_change")
        if not types:
            continue
        ordered = [name for name in ROLE_TRIGGER_TYPES if name in types]
        direction = (
            "expansion"
            if any(name in ROLE_EXPANSION_TYPES for name in ordered)
            else "contraction"
        )
        events.append(
            {
                "index": index,
                "gameId": row["gameId"],
                "date": row["date"],
                "playerId": row["playerId"],
                "team": row.get("team"),
                "types": ordered,
                "direction": direction,
                "minutes": minutes,
                "opportunity": opportunity,
                "opportunityRate": (
                    opportunity / minutes
                    if opportunity is not None and minutes > 0
                    else None
                ),
                "prior5MinutesMean": prior5_minutes,
                "prior8OpportunityMean": prior8_opp,
                "prior8OpportunityRateMean": prior8_rate,
                "starter": row.get("starter"),
            }
        )
    return events


def role_event_summary(
    rows: Sequence[Mapping[str, Any]] | None,
    *,
    min_prior_played: int = ROLE_MIN_PRIOR_PLAYED,
    forecast_min: int = ROLE_FORECAST_MIN_INDEX,
    forecast_max: int = ROLE_FORECAST_MAX_INDEX,
) -> dict[str, Any]:
    """Summarize the latest role trigger and the Dec role-change index rule.

    ``forecast_index = prior_played_count - latest_event_index``; the case is
    in the role cohort when the player has at least 8 prior played rows and
    the index is 1..5.  Direction is the latest event's direction (expansion
    if the event contains any expansion trigger, else contraction).
    """
    played = list(rows or [])
    events = role_trigger_events(played)
    latest = events[-1] if events else None
    prior_count = len(played)
    latest_index = prior_count - latest["index"] if latest is not None else None
    role_change = bool(
        latest is not None
        and prior_count >= min_prior_played
        and latest_index is not None
        and forecast_min <= latest_index <= forecast_max
    )
    summary: dict[str, Any] = {
        "priorPlayedCount": prior_count,
        "events": events,
        "latestEvent": latest,
        "latestForecastIndex": latest_index,
        "roleChange": role_change,
        "roleForecastIndex": latest_index if role_change else None,
        "roleDirection": latest["direction"] if role_change else None,
        "roleTriggerDate": latest["date"] if role_change else None,
        "roleTriggerGameId": latest["gameId"] if role_change else None,
        "roleTriggerTypes": list(latest["types"]) if role_change else [],
        "roleTriggerType": latest["types"][0] if role_change else None,
        "trailingMinutesMean": latest["prior5MinutesMean"] if role_change else None,
        "trailingOpportunityMean": (
            latest["prior8OpportunityMean"] if role_change else None
        ),
        "roleTrailingMinutesMean": (
            latest["prior5MinutesMean"] if role_change else None
        ),
        "roleTrailingOpportunityMean": (
            latest["prior8OpportunityMean"] if role_change else None
        ),
        "starterEvidenceAvailable": bool(played)
        and all(isinstance(row.get("starter"), bool) for row in played),
    }
    return summary


# ---------------------------------------------------------------------------
# Control flags (most recent completed played game)
# ---------------------------------------------------------------------------


def one_game_spike(rows: Sequence[Mapping[str, Any]] | None) -> bool:
    played = list(rows or [])
    if len(played) < 6:
        return False
    last = played[-1]
    prior5 = _mean([row["minutes"] for row in played[-6:-1]])
    if prior5 is None:
        return False
    return (
        last["minutes"] >= CONTROL_SPIKE_MIN_MINUTES
        and last["minutes"] >= prior5 + CONTROL_SPIKE_DELTA
    )


def hot_shooting_trigger(row: Mapping[str, Any] | None) -> bool:
    if not isinstance(row, Mapping):
        return False
    fg3m = _finite_number(row.get("fg3m"))
    if fg3m is not None and fg3m >= CONTROL_HOT_FG3M:
        return True
    fga = _finite_number(row.get("fga"))
    fgm = _finite_number(row.get("fgm"))
    if fga is not None and fgm is not None and fga >= CONTROL_HOT_FGA and fga > 0:
        return fgm / fga >= CONTROL_HOT_FG_PCT
    return False


def outcome_is_played(outcome: Mapping[str, Any] | None) -> bool:
    """True when a final outcome is a positive-minute verified played row."""
    if not isinstance(outcome, Mapping):
        return False
    if outcome.get("positiveMinutes") is True:
        return True
    if outcome.get("playedVerified") is True:
        minutes = _finite_number(outcome.get("minutes"))
        return minutes is not None and minutes > 0
    return False


def _teammate_outcome_rows(
    outcomes_for_game: Iterable[Mapping[str, Any]] | None,
) -> list[Mapping[str, Any]]:
    return [row for row in (outcomes_for_game or ()) if isinstance(row, Mapping)]


def teammate_absence_opening(
    trigger_row: Mapping[str, Any],
    outcomes_for_game: Iterable[Mapping[str, Any]] | None,
    played_by_player: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    *,
    trigger_team: str | None = None,
    prior_games: int = TEAMMATE_ABSENCE_PRIOR_GAMES,
    min_prior_minutes: float = TEAMMATE_ABSENCE_MIN_PRIOR_MINUTES,
) -> bool:
    """True when a high-minute teammate was DNP in the trigger game.

    Final outcomes decide the DNP for the trigger game (which is strictly
    before the origin); origin-known played histories decide each teammate's
    prior-5 mean minutes strictly before that game.  A teammate needs five
    prior played rows to contribute.
    """
    if not isinstance(trigger_row, Mapping):
        return False
    player_id = str(trigger_row.get("playerId") or trigger_row.get("player") or "")
    team = trigger_row.get("team")
    team = str(team) if team is not None else (
        str(trigger_team) if trigger_team is not None else None
    )
    if team is None:
        return False
    trigger_date = _date_text(trigger_row.get("date")) or ""
    trigger_game = str(trigger_row.get("gameId") or trigger_row.get("game") or "")
    trigger_key = (trigger_date, trigger_game)
    histories = played_by_player or {}
    for outcome in _teammate_outcome_rows(outcomes_for_game):
        teammate_id = str(outcome.get("playerId") or outcome.get("player") or "")
        if not teammate_id or teammate_id == player_id:
            continue
        outcome_team = outcome.get("team")
        if outcome_team is not None and str(outcome_team) != team:
            continue
        if outcome_is_played(outcome):
            continue
        rows = list(histories.get(teammate_id) or ())
        prior = [
            row
            for row in rows
            if (str(row.get("date"))[:10], str(row.get("gameId") or row.get("game")))
            < trigger_key
        ]
        if len(prior) < prior_games:
            continue
        recent = prior[-prior_games:]
        mean_minutes = _mean([row["minutes"] for row in recent])
        if mean_minutes is not None and mean_minutes >= min_prior_minutes:
            return True
    return False


def control_event_summary(
    rows: Sequence[Mapping[str, Any]] | None,
    *,
    overtime_by_game: Mapping[str, Any] | None = None,
    outcomes_for_game: Iterable[Mapping[str, Any]] | None = None,
    played_by_player: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    trigger_team: str | None = None,
    teammate_absence_override: bool | None = None,
) -> dict[str, Any]:
    """Evaluate all four control flags on the most recent played game."""
    played = list(rows or [])
    default: dict[str, Any] = {
        "oneGameSpike": False,
        "overtimeTrigger": False,
        "hotShootingTrigger": False,
        "teammateAbsenceOpening": False,
        "controlTriggerDate": None,
        "controlTriggerGameId": None,
        "controlTriggerTypes": [],
        "controlTrailingMinutesMean": None,
        "controlTrailingOpportunityMean": None,
    }
    if not played:
        return default
    trigger = played[-1]
    prior5 = _prior5_minutes_mean(played, len(played) - 1)
    if len(played) >= ROLE_TRAILING_OPPORTUNITY_WINDOW + 1:
        window = played[-ROLE_TRAILING_OPPORTUNITY_WINDOW - 1:-1]
        opps = [row.get("opportunity") for row in window]
        control_opp = _mean(opps) if all(value is not None for value in opps) else None
    else:
        control_opp = None
    spike = one_game_spike(played)
    overtime = False
    if overtime_by_game is not None:
        overtime = bool(overtime_by_game.get(trigger["gameId"], 0))
    hot = hot_shooting_trigger(trigger)
    if teammate_absence_override is not None:
        teammate_absence = bool(teammate_absence_override)
    else:
        teammate_absence = teammate_absence_opening(
            trigger,
            outcomes_for_game,
            played_by_player,
            trigger_team=trigger_team,
        )
    flags = {
        "oneGameSpike": spike,
        "overtimeTrigger": overtime,
        "hotShootingTrigger": hot,
        "teammateAbsenceOpening": teammate_absence,
    }
    result = dict(default)
    result.update(flags)
    result["controlTriggerDate"] = trigger["date"]
    result["controlTriggerGameId"] = trigger["gameId"]
    result["controlTriggerTypes"] = [
        name for name in CONTROL_TRIGGER_TYPES if flags[name]
    ]
    result["controlTrailingMinutesMean"] = prior5
    result["controlTrailingOpportunityMean"] = control_opp
    result["starterEvidenceAvailable"] = bool(played) and all(
        isinstance(row.get("starter"), bool) for row in played
    )
    return result


# ---------------------------------------------------------------------------
# Injury absence episodes
# ---------------------------------------------------------------------------


def load_team_calendars(
    team_game_rows: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], list[dict[str, str]]]:
    """Build ``(team, season) -> sorted completed games`` calendars."""
    calendars: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in team_game_rows:
        game = row.get("gameId") or row.get("game")
        team = row.get("team")
        day = _date_text(row.get("date"))
        if game is None or team is None or day is None:
            continue
        season = season_year_for_date(day)
        calendars[(str(team), season)].append({"gameId": str(game), "date": day})
    result: dict[tuple[str, str], list[dict[str, str]]] = {}
    for key, games in calendars.items():
        seen: set[str] = set()
        clean = []
        for game in sorted(games, key=lambda item: (item["date"], item["gameId"])):
            if game["gameId"] in seen:
                continue
            seen.add(game["gameId"])
            clean.append(game)
        result[key] = clean
    return result


def _team_games_from_db(con: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = con.execute(
        """
        SELECT t.game, t.team, f.date
        FROM team_games t
        JOIN final_game_coverage f ON f.game = t.game
        WHERE f.coverage_status = 'complete'
        ORDER BY f.date, t.game, t.team
        """
    ).fetchall()
    return [
        {"gameId": str(game), "team": str(team), "date": str(day)[:10]}
        for game, team, day in rows
    ]


def load_db_team_calendars(con: sqlite3.Connection) -> dict[tuple[str, str], list[dict[str, str]]]:
    """Load completed team-game calendars from the read-only replay DB."""
    return load_team_calendars(_team_games_from_db(con))


def load_overtime_games(con: sqlite3.Connection) -> dict[str, int]:
    """Map completed game IDs to their overtime period count.

    ``final_game_coverage.evidence_summary.duration.overtimePeriods`` is the
    archived duration evidence; 0 means regulation.
    """
    result: dict[str, int] = {}
    for game, summary in con.execute(
        "SELECT game, evidence_summary FROM final_game_coverage WHERE coverage_status = 'complete'"
    ):
        try:
            payload = json.loads(summary) if summary else {}
        except (TypeError, ValueError):
            payload = {}
        duration = payload.get("duration") if isinstance(payload, dict) else None
        if not isinstance(duration, dict):
            participation = payload.get("participation") if isinstance(payload, dict) else None
            duration = (
                participation.get("duration")
                if isinstance(participation, dict)
                else {}
            )
        try:
            overtime = int(duration.get("overtimePeriods") or 0)
        except (TypeError, ValueError, AttributeError):
            overtime = 0
        result[str(game)] = overtime
    return result


def load_absence_report_rows(
    con: sqlite3.Connection,
    *,
    statuses: Iterable[str] = ABSENT_STATUSES,
) -> dict[str, Any]:
    """Load publication-timed archived Out/Doubtful report rows.

    A row qualifies when its archived edition's ``published_at`` is strictly
    before the end of the game date (``game_date + 1 day UTC``) and the game
    is completed.  The archive is non-strict (observed 2026-12-29); only the
    original publication timestamp is used, never the observation time.
    """
    status_list = sorted(statuses)
    placeholders = ",".join("?" for _ in status_list)
    rows = con.execute(
        f"""
        SELECT s.player_id, s.game_id, s.team, s.normalized_status,
               s.published_at, e.published_at, s.edition_id, f.date,
               f.coverage_status
        FROM injury_report_player_statuses s
        JOIN injury_report_editions e ON e.edition_id = s.edition_id
        JOIN final_game_coverage f ON f.game = s.game_id
        WHERE s.normalized_status IN ({placeholders})
        ORDER BY f.date, s.game_id, s.player_id, e.published_at
        """,
        status_list,
    ).fetchall()
    stats = Counter()
    qualifying: list[dict[str, Any]] = []
    for (
        player_id,
        game_id,
        team,
        status,
        status_published,
        edition_published,
        edition_id,
        game_date,
        coverage_status,
    ) in rows:
        stats["rawRows"] += 1
        if coverage_status != "complete":
            stats["ignoredNonFinalGames"] += 1
            continue
        day = _parse_date(game_date)
        if day is None:
            stats["invalidGameDates"] += 1
            continue
        end_of_game_date = datetime(
            day.year, day.month, day.day, tzinfo=timezone.utc
        ) + timedelta(days=1)
        published = _parse_utc_timestamp(edition_published)
        if published is None:
            published = _parse_utc_timestamp(status_published)
        if published is None:
            stats["missingPublicationTimes"] += 1
            continue
        if published >= end_of_game_date:
            stats["publishedAfterGameDateEnd"] += 1
            continue
        stats["qualifyingRows"] += 1
        if team is None:
            stats["qualifyingRowsWithoutTeam"] += 1
        qualifying.append(
            {
                "playerId": str(player_id),
                "gameId": str(game_id),
                "team": str(team) if team is not None else None,
                "status": str(status),
                "publishedAt": published.isoformat(),
                "editionId": str(edition_id),
                "gameDate": day.isoformat(),
            }
        )
    stats["qualifyingPlayers"] = len({row["playerId"] for row in qualifying})
    stats["qualifyingGames"] = len({row["gameId"] for row in qualifying})
    return {"rows": qualifying, "stats": dict(stats)}


def build_player_season_teams(
    outcomes: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Associate each player-season with one team from final appearance rows.

    A traded player can have several teams; the primary team is the one with
    the most final appearance rows in that season (tie-break: later last
    appearance, then lexicographically smallest team ID).  The limitation is
    recorded in the manifest; runs are built on the primary team's calendar.
    """
    stats: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for outcome in outcomes:
        player_id = outcome.get("playerId")
        team = outcome.get("team")
        day = _date_text(outcome.get("targetDate"))
        if player_id is None or team is None or day is None:
            continue
        season = season_year_for_date(day)
        key = (str(player_id), season)
        entry = stats[key].setdefault(
            str(team), {"count": 0, "firstDate": day, "lastDate": day}
        )
        entry["count"] += 1
        if day < entry["firstDate"]:
            entry["firstDate"] = day
        if day > entry["lastDate"]:
            entry["lastDate"] = day
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for key, teams in stats.items():
        # Most final appearance rows; tie-break: later last appearance, then
        # the lexicographically smallest team ID for determinism.
        best_count = max(info["count"] for info in teams.values())
        candidates = [
            team for team, info in teams.items() if info["count"] == best_count
        ]
        latest_day = max(teams[team]["lastDate"] for team in candidates)
        candidates = [
            team for team in candidates if teams[team]["lastDate"] == latest_day
        ]
        primary_team = min(candidates)
        result[key] = {
            "team": primary_team,
            "teams": {team: dict(info) for team, info in teams.items()},
            "multiTeam": len(teams) > 1,
            "primaryOutcomeRows": teams[primary_team]["count"],
        }
    return result


def build_absence_games(
    report_rows: Iterable[Mapping[str, Any]],
    played_game_ids: Mapping[str, set[str]],
) -> dict[str, Any]:
    """Turn qualifying report rows into absence games for non-played games."""
    absence: dict[str, set[str]] = defaultdict(set)
    stats = Counter()
    for row in report_rows:
        stats["qualifyingRows"] += 1
        player_id = row["playerId"]
        game_id = row["gameId"]
        if game_id in played_game_ids.get(player_id, set()):
            stats["reportRowsForPlayedGames"] += 1
            continue
        absence[player_id].add(game_id)
        stats["absenceGameRows"] += 1
    stats["absencePlayers"] = len(absence)
    return {"absenceGames": {player: set(games) for player, games in absence.items()}, "stats": dict(stats)}


def _episode_id(player_id: str, season: str, first_missed: Mapping[str, str]) -> str:
    return f"abs|{player_id}|{season}|{first_missed['date']}|{first_missed['gameId']}"


def build_absence_episodes(
    team_calendars: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    absence_games: Mapping[str, set[str]],
    played_game_ids: Mapping[str, set[str]],
    played_dates: Mapping[str, Sequence[str]],
    player_season_teams: Mapping[tuple[str, str], Any],
    *,
    return_window: int = RETURN_WINDOW_TEAM_GAMES,
    horizon_count: int = HORIZON_GAME_COUNT,
) -> dict[str, Any]:
    """Build report-confirmed injury-absence runs and return horizons.

    Inputs are plain mappings (fixture-friendly): completed team calendars,
    per-player absence game IDs, per-player final positive-minute played game
    IDs, per-player sorted played dates, and each player-season's team.

    For every maximal consecutive run of absence games on the player's team
    calendar:

    * the return is the first subsequent team game where the player played,
      required within ``return_window`` team games of the run end;
    * episodes without such a return are retained with ``included=false`` and
      counted separately;
    * horizons are the return game (h0) and the next five verified played
      appearances (h1..h5), skipping unreported DNPs and stopping at season
      end or the start of another report-confirmed absence run.
    """
    episodes: list[dict[str, Any]] = []
    stats = Counter()
    for (player_id, season), info in sorted(player_season_teams.items()):
        team = info.get("team") if isinstance(info, Mapping) else info
        if not team:
            stats["seasonsWithoutTeam"] += 1
            continue
        calendar = list(team_calendars.get((str(team), season)) or ())
        if not calendar:
            stats["seasonsWithoutCalendar"] += 1
            continue
        absent = absence_games.get(player_id, set())
        played = played_game_ids.get(player_id, set())
        played_list = sorted(str(day)[:10] for day in played_dates.get(player_id, ()) or ())
        index = 0
        while index < len(calendar):
            if calendar[index]["gameId"] not in absent:
                index += 1
                continue
            end = index
            while (
                end + 1 < len(calendar)
                and calendar[end + 1]["gameId"] in absent
            ):
                end += 1
            run_games = [
                {"gameId": calendar[pos]["gameId"], "date": calendar[pos]["date"]}
                for pos in range(index, end + 1)
            ]
            first_missed = run_games[0]
            last_missed = run_games[-1]
            length = end - index + 1
            prior_played_date = next(
                (day for day in reversed(played_list) if day < first_missed["date"]),
                None,
            )
            base: dict[str, Any] = {
                "recordType": "absenceEpisode",
                "episodeId": _episode_id(player_id, season, first_missed),
                "playerId": player_id,
                "season": season,
                "team": str(team),
                "firstMissedDate": first_missed["date"],
                "lastMissedDate": last_missed["date"],
                "absenceLengthGames": length,
                "absenceLengthBucket": absence_length_bucket(length),
                "runGameIds": [game["gameId"] for game in run_games],
                "runGames": run_games,
                "priorPlayedDate": prior_played_date,
                "returnDate": None,
                "returnGameId": None,
                "returnedWithinWindow": False,
                "interveningDnpGameIds": [],
                "postReturnDnpGameIds": [],
                "horizonGames": [],
                "horizonGameIds": [],
                "horizonDates": [],
                "horizonCount": 0,
                "censored": True,
                "censorReason": None,
                "linkedGameIds": [game["gameId"] for game in run_games],
                "included": False,
                "exclusionReason": None,
            }
            # Locate the first subsequent team game where the player played.
            # If another report-confirmed absence run starts before any played
            # game, this run has no clean return (a report gap / ambiguous
            # episode); exclude it and let the later run own the return so
            # episode horizons cannot overlap.
            return_pos = None
            new_run_before_return = False
            limit = min(len(calendar) - 1, end + return_window)
            pos = end + 1
            while pos <= limit:
                game_id = calendar[pos]["gameId"]
                if game_id in played:
                    return_pos = pos
                    break
                if game_id in absent:
                    new_run_before_return = True
                    break
                pos += 1
            if return_pos is None:
                stats["runs"] += 1
                stats["excludedRuns"] += 1
                if new_run_before_return:
                    base["exclusionReason"] = "new_absence_run_before_return"
                    stats["excludedNewRunBeforeReturn"] += 1
                    stats["excludedAmbiguousReportGap"] += 1
                elif end + 1 >= len(calendar):
                    base["exclusionReason"] = "season_end_before_return"
                    stats["excludedSeasonEnd"] += 1
                else:
                    base["exclusionReason"] = "no_played_appearance_within_10_team_games"
                    stats["excludedNoReturnWithinWindow"] += 1
                episodes.append(base)
                index = end + 1
                continue
            return_game = calendar[return_pos]
            intervening = [
                {"gameId": calendar[pos]["gameId"], "date": calendar[pos]["date"]}
                for pos in range(end + 1, return_pos)
            ]
            base.update(
                {
                    "returnDate": return_game["date"],
                    "returnGameId": return_game["gameId"],
                    "returnedWithinWindow": True,
                    "interveningDnpGameIds": [game["gameId"] for game in intervening],
                    "included": True,
                    "censored": False,
                }
            )
            # Follow-up horizons: h0 = return game, then five verified played
            # appearances, stopping at season end or a new report-confirmed run.
            horizons = [
                {"gameId": return_game["gameId"], "date": return_game["date"]}
            ]
            post_return_dnps: list[dict[str, str]] = []
            censor_reason: str | None = None
            cursor = return_pos + 1
            while cursor < len(calendar) and len(horizons) < horizon_count:
                game = calendar[cursor]
                if game["gameId"] in played:
                    horizons.append({"gameId": game["gameId"], "date": game["date"]})
                elif game["gameId"] in absent:
                    censor_reason = "new_absence_run"
                    break
                else:
                    post_return_dnps.append(
                        {"gameId": game["gameId"], "date": game["date"]}
                    )
                cursor += 1
            if len(horizons) >= horizon_count:
                censor_reason = None
            elif censor_reason is None:
                censor_reason = "season_end"
            base.update(
                {
                    "horizonGames": horizons,
                    "horizonGameIds": [game["gameId"] for game in horizons],
                    "horizonDates": [game["date"] for game in horizons],
                    "horizonCount": len(horizons),
                    "censored": len(horizons) < horizon_count,
                    "censorReason": censor_reason,
                    "postReturnDnpGameIds": [
                        game["gameId"] for game in post_return_dnps
                    ],
                    "postReturnDnpGames": post_return_dnps,
                    "linkedGameIds": [
                        *[game["gameId"] for game in run_games],
                        *[game["gameId"] for game in intervening],
                        *[game["gameId"] for game in post_return_dnps],
                        *[game["gameId"] for game in horizons],
                    ],
                }
            )
            stats["runs"] += 1
            stats["includedRuns"] += 1
            if base["censored"]:
                stats["censoredEpisodes"] += 1
                stats[f"censor:{base['censorReason']}"] += 1
            else:
                stats["completeHorizonEpisodes"] += 1
            episodes.append(base)
            index = end + 1
    episodes.sort(
        key=lambda item: (
            item["playerId"],
            item["season"],
            item["firstMissedDate"],
            item["episodeId"],
        )
    )
    return {"episodes": episodes, "stats": dict(stats)}


def absence_state_at_origin(
    episodes: Iterable[Mapping[str, Any]],
    origin_date: Any,
    played_rows: Sequence[Mapping[str, Any]] | None,
    *,
    recent_appearance_window: int = 5,
) -> dict[str, Any]:
    """Origin-known absence state used to gate the absence anchor event.

    ``origin_date`` is the strict known-date bound (the origin's UTC date for
    a noon-UTC origin).  A candidate episode qualifies when either

    * its first missed team game is strictly before the origin and the player
      has not returned by the origin (return date is None or >= origin), or
    * the return date is strictly before the origin and the return game is
      within the last five origin-known verified played appearances.

    The most recent absence start wins.  Returns ``found=false`` when neither
    condition holds, so callers fall back to career_start/block_start.
    """
    origin_day = _date_text(origin_date)
    if origin_day is None:
        return {"found": False}
    origin = _parse_date(origin_day)
    if origin is None:
        return {"found": False}
    rows = list(played_rows or ())
    # Accept raw history rows by normalizing when needed.
    if rows and "minutes" not in rows[0]:
        rows = normalize_played_rows(rows)
    best: tuple[tuple[str, int, str], dict[str, Any]] | None = None
    for episode in episodes or ():
        start_text = _date_text(episode.get("firstMissedDate"))
        if start_text is None:
            continue
        start = _parse_date(start_text)
        if start is None or start >= origin:
            continue
        return_text = _date_text(episode.get("returnDate"))
        return_day = _parse_date(return_text) if return_text else None
        active = return_day is None or return_day >= origin
        recent = False
        appearances_since_return: int | None = None
        if return_day is not None and return_day < origin:
            count = sum(
                1
                for row in rows
                if str(row.get("date"))[:10] >= return_text
            )
            appearances_since_return = count
            recent = 1 <= count <= recent_appearance_window
        if not (active or recent):
            continue
        candidate = {
            "found": True,
            "originDate": origin_day,
            "episodeId": episode.get("episodeId"),
            "absenceStartDate": start_text,
            "returnDate": return_text,
            "activeRun": bool(active),
            "recentReturn": bool(recent),
            "appearancesSinceReturn": appearances_since_return,
            "includedEpisode": bool(episode.get("included")),
            "absenceLengthGames": episode.get("absenceLengthGames"),
            "absenceLengthBucket": episode.get("absenceLengthBucket"),
        }
        key = (start_text, 1 if active else 0, str(episode.get("episodeId")))
        if best is None or key > best[0]:
            best = (key, candidate)
    if best is None:
        return {
            "found": False,
            "originDate": origin_day,
            "activeRun": False,
            "recentReturn": False,
            "episodeId": None,
            "absenceStartDate": None,
            "returnDate": None,
            "appearancesSinceReturn": None,
        }
    return best[1]


# ---------------------------------------------------------------------------
# Anchor selection
# ---------------------------------------------------------------------------


def last_played_before(played_dates: Iterable[Any] | None, event_date: Any) -> str | None:
    """Latest played date strictly before ``event_date`` (YYYY-MM-DD)."""
    event_text = _date_text(event_date)
    if event_text is None:
        return None
    dates = sorted(
        text
        for text in (_date_text(value) for value in (played_dates or ()))
        if text is not None and text < event_text
    )
    return dates[-1] if dates else None


def select_anchor(
    *,
    role_trigger_date: Any = None,
    absence_start_date: Any = None,
    true_rookie: bool = False,
    prior_verified_appearances: int | None = 0,
    block_prior_fit_date: Any = None,
    played_dates: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Select ``anchorKind``, ``anchorEventDate`` and ``fixedThroughDate``.

    * Event anchors: the most recent of the role-trigger date and the origin-
      gated absence-start date.  ``fixedThroughDate`` is the last played game
      strictly before the event (``null`` if none).
    * Else a true rookie with at most five prior appearances uses
      ``career_start`` with ``fixedThroughDate=null``.
    * Else ``block_start`` with ``fixedThroughDate`` equal to the block's
      prior-pool fit date minus one day.

    ``block_prior_fit_date`` is the UTC date of the block's prior-pool fit
    origin (e.g. ``"2025-11-15"`` for development).
    """
    events: list[tuple[str, str]] = []
    role_text = _date_text(role_trigger_date)
    if role_text:
        events.append((role_text, "role_change"))
    absence_text = _date_text(absence_start_date)
    if absence_text:
        events.append((absence_text, "injury_return"))
    if events:
        # Most recent event date; on a tie prefer role_change deterministically.
        events.sort(key=lambda item: (item[0], 1 if item[1] == "role_change" else 0))
        event_date, kind = events[-1]
        return {
            "anchorKind": kind,
            "anchorEventDate": event_date,
            "fixedThroughDate": last_played_before(played_dates, event_date),
        }
    prior = prior_verified_appearances if prior_verified_appearances is not None else 0
    if true_rookie and 0 <= int(prior) <= EARLY_ROOKIE_MAX_PRIOR:
        return {
            "anchorKind": "career_start",
            "anchorEventDate": None,
            "fixedThroughDate": None,
        }
    prior_fit_day = _parse_date(block_prior_fit_date)
    if prior_fit_day is None:
        raise ValueError("block_prior_fit_date is required for a block_start anchor")
    return {
        "anchorKind": "block_start",
        "anchorEventDate": None,
        "fixedThroughDate": (prior_fit_day - timedelta(days=1)).isoformat(),
    }


def stable_role(
    *,
    true_rookie: bool,
    prior_verified_appearances: int | None,
    injury_return: bool,
    role_change: bool,
    one_game_spike: bool,
) -> bool:
    """Frozen stable-role exclusion: early rookies, returns, role, spikes."""
    prior = prior_verified_appearances or 0
    early_rookie = bool(true_rookie and prior <= EARLY_ROOKIE_MAX_PRIOR)
    return not (early_rookie or injury_return or role_change or one_game_spike)


# ---------------------------------------------------------------------------
# Replay evidence helper
# ---------------------------------------------------------------------------


def primary_weights() -> dict[str, float]:
    """Primary Sleeper scoring weights (fallback for origin evidence)."""
    try:
        from . import ml_replay as _ml_replay

        return dict(_ml_replay.PRIMARY_WEIGHTS)
    except Exception:  # pragma: no cover - defensive fallback
        return dict(PRIMARY_SCORING_WEIGHTS)


def origin_histories(
    index: Any,
    origin: str,
    *,
    fallback_weights: Mapping[str, float] | None = None,
    target_date: Any = None,
    league: str | None = None,
    season: str | None = None,
    roster: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Call ``EvidenceIndex.evidence`` once for an origin and return histories.

    Uses the frozen origin-evidence policy: strict noon-UTC date bound,
    appearances only, no team/role/injury/opportunity/schedule evidence and no
    calibration.  Only origin-known played rows should be counted from the
    result; the prepared-case script calls this once per distinct origin.
    """
    evidence = index.evidence(
        origin,
        target_date=target_date if target_date is not None else str(origin)[:10],
        policy="strict",
        include_team=False,
        include_role_events=False,
        include_injuries=False,
        include_opportunity=False,
        include_schedule=False,
        calibration_mode="none",
        fallback_weights=dict(fallback_weights or primary_weights()),
        fallback_scoring_provenance="online_cohorts_primary_fallback",
        league=league,
        season=season,
        roster=roster,
    )
    return evidence.get("histories") or {}
