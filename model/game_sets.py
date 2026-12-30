"""Shared Lock-In game-set resolution and coverage semantics.

This module is the single contract for turning a requested game set (explicit
``gameIds`` or the implicit applicable games for a player/week/date query) into
usable, omitted and status-excluded game IDs with explicit reasons.  It is
shared by comparison responses, saved decision odds, decision finalization and
weekly replay/evaluation evidence.

The probability model itself is owned by the weekly path modules; this module
only decides which games are part of the requested set, which games contribute
a played-game distribution and why omitted games were not used.
"""
from __future__ import annotations

import copy
import math

import numpy as np

COVERAGE_SCHEMA_VERSION = "lockin-game-set-coverage-1"
SEMANTICS_VERSION = "lockin-game-set-semantics-1"

REASON_USABLE = "usable"
REASON_OFFICIAL_STATUS_ZERO = "official_status_zero"
REASON_UNAVAILABLE = "unavailable_forecast"
REASON_ABSENT_DRAWS = "absent_draws"
REASON_INVALID_DRAWS = "invalid_draws"
REASON_WRONG_WEEK = "wrong_week"
REASON_DATE_FILTERED = "date_filtered"
REASON_NOT_APPLICABLE = "not_applicable_to_player"
REASON_UNRECOGNIZED = "unrecognized_game_id"
REASON_PLAYER_FORECAST_UNAVAILABLE = "player_forecast_unavailable"
REASON_DUPLICATE = "duplicate_requested_id"

# Weekly replay / grading reason vocabulary.  Existing exclusion reason strings
# are preserved; these codes provide the shared game-set explanation layer.
REASON_PENDING_FINAL = "pending_final"
REASON_SELECTED_DNP_UNVERIFIABLE = "selected_dnp_unverifiable"
REASON_AMBIGUOUS_ELIGIBILITY = "ambiguous_eligibility"
REASON_RESCHEDULE_PENDING = "reschedule_pending_verification"
REASON_TEAM_CHANGED = "team_changed_or_roster_unavailable"
REASON_MOVED_OUTSIDE_WEEK = "moved_outside_selected_week"
REASON_FORECAST_UNAVAILABLE = "forecast_unavailable"
REASON_GAME_NOT_IN_SCHEDULE = "game_not_in_schedule"
REASON_SCHEDULE_METADATA_UNAVAILABLE = "schedule_metadata_unavailable"
REASON_SCHEDULE_TEAM_MISMATCH = "schedule_team_mismatch"
REASON_SCHEDULE_TIPOFF_UNAVAILABLE = "schedule_tipoff_unavailable"
REASON_SCHEDULE_TIPOFF_INVALID = "schedule_tipoff_invalid"
REASON_FORECAST_ISSUE_AT_OR_AFTER_TIPOFF = "forecast_issue_at_or_after_tipoff"
REASON_GAME_CANCELLED = "game_cancelled"
REASON_IDENTITY_UNVERIFIED = "identity_unverified"
REASON_CROSS_WEEK_MOVE_UNVERIFIED = "cross_week_move_unverified"
REASON_CROSS_WEEK_MOVE_EXCLUDED = "cross_week_move_excluded"
REASON_UNVERIFIABLE_ELIGIBILITY = "unverifiable_eligibility"
REASON_NO_SELECTED_GAMES = "no_selected_games"
REASON_GAME_COUNT_OUT_OF_RANGE = "selected_game_count_not_1_to_4"
REASON_TEAM_IDENTITY_UNAVAILABLE = "team_identity_unavailable"
REASON_NOT_EVALUATED_AFTER_FAILURE = "not_evaluated_after_event_failure"

CANDIDATE_REASONS = frozenset({
    REASON_USABLE,
    REASON_OFFICIAL_STATUS_ZERO,
    REASON_UNAVAILABLE,
    REASON_ABSENT_DRAWS,
    REASON_INVALID_DRAWS,
})
MISSING_REASONS = frozenset({
    REASON_UNAVAILABLE,
    REASON_ABSENT_DRAWS,
    REASON_INVALID_DRAWS,
    REASON_WRONG_WEEK,
    REASON_DATE_FILTERED,
    REASON_UNRECOGNIZED,
    REASON_PLAYER_FORECAST_UNAVAILABLE,
    REASON_PENDING_FINAL,
    REASON_SELECTED_DNP_UNVERIFIABLE,
    REASON_AMBIGUOUS_ELIGIBILITY,
    REASON_RESCHEDULE_PENDING,
    REASON_TEAM_CHANGED,
    REASON_MOVED_OUTSIDE_WEEK,
    REASON_FORECAST_UNAVAILABLE,
    REASON_GAME_NOT_IN_SCHEDULE,
    REASON_SCHEDULE_METADATA_UNAVAILABLE,
    REASON_SCHEDULE_TEAM_MISMATCH,
    REASON_SCHEDULE_TIPOFF_UNAVAILABLE,
    REASON_SCHEDULE_TIPOFF_INVALID,
    REASON_FORECAST_ISSUE_AT_OR_AFTER_TIPOFF,
    REASON_GAME_CANCELLED,
    REASON_IDENTITY_UNVERIFIED,
    REASON_CROSS_WEEK_MOVE_UNVERIFIED,
    REASON_CROSS_WEEK_MOVE_EXCLUDED,
    REASON_UNVERIFIABLE_ELIGIBILITY,
    REASON_TEAM_IDENTITY_UNAVAILABLE,
    REASON_NOT_EVALUATED_AFTER_FAILURE,
})
INELIGIBLE_REASONS = frozenset({
    REASON_OFFICIAL_STATUS_ZERO,
    REASON_UNAVAILABLE,
    REASON_ABSENT_DRAWS,
    REASON_INVALID_DRAWS,
})

# Additive response/odds keys that must not change the canonical decision
# identity hash (saved decision IDs from the baseline contract stay stable).
COVERAGE_ADDITIVE_KEYS = frozenset({
    "requestedGameIds",
    "requestedGameIdsRaw",
    "requestedGameSetSource",
    "duplicateGameIds",
    "usableGameIds",
    "eligibleGameIds",
    "distributionGameIds",
    "officialStatusZeroGameIds",
    "ineligibleGameIds",
    "unavailableGameIds",
    "absentDrawGameIds",
    "invalidDrawGameIds",
    "wrongWeekGameIds",
    "dateFilteredGameIds",
    "notApplicableGameIds",
    "unrecognizedGameIds",
    "playerForecastUnavailableGameIds",
    "omittedGameIds",
    "omitted",
    "omittedByReason",
    "coverageStatus",
    "complete",
    "partial",
    "probabilityStatus",
    "probabilityGameIds",
    "gameSetCoverage",
})


def _game_id(value):
    if value is None:
        return ""
    return str(value)


def _as_int(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _text_or_none(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def normalize_requested_ids(value):
    """Return raw requested IDs preserving order and duplicates.

    A set has no user order and is sorted for deterministic output.  Strings
    are treated as a comma-separated request list.
    """
    if isinstance(value, str):
        return [part.strip() for part in value.split(",")]
    if isinstance(value, set):
        return sorted(_game_id(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [_game_id(item) for item in value]
    return [_game_id(value)]


def _unique_with_duplicates(raw):
    seen = set()
    unique = []
    duplicate_ids = []
    duplicate_seen = set()
    for gid in raw:
        if gid in seen:
            if gid not in duplicate_seen:
                duplicate_ids.append(gid)
                duplicate_seen.add(gid)
            continue
        seen.add(gid)
        unique.append(gid)
    return unique, duplicate_ids


def parse_draws(raw):
    """Validate saved draw values without raising.

    Returns ``(draws, issue)`` where ``issue`` is one of ``None``, ``missing``,
    ``empty``, ``invalid_type``, ``non_numeric`` or ``non_finite``.
    """
    if raw is None:
        return [], "missing"
    if not isinstance(raw, (list, tuple, np.ndarray)):
        return None, "invalid_type"
    draws = []
    try:
        values = list(raw)
    except TypeError:
        return None, "invalid_type"
    for value in values:
        if isinstance(value, bool):
            return None, "non_numeric"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, "non_numeric"
        if not math.isfinite(number):
            return None, "non_finite"
        draws.append(number)
    if not draws:
        return [], "empty"
    return draws, None


def finite_draws(raw):
    return parse_draws(raw)[0] or []


def _is_forecast_game(game):
    if not isinstance(game, dict):
        return False
    return any(key in game for key in ("forecastBasis", "_draws", "forecastId"))


def _game_team_tokens(game, aliases=None):
    tokens = set()
    if not isinstance(game, dict):
        return tokens
    for key in ("homeTeamId", "awayTeamId", "home", "away", "teamId", "team"):
        value = game.get(key)
        if value not in (None, ""):
            text = str(value).strip()
            tokens.add(text.upper())
            if aliases:
                mapped = aliases.get(text) or aliases.get(text.upper())
                if mapped is not None:
                    tokens.add(str(mapped).upper())
    return tokens


def team_tokens(values, aliases=None):
    tokens = set()
    for value in values or ():
        if value in (None, ""):
            continue
        text = str(value).strip()
        tokens.add(text.upper())
        if aliases:
            mapped = aliases.get(text) or aliases.get(text.upper())
            if mapped is not None:
                tokens.add(str(mapped).upper())
    return tokens


def _date_range(context):
    raw = (context or {}).get("dateRange") or {}
    if isinstance(raw, dict):
        start = _text_or_none(raw.get("start") or raw.get("from"))
        end = _text_or_none(raw.get("end") or raw.get("to"))
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        start = _text_or_none(raw[0])
        end = _text_or_none(raw[1])
    else:
        start = _text_or_none((context or {}).get("start"))
        end = _text_or_none((context or {}).get("end"))
    if not start and not end:
        return None
    return {"start": start, "end": end}


def _date_outside_range(day, date_range):
    if not date_range or not day:
        return False
    text = str(day)[:10]
    start = date_range.get("start")
    end = date_range.get("end")
    if start and text < str(start)[:10]:
        return True
    if end and text > str(end)[:10]:
        return True
    return False


def _forecast_classification(game):
    basis = game.get("forecastBasis")
    basis = "assumes_playing" if basis in (None, "") else str(basis)
    if basis == "official_status_zero":
        return {
            "reason": REASON_OFFICIAL_STATUS_ZERO,
            "detail": ("official Doubtful/Out zero rule; excluded from the "
                       "played-game draw distribution"),
            "draws": [],
            "basis": basis,
        }
    if basis == "unavailable":
        return {
            "reason": REASON_UNAVAILABLE,
            "detail": "saved forecast basis is unavailable",
            "draws": [],
            "basis": basis,
        }
    draws, issue = parse_draws(game.get("_draws"))
    if issue in {"missing", "empty"}:
        return {
            "reason": REASON_ABSENT_DRAWS,
            "detail": f"{basis} forecast has no usable draws ({issue})",
            "draws": [],
            "basis": basis,
        }
    if issue is not None:
        return {
            "reason": REASON_INVALID_DRAWS,
            "detail": f"saved draws are invalid ({issue})",
            "draws": None,
            "basis": basis,
        }
    return {
        "reason": REASON_USABLE,
        "detail": "usable played-game draw distribution",
        "draws": draws,
        "basis": basis,
    }


def _entry(game_id, reason, detail, *, forecast=None, schedule=None,
           draws=None, week=None, date=None, basis=None):
    return {
        "gameId": game_id,
        "reason": reason,
        "status": reason,
        "detail": detail,
        "forecast": forecast,
        "schedule": schedule,
        "draws": draws,
        "week": week,
        "date": date,
        "forecastBasis": basis,
        "forecastId": (forecast or {}).get("forecastId") if forecast else None,
    }


def make_entry(game_id, reason, detail, **kwargs):
    return _entry(_game_id(game_id), reason, detail, **kwargs)


def _classify_one(game_id, *, input_by_id, player_by_id, schedule_by_id,
                  other_player_ids, player_tokens, date_range, requested_week,
                  aliases):
    input_game = input_by_id.get(game_id)
    player_game = player_by_id.get(game_id) if player_by_id else None
    forecast = None
    if _is_forecast_game(input_game):
        forecast = input_game
    elif _is_forecast_game(player_game):
        forecast = player_game
    schedule = schedule_by_id.get(game_id) if schedule_by_id else None
    known_week = _as_int((forecast or {}).get("week"))
    if known_week is None and schedule is not None:
        known_week = _as_int(schedule.get("week"))
    if known_week is None and isinstance(input_game, dict):
        known_week = _as_int(input_game.get("week"))
    if known_week is None and isinstance(player_game, dict):
        known_week = _as_int(player_game.get("week"))
    known_date = None
    for source in (forecast, schedule,
                   input_game if isinstance(input_game, dict) else None,
                   player_game if isinstance(player_game, dict) else None):
        if isinstance(source, dict):
            candidate = source.get("date")
            if candidate not in (None, ""):
                known_date = str(candidate)
                break

    if _date_outside_range(known_date, date_range):
        start = (date_range or {}).get("start")
        end = (date_range or {}).get("end")
        return _entry(
            game_id, REASON_DATE_FILTERED,
            f"game date {str(known_date)[:10]} is outside requested date range "
            f"{start or 'open'}..{end or 'open'}",
            forecast=forecast, schedule=schedule, week=known_week,
            date=known_date, basis=(forecast or {}).get("forecastBasis"))

    if requested_week is not None and known_week is not None:
        if int(known_week) != int(requested_week):
            return _entry(
                game_id, REASON_WRONG_WEEK,
                f"game week {known_week} does not match requested week {requested_week}",
                forecast=forecast, schedule=schedule, week=known_week,
                date=known_date, basis=(forecast or {}).get("forecastBasis"))

    if forecast is not None:
        classified = _forecast_classification(forecast)
        return _entry(
            game_id, classified["reason"], classified["detail"],
            forecast=forecast, schedule=schedule, draws=classified["draws"],
            week=known_week, date=known_date, basis=classified["basis"])

    if schedule is not None:
        tokens = _game_team_tokens(schedule, aliases)
        if player_tokens and (tokens & player_tokens):
            return _entry(
                game_id, REASON_PLAYER_FORECAST_UNAVAILABLE,
                "player's team is scheduled but no saved forecast row exists for this game",
                schedule=schedule, week=known_week, date=known_date)
        return _entry(
            game_id, REASON_NOT_APPLICABLE,
            "scheduled game does not involve this player's team",
            schedule=schedule, week=known_week, date=known_date)

    if game_id in other_player_ids:
        return _entry(
            game_id, REASON_NOT_APPLICABLE,
            "game appears only in other players' saved forecasts; not applicable to this player",
            week=known_week, date=known_date)

    if isinstance(input_game, dict):
        return _entry(
            game_id, REASON_ABSENT_DRAWS,
            "requested game entry has no saved forecast draws",
            week=known_week, date=known_date)

    return _entry(
        game_id, REASON_UNRECOGNIZED,
        "game ID was not found in the requested forecast, schedule, or other player forecasts",
        week=known_week, date=known_date)


def _build_coverage(entries, *, source, week, date_range, requested_raw,
                    duplicate_ids, selected_order=None):
    requested_ids = [entry["gameId"] for entry in entries]
    usable_entries = [entry for entry in entries if entry["reason"] == REASON_USABLE]
    omitted_entries = [entry for entry in entries if entry["reason"] != REASON_USABLE]

    def ids_for(reasons):
        wanted = set(reasons)
        return [entry["gameId"] for entry in entries if entry["reason"] in wanted]

    usable_ids = [entry["gameId"] for entry in usable_entries]
    selected_ids = (list(selected_order)
                    if selected_order is not None
                    and set(selected_order) == set(usable_ids)
                    else usable_ids)
    missing_ids = ids_for(MISSING_REASONS)
    omitted = [
        {"gameId": entry["gameId"], "reason": entry["reason"],
         "detail": entry["detail"]}
        for entry in omitted_entries
    ]
    omitted_by_reason = {}
    for entry in omitted_entries:
        omitted_by_reason.setdefault(entry["reason"], []).append(entry["gameId"])
    if duplicate_ids:
        omitted_by_reason[REASON_DUPLICATE] = list(duplicate_ids)

    if not requested_ids:
        status = "empty"
    elif not omitted_entries:
        status = "complete"
    elif usable_ids:
        status = "partial"
    else:
        status = "unavailable"
    probability_status = "available" if usable_ids else "unavailable"
    reason_codes = []
    if usable_ids:
        reason_codes.append(REASON_USABLE)
    for entry in omitted_entries:
        if entry["reason"] not in reason_codes:
            reason_codes.append(entry["reason"])
    if duplicate_ids and REASON_DUPLICATE not in reason_codes:
        reason_codes.append(REASON_DUPLICATE)

    duplicate_samples = []
    for gid in duplicate_ids:
        occurrences = [index for index, raw_gid in enumerate(requested_raw)
                       if raw_gid == gid]
        duplicate_samples.append({
            "gameId": gid,
            "reason": REASON_DUPLICATE,
            "detail": (f"game ID requested {len(occurrences)} times at positions "
                       f"{occurrences}; first occurrence classified"),
            "occurrences": len(occurrences),
            "positions": occurrences,
        })
    counts = {
        "requested": len(requested_ids),
        "uniqueRequested": len(requested_ids),
        "rawRequested": len(requested_raw),
        "duplicate": len(duplicate_ids),
        "usable": len(usable_ids),
        "selected": len(selected_ids),
        "distribution": len(usable_ids),
        "probability": len(usable_ids) if usable_ids else 0,
        "officialStatusZero": len(ids_for({REASON_OFFICIAL_STATUS_ZERO})),
        "ineligible": len(ids_for(INELIGIBLE_REASONS)),
        "unavailable": len(ids_for({REASON_UNAVAILABLE})),
        "absentDraws": len(ids_for({REASON_ABSENT_DRAWS})),
        "invalidDraws": len(ids_for({REASON_INVALID_DRAWS})),
        "wrongWeek": len(ids_for({REASON_WRONG_WEEK})),
        "dateFiltered": len(ids_for({REASON_DATE_FILTERED})),
        "notApplicable": len(ids_for({REASON_NOT_APPLICABLE})),
        "unrecognized": len(ids_for({REASON_UNRECOGNIZED})),
        "playerForecastUnavailable": len(ids_for(
            {REASON_PLAYER_FORECAST_UNAVAILABLE})),
        "omitted": len(omitted_entries),
    }
    coverage = {
        "schemaVersion": COVERAGE_SCHEMA_VERSION,
        "semanticsVersion": SEMANTICS_VERSION,
        "source": source,
        "requestedGameSetSource": source,
        "week": week,
        "requestedWeek": week,
        "dateRange": date_range,
        "requestedGameIds": requested_ids,
        "requestedGameIdsRaw": list(requested_raw),
        "duplicateGameIds": list(duplicate_ids),
        "usableGameIds": list(usable_ids),
        "selectedGameIds": list(selected_ids),
        "distributionGameIds": list(selected_ids),
        "probabilityGameIds": list(selected_ids) if usable_ids else [],
        "officialStatusZeroGameIds": ids_for({REASON_OFFICIAL_STATUS_ZERO}),
        "ineligibleGameIds": ids_for(INELIGIBLE_REASONS),
        "unavailableGameIds": ids_for({REASON_UNAVAILABLE}),
        "absentDrawGameIds": ids_for({REASON_ABSENT_DRAWS}),
        "invalidDrawGameIds": ids_for({REASON_INVALID_DRAWS}),
        "wrongWeekGameIds": ids_for({REASON_WRONG_WEEK}),
        "dateFilteredGameIds": ids_for({REASON_DATE_FILTERED}),
        "notApplicableGameIds": ids_for({REASON_NOT_APPLICABLE}),
        "unrecognizedGameIds": ids_for({REASON_UNRECOGNIZED}),
        "playerForecastUnavailableGameIds": ids_for(
            {REASON_PLAYER_FORECAST_UNAVAILABLE}),
        "missingGameIds": list(missing_ids),
        "omittedGameIds": [entry["gameId"] for entry in omitted_entries],
        "omitted": omitted,
        "omittedByReason": omitted_by_reason,
        "duplicateEntries": duplicate_samples,
        "reasonCodes": reason_codes,
        "counts": counts,
        "status": status,
        "coverageStatus": status,
        "complete": status == "complete",
        "partial": status == "partial",
        "usableSubsetOnly": status == "partial",
        "probabilityStatus": probability_status,
    }
    return coverage


def coverage_from_entries(entries, *, source="explicit", week=None,
                          date_range=None, requested_raw=None,
                          duplicate_ids=None, selected_order=None,
                          requested_ids=None):
    """Build canonical coverage from explicitly supplied game entries."""
    raw = (list(requested_raw) if requested_raw is not None
           else list(requested_ids) if requested_ids is not None
           else [entry["gameId"] for entry in entries])
    unique, inferred_duplicates = _unique_with_duplicates(raw)
    duplicate_ids = list(duplicate_ids) if duplicate_ids is not None else inferred_duplicates
    return _build_coverage(
        list(entries), source=source, week=week, date_range=date_range,
        requested_raw=raw, duplicate_ids=duplicate_ids,
        selected_order=selected_order)


def resolve_game_set(games, *, week=None, requested_ids=None, context=None):
    """Resolve one requested game set for one week context.

    ``requested_ids=None`` resolves the implicit applicable game set for
    ``week`` from the caller-supplied applicable ``games`` list.  Explicit
    ``requested_ids`` preserves raw order and duplicates and uses the supplied
    context (full player forecasts, schedule metadata, other players' forecast
    IDs and date range) to classify requested IDs that are not in the
    applicable list.
    """
    context = context or {}
    games = list(games or [])
    input_by_id = {}
    input_order = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = _game_id(game.get("gameId"))
        if not gid:
            continue
        if gid not in input_by_id:
            input_order.append(gid)
        input_by_id[gid] = game

    player_games = context.get("playerGames")
    if player_games is None:
        player_by_id = input_by_id
        player_order = input_order
    else:
        player_by_id = {}
        player_order = []
        for game in player_games or []:
            if not isinstance(game, dict):
                continue
            gid = _game_id(game.get("gameId"))
            if not gid:
                continue
            if gid not in player_by_id:
                player_order.append(gid)
            player_by_id[gid] = game

    schedule_by_id = {}
    for gid, game in (context.get("scheduleGamesById") or {}).items():
        if isinstance(game, dict):
            schedule_by_id[_game_id(game.get("gameId", gid))] = game
    other_player_ids = set()
    for value in (context.get("otherPlayerGameIds") or ()):
        if value not in (None, ""):
            other_player_ids.add(_game_id(value))
    for gid in (context.get("otherPlayerGamesById") or {}):
        other_player_ids.add(_game_id(gid))
    aliases = context.get("teamAliases") or {}
    player_tokens = team_tokens(context.get("playerTeams") or (), aliases)
    date_range = _date_range(context)

    source = "explicit" if requested_ids is not None else "implicit"
    if source == "explicit":
        raw = normalize_requested_ids(requested_ids)
    else:
        # The implicit requested set is exactly the caller's applicable game
        # list for this week (already date-filtered by the lookup).  Do not
        # silently add games outside the caller's forecast/date selection.
        raw = []
        for gid in input_order:
            game = input_by_id.get(gid) or {}
            if week is not None:
                game_week = _as_int(game.get("week"))
                if game_week is None or int(game_week) != int(week):
                    continue
            raw.append(gid)

    requested_unique, duplicate_ids = _unique_with_duplicates(raw)

    entries = []
    for gid in requested_unique:
        entry = _classify_one(
            gid, input_by_id=input_by_id, player_by_id=player_by_id,
            schedule_by_id=schedule_by_id, other_player_ids=other_player_ids,
            player_tokens=player_tokens, date_range=date_range,
            requested_week=week, aliases=aliases)
        entries.append(entry)
    coverage = _build_coverage(
        entries, source=source, week=week, date_range=date_range,
        requested_raw=raw, duplicate_ids=duplicate_ids)
    return {
        "source": source,
        "week": week,
        "requestedWeek": week,
        "dateRange": date_range,
        "requestedGameIdsRaw": list(raw),
        "requestedGameIds": requested_unique,
        "duplicateGameIds": duplicate_ids,
        "entries": entries,
        "entriesById": {entry["gameId"]: entry for entry in entries},
        "coverage": coverage,
    }


def insight_detail_for_reason(reason):
    return {
        REASON_USABLE: "usable played-game draw distribution",
        REASON_OFFICIAL_STATUS_ZERO: "official status-zero rule excluded game",
        REASON_UNAVAILABLE: "forecast basis unavailable",
        REASON_ABSENT_DRAWS: "saved forecast has no draws",
        REASON_INVALID_DRAWS: "saved draws are invalid",
        REASON_WRONG_WEEK: "game belongs to another week",
        REASON_DATE_FILTERED: "game date outside requested date range",
        REASON_NOT_APPLICABLE: "game not applicable to player",
        REASON_UNRECOGNIZED: "unrecognized/missing game ID",
        REASON_PLAYER_FORECAST_UNAVAILABLE: "player forecast unavailable for scheduled game",
        REASON_DUPLICATE: "duplicate requested game ID",
    }.get(reason, reason)


def response_coverage_fields(coverage, *, missing_game_ids=None):
    """Flat additive response fields plus the canonical coverage object."""
    missing = (list(missing_game_ids)
               if missing_game_ids is not None
               else list(coverage.get("missingGameIds") or []))
    return {
        "requestedGameIds": list(coverage.get("requestedGameIds") or []),
        "requestedGameIdsRaw": list(coverage.get("requestedGameIdsRaw") or []),
        "requestedGameSetSource": coverage.get("source"),
        "duplicateGameIds": list(coverage.get("duplicateGameIds") or []),
        "usableGameIds": list(coverage.get("usableGameIds") or []),
        "missingGameIds": missing,
        "officialStatusZeroGameIds": list(
            coverage.get("officialStatusZeroGameIds") or []),
        "ineligibleGameIds": list(coverage.get("ineligibleGameIds") or []),
        "unavailableGameIds": list(coverage.get("unavailableGameIds") or []),
        "absentDrawGameIds": list(coverage.get("absentDrawGameIds") or []),
        "invalidDrawGameIds": list(coverage.get("invalidDrawGameIds") or []),
        "wrongWeekGameIds": list(coverage.get("wrongWeekGameIds") or []),
        "dateFilteredGameIds": list(coverage.get("dateFilteredGameIds") or []),
        "notApplicableGameIds": list(coverage.get("notApplicableGameIds") or []),
        "unrecognizedGameIds": list(coverage.get("unrecognizedGameIds") or []),
        "playerForecastUnavailableGameIds": list(
            coverage.get("playerForecastUnavailableGameIds") or []),
        "omittedGameIds": list(coverage.get("omittedGameIds") or []),
        "omitted": [dict(item) for item in (coverage.get("omitted") or [])],
        "omittedByReason": {
            key: list(value)
            for key, value in (coverage.get("omittedByReason") or {}).items()
        },
        "coverageStatus": coverage.get("status"),
        "complete": bool(coverage.get("complete")),
        "partial": bool(coverage.get("partial")),
        "probabilityStatus": coverage.get("probabilityStatus"),
        "probabilityGameIds": list(coverage.get("probabilityGameIds") or []),
        "gameSetCoverage": copy.deepcopy(coverage),
    }


def decision_coverage_fields(coverage, *, include_selected=True,
                             include_missing=True):
    """Flat coverage aliases for decision rows and finalization payloads.

    ``include_selected``/``include_missing`` let grading payloads keep their
    existing result-level ``selectedGameIds`` and ``missingGameIds`` fields
    while still exposing all coverage evidence additively.
    """
    fields = response_coverage_fields(coverage)
    fields["eligibleGameIds"] = list(coverage.get("usableGameIds") or [])
    fields["distributionGameIds"] = list(
        coverage.get("distributionGameIds")
        or coverage.get("selectedGameIds") or [])
    if include_selected:
        fields["selectedGameIds"] = list(coverage.get("selectedGameIds") or [])
    if not include_missing:
        fields.pop("missingGameIds", None)
    return fields


def odds_identity_view(odds):
    """Return the baseline canonical odds view for decision identity hashing.

    Additive game-set coverage fields are stripped and ``missingGameIds`` is
    normalized to the baseline contract (forecastBasis unavailable only) so
    previously saved decision IDs and A18a identity fixtures remain stable.
    """
    if not isinstance(odds, dict):
        return odds
    view = {
        key: value for key, value in odds.items()
        if key not in COVERAGE_ADDITIVE_KEYS
    }
    if isinstance(view.get("games"), list):
        view = dict(view)
        view["missingGameIds"] = [
            entry.get("gameId") for entry in view["games"]
            if isinstance(entry, dict)
            and entry.get("forecastBasis") == "unavailable"
        ]
    return view


def _entries_from_coverage_lists(odds, decision=None):
    odds = odds or {}
    decision = decision or {}
    requested = list(odds.get("requestedGameIds") or decision.get("gameIds") or [])
    games = odds.get("games") or []
    games_by_id = {_game_id(entry.get("gameId")): entry for entry in games
                   if isinstance(entry, dict)}
    if not requested:
        requested = list(games_by_id)
    selected = set(_game_id(gid) for gid in (odds.get("selectedGameIds") or []))
    missing = set(_game_id(gid) for gid in (odds.get("missingGameIds") or []))
    entries = []
    for raw_gid in requested:
        gid = _game_id(raw_gid)
        entry = games_by_id.get(gid) or {}
        basis = entry.get("forecastBasis")
        if gid in selected:
            entries.append(_entry(gid, REASON_USABLE,
                                  "usable played-game draw distribution",
                                  basis=basis))
            continue
        if basis == "official_status_zero":
            entries.append(_entry(
                gid, REASON_OFFICIAL_STATUS_ZERO,
                "official Doubtful/Out zero rule; excluded from the played-game draw distribution",
                basis=basis))
        elif basis == "unavailable":
            entries.append(_entry(gid, REASON_UNAVAILABLE,
                                  "saved forecast basis is unavailable",
                                  basis=basis))
        elif gid in missing:
            entries.append(_entry(gid, REASON_UNAVAILABLE,
                                  "game was recorded as missing in saved odds",
                                  basis=basis))
        elif entry:
            entries.append(_entry(
                gid, REASON_ABSENT_DRAWS,
                "saved forecast did not contribute draws to the selected distribution",
                basis=basis))
        else:
            entries.append(_entry(
                gid, REASON_UNRECOGNIZED,
                "game was not present in saved odds entries",
                basis=basis))
    return entries, requested


def coverage_from_odds(odds, decision=None, *, week=None):
    """Return a saved decision's canonical game-set coverage.

    New decisions persist ``gameSetCoverage``.  Older saved decisions are
    reconstructed from the immutable baseline odds fields (gameIds,
    selectedGameIds, missingGameIds and per-game forecastBasis); the saved odds
    are never modified.
    """
    odds = odds or {}
    decision = decision or {}
    saved = odds.get("gameSetCoverage")
    if isinstance(saved, dict) and saved.get("schemaVersion") == COVERAGE_SCHEMA_VERSION:
        coverage = copy.deepcopy(saved)
        coverage.setdefault("missingGameIds", list(odds.get("missingGameIds") or []))
        return coverage
    week_value = week
    if week_value is None:
        week_value = odds.get("week", decision.get("week"))
    entries, requested = _entries_from_coverage_lists(odds, decision)
    duplicate_ids = list(odds.get("duplicateGameIds") or [])
    raw = list(odds.get("requestedGameIdsRaw") or requested)
    coverage = _build_coverage(
        entries, source=odds.get("requestedGameSetSource") or "explicit",
        week=week_value, date_range=None, requested_raw=raw,
        duplicate_ids=duplicate_ids,
        selected_order=list(odds.get("selectedGameIds") or []))
    for key in ("officialStatusZeroGameIds", "unrecognizedGameIds",
                "wrongWeekGameIds", "dateFilteredGameIds",
                "notApplicableGameIds", "playerForecastUnavailableGameIds"):
        saved_value = odds.get(key)
        if isinstance(saved_value, list) and saved_value:
            coverage[key] = list(saved_value)
    # Legacy saved odds only listed forecastBasis=unavailable in
    # missingGameIds.  Keep the saved odds field itself immutable, but report
    # every omitted/missing game reason category (including absent draws) in
    # the derived coverage for display and grading.
    return coverage


def coverage_odds_fields(coverage, odds):
    """Build additive saved-odds fields while preserving existing odds fields."""
    fields = response_coverage_fields(
        coverage, missing_game_ids=coverage.get("missingGameIds"))
    fields["missingGameIds"] = list(odds.get("missingGameIds") or coverage.get(
        "missingGameIds") or [])
    return fields


def build_context(*, player_games=None, date_range=None, schedule_games_by_id=None,
                  schedule_available=None, other_player_game_ids=None,
                  player_teams=None, team_aliases=None, player_id=None):
    context = {
        "playerGames": player_games,
        "dateRange": date_range,
        "scheduleGamesById": schedule_games_by_id or {},
        "otherPlayerGameIds": sorted(set(other_player_game_ids or ())),
        "playerTeams": sorted(set(str(value) for value in (player_teams or ())
                                  if value not in (None, ""))),
        "teamAliases": dict(team_aliases or {}),
    }
    if schedule_available is not None:
        context["scheduleAvailable"] = bool(schedule_available)
    if player_id is not None:
        context["playerId"] = str(player_id)
    return context


# ---------------------------------------------------------------------------
# Weekly event/evaluation game-set helpers


def _parse_ts_service(value):
    from datetime import datetime, timezone
    parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _weekly_grade_one(game_id, final_rows, player_id, weights):
    from . import lock_in, replay_targets

    row = (final_rows or {}).get((str(game_id), str(player_id)))
    if row is None:
        return "missing", None
    status = lock_in._classify_appearance(row)
    if status == "dnp":
        return "dnp", row
    if status == "unknown":
        return "ambiguous", row
    # Shared verified label classification: provisional/unverified discipline,
    # partial/corrupt or DNP rows never silently count as a valid played score.
    label = replay_targets.resolve_target_label(
        source_row=row, scoring_weights=weights or {}, grade_cutoff=None)
    label_status = label.get("labelStatus")
    if label_status == replay_targets.LABEL_EXCLUDED_NONAPPEARANCE:
        return "dnp", row
    if label_status in (replay_targets.LABEL_AUTHORITATIVE,
                        replay_targets.LABEL_LEGACY_DIAGNOSTIC):
        value = label.get("labelValue")
        if isinstance(value, bool) or value is None:
            return "ambiguous", row
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            return "ambiguous", row
        return "played", row
    return "ambiguous", row


def classify_weekly_games(requested_ids, *, schedule, final_rows=None,
                          player_id=None, week=None, team_numeric=None,
                          team_abbr=None, issue_time=None, weights=None,
                          source="explicit", date_range=None):
    """Resolve a weekly event's requested game set and per-game evidence.

    This mirrors the existing strict weekly-event validation order in
    ``form_replay.build_weekly_case`` so the legacy exclusion reason string and
    arm-failure shape stay unchanged while adding complete requested/usable/
    omitted coverage.
    """
    schedule = schedule or {}
    by_id = schedule.get("byId") or {}
    teams_map = {str(key): str(value)
                 for key, value in (schedule.get("teams") or {}).items()}
    if teams_map:
        team_abbr = (teams_map.get(str(team_numeric))
                     if team_numeric is not None else None)
    raw = normalize_requested_ids(requested_ids)
    unique, duplicate_ids = _unique_with_duplicates(raw)

    week_dates = set()
    if week is not None:
        try:
            requested_week_int = int(week)
        except (TypeError, ValueError):
            requested_week_int = None
        if requested_week_int is not None:
            for game in (schedule.get("games") or []):
                try:
                    game_week = int(game.get("week") or 0)
                except (TypeError, ValueError):
                    continue
                if game_week == requested_week_int:
                    week_dates.add(str(game.get("date") or "")[:10])

    issue_dt = None
    issue_invalid = False
    if issue_time:
        try:
            issue_dt = _parse_ts_service(str(issue_time))
        except (TypeError, ValueError):
            issue_invalid = True

    team_missing = not team_abbr
    duplicate = bool(duplicate_ids)
    count_invalid = not 1 <= len(unique) <= 4

    per_game = {}
    selected_games = []
    played_rows = {}
    for gid in sorted(unique):
        scheduled = by_id.get(gid)
        if scheduled is None:
            scheduled = by_id.get(str(gid))
        scheduled_date = (str(scheduled.get("date") or "")[:10] or None
                          if isinstance(scheduled, dict) else None)
        if team_missing:
            per_game[gid] = {
                "reason": REASON_TEAM_IDENTITY_UNAVAILABLE,
                "detail": "player team identity is unavailable in the resolved schedule",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        if not isinstance(scheduled, dict):
            per_game[gid] = {
                "reason": REASON_GAME_NOT_IN_SCHEDULE,
                "detail": "scheduled game metadata not found for game ID",
                "schedule": None, "date": None,
            }
            continue
        home = str(scheduled.get("home"))
        away = str(scheduled.get("away"))
        if team_abbr not in {home, away}:
            per_game[gid] = {
                "reason": REASON_SCHEDULE_TEAM_MISMATCH,
                "detail": "scheduled game does not include the player's team",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        tipoff_raw = (scheduled.get("verifiedTipoff")
                      or scheduled.get("effectiveTipoff")
                      or scheduled.get("tipoff")
                      or scheduled.get("scheduledTipoff"))
        if not tipoff_raw:
            per_game[gid] = {
                "reason": REASON_SCHEDULE_TIPOFF_UNAVAILABLE,
                "detail": "scheduled game has no tipoff timestamp",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        try:
            tipoff_dt = _parse_ts_service(str(tipoff_raw))
        except (TypeError, ValueError):
            per_game[gid] = {
                "reason": REASON_SCHEDULE_TIPOFF_INVALID,
                "detail": "scheduled tipoff timestamp is invalid",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        if issue_invalid:
            per_game[gid] = {
                "reason": REASON_SCHEDULE_TIPOFF_INVALID,
                "detail": "weekly forecast issue time is invalid",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        if issue_dt is not None and tipoff_dt <= issue_dt:
            per_game[gid] = {
                "reason": REASON_FORECAST_ISSUE_AT_OR_AFTER_TIPOFF,
                "detail": "weekly forecast issue time is at or after tipoff",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        selected_games.append((gid, scheduled, scheduled_date))
        grade_status, row = _weekly_grade_one(
            gid, final_rows, player_id, weights or {})
        if grade_status == "missing":
            per_game[gid] = {
                "reason": REASON_PENDING_FINAL,
                "detail": "no final appearance row is available for grading",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        if grade_status == "dnp":
            per_game[gid] = {
                "reason": REASON_SELECTED_DNP_UNVERIFIABLE,
                "detail": "selected game has a verified DNP/non-appearance result",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        if grade_status == "ambiguous":
            per_game[gid] = {
                "reason": REASON_AMBIGUOUS_ELIGIBILITY,
                "detail": "final appearance status/eligibility is ambiguous",
                "schedule": scheduled, "date": scheduled_date,
            }
            continue
        played_rows[gid] = row
        actual_date = str(row.get("date") or "")[:10]
        if scheduled_date and actual_date and scheduled_date != actual_date:
            per_game[gid] = {
                "reason": REASON_RESCHEDULE_PENDING,
                "detail": "game appearance date differs from the saved schedule date",
                "schedule": scheduled, "date": scheduled_date,
            }
        elif str(row.get("team")) != str(team_numeric):
            per_game[gid] = {
                "reason": REASON_TEAM_CHANGED,
                "detail": "final appearance team differs from the resolved player team",
                "schedule": scheduled, "date": scheduled_date,
            }
        else:
            per_game[gid] = {
                "reason": REASON_USABLE,
                "detail": "scheduled team game has a verified final result",
                "schedule": scheduled, "date": scheduled_date,
            }
    # A verified played game whose scheduled date is outside the selected week
    # is only checked after the date/team played-game loop in build_weekly_case.
    if week is not None:
        for gid, _scheduled, scheduled_date in selected_games:
            info = per_game.get(gid)
            if info is None or info["reason"] != REASON_USABLE:
                continue
            if scheduled_date not in week_dates:
                info["reason"] = REASON_MOVED_OUTSIDE_WEEK
                info["detail"] = "scheduled game date is outside the selected matchup week"

    def legacy_for(code):
        return {
            REASON_GAME_NOT_IN_SCHEDULE: "SCHEDULE_METADATA_UNAVAILABLE",
            REASON_SCHEDULE_TEAM_MISMATCH: "SCHEDULE_TEAM_MISMATCH",
            REASON_SCHEDULE_TIPOFF_UNAVAILABLE: "SCHEDULE_TIPOFF_UNAVAILABLE",
            REASON_SCHEDULE_TIPOFF_INVALID: "SCHEDULE_TIPOFF_INVALID",
            REASON_FORECAST_ISSUE_AT_OR_AFTER_TIPOFF:
                "forecast_issue_at_or_after_tipoff",
            REASON_PENDING_FINAL: "pending_final",
            REASON_SELECTED_DNP_UNVERIFIABLE: "selected_dnp_unverifiable",
            REASON_AMBIGUOUS_ELIGIBILITY: "ambiguous_eligibility",
            REASON_RESCHEDULE_PENDING: "reschedule_pending_verification",
            REASON_TEAM_CHANGED: "team_changed_or_roster_unavailable",
            REASON_MOVED_OUTSIDE_WEEK: "moved_outside_selected_week",
            REASON_TEAM_IDENTITY_UNAVAILABLE: "TEAM_IDENTITY_UNAVAILABLE",
        }.get(code, legacy_for_default(code))

    def legacy_for_default(code):
        return str(code).upper() if code in {
            REASON_TEAM_IDENTITY_UNAVAILABLE} else code

    exclusion = None
    exclusion_code = None
    if team_missing:
        exclusion = "TEAM_IDENTITY_UNAVAILABLE"
        exclusion_code = REASON_TEAM_IDENTITY_UNAVAILABLE
    elif duplicate:
        exclusion = "DUPLICATE_SELECTED_GAME_ID"
        exclusion_code = REASON_DUPLICATE
    elif count_invalid:
        exclusion = "SELECTED_TEAM_GAMES_NOT_1_TO_4"
        exclusion_code = (REASON_GAME_COUNT_OUT_OF_RANGE if unique
                          else REASON_NO_SELECTED_GAMES)
    else:
        schedule_codes = {
            REASON_GAME_NOT_IN_SCHEDULE, REASON_SCHEDULE_TEAM_MISMATCH,
            REASON_SCHEDULE_TIPOFF_UNAVAILABLE, REASON_SCHEDULE_TIPOFF_INVALID,
            REASON_FORECAST_ISSUE_AT_OR_AFTER_TIPOFF,
            REASON_TEAM_IDENTITY_UNAVAILABLE,
        }
        for gid in sorted(unique):
            code = per_game[gid]["reason"]
            if code in schedule_codes:
                exclusion = legacy_for(code)
                exclusion_code = code
                break
        if exclusion is None:
            if any(per_game[gid]["reason"] == REASON_PENDING_FINAL
                   for gid in unique):
                exclusion = "pending_final"
                exclusion_code = REASON_PENDING_FINAL
            elif any(per_game[gid]["reason"] == REASON_SELECTED_DNP_UNVERIFIABLE
                     for gid in unique):
                exclusion = "selected_dnp_unverifiable"
                exclusion_code = REASON_SELECTED_DNP_UNVERIFIABLE
            elif any(per_game[gid]["reason"] == REASON_AMBIGUOUS_ELIGIBILITY
                     for gid in unique):
                exclusion = "ambiguous_eligibility"
                exclusion_code = REASON_AMBIGUOUS_ELIGIBILITY
            else:
                # build_weekly_case iterates played games in raw selected order
                # and checks date mismatch before team change within each game.
                for gid in unique:
                    if gid not in played_rows:
                        continue
                    code = per_game[gid]["reason"]
                    if code == REASON_RESCHEDULE_PENDING:
                        exclusion = "reschedule_pending_verification"
                        exclusion_code = REASON_RESCHEDULE_PENDING
                        break
                    if code == REASON_TEAM_CHANGED:
                        exclusion = "team_changed_or_roster_unavailable"
                        exclusion_code = REASON_TEAM_CHANGED
                        break
                if exclusion is None:
                    for gid, _scheduled, _scheduled_date in selected_games:
                        if per_game[gid]["reason"] == REASON_MOVED_OUTSIDE_WEEK:
                            exclusion = "moved_outside_selected_week"
                            exclusion_code = REASON_MOVED_OUTSIDE_WEEK
                            break

    entries = []
    for gid in unique:
        info = per_game[gid]
        entries.append(_entry(
            gid, info["reason"], info["detail"],
            schedule=info.get("schedule"), week=week,
            date=info.get("date"),
            basis="assumes_playing" if info["reason"] == REASON_USABLE else None))
    coverage = _build_coverage(
        entries, source=source, week=week, date_range=date_range,
        requested_raw=raw, duplicate_ids=duplicate_ids)
    coverage["weeklyEventUsable"] = exclusion is None
    coverage["eventExclusionReason"] = exclusion
    coverage["eventExclusionReasonCode"] = exclusion_code
    if exclusion is not None:
        if exclusion_code and exclusion_code not in coverage["reasonCodes"]:
            coverage["reasonCodes"].append(exclusion_code)
        # A rejected weekly event uses no subset distribution.
        coverage["selectedGameIds"] = []
        coverage["distributionGameIds"] = []
        coverage["probabilityGameIds"] = []
        coverage["probabilityStatus"] = "unavailable"
        coverage["counts"] = {
            **coverage.get("counts", {}),
            "selected": 0,
            "distribution": 0,
            "probability": 0,
        }
    return {
        "entries": entries,
        "entriesById": {entry["gameId"]: entry for entry in entries},
        "requestedGameIds": unique,
        "requestedGameIdsRaw": raw,
        "duplicateGameIds": duplicate_ids,
        "usableGameIds": [entry["gameId"] for entry in entries
                          if entry["reason"] == REASON_USABLE],
        "coverage": coverage,
        "exclusionReason": exclusion,
        "exclusionReasonCode": exclusion_code,
    }


def weekly_exclusion_reason(classification, *, requested_ids=None, team_abbr=None):
    """Return the existing weekly-event exclusion reason for a classification."""
    if isinstance(classification, dict) and "exclusionReason" in classification:
        return classification.get("exclusionReason")
    return None


def weekly_coverage_from_odds_or_decision(decision, odds):
    return coverage_from_odds(odds, decision)


# ---------------------------------------------------------------------------
# Grading coverage overlay


def grading_coverage(coverage, *, weekly_status=None, weekly_reason=None,
                     selected_played_ids=(), selected_dnp_ids=(),
                     selected_pending_ids=(), selected_missing_ids=(),
                     selected_cancelled_ids=(), selected_excluded_ids=(),
                     graded_single_game_ids=(), result_game_ids=(),
                     result_played_ids=(), result_dnp_ids=(),
                     result_missing_ids=(), result_cancelled_ids=(),
                     result_excluded_ids=(), saved_probability=None):
    """Overlay grading availability on the immutable saved game-set coverage."""
    base = copy.deepcopy(coverage or {})
    grading = {
        "schemaVersion": COVERAGE_SCHEMA_VERSION,
        "semanticsVersion": SEMANTICS_VERSION,
        "requestedGameIds": list(base.get("requestedGameIds") or []),
        "eligibleGameIds": list(base.get("usableGameIds") or []),
        "officialStatusZeroGameIds": list(
            base.get("officialStatusZeroGameIds") or []),
        "unavailableGameIds": list(base.get("unavailableGameIds") or []),
        "absentDrawGameIds": list(base.get("absentDrawGameIds") or []),
        "omittedGameIds": list(base.get("omittedGameIds") or []),
        "probabilityStatus": base.get("probabilityStatus"),
        "savedProbability": saved_probability,
        "selectedGameIds": list(base.get("selectedGameIds") or []),
        "selectedPlayedGameIds": list(selected_played_ids),
        "selectedDnpGameIds": list(selected_dnp_ids),
        "selectedPendingGameIds": list(selected_pending_ids),
        "selectedMissingGameIds": list(selected_missing_ids),
        "selectedCancelledGameIds": list(selected_cancelled_ids),
        "selectedExcludedGameIds": list(selected_excluded_ids),
        "gradedSingleGameIds": list(graded_single_game_ids),
        "resultGameIds": list(result_game_ids),
        "resultPlayedGameIds": list(result_played_ids),
        "resultDnpGameIds": list(result_dnp_ids),
        "resultMissingGameIds": list(result_missing_ids),
        "resultCancelledGameIds": list(result_cancelled_ids),
        "resultExcludedGameIds": list(result_excluded_ids),
        "weeklyStatus": weekly_status,
        "weeklyReason": weekly_reason,
        "probabilitySource": "saved_decision_odds",
    }
    base["grading"] = grading
    return base


def decision_game_set_summary(coverage, *, selected_ids=None):
    coverage = coverage or {}
    return {
        "schemaVersion": coverage.get("schemaVersion", COVERAGE_SCHEMA_VERSION),
        "semanticsVersion": coverage.get("semanticsVersion", SEMANTICS_VERSION),
        "requestedGameIds": list(coverage.get("requestedGameIds") or []),
        "eligibleGameIds": list(coverage.get("usableGameIds") or []),
        "selectedGameIds": list(selected_ids if selected_ids is not None
                                else (coverage.get("selectedGameIds") or [])),
        "officialStatusZeroGameIds": list(
            coverage.get("officialStatusZeroGameIds") or []),
        "unavailableGameIds": list(coverage.get("unavailableGameIds") or []),
        "absentDrawGameIds": list(coverage.get("absentDrawGameIds") or []),
        "omittedGameIds": list(coverage.get("omittedGameIds") or []),
        "omitted": [dict(item) for item in (coverage.get("omitted") or [])],
        "coverageStatus": coverage.get("status") or coverage.get("coverageStatus"),
        "probabilityStatus": coverage.get("probabilityStatus"),
    }
