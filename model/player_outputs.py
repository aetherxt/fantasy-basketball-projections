"""Point-in-time player comparison outputs for Task 6.

This module contains the additive historical-player outputs:

* last-eight versus preceding-twenty role comparison with explicit coverage,
  starts, median minutes, and minutes-weighted FPTS per 36;
* pooled role-prior evidence (role cohort versus league fallback, observed
  exposure versus the fitted prior weights);
* weekly-high qualification buckets, schedule counts, floor sensitivity, and
  timestamped minutes-restriction exclusion;
* small helpers for loading Task 6 schedule fixtures without leaking later
  schedule revisions.

All functions are pure and point-in-time: callers pass rows already filtered
to the selected snapshot/revision cutoff, and restriction/schedule helpers
filter by their publication timestamp before use.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, OrderedDict
from datetime import date, datetime, timezone
from pathlib import Path

from . import form
from . import history_aggregates

RECENT_PLAYED_GAMES = 8
PRIOR_PLAYED_GAMES = 20
ROLE_COMPARISON_VERSION = "role-comparison-2"
WEEKLY_HIGH_VERSION = "weekly-highs-3"
HISTORY_AGGREGATES_VERSION = history_aggregates.HISTORY_AGGREGATES_VERSION
RATE_POOLING_PRIOR_EXPOSURE = 240.0
CONVERSION_POOLING_PRIOR_ATTEMPTS = 250.0
RESTRICTION_TYPES = ("minutes_cap", "minutes_restriction")

# Frozen floor variants.  ``default`` exactly preserves the released rule.
FLOOR_VARIANTS = OrderedDict((
    ("default", {
        "rule": "60% of previous typical minutes, bounded to 10-20",
        "kind": "percent", "percent": 0.60, "min": 10.0, "max": 20.0,
    }),
    ("percent50", {
        "rule": "50% of previous typical minutes, bounded to 10-20",
        "kind": "percent", "percent": 0.50, "min": 10.0, "max": 20.0,
    }),
    ("percent70", {
        "rule": "70% of previous typical minutes, bounded to 10-20",
        "kind": "percent", "percent": 0.70, "min": 10.0, "max": 20.0,
    }),
    ("fixed10", {"rule": "fixed 10 minutes", "kind": "fixed", "value": 10.0}),
    ("fixed15", {"rule": "fixed 15 minutes", "kind": "fixed", "value": 15.0}),
    ("fixed20", {"rule": "fixed 20 minutes", "kind": "fixed", "value": 20.0}),
))


def _score(weights, row, score_fn=None):
    if score_fn is not None:
        return score_fn(row, weights)
    from .model import score as model_score
    return model_score(row, weights)


def _day(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _known(known, as_of):
    """Timestamp-aware publication check; date-only as_of covers that day."""
    return form._known_by(known, as_of)


def normalize_restrictions(events, as_of=None):
    """Return documented minutes restrictions known by ``as_of``.

    Events without a publication timestamp are ignored because the task
    requires timestamped evidence before a restriction can be excluded.
    """
    output = []
    for event in events or ():
        if not isinstance(event, dict):
            continue
        kind = event.get("type") or event.get("event_type") or event.get("eventType")
        if kind not in RESTRICTION_TYPES:
            continue
        effective = event.get("effectiveDate") or event.get("effective_date")
        if not effective:
            continue
        known = event.get("knownFrom") or event.get("known_from")
        metadata_present = any(
            event.get(key) not in (None, "")
            for key in ("availableFrom", "available_from",
                        "provenanceStatus", "availabilityBasis"))
        if metadata_present:
            from . import role_events as role_event_store
            if not role_event_store.event_is_available(event, as_of):
                continue
        elif not _known(known, as_of):
            continue
        end = event.get("endDate") or event.get("end_date")
        try:
            effective_day = _day(effective).isoformat()
            end_day = _day(end).isoformat() if end else None
        except (TypeError, ValueError):
            continue
        if end_day and end_day < effective_day:
            continue
        item = {
            "type": kind,
            "effectiveDate": effective_day,
            "endDate": end_day,
            "knownFrom": str(known),
            "team": (str(event["team"]) if event.get("team") is not None else None),
            "note": event.get("note"),
            "source": event.get("source", "documented_role_event"),
        }
        for source_key, target_key in (
                ("availableFrom", "availableFrom"),
                ("availableUntil", "availableUntil"),
                ("knownUntil", "knownUntil"),
                ("observedAt", "observedAt"),
                ("recordedAt", "recordedAt"),
                ("revisionId", "revisionId"),
                ("bodySha256", "bodySha256"),
                ("provenanceStatus", "provenanceStatus"),
                ("evidenceQuality", "evidenceQuality"),
                ("availabilityBasis", "availabilityBasis"),
                ("verified", "verified"),
                ("current", "current")):
            if source_key in event and event.get(source_key) is not None:
                item[target_key] = event.get(source_key)
        output.append(item)
    output.sort(key=lambda row: (row["effectiveDate"], row["knownFrom"], row["type"]))
    return output


def restriction_for_day(restrictions, day):
    """Matching timestamped restriction events for one appearance date."""
    text = day.isoformat() if isinstance(day, date) else str(day)[:10]
    return [event for event in restrictions or ()
            if event["effectiveDate"] <= text
            and (event.get("endDate") is None or text <= event["endDate"])]


def floor_for_variant(variant, usual):
    """Minutes floor for the default or a named sensitivity variant."""
    spec = FLOOR_VARIANTS.get(variant)
    if spec is None:
        raise ValueError("unknown floor variant: " + str(variant))
    if usual is None:
        return spec.get("min", spec.get("value", 10.0))
    if spec["kind"] == "fixed":
        return float(spec["value"])
    return min(float(spec["max"]), max(float(spec["min"]), float(usual) * float(spec["percent"])))


def weekly_high_buckets(records, *, value_key="high", require_complete=True):
    """Median and sample count for one-, two-, and three-plus-qualifying weeks.

    By default only authoritative complete weeks (``weeklyHighComplete`` true
    and a finite ``high``) enter the buckets.  Diagnostic summaries pass
    ``value_key="diagnosticHigh"`` and ``require_complete=False`` so available
    provisional/observed estimates are reported separately.
    """
    buckets = OrderedDict()
    for key in ("one", "two", "threePlus"):
        selected = []
        for row in records:
            if require_complete:
                if row.get("weeklyHighComplete") is not True:
                    continue
                value = row.get(value_key)
                if value is None:
                    continue
            else:
                value = row.get(value_key)
                if value is None:
                    continue
            qualifying = row.get("qualifyingGames") or 0
            if key == "one":
                match = qualifying == 1
            elif key == "two":
                match = qualifying == 2
            else:
                match = qualifying >= 3
            if match:
                selected.append(float(value))
        buckets[key] = {
            "median": _median(selected),
            "weeks": len(selected),
        }
    return buckets


def _median_raw(values):
    if not values:
        return None
    clean = sorted(float(value) for value in values)
    middle = len(clean) // 2
    return clean[middle] if len(clean) % 2 else (clean[middle - 1] + clean[middle]) / 2.0


def _median(values):
    value = _median_raw(values)
    return round(value, 2) if value is not None else None


def _parse_timestamp(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _looks_like_date(value):
    try:
        return date.fromisoformat(str(value)[:10]).isoformat() == str(value)[:10]
    except (TypeError, ValueError):
        return False


def _row_game_id(row):
    value = row.get("gameId", row.get("game", row.get("game_id")))
    return str(value) if value is not None else None


def _row_before_week(row, week_key, week_start_day, week_start_at, row_time, row_week):
    """Whether a played row occurred strictly before the target week starts."""
    start_at = _parse_timestamp(week_start_at)
    row_at = _parse_timestamp(row_time)
    if start_at is not None and row_at is not None:
        return row_at < start_at
    day = str(row.get("date", ""))[:10]
    if week_start_day and day:
        if day < week_start_day:
            return True
        if day > week_start_day:
            return False
    if row_week is not None and week_key is not None and str(row_week) != str(week_key):
        # Two games may share a local date across a custom matchup boundary.
        # When exact tipoffs are unavailable, the resolved week order is the
        # best available chronological key.
        left, right = str(row_week), str(week_key)
        if left.isdigit() and right.isdigit():
            return int(left) < int(right)
        return left < right
    return False


def weekly_floor_details(played_rows, restrictions, *, week_key, week_start=None,
                         week_start_at=None, row_times=None, row_weeks=None,
                         variant="default", limit=PRIOR_PLAYED_GAMES):
    """Shared bounded workload floor for one week.

    Only unrestricted played appearances strictly before the week starts are
    used.  The previous up-to-20 typical minutes are multiplied by the variant
    percentage (60% default) and bounded to 10-20 minutes.  With no prior
    appearances the documented lower bound (10 minutes) applies; current-week
    rows never bootstrap their own floor.
    """
    restrictions = normalize_restrictions(restrictions)
    row_times = row_times or {}
    row_weeks = row_weeks or {}
    candidates = []
    for row in played_rows or ():
        minutes = row.get("min", row.get("minutes"))
        if minutes is None or float(minutes) <= 0:
            continue
        if restriction_for_day(restrictions, row.get("date", "")):
            continue
        game_id = _row_game_id(row)
        row_time = row_times.get(game_id) if game_id else None
        if isinstance(row_time, dict):
            row_time = row_time.get("effectiveTipoff") or row_time.get("tipoff")
        row_week = row_weeks.get(game_id) if game_id else None
        if row_week is None:
            row_week = row.get("weekKey", row.get("week"))
        if not _row_before_week(row, week_key, week_start, week_start_at,
                                row_time, row_week):
            continue
        candidates.append((_parse_timestamp(row_time) or str(row.get("date", ""))[:10],
                           game_id or "", float(minutes)))
    candidates.sort(key=lambda item: (str(item[0]), item[1]))
    prior_minutes = [item[2] for item in candidates[-limit:]] if limit else []
    usual = _median_raw(prior_minutes)
    floor = floor_for_variant(variant, usual)
    return {
        "floor": floor,
        "usualMinutes": usual,
        "priorAppearances": len(prior_minutes),
        "variant": variant,
    }


def weekly_appearance_eligibility(played_rows, restrictions, floor):
    """Shared qualification rule for week counts and weekly highs.

    A documented restriction excludes an appearance regardless of whether the
    player happened to exceed the numeric workload floor.
    """
    restricted = []
    eligible_base = []
    for row in played_rows or ():
        matches = restriction_for_day(restrictions, row.get("date", ""))
        if matches:
            restricted.append((row, matches))
        else:
            eligible_base.append(row)
    eligible = [row for row in eligible_base
                if float(row.get("min", row.get("minutes", 0)) or 0) >= float(floor)]
    return eligible, eligible_base, restricted


def build_weekly_highs(week_items, weights, current_week, *, restrictions=None,
                       week_schedule=None, schedule_metadata=None, score_fn=None,
                       as_of=None, week_info=None, played_rows=None,
                       game_times=None, week_by_game=None, final_coverage=None,
                       player_id=None):
    """Build evidence-aware weekly-high records and floor-sensitivity summaries.

    ``week_items`` is a chronological list of ``(week_key, games)`` containing
    all cutoff rows assigned to each week (played, verified DNP, pending or
    unknown).  Qualifying appearances require verified participation, known
    positive minutes at or above the shared floor, and no applicable documented
    minute restriction at the cutoff.  Verified injury absences (DNP) are
    excluded from qualification and from the prior-minutes reference floor while
    played counts remain available.

    A completed week containing any potentially qualifying game whose FPTS is
    provisional or unavailable cannot claim a verified full-week maximum:
    ``weeklyHighComplete`` is false and ``high`` is null, while the diagnostic
    estimates (``diagnosticHigh``/``provisionalHigh``) and
    ``authoritativeObservedLowerBound`` are reported separately with counts and
    game IDs.  Unresolved listed games (unknown/pending participation) remain
    potentially qualifying unless a verified fact excludes them: documented
    DNP, an eligible documented restriction or a finite positive workload
    below the floor.  Missing or corrupt minutes cannot prove exclusion.
    ``median``/``byQualifyingGames``/``floorSensitivity`` use only
    authoritative complete weeks; the separate ``diagnosticMedian`` and
    ``diagnosticByQualifyingGames`` fields summarize all available estimates.
    """
    restrictions = history_aggregates.select_restrictions_at(restrictions or (), as_of)
    restrictions = normalize_restrictions(restrictions, as_of)
    records_by_variant = OrderedDict((name, []) for name in FLOOR_VARIANTS)
    excluded_total = 0
    week_schedule = week_schedule or {}
    schedule_metadata = schedule_metadata or {}
    week_info = week_info or {}
    game_times = game_times or {}
    week_by_game = week_by_game or {}

    def classify(games):
        return [history_aggregates.classify_aggregate_row(
                    row, weights, final_coverage=final_coverage,
                    player_id=(row.get("player") if row.get("player") is not None
                               else player_id))
                for row in games or () if isinstance(row, dict)]

    def played_wrapper(entry):
        row = dict(entry.get("row") or {})
        row["min"] = entry["minutes"]
        row["_aggregateEntry"] = entry
        return row

    # Build the full chronological verified-played reference once.  Each week
    # still computes its own floor from verified played (unrestricted) rows
    # strictly before that week starts.
    all_played = []
    row_weeks = {}
    if played_rows is None:
        for week_key, games in week_items:
            for entry in classify(games):
                if (entry["participation"] != "verified_played"
                        or entry["minutes"] is None or entry["minutes"] <= 0):
                    continue
                item = played_wrapper(entry)
                item["_weekKey"] = str(week_key)
                all_played.append(item)
                game_id = entry.get("gameId")
                if game_id:
                    row_weeks[game_id] = str(week_key)
    else:
        for row in played_rows:
            if not isinstance(row, dict):
                continue
            entry = history_aggregates.classify_aggregate_row(
                row, weights, final_coverage=final_coverage,
                player_id=(row.get("player") if row.get("player") is not None
                           else player_id))
            if (entry["participation"] != "verified_played"
                    or entry["minutes"] is None or entry["minutes"] <= 0):
                continue
            item = played_wrapper(entry)
            game_id = entry.get("gameId")
            week_key = None
            if game_id and game_id in week_by_game:
                week_key = str(week_by_game[game_id])
            elif item.get("weekKey") is not None:
                week_key = str(item["weekKey"])
            elif item.get("week") is not None:
                week_key = str(item["week"])
            item["_weekKey"] = week_key
            all_played.append(item)
            if game_id and week_key is not None:
                row_weeks[game_id] = week_key
    if week_by_game:
        for game_id, key in week_by_game.items():
            row_weeks.setdefault(str(game_id), str(key))

    for week_key, games in week_items:
        if str(current_week) == str(week_key) or not games:
            continue
        info = week_info.get(str(week_key), week_info.get(week_key)) or {}
        if info.get("finalHighMayChange") is True:
            continue
        schedule_info = week_schedule.get(str(week_key), week_schedule.get(week_key))
        if schedule_info is not None and not isinstance(schedule_info, dict):
            schedule_info = {"scheduledGames": int(schedule_info), "verified": True,
                             "source": schedule_metadata.get("source"),
                             "scheduledGameIds": None}
        entries = classify(games)
        verified_played = [entry for entry in entries
                           if entry["participation"] == "verified_played"
                           and entry["minutes"] is not None
                           and entry["minutes"] > 0]
        verified_dnp = [entry for entry in entries
                        if entry["participation"] == "verified_dnp"]
        pending_or_unknown = [entry for entry in entries
                              if entry["participation"] in {"pending_final", "unknown"}]
        week_restricted = []
        for entry in verified_played:
            matches = restriction_for_day(restrictions, entry.get("date", ""))
            if matches:
                week_restricted.append((entry, matches))
        excluded_total += len(week_restricted)

        start_day = info.get("weekStart")
        if not start_day and _looks_like_date(week_key):
            start_day = str(week_key)[:10]
        if not start_day:
            dates = [str(entry.get("date") or "")[:10] for entry in entries
                     if entry.get("date")]
            start_day = min(dates) if dates else None
        start_at = info.get("weekStartAt")

        base_incomplete = set(info.get("incompleteReasons") or ())
        if info.get("weekComplete") is False and not base_incomplete:
            base_incomplete.add("WEEK_INCOMPLETE")
        if schedule_info is not None:
            if schedule_info.get("missingCompletedOutcomeGameIds"):
                base_incomplete.add("MISSING_COMPLETED_PLAYER_OUTCOMES")
            if schedule_info.get("scheduledFutureGameIds"):
                base_incomplete.add("SCHEDULED_FUTURE_GAME")
        blocking_incomplete = sorted(
            base_incomplete & set(history_aggregates.WEEK_BLOCKING_REASONS))

        for variant in FLOOR_VARIANTS:
            floor_detail = weekly_floor_details(
                all_played, restrictions, week_key=week_key,
                week_start=start_day, week_start_at=start_at,
                row_times=game_times, row_weeks=row_weeks, variant=variant)
            floor = floor_detail["floor"]
            wrappers = [played_wrapper(entry) for entry in verified_played]
            eligible, _eligible_base, restricted_games = (
                weekly_appearance_eligibility(wrappers, restrictions, floor))
            eligible_entries = [wrapper["_aggregateEntry"] for wrapper in eligible]
            if not eligible_entries:
                continue

            # Potentially qualifying pending/unknown rows can still change a
            # completed week's maximum even though they cannot be scored.
            # Verified DNP rows are classified separately above. A documented
            # restriction applicable at the cutoff, or a reliable finite
            # below-floor workload, excludes a listed game; missing or corrupt
            # minutes (rawMinutes is None) cannot prove exclusion and remain
            # in the possible qualifying set.
            potential_pending = []
            for entry in pending_or_unknown:
                raw_minutes = entry.get("rawMinutes")
                if raw_minutes is not None and not isinstance(raw_minutes, bool):
                    try:
                        minutes_value = float(raw_minutes)
                        below_floor = (math.isfinite(minutes_value)
                                       and 0 < minutes_value < float(floor))
                    except (TypeError, ValueError, OverflowError):
                        below_floor = False
                    if below_floor:
                        continue
                if restriction_for_day(restrictions, entry.get("date", "")):
                    continue
                potential_pending.append(entry)

            auth_entries = [entry for entry in eligible_entries
                            if entry["scoreStatus"] == "authoritative"
                            and entry["authoritativeFpts"] is not None]
            prov_entries = [entry for entry in eligible_entries
                            if entry["scoreStatus"] == "provisional"
                            and entry["provisionalFpts"] is not None]
            unavailable_entries = [entry for entry in eligible_entries
                                   if entry["scoreStatus"] == "unavailable"]
            reasons = list(blocking_incomplete)
            if prov_entries:
                reasons.append("PROVISIONAL_SCORE_EVIDENCE")
            if unavailable_entries:
                reasons.append("SCORE_EVIDENCE_UNAVAILABLE")
                for entry in unavailable_entries:
                    if entry.get("scoreReason"):
                        reasons.append(str(entry["scoreReason"]))
            if potential_pending:
                pending_ids = [entry.get("gameId") for entry in potential_pending]
                if any(entry["participation"] == "pending_final"
                       for entry in potential_pending):
                    reasons.append("PENDING_FINAL_EVIDENCE")
                if any(entry["participation"] == "unknown"
                       for entry in potential_pending):
                    reasons.append("UNKNOWN_PARTICIPATION_EVIDENCE")
                for entry in potential_pending:
                    if entry.get("scoreReason"):
                        reasons.append(str(entry["scoreReason"]))
            reasons = list(dict.fromkeys(reason for reason in reasons if reason))
            weekly_complete = not reasons
            auth_values = [float(entry["authoritativeFpts"]) for entry in auth_entries]
            prov_values = [float(entry["provisionalFpts"]) for entry in prov_entries]
            auth_sources = Counter(
                str(entry.get("authoritativeFptsSource") or "computed_box_line")
                for entry in auth_entries)
            diagnostic_values = auth_values + prov_values
            high = max(auth_values) if weekly_complete and auth_values else None
            diagnostic_high = max(diagnostic_values) if diagnostic_values else None
            provisional_high = max(prov_values) if prov_values else None
            lower_bound = max(auth_values) if auth_values else None

            record = {
                "week": week_key,
                "high": high,
                "qualifyingGames": len(eligible_entries),
                "tentative": len(eligible_entries) == 1,
                "playedGames": len(verified_played),
                "minutesFloor": round(float(floor), 2),
                "verifiedPlayedGames": len(verified_played),
                "playedGameIds": [entry.get("gameId") for entry in verified_played],
                "qualifyingGameIds": [entry.get("gameId") for entry in eligible_entries],
                "verifiedDnpGames": len(verified_dnp),
                "verifiedDnpGameIds": [entry.get("gameId") for entry in verified_dnp],
                "weeklyHighComplete": weekly_complete,
                "weeklyHighReason": reasons[0] if reasons else None,
                "weeklyHighReasons": reasons,
                "scoreEvidenceStatus": ("authoritative" if weekly_complete
                                        else "provisional_or_incomplete"),
                "authoritativeScoreSources": dict(sorted(auth_sources.items())),
                "authoritativeQualifyingGames": len(auth_entries),
                "authoritativeQualifyingGameIds": [
                    entry.get("gameId") for entry in auth_entries],
                "provisionalQualifyingGames": len(prov_entries),
                "provisionalQualifyingGameIds": [
                    entry.get("gameId") for entry in prov_entries],
                "unavailableScoreQualifyingGames": len(unavailable_entries),
                "unavailableScoreQualifyingGameIds": [
                    entry.get("gameId") for entry in unavailable_entries],
                "diagnosticHigh": diagnostic_high,
                "provisionalHigh": provisional_high,
                "authoritativeObservedLowerBound": lower_bound,
                "provisionalGames": len(prov_entries),
                "provisionalGameIds": [entry.get("gameId") for entry in prov_entries],
                "unavailableScoreGames": len(unavailable_entries),
                "unavailableScoreGameIds": [
                    entry.get("gameId") for entry in unavailable_entries],
                "pendingScoreGames": len(unavailable_entries) + len(potential_pending),
                "pendingScoreGameIds": list(dict.fromkeys(
                    [entry.get("gameId") for entry in unavailable_entries]
                    + [entry.get("gameId") for entry in potential_pending])),
                "missingOrProvisionalCount": (
                    len(prov_entries) + len(unavailable_entries)
                    + len(potential_pending)),
                "missingOrProvisionalGameIds": list(dict.fromkeys(
                    [entry.get("gameId") for entry in prov_entries]
                    + [entry.get("gameId") for entry in unavailable_entries]
                    + [entry.get("gameId") for entry in potential_pending])),
                "scoreCohorts": {
                    "authoritative": {
                        "games": len(auth_entries),
                        "gameIds": [entry.get("gameId") for entry in auth_entries],
                        "maxFpts": lower_bound,
                        "fptsSources": dict(sorted(auth_sources.items())),
                    },
                    "provisional": {
                        "games": len(prov_entries),
                        "gameIds": [entry.get("gameId") for entry in prov_entries],
                        "maxFpts": provisional_high,
                    },
                    "unavailable": {
                        "games": len(unavailable_entries)
                        + len(potential_pending),
                        "gameIds": [entry.get("gameId")
                                    for entry in unavailable_entries]
                        + [entry.get("gameId") for entry in potential_pending],
                    },
                },
            }
            if floor_detail.get("usualMinutes") is not None:
                record["minutesFloorUsualMinutes"] = round(
                    float(floor_detail["usualMinutes"]), 2)
            record["minutesFloorPriorAppearances"] = floor_detail["priorAppearances"]
            if schedule_info is not None:
                verified = schedule_info.get("verified", schedule_info.get("scheduleVerified"))
                record["scheduledGames"] = (
                    int(schedule_info["scheduledGames"])
                    if verified is True and schedule_info.get("scheduledGames") is not None
                    else None)
                record["scheduleVerified"] = verified
                record["scheduleSource"] = schedule_info.get("source", schedule_info.get("scheduleSource"))
                if schedule_info.get("provisionalScheduledGames") is not None:
                    record["provisionalScheduledGames"] = int(schedule_info["provisionalScheduledGames"])
                for source_key, target_key in (
                        ("scheduledGameIds", "scheduledGameIds"),
                        ("verifiedScheduledGameIds", "verifiedScheduledGameIds"),
                        ("provisionalScheduledGameIds", "provisionalScheduledGameIds"),
                        ("completedGameIds", "completedGameIds"),
                        ("missingCompletedOutcomeGameIds", "missingCompletedOutcomeGameIds"),
                        ("scheduledFutureGameIds", "scheduledFutureGameIds")):
                    if source_key in schedule_info and schedule_info[source_key] is not None:
                        record[target_key] = list(schedule_info[source_key])
                if schedule_info.get("teamScheduledOneGame") is not None:
                    record["teamScheduledOneGame"] = bool(schedule_info["teamScheduledOneGame"])
                if schedule_info.get("coverageGaps") is not None:
                    record["coverageGaps"] = list(schedule_info["coverageGaps"])
            else:
                record["scheduledGames"] = None
                record["scheduleVerified"] = None
                record["scheduleSource"] = None
            if restricted_games:
                record["restrictedGames"] = len(restricted_games)
                record["restrictedGameIds"] = [
                    (wrapper.get("_aggregateEntry") or {}).get("gameId")
                    for wrapper, _matches in restricted_games]
            if info.get("incompleteReasons"):
                record["incompleteReasons"] = list(info["incompleteReasons"])
            if info.get("weekComplete") is not None:
                record["weekComplete"] = info["weekComplete"]
            records_by_variant[variant].append(record)

    def summarize(records):
        authoritative = [row for row in records
                         if row.get("weeklyHighComplete") is True
                         and row.get("high") is not None]
        diagnostic = [row for row in records
                      if row.get("diagnosticHigh") is not None]
        multi = [row["high"] for row in authoritative
                 if row["qualifyingGames"] > 1]
        diag_multi = [row["diagnosticHigh"] for row in diagnostic
                      if row["qualifyingGames"] > 1]
        return {
            "median": _median([row["high"] for row in authoritative]),
            "medianTwoPlus": _median(multi),
            "weeks": len(authoritative),
            "tentativeWeeks": sum(1 for row in authoritative if row["tentative"]),
            "twoPlusWeeks": len(multi),
            "byQualifyingGames": weekly_high_buckets(
                records, value_key="high", require_complete=True),
            "highs": records,
            "authoritativeAvailable": bool(authoritative),
            "authoritativeUnavailableReason": (
                None if authoritative else
                ("NO_VERIFIED_COMPLETE_WEEK" if records else
                 "NO_QUALIFYING_WEEKS")),
            "diagnosticMedian": _median([row["diagnosticHigh"] for row in diagnostic]),
            "diagnosticMedianTwoPlus": _median(diag_multi),
            "diagnosticWeeks": len(diagnostic),
            "diagnosticTentativeWeeks": sum(
                1 for row in diagnostic if row["tentative"]),
            "diagnosticTwoPlusWeeks": len(diag_multi),
            "diagnosticByQualifyingGames": weekly_high_buckets(
                records, value_key="diagnosticHigh", require_complete=False),
            "provisionalOrIncompleteWeeks": sum(
                1 for row in records if row.get("weeklyHighComplete") is not True),
            "medianBasis": "authoritative_complete_weeks",
            "diagnosticMedianBasis": "available_authoritative_and_provisional_scores",
            "evidenceContractVersion": HISTORY_AGGREGATES_VERSION,
        }

    default = summarize(records_by_variant["default"])
    sensitivity = OrderedDict()
    for variant, records in records_by_variant.items():
        summary = summarize(records)
        sensitivity[variant] = {
            "rule": FLOOR_VARIANTS[variant]["rule"],
            "median": summary["median"],
            "medianTwoPlus": summary["medianTwoPlus"],
            "weeks": summary["weeks"],
            "tentativeWeeks": summary["tentativeWeeks"],
            "twoPlusWeeks": summary["twoPlusWeeks"],
            "byQualifyingGames": summary["byQualifyingGames"],
            "authoritativeAvailable": summary["authoritativeAvailable"],
            "diagnosticMedian": summary["diagnosticMedian"],
            "diagnosticMedianTwoPlus": summary["diagnosticMedianTwoPlus"],
            "diagnosticWeeks": summary["diagnosticWeeks"],
            "diagnosticByQualifyingGames": summary["diagnosticByQualifyingGames"],
            "evidenceContractVersion": HISTORY_AGGREGATES_VERSION,
        }
    default["version"] = WEEKLY_HIGH_VERSION
    default["floorSensitivity"] = sensitivity
    return default, sensitivity, excluded_total


def schedule_week_counts(schedule, team_ids, as_of=None):
    """Verified scheduled-game counts per week for a set of team IDs.

    Accepts the contract-shaped Task 6 fixture (``games[]`` with optional team
    identity fields added by the fixture).  Unverified week assignments are
    retained as explicit missing coverage rather than counted as verified.
    """
    if not isinstance(schedule, dict):
        return {}, {"available": False, "reason": "SCHEDULE_NOT_SUPPLIED"}
    known_from = schedule.get("knownFrom")
    if as_of is not None and known_from is not None and not _known(known_from, as_of):
        return {}, {"available": False, "reason": "SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF",
                    "scheduleVersion": schedule.get("scheduleVersion")}
    teams = {str(team) for team in (team_ids or ()) if team is not None and str(team) != ""}
    if not teams:
        return {}, {"available": False, "reason": "TEAM_IDENTITY_UNAVAILABLE",
                    "scheduleVersion": schedule.get("scheduleVersion")}
    games = schedule.get("games")
    if not isinstance(games, list):
        return {}, {"available": False, "reason": "SCHEDULE_GAMES_UNAVAILABLE",
                    "scheduleVersion": schedule.get("scheduleVersion")}
    grouped = OrderedDict()
    for game in games:
        home_values = {str(game.get(key)) for key in ("homeTeamId", "homeTeam", "home")
                       if game.get(key) is not None}
        away_values = {str(game.get(key)) for key in ("awayTeamId", "awayTeam", "away")
                       if game.get(key) is not None}
        if not (home_values & teams or away_values & teams):
            continue
        week = str(game.get("week"))
        entry = grouped.setdefault(week, {"gameIds": set(), "unverified": set(),
                                          "sources": set(), "tipoffUnverified": 0,
                                          "tipoffUnknown": 0, "tipoffChanged": 0,
                                          "tipoffVerified": 0})
        game_id = str(game.get("gameId"))
        entry["gameIds"].add(game_id)
        if game.get("weekAssignmentVerified") is not True:
            entry["unverified"].add(game_id)
        source = game.get("weekAssignmentSource")
        if source:
            entry["sources"].add(str(source))
        if game.get("tipoff") is None:
            entry["tipoffUnknown"] += 1
        elif game.get("verifiedTipoff") is None:
            entry["tipoffUnverified"] += 1
        elif str(game.get("verifiedTipoff")) != str(game.get("tipoff")):
            entry["tipoffChanged"] += 1
        else:
            entry["tipoffVerified"] += 1
    output = {}
    for week, entry in grouped.items():
        verified = not entry["unverified"]
        output[week] = {
            "scheduledGames": len(entry["gameIds"]) if verified else None,
            "verified": verified,
            "source": ("+".join(sorted(entry["sources"])) if entry["sources"] else None),
            "unverifiedGames": len(entry["unverified"]),
            "tipoffVerified": entry["tipoffVerified"],
            "tipoffUnverified": entry["tipoffUnverified"],
            "tipoffUnknown": entry["tipoffUnknown"],
            "tipoffChanged": entry["tipoffChanged"],
        }
    if not output:
        return {}, {"available": False, "reason": "NO_SCHEDULE_COVERAGE_FOR_TEAM",
                    "scheduleVersion": schedule.get("scheduleVersion")}
    return output, {"available": True, "scheduleVersion": schedule.get("scheduleVersion"),
                    "knownFrom": known_from, "provisional": bool(schedule.get("provisional", False)),
                    "source": schedule.get("source")}


def _starter_missing(row):
    return not isinstance(row.get("starter"), bool)


def _restriction_summary(entries, restrictions):
    counts = Counter()
    dates = []
    game_ids = []
    for entry in entries:
        matches = restriction_for_day(restrictions, entry.get("date", ""))
        if matches:
            for event in matches:
                counts[event["type"]] += 1
            dates.append(entry.get("date"))
            game_ids.append(entry.get("gameId"))
    return {
        "restrictedGames": len(dates),
        "restrictionTypes": dict(sorted(counts.items())),
        "dates": dates,
        "restrictedGameIds": game_ids,
    }


def _team_spells(rows):
    spells = []
    for row in rows:
        team = None if row.get("team") is None else str(row.get("team"))
        if not spells or spells[-1]["team"] != team:
            spells.append({"team": team, "games": 0,
                           "from": row.get("date"), "to": row.get("date")})
        spells[-1]["games"] += 1
        spells[-1]["to"] = row.get("date")
    return spells


def _window(entries, target, label, weights, *, score_fn=None, restrictions=None):
    rows = [entry.get("row") or {} for entry in entries]
    minutes = [float(entry["minutes"]) for entry in entries
               if entry.get("minutes") is not None]
    total_minutes = round(sum(minutes), 2)
    groups = history_aggregates.score_cohorts(entries)
    auth = history_aggregates.cohort_summary(groups["authoritative"])
    prov = history_aggregates.cohort_summary(groups["provisional"])
    unavailable = groups["unavailable"]
    unavailable_ids = [entry.get("gameId") for entry in unavailable]
    unavailable_minutes = round(sum(
        float(entry["minutes"]) for entry in unavailable
        if entry.get("minutes") is not None), 2)
    stats = history_aggregates.per_stat_samples(entries)
    observed_attempts = stats["observedAttempts"]
    known_starter = sum(1 for entry in entries
                        if isinstance(entry.get("starter"), bool))
    starts = sum(1 for entry in entries if entry.get("starter") is True)
    missing_starter = len(entries) - known_starter
    reasons = []
    if not entries:
        status = "missing"
        reasons.append("NO_PLAYED_APPEARANCES")
    else:
        if len(entries) < target:
            reasons.append("FEWER_THAN_TARGET_PLAYED_GAMES")
        if missing_starter:
            reasons.append("MISSING_STARTER_LABELS")
        status = "partial" if reasons else "complete"
    team_counts = Counter(str(row.get("team")) for row in rows
                          if row.get("team") is not None)
    restriction_info = _restriction_summary(entries, restrictions)
    exposure = total_minutes
    availability = {
        "playedAppearances": len(entries),
        "knownMinutesAppearances": len(minutes),
        "scoreAuthoritativeGames": auth["games"],
        "scoreProvisionalGames": prov["games"],
        "scoreUnavailableGames": len(unavailable),
        "evidenceVersion": HISTORY_AGGREGATES_VERSION,
    }
    output = {
        "window": label,
        "playedGames": len(entries),
        "sampleSize": len(entries),
        "appearances": len(entries),
        "targetGames": target,
        "from": entries[0].get("date") if entries else None,
        "to": entries[-1].get("date") if entries else None,
        "totalMinutes": total_minutes,
        "medianMinutes": _median(minutes),
        "minutesPerGame": round(total_minutes / len(entries), 2) if entries else None,
        "fptsTotal": auth["fptsTotal"],
        "fptsPerGame": auth["fptsPerGame"],
        "fptsPer36": auth["fptsPer36"],
        "minutesWeightedFptsPer36": auth["minutesWeightedFptsPer36"],
        "authoritativeGames": auth["games"],
        "authoritativeMinutes": auth["minutes"],
        "authoritativeFptsTotal": auth["fptsTotal"],
        "authoritativeFptsPerGame": auth["fptsPerGame"],
        "authoritativeFptsPer36": auth["fptsPer36"],
        "authoritativeGameIds": auth["gameIds"],
        "authoritativeFptsSources": dict(sorted(Counter(
            str(entry.get("authoritativeFptsSource") or "computed_box_line")
            for entry in entries
            if entry.get("scoreStatus") == "authoritative").items())),
        "provisionalGames": prov["games"],
        "provisionalMinutes": prov["minutes"],
        "provisionalFptsTotal": prov["fptsTotal"],
        "provisionalFptsPerGame": prov["fptsPerGame"],
        "provisionalFptsPer36": prov["fptsPer36"],
        "provisionalMinutesWeightedFptsPer36": prov["fptsPer36"],
        "provisionalGameIds": prov["gameIds"],
        "unavailableScoreGames": len(unavailable),
        "unavailableScoreMinutes": unavailable_minutes,
        "unavailableScoreGameIds": unavailable_ids,
        "scoreCohorts": {
            "authoritative": auth,
            "provisional": prov,
            "unavailable": {
                "games": len(unavailable),
                "minutes": unavailable_minutes,
                "gameIds": unavailable_ids,
                "reason": "SCORE_EVIDENCE_UNAVAILABLE",
            },
            "bases": {
                "authoritative": "verified_complete_league_scored_rows",
                "provisional": "discipline_unverified_provisional_rows",
                "denominators": "matched_cohort_minutes",
            },
        },
        "scoreEvidence": availability,
        "perStat": stats["perStat"],
        "conversion": stats["conversion"],
        "starts": starts,
        "startStatusKnown": known_starter,
        "missingStarterLabels": missing_starter,
        "startRate": round(starts / known_starter, 5) if known_starter else None,
        "teams": dict(sorted(team_counts.items())),
        "teamSpells": _team_spells(rows),
        **restriction_info,
        "observedExposure": round(exposure, 2),
        "observedAttempts": observed_attempts,
        "attemptSampleSize": stats["attemptSampleSize"],
        "ratePriorWeight": RATE_POOLING_PRIOR_EXPOSURE,
        "conversionPriorWeight": CONVERSION_POOLING_PRIOR_ATTEMPTS,
        "observedRateShare": (round(exposure / (exposure + RATE_POOLING_PRIOR_EXPOSURE), 5)
                              if exposure + RATE_POOLING_PRIOR_EXPOSURE > 0 else None),
        "pooledRateShare": (round(RATE_POOLING_PRIOR_EXPOSURE
                                  / (exposure + RATE_POOLING_PRIOR_EXPOSURE), 5)
                            if exposure + RATE_POOLING_PRIOR_EXPOSURE > 0 else None),
        "observedConversionShare": (round(observed_attempts / (observed_attempts + CONVERSION_POOLING_PRIOR_ATTEMPTS), 5)
                                    if observed_attempts + CONVERSION_POOLING_PRIOR_ATTEMPTS > 0 else None),
        "pooledConversionShare": (round(CONVERSION_POOLING_PRIOR_ATTEMPTS
                                        / (observed_attempts + CONVERSION_POOLING_PRIOR_ATTEMPTS), 5)
                                  if observed_attempts + CONVERSION_POOLING_PRIOR_ATTEMPTS > 0 else None),
        "coverage": {"status": status, "reasons": reasons},
        "coverageStatus": status,
        "missingCoverage": reasons,
        "missingGames": max(0, target - len(entries)),
        "evidenceContractVersion": HISTORY_AGGREGATES_VERSION,
    }
    return output


def _evidence(entries):
    minutes = round(sum(float(entry["minutes"]) for entry in entries
                        if entry.get("minutes") is not None), 2)
    stats = history_aggregates.per_stat_samples(entries)
    attempts = stats["observedAttempts"]
    groups = history_aggregates.score_cohorts(entries)
    return {
        "observedGames": len(entries),
        "observedMinutes": minutes,
        "observedExposure": minutes,
        "observedAttempts": attempts,
        "pooledPriorWeight": RATE_POOLING_PRIOR_EXPOSURE,
        "conversionPooledPriorWeight": CONVERSION_POOLING_PRIOR_ATTEMPTS,
        "observedRateShare": (round(minutes / (minutes + RATE_POOLING_PRIOR_EXPOSURE), 5)
                              if minutes + RATE_POOLING_PRIOR_EXPOSURE > 0 else None),
        "pooledRateShare": (round(RATE_POOLING_PRIOR_EXPOSURE
                                  / (minutes + RATE_POOLING_PRIOR_EXPOSURE), 5)
                            if minutes + RATE_POOLING_PRIOR_EXPOSURE > 0 else None),
        "observedConversionShare": (round(attempts / (attempts + CONVERSION_POOLING_PRIOR_ATTEMPTS), 5)
                                    if attempts + CONVERSION_POOLING_PRIOR_ATTEMPTS > 0 else None),
        "pooledConversionShare": (round(CONVERSION_POOLING_PRIOR_ATTEMPTS
                                        / (attempts + CONVERSION_POOLING_PRIOR_ATTEMPTS), 5)
                                  if attempts + CONVERSION_POOLING_PRIOR_ATTEMPTS > 0 else None),
        "scoreEvidence": {
            "authoritativeGames": len(groups["authoritative"]),
            "provisionalGames": len(groups["provisional"]),
            "unavailableScoreGames": len(groups["unavailable"]),
            "validStatSamples": dict(stats["attemptSampleSize"]),
        },
    }


def role_comparison(played_rows, weights, *, as_of=None, cutoff_date=None,
                    role_priors=None, restrictions=None, score_fn=None,
                    final_coverage=None, player_id=None):
    """Last 8 verified played appearances versus the 20 preceding appearances.

    Verified attendance and known minutes select the windows; authoritative
    and provisional FPTS cohorts use matched minutes denominators, and genuine
    individual counts remain usable even when score evidence is unavailable.
    """
    restrictions = history_aggregates.select_restrictions_at(restrictions or (), as_of)
    normalized_restrictions = normalize_restrictions(restrictions, as_of)
    resolved = history_aggregates.resolve_aggregate_entries(
        played_rows, weights, cutoff_date=cutoff_date, as_of=as_of,
        final_coverage=final_coverage, player_id=player_id)
    entries = resolved["playedEntries"]
    rows = [entry.get("row") or {} for entry in entries]
    recent = entries[-RECENT_PLAYED_GAMES:]
    split = max(0, len(entries) - RECENT_PLAYED_GAMES)
    prior = entries[max(0, split - PRIOR_PLAYED_GAMES):split]
    recent_view = _window(recent, RECENT_PLAYED_GAMES, "recent", weights,
                          score_fn=score_fn, restrictions=normalized_restrictions)
    prior_view = _window(prior, PRIOR_PLAYED_GAMES, "prior", weights,
                         score_fn=score_fn, restrictions=normalized_restrictions)
    # Match the form model's pre-evidence cohort assignment: only appearances
    # before the recent eight-game window inform the cohort.  A new player or
    # a player with fewer than eight prior appearances falls back to the
    # pooled league prior.  Reads never refit the prior catalog.
    cohort_rows = rows[:-RECENT_PLAYED_GAMES] if len(rows) > RECENT_PLAYED_GAMES else []
    prior_observations = ([o for o in form.prepare_observations(cohort_rows) if o["played"]]
                          if role_priors else [])
    cohort = form.assign_cohort(prior_observations, role_priors) if role_priors else None
    pooled_available = bool(role_priors)
    prior_source = ("role_cohort" if cohort is not None else "league") if pooled_available else None
    rates = form._prior_for(role_priors, cohort, "rates") if pooled_available else None
    conversion = form._prior_for(role_priors, cohort, "conversion") if pooled_available else None
    if not pooled_available:
        cohort_fallback_reason = "ROLE_PRIORS_NOT_AVAILABLE_AT_SELECTED_REVISION"
    elif cohort is None:
        cohort_fallback_reason = "FEWER_THAN_8_PRIOR_PLAYED_GAMES"
    else:
        cohort_fallback_reason = None
    pooled = {
        "available": pooled_available,
        "version": (role_priors.get("version") if pooled_available else None) or form.COHORT_VERSION,
        "through": role_priors.get("through") if pooled_available else None,
        "priorSource": prior_source,
        "cohort": cohort,
        "cohortFallbackReason": cohort_fallback_reason,
        "minimumGamesForCohort": form.EVIDENCE_GAMES,
        "observedGamesForCohort": len(prior_observations),
        "pooledPriorWeight": RATE_POOLING_PRIOR_EXPOSURE,
        "conversionPooledPriorWeight": CONVERSION_POOLING_PRIOR_ATTEMPTS,
        "ratePriorExposure": RATE_POOLING_PRIOR_EXPOSURE,
        "conversionPriorAttempts": CONVERSION_POOLING_PRIOR_ATTEMPTS,
        "rates": ({key: round(float(value), 6) for key, value in rates.items()}
                  if rates else None),
        "conversion": ({key: round(float(value), 6) for key, value in conversion.items()}
                       if conversion else None),
        "windows": {"recent": _evidence(recent), "prior": _evidence(prior)},
        "allObserved": _evidence(entries),
        "rule": ("Observed exposure and shot attempts are reported against the documented "
                 "form pooling weights (240 exposure for rates, 250 attempts for conversion). "
                 "When a saved role-prior catalog is available, cohort/league prior rates are "
                 "reported; older snapshots may omit the catalog and report weights-only "
                 "evidence without refitting on read. The cohort uses appearances before the "
                 "recent eight-game window; fewer than 8 prior appearances use the league prior."),
    }
    if not pooled_available:
        pooled["reason"] = "ROLE_PRIORS_NOT_AVAILABLE_AT_SELECTED_REVISION"
    team_changes = max(0, len(_team_spells(rows)) - 1)
    coverage_reasons = list(dict.fromkeys(
        recent_view["coverage"]["reasons"] + prior_view["coverage"]["reasons"]))
    statuses = {recent_view["coverageStatus"], prior_view["coverageStatus"]}
    overall_status = ("complete" if statuses == {"complete"}
                      else "missing" if statuses == {"missing"} else "partial")
    groups = history_aggregates.score_cohorts(entries)
    score_evidence = {
        "version": HISTORY_AGGREGATES_VERSION,
        "basis": "verified_played_attendance_with_separate_score_cohorts",
        "rawRows": resolved["rawRows"],
        "verifiedPlayedAppearances": len(entries),
        "authoritativeGames": len(groups["authoritative"]),
        "provisionalGames": len(groups["provisional"]),
        "unavailableScoreGames": len(groups["unavailable"]),
        "unavailableScoreGameIds": [
            entry.get("gameId") for entry in groups["unavailable"]],
        "verifiedDnpGames": len(resolved["verifiedDnpEntries"]),
        "unknownParticipationRows": len(resolved["pendingEntries"]),
        "matchedExposureDenominators": True,
    }
    return {
        "version": ROLE_COMPARISON_VERSION,
        "asOf": str(as_of) if as_of is not None else None,
        "cutoffDate": (_day(cutoff_date).isoformat() if cutoff_date is not None else None),
        "rule": ("recent = last 8 verified played appearances; prior = 20 verified "
                 "played appearances immediately preceding recent; no overlap; as-of "
                 "cutoff only; FPTS cohorts use matched minutes denominators"),
        "recent": recent_view,
        "prior": prior_view,
        "pooledPrior": pooled,
        "observedVersusPooled": {
            "recent": pooled["windows"]["recent"],
            "prior": pooled["windows"]["prior"],
            "all": pooled["allObserved"],
        },
        "totalPlayedGames": len(entries),
        "currentTeam": (str(rows[-1].get("team")) if rows and rows[-1].get("team") is not None else None),
        "teams": [spell["team"] for spell in _team_spells(rows)],
        "teamSpells": _team_spells(rows),
        "teamChanges": team_changes,
        "restrictions": normalized_restrictions,
        "scoreEvidence": score_evidence,
        "evidenceContractVersion": HISTORY_AGGREGATES_VERSION,
        "coverage": {"status": overall_status, "reasons": coverage_reasons},
        "missingCoverage": coverage_reasons,
    }


def load_schedule_fixture(path):
    """Load and lightly validate a Task 6 schedule fixture from disk."""
    value = json.loads(Path(path).read_text())
    for key in ("scheduleVersion", "knownFrom", "boundaries", "games"):
        if key not in value:
            raise ValueError(f"schedule fixture missing {key}")
    if not isinstance(value["boundaries"], list) or not isinstance(value["games"], list):
        raise ValueError("schedule fixture boundaries and games must be arrays")
    seen = set()
    boundary_fields = ("leagueId", "season", "week", "startAt", "endAt", "source", "verified")
    for boundary in value["boundaries"]:
        for key in boundary_fields:
            if key not in boundary:
                raise ValueError(f"schedule boundary missing {key}")
        if not isinstance(boundary["verified"], bool):
            raise ValueError("schedule boundary verified must be boolean")
        if (isinstance(boundary["startAt"], str) and isinstance(boundary["endAt"], str)
                and boundary["startAt"] >= boundary["endAt"]):
            raise ValueError("schedule boundary startAt must precede endAt")
    for game in value["games"]:
        for key in ("gameId", "week", "tipoff", "verifiedTipoff",
                    "weekAssignmentSource", "weekAssignmentVerified"):
            if key not in game:
                raise ValueError(f"schedule game missing {key}")
        game_id = str(game["gameId"])
        if game_id in seen:
            raise ValueError("schedule gameIds must be unique")
        seen.add(game_id)
        if not isinstance(game["week"], int) or game["week"] <= 0:
            raise ValueError("schedule game week must be a positive integer")
        if not isinstance(game["weekAssignmentVerified"], bool):
            raise ValueError("schedule weekAssignmentVerified must be boolean")
    return value


def load_decisions_fixture(path):
    """Load and lightly validate a Task 6 decision-log fixture."""
    value = json.loads(Path(path).read_text())
    decisions = value.get("decisions") if isinstance(value, dict) else value
    if not isinstance(decisions, list):
        raise ValueError("decisions fixture must contain an array")
    required = ("decisionId", "leagueId", "rosterId", "playerId", "week",
                "decisionAt", "deadline", "scoreToBeat", "gameIds", "odds",
                "forecastIssuedAt", "issuedAt", "modelVersion", "scoringVersion",
                "gradeStatus", "result")
    for decision in decisions:
        for key in required:
            if key not in decision:
                raise ValueError(f"decision missing {key}")
        odds = decision["odds"]
        for key in ("selectedGameIds", "pBeatsScoreIfPlaysSelectedGames", "games"):
            if key not in odds:
                raise ValueError(f"decision odds missing {key}")
        for game in odds["games"]:
            for key in ("gameId", "forecastId", "forecastBasis", "pBeatsScoreIfPlays"):
                if key not in game:
                    raise ValueError(f"decision odds game missing {key}")
    return decisions


def fixture_evidence(schedule, decisions):
    """Contract-coverage checks used by fixture regression tests/reports."""
    weeks = {}
    for game in schedule.get("games", []):
        week = game.get("week")
        weeks.setdefault(week, []).append(game)
    team_week_games = Counter()
    for game in schedule.get("games", []):
        teams = {str(game.get(key)) for key in ("homeTeamId", "awayTeamId",
                                                "homeTeam", "awayTeam", "home", "away")
                 if game.get(key) is not None}
        for team in teams:
            team_week_games[(team, game.get("week"))] += 1
    one_game_week_teams = sorted(
        [{"team": team, "week": week} for (team, week), count in team_week_games.items()
         if count == 1], key=lambda item: (item["week"], item["team"]))
    postponements = [game for game in schedule.get("games", [])
                     if game.get("previousWeek") is not None and game.get("week") != game.get("previousWeek")]
    unknown_tipoffs = [game for game in schedule.get("games", [])
                       if game.get("tipoff") is None or game.get("verifiedTipoff") is None]
    unresolved = [decision for decision in decisions
                  if decision.get("result", {}).get("gradeStatus") == "pending"
                  and decision.get("result", {}).get("reason") == "FINAL_UNRESOLVED"]
    return {
        "scheduleVersion": schedule.get("scheduleVersion"),
        "boundaryCount": len(schedule.get("boundaries", [])),
        "gameCount": len(schedule.get("games", [])),
        "trueOneGameWeek": bool(one_game_week_teams),
        "oneGameWeekTeams": one_game_week_teams,
        "crossWeekPostponement": bool(postponements),
        "unknownTipoff": bool(unknown_tipoffs),
        "unresolvedFinalDecision": bool(unresolved),
        "decisionCount": len(decisions),
    }
