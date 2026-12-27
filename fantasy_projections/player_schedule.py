"""Shared per-player/week team schedule resolution for player lookups.

The resolver treats the selected league, season, player team spells and the
stored schedule/boundary revisions as of a snapshot's ``issuedAt`` as the
authoritative source for a team's full-week schedule.  NBA game IDs are the
keys everywhere.  Verified observed appearances and documented trades define
membership intervals; a last-played-team fallback is kept explicitly
provisional and can never establish a verified one-game team week.

The module returns plain JSON-compatible values and performs no writes.
"""
from __future__ import annotations

import gzip
import json
import re
import sqlite3
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import form as form_model
from . import player_outputs
from . import schedule as schedule_model
from . import sources

WEEK_SCHEDULE_SCHEMA = "player-week-schedule-1"
WEEK_SCHEDULE_VERSION = "player-week-schedule-1.0"
PLAYER_WEEK_COUNTS_VERSION = "player-week-counts-1"

DNP_STATUSES = frozenset({
    "dnp", "dnd", "inactive", "nwt", "out", "not_playing", "notplaying",
    "did_not_play", "didnotplay",
})

# Reasons that can change a completed week's high.  Provisional week-boundary
# labels alone do not block a historical high (the represented completed games
# are still final); they remain visible as incompleteReasons/coverageGaps.
FINAL_HIGH_BLOCKING_REASONS = frozenset({
    "CURRENT_WEEK_INCOMPLETE",
    "MISSING_COMPLETED_PLAYER_OUTCOMES",
    "GAME_IN_PROGRESS",
    "SCHEDULED_FUTURE_GAME",
    "GAME_RESCHEDULE_OR_TIMING_UNRESOLVED",
    "GAME_TIPOFF_UNKNOWN",
    "FUTURE_FORECAST_IN_WEEK",
    "GAME_MEMBERSHIP_AMBIGUOUS",
    "TEAM_MEMBERSHIP_PROVISIONAL",
    "BOUNDARY_REFERENCE_INVALID",
})


def _unpack(blob):
    return json.loads(gzip.decompress(blob))


def _parse_ts(value):
    if value is None:
        return None
    try:
        return schedule_model.parse_timestamp(value)
    except (TypeError, ValueError):
        return None


def _iso_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        try:
            date.fromisoformat(text[:10])
            return text[:10]
        except ValueError:
            pass
    parsed = _parse_ts(text)
    return parsed.date().isoformat() if parsed is not None else None


def _et_date(value):
    parsed = _parse_ts(value)
    if parsed is None:
        return _iso_date(value)
    return parsed.astimezone(sources.ET).date().isoformat()


def _et_date_from_end(value):
    parsed = _parse_ts(value)
    if parsed is None:
        return _iso_date(value)
    return (parsed - timedelta(seconds=1)).astimezone(sources.ET).date().isoformat()


def _day_before(day):
    if not day:
        return None
    return (date.fromisoformat(str(day)[:10]) - timedelta(days=1)).isoformat()


def _known_at(known, as_of):
    return form_model._known_by(known, as_of)


def _season_for_day(day):
    parsed = _iso_date(day)
    if not parsed:
        return None
    value = date.fromisoformat(parsed)
    return str(value.year if value.month >= 7 else value.year - 1)


def infer_snapshot_season(snapshot):
    """Infer the NBA start-year season for a snapshot when not stored."""
    if not isinstance(snapshot, dict):
        return None
    value = snapshot.get("season")
    if value:
        try:
            return schedule_model.normalize_season(value)
        except ValueError:
            pass
    version = snapshot.get("scheduleVersion")
    if isinstance(version, str):
        match = re.search(r"(?:^|[-_:])(20\d{2})(?:[-_]|$)", version)
        if match:
            return match.group(1)
    compact = snapshot.get("weekSchedule")
    if isinstance(compact, dict) and compact.get("season"):
        try:
            return schedule_model.normalize_season(compact["season"])
        except ValueError:
            pass
    for key in ("scheduleWeeksByDate",):
        dates = list((snapshot.get(key) or {}).keys())
        if dates:
            season_value = _season_for_day(min(dates))
            if season_value:
                return season_value
    for group in ("forecasts", "results"):
        for rows in (snapshot.get(group) or {}).values():
            for row in rows or ():
                for key in ("date", "tipoff"):
                    if row.get(key):
                        stamp = row.get(key)
                        parsed = _parse_ts(stamp)
                        if parsed is not None:
                            return schedule_model.season_for_timestamp(parsed)
                        season_value = _season_for_day(stamp)
                        if season_value:
                            return season_value
    issued = snapshot.get("issuedAt")
    if issued:
        parsed = _parse_ts(issued)
        if parsed is not None:
            return schedule_model.season_for_timestamp(parsed)
        season_value = _season_for_day(issued)
        if season_value:
            return season_value
    return None


def _team_tokens(raw, id_keys, tri_keys):
    team_id = None
    tri = None
    for key in id_keys:
        value = raw.get(key)
        if isinstance(value, dict):
            team_id = value.get("teamId", value.get("id"))
            tri = value.get("teamTricode", value.get("abbreviation", value.get("tricode")))
        elif value is not None:
            team_id = value
        if team_id is not None:
            break
    for key in tri_keys:
        value = raw.get(key)
        if isinstance(value, dict):
            tri = tri or value.get("teamTricode", value.get("abbreviation", value.get("tricode")))
        elif value is not None:
            tri = value
        if tri is not None:
            break
    return (str(team_id) if team_id is not None else None,
            str(tri).upper() if tri is not None else None)


def _collect_team_aliases(teams_map, games, people):
    pairs = []

    def add_pair(team_id, tri):
        if team_id is None and tri is None:
            return
        tid = str(team_id) if team_id is not None else None
        tricode = str(tri).upper() if tri is not None else None
        if tid is None and tricode is not None and tricode.isdigit():
            tid, tricode = tricode, None
        if tricode is not None and tid is None:
            tid = tricode
        if tid is not None:
            pairs.append((tid, tricode))

    if isinstance(teams_map, dict):
        for key, value in teams_map.items():
            if isinstance(value, dict):
                tid = value.get("teamId", value.get("id", key))
                tri = value.get("teamTricode", value.get("abbreviation",
                                                          value.get("tricode", value.get("team"))))
                add_pair(tid, tri)
            else:
                key_text, value_text = str(key), str(value)
                if key_text.isdigit() and not value_text.isdigit():
                    add_pair(key_text, value_text)
                elif value_text.isdigit() and not key_text.isdigit():
                    add_pair(value_text, key_text)
                elif key_text.isdigit() and value_text.isdigit():
                    add_pair(key_text, value_text)
                else:
                    add_pair(key_text, value_text)
    for game in games or ():
        for id_keys, tri_keys in (
                (("homeTeamId", "home_team_id", "homeTeam"), ("home", "homeTricode", "homeAbbreviation")),
                (("awayTeamId", "away_team_id", "awayTeam"), ("away", "awayTricode", "awayAbbreviation"))):
            tid, tri = _team_tokens(game, id_keys, tri_keys)
            add_pair(tid, tri)
        tid, tri = _team_tokens(game, ("teamId", "team_id"), ("team", "tricode", "teamTricode"))
        add_pair(tid, tri)
    for person in (people or {}).values() if isinstance(people, dict) else (people or ()):
        if not isinstance(person, dict):
            continue
        tid, tri = _team_tokens(person, ("nbaTeamId", "teamId"), ("team",))
        add_pair(tid, tri)
    tri_to_tid = {}
    tid_to_tri = {}
    for tid, tri in pairs:
        if tri and tid and not tid.isdigit() and tri.isdigit():
            tid, tri = tri, tid
        if tid is not None and tri:
            tid_to_tri.setdefault(tid, tri)
            tri_to_tid.setdefault(tri, tid)
    aliases = {}
    for tid, tri in tid_to_tri.items():
        aliases[tid] = tid
        aliases[tri] = tid
        aliases[tri.lower()] = tid
        aliases[tri.capitalize()] = tid
    for tri, tid in tri_to_tid.items():
        aliases[tri] = tid
        aliases[tri.upper()] = tid
        aliases[tid] = tid
    for tid, tri in pairs:
        if tid is not None:
            aliases.setdefault(tid, tid)
        if tri is not None and tri not in tri_to_tid and tid is None:
            aliases.setdefault(tri, tri)
    return aliases


def _canonical_team(value, aliases):
    if value is None:
        return None
    text = str(value)
    if text in aliases:
        return aliases[text]
    upper = text.upper()
    if upper in aliases:
        return aliases[upper]
    if text.lower() in aliases:
        return aliases[text.lower()]
    return text


def _normalize_game(raw, *, boundaries=None, fixture=False):
    game_id = raw.get("gameId", raw.get("game_id", raw.get("id")))
    if game_id is None or str(game_id).strip() == "":
        return None
    game_id = str(game_id)
    raw_week = raw.get("week", raw.get("weekNumber"))
    try:
        raw_week = int(raw_week) if raw_week is not None and not isinstance(raw_week, bool) else None
    except (TypeError, ValueError):
        raw_week = None
    scheduled = raw.get("scheduledTipoff") or raw.get("tipoff") or raw.get("scheduled_tipoff")
    verified = raw.get("verifiedTipoff")
    effective = verified or scheduled or raw.get("effectiveTipoff")
    week = raw_week
    assignment_source = raw.get("weekAssignmentSource") or (
        "schedule_input" if week is not None else "unknown")
    assignment_verified = bool(raw.get("weekAssignmentVerified", False))
    boundary = None
    if boundaries and effective:
        try:
            boundary = schedule_model.week_for_timestamp(boundaries, effective)
        except (TypeError, ValueError):
            boundary = None
    if boundary is not None:
        boundary_week = int(boundary["week"])
        boundary_source = schedule_model.boundary_assignment_source(
            boundary.get("source"), bool(boundary.get("verified")))
        preserve_fixture_label = (
            fixture and raw.get("weekAssignmentSource") and raw_week == boundary_week
            and raw.get("weekAssignmentVerified") is True)
        if not preserve_fixture_label:
            assignment_source = boundary_source
        week = boundary_week
        assignment_verified = bool(boundary.get("verified", False))
    day = _iso_date(raw.get("date"))
    if not day and effective:
        day = _et_date(effective)
    status_raw = raw.get("status")
    try:
        status = int(status_raw or 0)
    except (TypeError, ValueError):
        status = 0
    marker = str(raw.get("postponedStatus") or "").strip().upper()
    postponed = bool(raw.get("postponed")) or marker in {"P", "POSTPONED"}
    rescheduled = bool(raw.get("rescheduled")) or marker in {"R", "RESCHEDULED"}
    if postponed and not verified:
        # A postponement without a verified actual start cannot verify its
        # original week assignment: the stale scheduled time may place it in
        # the wrong matchup week after the game is rescheduled.
        assignment_verified = False
        assignment_source = "postponed_timing_unresolved_provisional"
    home_tid, home_tri = _team_tokens(
        raw, ("homeTeamId", "home_team_id", "homeTeam"),
        ("home", "homeTricode", "homeAbbreviation"))
    away_tid, away_tri = _team_tokens(
        raw, ("awayTeamId", "away_team_id", "awayTeam"),
        ("away", "awayTricode", "awayAbbreviation"))
    single_tid, single_tri = _team_tokens(raw, ("teamId", "team_id"), ("team",))
    return {
        "gameId": game_id,
        "week": week,
        "rawWeek": raw_week,
        "weekAssignmentSource": str(assignment_source or "unknown"),
        "weekAssignmentVerified": bool(assignment_verified),
        "date": day,
        "tipoff": scheduled,
        "scheduledTipoff": scheduled,
        "verifiedTipoff": verified,
        "effectiveTipoff": effective,
        "status": status,
        "postponedStatus": raw.get("postponedStatus") or "",
        "postponed": postponed,
        "rescheduled": rescheduled,
        "homeTeamId": home_tid,
        "awayTeamId": away_tid,
        "home": home_tri,
        "away": away_tri,
        "teamId": single_tid,
        "team": single_tri,
        "source": raw.get("source"),
        "previousWeek": raw.get("previousWeek"),
        "originalTipoff": raw.get("originalTipoff"),
    }


def _trim_game(game):
    keys = (
        "gameId", "week", "weekAssignmentSource", "weekAssignmentVerified",
        "date", "tipoff", "scheduledTipoff", "verifiedTipoff", "effectiveTipoff",
        "status", "postponed", "rescheduled", "postponedStatus", "source",
        "homeTeamId", "awayTeamId", "home", "away", "teamId", "team",
        "previousWeek", "originalTipoff",
    )
    return {key: game.get(key) for key in keys if key in game}


def _boundary_week_starts(boundaries):
    week_starts = {}
    for boundary in boundaries or ():
        try:
            week = int(boundary.get("week"))
        except (TypeError, ValueError):
            continue
        start = boundary.get("startAt")
        end = boundary.get("endAt")
        week_starts[str(week)] = {
            "week": week,
            "startAt": start,
            "endAt": end,
            "startDate": _et_date(start) if start else None,
            "endDate": _et_date_from_end(end) if end else None,
            "source": boundary.get("source"),
            "verified": bool(boundary.get("verified", False)),
            "revisionId": boundary.get("revisionId"),
            "boundary": True,
        }
    return week_starts


def _coverage_from_context(context):
    return dict((context or {}).get("coverage") or {
        "available": bool((context or {}).get("available")),
        "reason": (context or {}).get("reason"),
    })


def unavailable_context(reason, *, league=None, season=None, as_of=None,
                        schedule_version=None, boundary_revision_id=None,
                        source=None, source_kind=None, known_from=None,
                        extra=None):
    coverage = {
        "available": False,
        "reason": reason,
        "source": source,
        "sourceKind": source_kind,
        "leagueId": str(league) if league is not None else None,
        "season": str(season) if season is not None else None,
        "scheduleVersion": schedule_version,
        "boundaryRevisionId": boundary_revision_id,
        "knownFrom": known_from,
        "resolvedAsOf": as_of,
        "provisional": None,
        "boundaryVerified": None,
    }
    if extra:
        coverage.update(extra)
    return {
        "available": False,
        "reason": reason,
        "sourceKind": source_kind,
        "leagueId": str(league) if league is not None else None,
        "season": str(season) if season is not None else None,
        "scheduleVersion": schedule_version,
        "boundaryRevisionId": boundary_revision_id,
        "knownFrom": known_from,
        "resolvedAsOf": as_of,
        "source": source,
        "provisional": None,
        "boundaryVerified": None,
        "boundaries": [],
        "weekStarts": {},
        "teamWeeks": {},
        "gamesById": {},
        "teams": {},
        "teamAliases": {},
        "knownTeams": [],
        "duplicateGameIds": [],
        "coverage": coverage,
    }


def _build_context(games, boundaries, metadata, *, teams_map=None, people=None,
                   week_intervals=None, fixture=False, duplicate_game_ids=None):
    raw_games = [dict(game) for game in (games or ()) if isinstance(game, dict)]
    aliases = _collect_team_aliases(teams_map, raw_games, people)
    by_id = {}
    duplicates = []
    for raw in raw_games:
        fact = _normalize_game(raw, boundaries=boundaries, fixture=fixture)
        if fact is None:
            continue
        # Canonicalize team identifiers on the fact.
        if fact["homeTeamId"] is not None:
            fact["homeTeamId"] = _canonical_team(fact["homeTeamId"], aliases)
        if fact["awayTeamId"] is not None:
            fact["awayTeamId"] = _canonical_team(fact["awayTeamId"], aliases)
        if fact["teamId"] is not None:
            fact["teamId"] = _canonical_team(fact["teamId"], aliases)
        game_id = fact["gameId"]
        existing = by_id.get(game_id)
        if existing is not None:
            duplicates.append(game_id)
            rank_new = (int(bool(fact["weekAssignmentVerified"])),
                        int(fact["status"] == 3),
                        int(bool(fact["verifiedTipoff"])),
                        int(bool(fact["effectiveTipoff"])))
            rank_old = (int(bool(existing["weekAssignmentVerified"])),
                        int(existing["status"] == 3),
                        int(bool(existing["verifiedTipoff"])),
                        int(bool(existing["effectiveTipoff"])))
            if rank_new >= rank_old:
                by_id[game_id] = fact
            continue
        by_id[game_id] = fact
    duplicates.extend(duplicate_game_ids or ())
    duplicates = sorted(set(str(value) for value in duplicates))

    team_weeks = {}
    known_teams = set()
    for game in by_id.values():
        week = game.get("week")
        sides = []
        if game.get("homeTeamId") is not None:
            sides.append(game["homeTeamId"])
        elif game.get("home"):
            sides.append(_canonical_team(game["home"], aliases))
        if game.get("awayTeamId") is not None:
            sides.append(game["awayTeamId"])
        elif game.get("away"):
            sides.append(_canonical_team(game["away"], aliases))
        if not sides:
            if game.get("teamId") is not None:
                sides.append(game["teamId"])
            elif game.get("team"):
                sides.append(_canonical_team(game["team"], aliases))
        for team_id in sides:
            if team_id is not None:
                known_teams.add(str(team_id))
        if week is None:
            continue
        for team_id in sides:
            if team_id is None:
                continue
            team_map = team_weeks.setdefault(str(team_id), {})
            entry = team_map.setdefault(str(week), {"week": int(week), "games": []})
            if not any(str(item.get("gameId")) == game["gameId"] for item in entry["games"]):
                entry["games"].append(_trim_game(game))
    for team_map in team_weeks.values():
        for entry in team_map.values():
            entry["games"].sort(key=lambda item: (
                str(item.get("effectiveTipoff") or item.get("verifiedTipoff")
                    or item.get("scheduledTipoff") or item.get("tipoff") or ""),
                str(item.get("date") or ""), str(item.get("gameId"))))

    week_starts = _boundary_week_starts(boundaries)
    for row in week_intervals or ():
        try:
            week = int(row.get("week", row.get("weekNumber")))
        except (TypeError, ValueError):
            continue
        key = str(week)
        if key in week_starts and week_starts[key].get("startAt"):
            continue
        start = row.get("startAt") or row.get("startDate") or row.get("startDateEst")
        end = row.get("endAt") or row.get("endDate") or row.get("endDateEst")
        start_at = _parse_ts(start)
        end_at = _parse_ts(end)
        week_starts.setdefault(key, {
            "week": week,
            "startAt": start_at.isoformat() if start_at else None,
            "endAt": end_at.isoformat() if end_at else None,
            "startDate": _et_date(start) if start else None,
            "endDate": _et_date_from_end(end) if end else None,
            "source": row.get("source") or "nba_schedule_week",
            "verified": False,
            "revisionId": None,
            "boundary": False,
        })
    earliest = {}
    for team_map in team_weeks.values():
        for week_key, entry in team_map.items():
            for game in entry.get("games") or ():
                day = game.get("date") or (_et_date(game.get("effectiveTipoff"))
                                           if game.get("effectiveTipoff") else None)
                if day and (week_key not in earliest or day < earliest[week_key]):
                    earliest[week_key] = day
    for week_key, day in earliest.items():
        if week_key in week_starts and week_starts[week_key].get("startDate"):
            continue
        info = week_starts.setdefault(week_key, {
            "week": int(week_key) if str(week_key).isdigit() else week_key,
            "startAt": None, "endAt": None, "startDate": None, "endDate": None,
            "source": "schedule_min_game_date", "verified": False,
            "revisionId": None, "boundary": False,
        })
        if not info.get("startDate"):
            info["startDate"] = day

    all_games = list(by_id.values())
    boundary_verified = bool(boundaries) and all(bool(row.get("verified")) for row in boundaries)
    provisional = any(not game.get("weekAssignmentVerified") for game in all_games)
    if boundaries and not boundary_verified:
        provisional = True
    if not all_games:
        provisional = True
    source_versions = sorted({str(game.get("weekAssignmentSource"))
                              for game in all_games if game.get("weekAssignmentSource")})
    coverage = {
        "available": True,
        "reason": metadata.get("reason"),
        "source": metadata.get("source"),
        "sourceKind": metadata.get("sourceKind"),
        "leagueId": metadata.get("leagueId"),
        "season": metadata.get("season"),
        "scheduleVersion": metadata.get("scheduleVersion"),
        "boundaryRevisionId": metadata.get("boundaryRevisionId"),
        "knownFrom": metadata.get("knownFrom"),
        "resolvedAsOf": metadata.get("resolvedAsOf"),
        "provisional": bool(provisional),
        "boundaryVerified": bool(boundary_verified),
        "gameCount": len(all_games),
        "teamCount": len(team_weeks),
        "duplicateGameIds": duplicates,
        "assignmentSources": source_versions,
    }
    provenance_keys = (
        "boundarySelection", "boundaryRevisionRequestedId",
        "boundaryEvidenceReason", "boundaryRequestedRejected",
        "boundaryRejectionReason", "boundaryFallbackUsed",
        "boundaryRevisionSourceVersion", "boundaryRevisionSourceHash",
    )
    for key in provenance_keys:
        if metadata.get(key) is not None:
            coverage[key] = metadata.get(key)
    result = {
        "available": True,
        "reason": metadata.get("reason"),
        "sourceKind": metadata.get("sourceKind"),
        "leagueId": str(metadata.get("leagueId")) if metadata.get("leagueId") is not None else None,
        "season": metadata.get("season"),
        "scheduleVersion": metadata.get("scheduleVersion"),
        "boundaryRevisionId": metadata.get("boundaryRevisionId"),
        "knownFrom": metadata.get("knownFrom"),
        "resolvedAsOf": metadata.get("resolvedAsOf"),
        "source": metadata.get("source"),
        "provisional": bool(provisional),
        "boundaryVerified": bool(boundary_verified),
        "boundaries": [
            {key: row.get(key) for key in (
                "week", "startAt", "endAt", "source", "verified", "revisionId",
                "leagueId", "season") if key in row}
            for row in (boundaries or ())
        ],
        "weekStarts": week_starts,
        "teamWeeks": team_weeks,
        "gamesById": by_id,
        "teams": dict(teams_map or {}) if isinstance(teams_map, dict) else {},
        "teamAliases": aliases,
        "knownTeams": sorted(known_teams),
        "duplicateGameIds": duplicates,
        "coverage": coverage,
    }
    for key in provenance_keys:
        if metadata.get(key) is not None:
            result[key] = metadata.get(key)
    return result


def context_from_db(db, *, league=None, season=None, as_of=None, people=None):
    """Load the newest stored schedule/boundary revisions known by ``as_of``."""
    season_norm = schedule_model.normalize_season(season) if season else None
    if as_of is None:
        return unavailable_context(
            "SNAPSHOT_ISSUED_AT_UNAVAILABLE", league=league, season=season_norm,
            source_kind="stored_schedule_revision")
    try:
        as_text = schedule_model.utc_text(as_of, "asOf")
    except (TypeError, ValueError):
        return unavailable_context(
            "SNAPSHOT_ISSUED_AT_INVALID", league=league, season=season_norm,
            source_kind="stored_schedule_revision")
    resolved = schedule_model.resolved_schedule_games(
        db, league=league, season=season_norm, cutoff=as_text)
    if resolved is None:
        future = schedule_model.latest_schedule_revision(
            db, season=season_norm, cutoff=None)
        future_known = None
        if future is not None and future.get("knownFrom"):
            try:
                future_known = schedule_model.parse_timestamp(
                    future["knownFrom"], "knownFrom")
                as_dt = schedule_model.parse_timestamp(as_text, "asOf")
            except (TypeError, ValueError):
                future_known = None
            else:
                if future_known <= as_dt:
                    future_known = None
        if future_known is not None:
            return unavailable_context(
                "SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF", league=league,
                season=season_norm, as_of=as_text,
                schedule_version=future.get("revisionId"),
                source=future.get("source"), source_kind="stored_schedule_revision",
                known_from=future.get("knownFrom"))
        return unavailable_context(
            "SCHEDULE_NOT_AVAILABLE", league=league, season=season_norm,
            as_of=as_text, source_kind="stored_schedule_revision")
    revision = schedule_model.latest_schedule_revision(
        db, season=resolved.get("season"), cutoff=as_text)
    payload = (revision or {}).get("payload") or {}
    boundaries = resolved.get("boundaries") or []
    metadata = {
        "sourceKind": "stored_schedule_revision",
        "leagueId": str(league) if league is not None else None,
        "season": resolved.get("season") or season_norm,
        "scheduleVersion": resolved.get("scheduleVersion") or resolved.get("revisionId"),
        "boundaryRevisionId": resolved.get("boundaryRevisionId"),
        "knownFrom": resolved.get("knownFrom"),
        "resolvedAsOf": as_text,
        "source": resolved.get("source"),
    }
    return _build_context(
        resolved.get("games") or (), boundaries, metadata,
        teams_map=payload.get("teams") or {}, people=people,
        week_intervals=payload.get("nbaWeeks") or [], fixture=False)


def context_from_fixture(schedule_data, *, as_of=None, league=None, season=None,
                         people=None, source_kind=None, fixture_mode=None):
    """Build a resolver context from a Task 6 contract-shaped fixture.

    ``source_kind``/``fixture_mode`` let stored snapshot schedule views reuse
    this builder without being mislabelled as synthetic fixtures.
    """
    if isinstance(schedule_data, (str, Path)):
        path = Path(schedule_data)
        try:
            schedule_data = json.loads(path.read_text())
        except (OSError, ValueError):
            return unavailable_context(
                "SCHEDULE_FIXTURE_UNREADABLE", league=league, season=season,
                as_of=as_of, source_kind="fixture")
    if not isinstance(schedule_data, dict):
        return unavailable_context(
            "SCHEDULE_FIXTURE_INVALID", league=league, season=season,
            as_of=as_of, source_kind="fixture")
    known_from = schedule_data.get("knownFrom")
    as_text = None
    if as_of is not None:
        try:
            as_text = schedule_model.utc_text(as_of, "asOf")
        except (TypeError, ValueError):
            as_text = str(as_of)
    if as_text is not None and known_from is not None and not _known_at(known_from, as_text):
        return unavailable_context(
            "SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF", league=league, season=season,
            as_of=as_text, schedule_version=schedule_data.get("scheduleVersion"),
            source=schedule_data.get("source"), source_kind="fixture",
            known_from=known_from)
    season_norm = schedule_model.normalize_season(season) if season else None
    if season_norm is None and schedule_data.get("season"):
        try:
            season_norm = schedule_model.normalize_season(schedule_data["season"])
        except ValueError:
            season_norm = None
    if season_norm is None:
        for row in schedule_data.get("boundaries") or ():
            if row.get("season"):
                try:
                    season_norm = schedule_model.normalize_season(row["season"])
                    break
                except ValueError:
                    pass
    if season_norm is None:
        for game in schedule_data.get("games") or ():
            stamp = game.get("tipoff") or game.get("verifiedTipoff")
            if stamp:
                parsed = _parse_ts(stamp)
                if parsed is not None:
                    season_norm = schedule_model.season_for_timestamp(parsed)
                    break
    raw_boundaries = list(schedule_data.get("boundaries") or ())
    league_ids = {str(row.get("leagueId")) for row in raw_boundaries
                  if row.get("leagueId") is not None}
    if league is not None and str(league) in league_ids:
        boundaries = [row for row in raw_boundaries
                      if row.get("leagueId") is None or str(row.get("leagueId")) == str(league)]
    else:
        boundaries = raw_boundaries
    if season_norm is not None:
        filtered = []
        for row in boundaries:
            if row.get("season") is not None:
                try:
                    if schedule_model.normalize_season(row["season"]) != season_norm:
                        continue
                except ValueError:
                    pass
            filtered.append(row)
        boundaries = filtered
    is_fixture = True if fixture_mode is None else bool(fixture_mode)
    metadata = {
        "sourceKind": source_kind or ("fixture" if is_fixture else "stored_schedule_revision"),
        "fixture": is_fixture,
        "leagueId": (str(schedule_data.get("leagueId"))
                     if schedule_data.get("leagueId") is not None
                     else (str(league) if league is not None else None)),
        "season": season_norm,
        "scheduleVersion": schedule_data.get("scheduleVersion"),
        "boundaryRevisionId": schedule_data.get("boundaryRevisionId"),
        "knownFrom": known_from,
        "resolvedAsOf": as_text,
        "source": schedule_data.get("source"),
    }
    for key in (
            "boundarySelection", "boundaryRevisionRequestedId",
            "boundaryEvidenceReason", "boundaryRequestedRejected",
            "boundaryRejectionReason", "boundaryFallbackUsed",
            "boundaryRevisionSourceVersion", "boundaryRevisionSourceHash"):
        if schedule_data.get(key) is not None:
            metadata[key] = schedule_data.get(key)
    if (metadata.get("boundaryRequestedRejected")
            and not schedule_data.get("boundaryRevisionId")
            and metadata.get("boundaryEvidenceReason")):
        metadata["reason"] = metadata.get("boundaryEvidenceReason")
    return _build_context(
        schedule_data.get("games") or (), boundaries, metadata,
        teams_map=schedule_data.get("teams") or {}, people=people,
        week_intervals=schedule_data.get("nbaWeeks") or [], fixture=is_fixture)


def context_from_compact(compact, snapshot=None):
    """Rebuild a resolver context from a snapshot's compact ``weekSchedule``."""
    if not isinstance(compact, dict):
        return unavailable_context(
            "SCHEDULE_WEEK_COUNTS_NOT_SAVED",
            league=(snapshot or {}).get("leagueId"),
            season=infer_snapshot_season(snapshot),
            as_of=(snapshot or {}).get("issuedAt"))
    if compact.get("schemaVersion") != WEEK_SCHEDULE_SCHEMA:
        return unavailable_context(
            "SCHEDULE_WEEK_SCHEDULE_SHAPE_UNSUPPORTED",
            league=(snapshot or {}).get("leagueId"),
            season=infer_snapshot_season(snapshot),
            as_of=(snapshot or {}).get("issuedAt"))
    if not compact.get("available", True):
        return unavailable_context(
            compact.get("reason") or "SCHEDULE_NOT_AVAILABLE",
            league=compact.get("leagueId") or (snapshot or {}).get("leagueId"),
            season=compact.get("season") or infer_snapshot_season(snapshot),
            as_of=compact.get("resolvedAsOf") or (snapshot or {}).get("issuedAt"),
            schedule_version=compact.get("scheduleVersion"),
            boundary_revision_id=compact.get("boundaryRevisionId"),
            source=compact.get("source"), source_kind="snapshot_week_schedule",
            known_from=compact.get("knownFrom"))
    team_weeks = {}
    games_by_id = {}
    for team_id, weeks in (compact.get("teamWeeks") or {}).items():
        team_map = {}
        for week_key, entry in (weeks or {}).items():
            games = []
            for raw in entry.get("games") or ():
                item = dict(raw)
                if item.get("week") is None:
                    item["week"] = entry.get("week",
                                             int(week_key) if str(week_key).isdigit() else None)
                if item.get("effectiveTipoff") is None:
                    item["effectiveTipoff"] = (item.get("verifiedTipoff")
                                               or item.get("scheduledTipoff")
                                               or item.get("tipoff"))
                games.append(item)
                game_id = str(item.get("gameId"))
                if game_id not in games_by_id:
                    games_by_id[game_id] = dict(item)
            games.sort(key=lambda item: (
                str(item.get("effectiveTipoff") or item.get("verifiedTipoff")
                    or item.get("scheduledTipoff") or item.get("tipoff") or ""),
                str(item.get("date") or ""), str(item.get("gameId"))))
            team_map[str(week_key)] = {
                "week": entry.get("week", int(week_key) if str(week_key).isdigit() else week_key),
                "games": games,
            }
        team_weeks[str(team_id)] = team_map
    week_starts = {str(key): dict(value)
                   for key, value in (compact.get("weekStarts") or {}).items()}
    aliases = _collect_team_aliases(
        compact.get("teams") or {}, list(games_by_id.values()), None)
    boundaries = compact.get("boundaries") or []
    boundary_verified = compact.get("boundaryVerified",
                                    bool(boundaries) and all(bool(row.get("verified"))
                                                             for row in boundaries))
    metadata = {
        "sourceKind": "snapshot_week_schedule",
        "leagueId": compact.get("leagueId"),
        "season": compact.get("season"),
        "scheduleVersion": compact.get("scheduleVersion"),
        "boundaryRevisionId": compact.get("boundaryRevisionId"),
        "knownFrom": compact.get("knownFrom"),
        "resolvedAsOf": compact.get("resolvedAsOf"),
        "source": compact.get("source"),
    }
    coverage = dict(compact.get("coverage") or {})
    coverage.update({
        "available": True,
        "reason": None,
        "sourceKind": "snapshot_week_schedule",
        "leagueId": compact.get("leagueId"),
        "season": compact.get("season"),
        "scheduleVersion": compact.get("scheduleVersion"),
        "boundaryRevisionId": compact.get("boundaryRevisionId"),
        "knownFrom": compact.get("knownFrom"),
        "resolvedAsOf": compact.get("resolvedAsOf"),
        "source": compact.get("source"),
        "provisional": bool(compact.get("provisional", False)),
        "boundaryVerified": bool(boundary_verified),
        "gameCount": len(games_by_id),
        "teamCount": len(team_weeks),
        "duplicateGameIds": compact.get("duplicateGameIds") or [],
    })
    known_teams = sorted(set(team_weeks) | {
        tid for tid in ((compact.get("knownTeams") or [])) if tid is not None
    })
    return {
        "available": True,
        "reason": None,
        "sourceKind": "snapshot_week_schedule",
        "leagueId": str(metadata["leagueId"]) if metadata["leagueId"] is not None else None,
        "season": metadata["season"],
        "scheduleVersion": metadata["scheduleVersion"],
        "boundaryRevisionId": metadata["boundaryRevisionId"],
        "knownFrom": metadata["knownFrom"],
        "resolvedAsOf": metadata["resolvedAsOf"],
        "source": metadata["source"],
        "provisional": bool(compact.get("provisional", False)),
        "boundaryVerified": bool(boundary_verified),
        "boundaries": boundaries,
        "weekStarts": week_starts,
        "teamWeeks": team_weeks,
        "gamesById": games_by_id,
        "teams": compact.get("teams") or {},
        "teamAliases": aliases,
        "knownTeams": known_teams,
        "duplicateGameIds": compact.get("duplicateGameIds") or [],
        "coverage": coverage,
    }


def resolve_context(snapshot, db=None, *, schedule_override=None, as_of=None,
                    people=None):
    """Choose the authoritative schedule context for a snapshot read.

    Explicit fixtures win (tests/replay helpers), then stored revisions known
    by the snapshot's ``issuedAt``, then the compact copy saved in the issued
    snapshot.  Missing authoritative coverage produces an explicit gap.
    """
    snapshot = snapshot or {}
    stamp = as_of or snapshot.get("issuedAt")
    league = snapshot.get("leagueId")
    season = infer_snapshot_season(snapshot)
    if schedule_override is not None:
        return context_from_fixture(schedule_override, as_of=stamp, league=league,
                                    season=season, people=people or snapshot.get("people"))
    db_context = None
    if db is not None:
        if (snapshot.get("scheduleVersion")
                or snapshot.get("boundaryRevisionId")):
            try:
                snapshot_schedule = schedule_model.schedule_fixture_for_snapshot(
                    db, league=league,
                    schedule_version=snapshot.get("scheduleVersion"),
                    boundary_revision_id=snapshot.get("boundaryRevisionId"),
                    timestamp=stamp, season=season)
            except (sqlite3.Error, ValueError, KeyError, TypeError):
                snapshot_schedule = None
            if isinstance(snapshot_schedule, dict):
                return context_from_fixture(
                    snapshot_schedule, as_of=stamp, league=league,
                    season=season,
                    people=people or snapshot.get("people"),
                    source_kind="stored_schedule_revision",
                    fixture_mode=False)
        db_context = context_from_db(
            db, league=league, season=season, as_of=stamp,
            people=people or snapshot.get("people"))
        if db_context.get("available"):
            return db_context
    compact = snapshot.get("weekSchedule")
    if isinstance(compact, dict) and compact.get("schemaVersion") == WEEK_SCHEDULE_SCHEMA:
        compact_context = context_from_compact(compact, snapshot)
        if compact_context.get("available"):
            return compact_context
        if db_context is not None:
            return db_context
        return compact_context
    if db_context is not None:
        return db_context
    if isinstance(compact, dict):
        return context_from_compact(compact, snapshot)
    return unavailable_context(
        "SCHEDULE_WEEK_COUNTS_NOT_SAVED", league=league, season=season, as_of=stamp,
        schedule_version=snapshot.get("scheduleVersion"),
        extra={"legacySnapshot": True})


# ---------------------------------------------------------------------------
# Player rows and team-membership spells


def normalize_row(raw):
    """Normalize a snapshot result or stored appearance row."""
    if not isinstance(raw, dict):
        return None
    game_id = raw.get("gameId", raw.get("game", raw.get("game_id")))
    minutes = raw.get("minutes", raw.get("min"))
    try:
        minutes = float(minutes) if minutes is not None else None
    except (TypeError, ValueError):
        minutes = None
    status = raw.get("status")
    status_text = str(status).lower() if status is not None else None
    day = _iso_date(raw.get("date"))
    team = raw.get("team", raw.get("teamId", raw.get("nbaTeamId")))
    return {
        "gameId": str(game_id) if game_id is not None else None,
        "date": day,
        "week": raw.get("week"),
        "tipoff": raw.get("tipoff"),
        "team": str(team) if team is not None else None,
        "teamId": None,
        "minutes": minutes,
        "min": minutes,
        "status": status_text,
        "reason": raw.get("reason"),
        "starter": raw.get("starter"),
        "player": raw.get("player", raw.get("playerId")),
        "_known_from": raw.get("_known_from", raw.get("known_from",
                                                      raw.get("knownFrom"))),
        "_known_until": raw.get("_known_until", raw.get("known_until",
                                                        raw.get("knownUntil"))),
        "_revision_id": raw.get("_revision_id"),
        "raw": raw,
    }


def _load_rows_from_db(db, pid, as_of):
    parsed = _parse_ts(as_of)
    if parsed is None:
        return []
    stamp = parsed.isoformat()
    cut = parsed.astimezone(sources.ET).date()
    cut_text = cut.isoformat()
    rows = {}
    try:
        current_rows = db.execute("""
            SELECT body, game, known_from FROM appearances
            WHERE player=? AND date<=? AND (known_from='' OR known_from<=?)
            """, (str(pid), cut_text, stamp))
    except sqlite3.Error:
        try:
            current_rows = (
                (body, game, "")
                for body, game in db.execute(
                    "SELECT body, game FROM appearances WHERE player=? AND date<=?",
                    (str(pid), cut_text)))
        except sqlite3.Error:
            current_rows = ()
    try:
        for body, game, known_from in current_rows:
            row = _unpack(body)
            row["_known_from"] = known_from or None
            rows[(str(game), str(row.get("player", pid)))] = (known_from or "", row)
    except sqlite3.OperationalError:
        return []
    try:
        revision_rows = db.execute("""
            SELECT body, game, known_from, known_until FROM appearance_revisions
            WHERE player=? AND date<=? AND (known_from='' OR known_from<=?) AND known_until>?
            """, (str(pid), cut_text, stamp, stamp))
        for body, game, known_from, known_until in revision_rows:
            row = _unpack(body)
            row["_known_from"] = known_from or None
            row["_known_until"] = known_until or None
            key = (str(game), str(row.get("player", pid)))
            previous = rows.get(key)
            if previous is None or (known_from or "") >= previous[0]:
                rows[key] = (known_from or "", row)
    except sqlite3.Error:
        pass
    return sorted((value[1] for value in rows.values()),
                  key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))


def _load_role_events_from_db(db, pid, as_of=None):
    try:
        from . import role_events as role_event_store
        if as_of is not None:
            return list(role_event_store.resolve_model(
                db, as_of, player=str(pid))["events"])
        # No cutoff supplied: select the latest version per documented key
        # using the latest known timestamp (read-only).
        records = role_event_store.load_version_rows(db)
        latest = None
        for record in records:
            if str(record.get("player")) != str(pid):
                continue
            known = record.get("known_from")
            if known and (latest is None or _parse_ts(known) > latest):
                latest = _parse_ts(known)
        if latest is None:
            return []
        return list(role_event_store.resolve_model(
            db, latest, player=str(pid))["events"])
    except Exception:
        return []


def _trade_event_normalized(event, aliases, as_of):
    if not isinstance(event, dict):
        return None
    kind = event.get("type") or event.get("event_type") or event.get("eventType")
    if kind != "trade":
        return None
    known = event.get("knownFrom") or event.get("known_from")
    if any(event.get(key) not in (None, "")
           for key in ("availableFrom", "available_from",
                       "provenanceStatus", "availabilityBasis")):
        from . import role_events as role_event_store
        if not role_event_store.event_is_available(event, as_of):
            return None
    elif not _known_at(known, as_of):
        return None
    effective = _iso_date(event.get("effectiveDate") or event.get("effective_date"))
    if not effective:
        return None
    raw_from = event.get("fromTeam") or event.get("from_team")
    raw_to = event.get("toTeam") or event.get("to_team") or event.get("team")
    from_team = _canonical_team(raw_from, aliases) if raw_from is not None else None
    to_team = _canonical_team(raw_to, aliases) if raw_to is not None else None
    if from_team is None and to_team is None:
        return None
    return {
        "effectiveDate": effective,
        "fromTeam": from_team,
        "toTeam": to_team,
        "knownFrom": known,
        "source": event.get("source") or "documented_role_event",
    }


def derive_team_spells(pid, person, rows, events, context, *, as_of=None):
    """Derive non-overlapping verified team intervals and a provisional proxy.

    Observed appearance/DNP rows verify team membership from the first
    observed date of a stint onward until the next observed/trade change.
    Documented trade events known by the cutoff override the timeline at their
    effective date.  Dates before any verified observation, or all dates when
    no row carries team identity, use one explicitly provisional last-played
    or snapshot-team proxy.
    """
    aliases = (context or {}).get("teamAliases") or {}
    normalized_rows = []
    for raw in rows or ():
        row = normalize_row(raw)
        if row is None:
            continue
        if row.get("team") is not None:
            row["teamId"] = _canonical_team(row["team"], aliases)
        normalized_rows.append(row)
    normalized_rows.sort(key=lambda row: (str(row.get("date") or ""),
                                          str(row.get("gameId") or "")))

    trade_events = []
    seen_trades = set()
    for event in events or ():
        trade = _trade_event_normalized(event, aliases, as_of)
        if trade is None:
            continue
        key = (trade["effectiveDate"], trade["fromTeam"], trade["toTeam"],
               str(trade.get("knownFrom")))
        if key in seen_trades:
            continue
        seen_trades.add(key)
        trade_events.append(trade)

    # Derive conservative post-game team-change events from consecutive rows.
    observed_team_rows = [row for row in normalized_rows if row.get("teamId")
                          and row.get("date")]
    previous_team = None
    for row in observed_team_rows:
        team = row["teamId"]
        if previous_team is not None and team != previous_team:
            from . import role_events as role_event_store
            row_source_available = row.get("_known_from")
            known_from = role_event_store.derived_trade_available_from(
                row["date"], row_source_available)
            if _known_at(known_from, as_of):
                key = (row["date"], str(previous_team), str(team), known_from)
                if not any(trade["effectiveDate"] == row["date"]
                           and trade["fromTeam"] == previous_team
                           and trade["toTeam"] == team for trade in trade_events):
                    trade_events.append(role_event_store.decorate_derived_trade({
                        "effectiveDate": row["date"],
                        "fromTeam": str(previous_team),
                        "toTeam": str(team),
                        "knownFrom": known_from,
                        "source": "derived_from_team_change",
                    }, source_available_from=row_source_available,
                        source_revision_id=row.get("_revision_id")))
        previous_team = team
    trade_events.sort(key=lambda event: (event["effectiveDate"],
                                         str(event.get("knownFrom") or "")))

    # Observed contiguous-team stints.  Each verified stint extends from its
    # first observed team date through the day before the next observed team
    # change, or open-ended for the current stint.  Dates before the first
    # verified observation (or every date when no team rows exist) use an
    # explicitly provisional last-played-team/snapshot-team proxy.  Documented
    # or derived trades override the timeline at their effective date.
    segments = []
    for row in observed_team_rows:
        team = row["teamId"]
        if segments and segments[-1]["teamId"] == str(team):
            segments[-1]["last"] = max(segments[-1]["last"], row["date"])
            if row.get("gameId"):
                segments[-1]["gameIds"].append(row["gameId"])
        else:
            segments.append({
                "teamId": str(team), "first": row["date"], "last": row["date"],
                "gameIds": [row["gameId"]] if row.get("gameId") else [],
            })
    intervals = []
    for index, segment in enumerate(segments):
        next_segment = segments[index + 1] if index + 1 < len(segments) else None
        end = _day_before(next_segment["first"]) if next_segment else None
        if segment["first"] and end and end < segment["first"]:
            end = segment["first"]
        intervals.append({
            "teamId": segment["teamId"], "from": segment["first"], "to": end,
            "verified": True, "basis": "observed_team_rows",
            "gameIds": list(dict.fromkeys(segment["gameIds"])),
            "source": "appearances",
        })

    def active_team(day):
        if day is None:
            return None
        for spell in intervals:
            if not spell.get("verified"):
                continue
            start, end = spell.get("from"), spell.get("to")
            if start and day < start:
                continue
            if end and day > end:
                continue
            return str(spell.get("teamId"))
        return None

    def observed_team_on_or_after(day):
        matches = [row["teamId"] for row in observed_team_rows if row["date"] >= day]
        return str(matches[0]) if matches else None

    # Apply documented/derived trades chronologically, truncating prior
    # intervals and replacing the timeline from the effective date forward.
    for trade in trade_events:
        day = trade["effectiveDate"]
        day_before = _day_before(day)
        to_team = trade.get("toTeam") or active_team(day) or observed_team_on_or_after(day)
        from_team = trade.get("fromTeam") or active_team(day_before)
        if to_team is None:
            continue
        trimmed = []
        for spell in intervals:
            start, end = spell.get("from"), spell.get("to")
            if start is not None and start >= day:
                continue
            if end is None or end >= day:
                end = day_before
            if start is not None and end is not None and end < start:
                continue
            copied = dict(spell)
            copied["to"] = end
            trimmed.append(copied)
        intervals = trimmed
        if from_team is not None and str(from_team) != str(to_team):
            covering = [spell for spell in intervals if spell.get("verified")
                        and (spell.get("from") is None or spell["from"] <= day_before)
                        and (spell.get("to") is None or spell["to"] >= day_before)]
            if covering:
                covering[-1]["teamId"] = str(from_team)
                covering[-1]["basis"] = "documented_trade"
                covering[-1]["source"] = trade.get("source")
            else:
                intervals.append({
                    "teamId": str(from_team), "from": None, "to": day_before,
                    "verified": True, "basis": "documented_trade", "gameIds": [],
                    "source": trade.get("source"),
                })
        intervals.append({
            "teamId": str(to_team), "from": day, "to": None,
            "verified": True, "basis": "documented_trade", "gameIds": [],
            "source": trade.get("source"),
        })
        intervals.sort(key=lambda spell: (spell.get("from") or "",
                                          spell.get("to") or "9999-12-31"))

    # Merge adjacent same-team intervals and drop empty/invalid fragments.
    merged = []
    for spell in sorted(intervals, key=lambda row: (row.get("from") or "",
                                                     row.get("to") or "9999-12-31")):
        if not spell.get("teamId"):
            continue
        start, end = spell.get("from"), spell.get("to")
        if start is not None and end is not None and end < start:
            continue
        if merged:
            previous = merged[-1]
            same_team = str(previous.get("teamId")) == str(spell.get("teamId"))
            prev_end, next_start = previous.get("to"), start
            adjacent = (prev_end is None or next_start is None
                        or _day_before(next_start) <= prev_end)
            if same_team and adjacent:
                previous["to"] = None if prev_end is None or end is None else max(prev_end, end)
                previous["gameIds"] = list(dict.fromkeys(
                    list(previous.get("gameIds") or []) + list(spell.get("gameIds") or [])))
                continue
        merged.append(dict(spell))

    # Provisional proxy: prefer last played team, otherwise snapshot team.
    person_team = None
    if isinstance(person, dict):
        token = person.get("nbaTeamId") or person.get("team")
    else:
        token = person
    if token is not None:
        person_team = _canonical_team(token, aliases)
    last_played_team = (str(observed_team_rows[-1]["teamId"])
                        if observed_team_rows else None)
    proxy_team = last_played_team or (str(person_team) if person_team is not None else None)
    proxy_basis = "last_played_team_proxy" if last_played_team else "snapshot_team_proxy"
    proxy_spells = []
    if proxy_team is not None:
        proxy_spells.append({
            "teamId": str(proxy_team), "from": None, "to": None,
            "verified": False, "basis": proxy_basis, "gameIds": [],
            "source": "proxy",
        })

    deduped = []
    seen = set()
    for spell in merged + proxy_spells:
        key = (str(spell.get("teamId")), spell.get("from"), spell.get("to"),
               bool(spell.get("verified")), spell.get("basis"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(spell)
    return deduped, normalized_rows, trade_events, {
        "lastPlayedTeam": last_played_team,
        "snapshotTeam": str(person_team) if person_team is not None else None,
        "proxyTeam": str(proxy_team) if proxy_team is not None else None,
        "proxyBasis": proxy_basis if proxy_team is not None else None,
    }

def _spell_covers(spell, day):
    if day is None:
        return spell.get("from") is None and spell.get("to") is None
    day = str(day)[:10]
    start = spell.get("from")
    end = spell.get("to")
    if start and day < start:
        return False
    if end and day > end:
        return False
    return True


def _membership_for_day(team_id, day, spells):
    """Return (member, verified, basis) for one team/game date."""
    verified = [spell for spell in spells
                if spell.get("verified") and str(spell.get("teamId")) == str(team_id)
                and _spell_covers(spell, day)]
    if verified:
        verified.sort(key=lambda spell: int(spell.get("basis") == "observed_team_rows"),
                      reverse=True)
        return True, True, verified[0].get("basis")
    other_verified = any(spell.get("verified") and _spell_covers(spell, day)
                         for spell in spells)
    if not other_verified:
        proxy = [spell for spell in spells
                 if not spell.get("verified") and str(spell.get("teamId")) == str(team_id)
                 and _spell_covers(spell, day)]
        if proxy:
            return True, False, proxy[0].get("basis")
    return False, None, None


# ---------------------------------------------------------------------------
# Week resolution helpers


def _week_output_key(week_key):
    text = str(week_key)
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return int(text)
    return text


def _row_week(row, context, snapshot, week_by_date):
    game_id = row.get("gameId")
    if context and context.get("available") and game_id is not None:
        game = (context.get("gamesById") or {}).get(str(game_id))
        if game and game.get("week") is not None:
            return str(game["week"])
    raw_week = row.get("week")
    if raw_week is not None:
        return str(raw_week)
    day = row.get("date")
    if day:
        schedule_map = (snapshot or {}).get("scheduleWeeksByDate") or week_by_date or {}
        if day in schedule_map and schedule_map[day] is not None:
            return str(schedule_map[day])
        parsed = date.fromisoformat(day[:10])
        monday = parsed - timedelta(days=parsed.weekday())
        return monday.isoformat()
    return None


def _forecast_week(forecast, context, snapshot, week_by_date):
    game_id = forecast.get("gameId")
    if context and context.get("available") and game_id is not None:
        game = (context.get("gamesById") or {}).get(str(game_id))
        if game and game.get("week") is not None:
            return str(game["week"])
    week = forecast.get("week")
    if week is not None:
        return str(week)
    day = _iso_date(forecast.get("date"))
    if day:
        schedule_map = (snapshot or {}).get("scheduleWeeksByDate") or week_by_date or {}
        if day in schedule_map and schedule_map[day] is not None:
            return str(schedule_map[day])
    return None


def _game_day(game):
    day = _iso_date(game.get("date"))
    if day:
        return day
    stamp = (game.get("verifiedTipoff") or game.get("effectiveTipoff")
             or game.get("scheduledTipoff") or game.get("tipoff"))
    return _et_date(stamp) if stamp else None


def _game_state(game, as_of):
    """Classify one resolved schedule game relative to snapshot issue time."""
    status_raw = game.get("status")
    try:
        status = int(status_raw or 0)
    except (TypeError, ValueError):
        status = 0
    scheduled = _parse_ts(game.get("scheduledTipoff") or game.get("tipoff"))
    verified = _parse_ts(game.get("verifiedTipoff"))
    effective = verified or scheduled
    issued = _parse_ts(as_of)
    postponed = bool(game.get("postponed"))
    if postponed and not verified:
        # A postponement without an official verified actual start remains
        # unresolved even when the old scheduled time is still present.
        return "unresolved"
    if status == 3:
        return "completed"
    if status == 2:
        return "in_progress"
    if effective is None:
        if status == 1:
            return "future" if issued is None else "unknown"
        return "unknown"
    if issued is None:
        if status == 1:
            return "future"
        return "unknown"
    if effective > issued:
        return "future"
    day = _game_day(game)
    issue_day = issued.astimezone(sources.ET).date().isoformat()
    if day and day < issue_day:
        return "completed"
    if status == 0 and day is None:
        return "completed" if verified else "unknown"
    if status == 1 and day and day < issue_day:
        return "completed"
    return "in_progress"


def _week_start_info(context, week_key):
    starts = (context or {}).get("weekStarts") or {}
    info = starts.get(str(week_key))
    if info:
        return dict(info)
    text = str(week_key)
    day = _iso_date(text)
    if day and day == text:
        return {
            "week": week_key, "startAt": None, "endAt": None,
            "startDate": day, "endDate": day, "source": "week_key_date",
            "verified": False, "boundary": False,
        }
    return {"week": week_key, "startAt": None, "endAt": None,
            "startDate": None, "endDate": None, "source": None,
            "verified": False, "boundary": False}


def _normalize_restrictions(events, as_of):
    return player_outputs.normalize_restrictions(events, as_of)


def _dedupe_restrictions(events):
    output = []
    seen = set()
    for event in events or ():
        if not isinstance(event, dict):
            continue
        key = (event.get("type"), event.get("effectiveDate"), event.get("endDate"),
               str(event.get("knownFrom")), event.get("team"), event.get("note"))
        if key in seen:
            continue
        seen.add(key)
        output.append(event)
    return output


def _stored_week_floor(membership, week_key):
    if not membership:
        return None
    floors = membership.get("weekFloors") or {}
    value = floors.get(str(week_key), floors.get(_week_output_key(week_key)))
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    try:
        return {"default": float(value), "usual": None, "priorAppearances": None}
    except (TypeError, ValueError):
        return None


def _merge_rows_for_snapshot(snapshot, pid, rows, db, as_of):
    """Return (normalized_rows, full_history_loaded)."""
    snapshot_rows = [
        raw for raw in ((snapshot or {}).get("results") or {}).get(str(pid), []) or ()
        if isinstance(raw, dict)
    ]
    if rows is not None:
        raw_rows = [raw for raw in rows if isinstance(raw, dict)]
        return [row for row in (normalize_row(raw) for raw in raw_rows) if row], True
    db_rows = _load_rows_from_db(db, pid, as_of) if db is not None else []
    if db_rows:
        by_id = {}
        for raw in db_rows:
            row = normalize_row(raw)
            if row is None:
                continue
            if row.get("gameId"):
                by_id[str(row["gameId"])] = row
        for raw in snapshot_rows:
            row = normalize_row(raw)
            if row is None:
                continue
            gid = row.get("gameId")
            if gid and str(gid) in by_id:
                existing = by_id[str(gid)]
                # Preserve roster/team detail from DB while accepting snapshot
                # result facts if the DB row lacked them.
                for key in ("team", "status", "minutes", "min", "reason", "date"):
                    if existing.get(key) is None and row.get(key) is not None:
                        existing[key] = row[key]
                continue
            if gid:
                by_id[str(gid)] = row
            else:
                db_rows.append(raw)
        normalized = sorted(by_id.values(),
                            key=lambda row: (str(row.get("date") or ""),
                                             str(row.get("gameId") or "")))
        return normalized, True
    return [row for row in (normalize_row(raw) for raw in snapshot_rows) if row], False


def _merge_spells_from_membership(stored_spells, derived_spells):
    output = []
    seen = set()
    for spell in list(stored_spells or ()) + list(derived_spells or ()):
        if not isinstance(spell, dict):
            continue
        key = (str(spell.get("teamId")), spell.get("from"), spell.get("to"),
               bool(spell.get("verified")), spell.get("basis"))
        if key in seen:
            continue
        seen.add(key)
        output.append(dict(spell))
    return output


def _dedupe_player_rows(rows):
    """Deduplicate represented player rows by NBA game ID."""
    chosen = {}
    for index, row in enumerate(rows or ()):
        game_id = row.get("gameId")
        key = str(game_id) if game_id is not None else f"__row_{index}"
        previous = chosen.get(key)
        if previous is None:
            chosen[key] = row
            continue

        def rank(item):
            minutes = item.get("minutes", item.get("min"))
            try:
                played = float(minutes) > 0 if minutes is not None else False
            except (TypeError, ValueError):
                played = False
            return (int(played), str(item.get("date") or ""))

        if rank(row) >= rank(previous):
            chosen[key] = row
    return sorted(chosen.values(), key=lambda row: (
        str(row.get("date") or ""), str(row.get("gameId") or "")))


def _membership_for_game(team_id, game, spells, week_start_day, week_end_day):
    """Resolve (member, verified, basis) for one game date."""
    day = _game_day(game)
    if day:
        return _membership_for_day(team_id, day, spells)
    # Unknown tipoff inside a bounded matchup week.  Membership is verified
    # only when both week boundaries resolve to the same verified team spell;
    # a midweek trade makes the unknown-tipoff assignment ambiguous.
    if week_start_day and week_end_day:
        start = _membership_for_day(team_id, week_start_day, spells)
        end = _membership_for_day(team_id, week_end_day, spells)
        if start[0] and end[0]:
            if start[1] and end[1]:
                return True, True, (
                    start[2] if start[2] == end[2] else "week_bounds_membership")
            return True, False, "week_bounds_provisional"
        if start[0] or end[0]:
            return None, None, None
        return False, None, None
    open_proxy = [spell for spell in spells or ()
                  if not spell.get("verified")
                  and str(spell.get("teamId")) == str(team_id)
                  and spell.get("from") is None and spell.get("to") is None]
    if open_proxy:
        return True, False, open_proxy[0].get("basis")
    return False, None, None


def _verified_membership_for_week(team_id, week_start_day, week_end_day, spells):
    if not week_start_day:
        return False
    end_day = week_end_day or week_start_day
    start = _membership_for_day(team_id, week_start_day, spells)
    end = _membership_for_day(team_id, end_day, spells)
    return bool(start[0] and end[0] and start[1] and end[1])


def _forecast_is_usable(forecast):
    if not isinstance(forecast, dict):
        return False
    if forecast.get("forecastBasis") != "assumes_playing":
        return False
    draws = forecast.get("_draws")
    return bool(draws) and len(draws) > 0


def _forecast_state(forecast, as_of):
    """Whether a forecast still points at a future scheduled game."""
    issued = _parse_ts(as_of)
    tipoff = _parse_ts(forecast.get("tipoff"))
    if issued is not None and tipoff is not None:
        return "future" if tipoff > issued else "past_or_current"
    day = _iso_date(forecast.get("date"))
    if issued is not None and day:
        issue_day = issued.astimezone(sources.ET).date().isoformat()
        if day > issue_day:
            return "future"
        if day < issue_day:
            return "past_or_current"
        return "same_day"
    return "unknown"


def resolve_player_schedule(snapshot, pid, *, context=None, db=None, rows=None,
                            role_events=None, restrictions=None, as_of=None,
                            week_by_date=None, current_week=None,
                            week_keys=None, include_current_week=True,
                            schedule_override=None):
    """Shared per-player/week complete team-schedule resolver.

    Returns a JSON-compatible mapping with ``weeks`` keyed by resolved week
    identifiers.  Each week separates verified full-week scheduled team games
    (nullable when coverage is provisional/incomplete) from provisional
    counts, completed team games, played appearances, verified DNPs, missing
    completed player outcomes, qualifying appearances, scheduled future games
    and usable eligible forecasts.  NBA game IDs are the keys everywhere.
    """
    snapshot = snapshot or {}
    pid = str(pid)
    if as_of is None:
        as_of = snapshot.get("issuedAt", snapshot.get("issued_at"))
    if as_of is not None and not isinstance(as_of, str):
        try:
            as_of = schedule_model.utc_text(as_of, "asOf")
        except (TypeError, ValueError):
            as_of = str(as_of)
    if context is None:
        context = resolve_context(snapshot, db=db,
                                  schedule_override=schedule_override,
                                  as_of=as_of, people=snapshot.get("people"))
    if current_week is None:
        current_week = snapshot.get("currentWeek")
    if week_by_date is None:
        week_by_date = snapshot.get("scheduleWeeksByDate") or {}
    person = (snapshot.get("people") or {}).get(pid)
    compact = snapshot.get("weekSchedule") if isinstance(
        snapshot.get("weekSchedule"), dict) else {}
    membership = (compact.get("playerMembership") or {}).get(pid)
    if not isinstance(membership, dict):
        membership = None

    normalized_rows, full_history_loaded = _merge_rows_for_snapshot(
        snapshot, pid, rows, db, as_of)
    normalized_rows = _dedupe_player_rows(normalized_rows)

    # Merge caller events, stored compact membership evidence and DB events.
    events = []
    if role_events is not None:
        events.extend(role_events)
    elif db is not None:
        events.extend(_load_role_events_from_db(db, pid, as_of=as_of))
    elif membership:
        events.extend(membership.get("restrictions") or ())
        events.extend(membership.get("tradeEvents") or ())
    if restrictions:
        events.extend(restrictions)
    if membership:
        events.extend(membership.get("restrictions") or ())
        events.extend(membership.get("tradeEvents") or ())
    normalized_restrictions = _dedupe_restrictions(
        _normalize_restrictions(events, as_of))

    # Membership spells: prefer live full-history derivation, otherwise the
    # compact snapshot spells derived at issue time.
    stored_spells = membership.get("spells") if membership else None
    if full_history_loaded:
        spells, normalized_rows, trade_events, membership_meta = derive_team_spells(
            pid, person or (membership or {}).get("person"), normalized_rows,
            events, context, as_of=as_of)
        normalized_rows = _dedupe_player_rows(normalized_rows)
        if not any(spell.get("verified") for spell in spells) and stored_spells:
            spells = _merge_spells_from_membership(stored_spells, spells)
    elif stored_spells:
        aliases = (context or {}).get("teamAliases") or {}
        for row in normalized_rows:
            if row.get("team") is not None and row.get("teamId") is None:
                row["teamId"] = _canonical_team(row["team"], aliases)
        spells = [dict(spell) for spell in stored_spells]
        trade_events = list((membership or {}).get("tradeEvents") or ())
        membership_meta = {
            "lastPlayedTeam": (membership or {}).get("lastPlayedTeam"),
            "snapshotTeam": (membership or {}).get("snapshotTeam"),
            "proxyTeam": (membership or {}).get("proxyTeam"),
            "proxyBasis": (membership or {}).get("proxyBasis"),
        }
        if not spells and normalized_rows:
            spells, normalized_rows, trade_events, membership_meta = derive_team_spells(
                pid, person or (membership or {}).get("person"), normalized_rows,
                events, context, as_of=as_of)
            normalized_rows = _dedupe_player_rows(normalized_rows)
    else:
        spells, normalized_rows, trade_events, membership_meta = derive_team_spells(
            pid, person, normalized_rows, events, context, as_of=as_of)
        normalized_rows = _dedupe_player_rows(normalized_rows)
    if membership_meta.get("proxyTeam") is None:
        membership_meta["proxyTeam"] = next(
            (str(spell.get("teamId")) for spell in spells
             if not spell.get("verified")), None)
    if (membership_meta.get("proxyBasis") is None
            and membership_meta.get("proxyTeam") is not None):
        membership_meta["proxyBasis"] = next(
            (spell.get("basis") for spell in spells
             if not spell.get("verified")), None)

    # Group represented rows and forecasts by resolved schedule week.
    rows_by_week = defaultdict(list)
    row_week_map = {}
    for row in normalized_rows:
        week_key = _row_week(row, context, snapshot, week_by_date)
        if week_key is None:
            continue
        week_key = str(week_key)
        row["weekKey"] = week_key
        rows_by_week[week_key].append(row)
        if row.get("gameId"):
            row_week_map[str(row["gameId"])] = week_key
    forecasts_by_week = defaultdict(list)
    forecast_week_map = {}
    for forecast in (snapshot.get("forecasts") or {}).get(pid, []) or ():
        if not isinstance(forecast, dict):
            continue
        week_key = _forecast_week(forecast, context, snapshot, week_by_date)
        if week_key is None:
            continue
        week_key = str(week_key)
        forecasts_by_week[week_key].append(forecast)
        if forecast.get("gameId") is not None:
            forecast_week_map[str(forecast["gameId"])] = week_key

    if week_keys is not None:
        requested = {str(key) for key in week_keys}
        requested |= set(rows_by_week) | set(forecasts_by_week)
    else:
        requested = set(rows_by_week) | set(forecasts_by_week)
    if (include_current_week and current_week is not None
            and context.get("available")):
        requested.add(str(current_week))

    context_games = context.get("gamesById") or {}
    game_times = {}
    for game_id, game in context_games.items():
        stamp = (game.get("verifiedTipoff") or game.get("effectiveTipoff")
                 or game.get("scheduledTipoff") or game.get("tipoff"))
        if stamp:
            game_times[str(game_id)] = stamp
    for row in normalized_rows:
        gid = row.get("gameId")
        if gid is not None and str(gid) not in game_times and row.get("tipoff"):
            game_times[str(gid)] = row["tipoff"]
    for forecast in (snapshot.get("forecasts") or {}).get(pid, []) or ():
        if not isinstance(forecast, dict):
            continue
        gid = forecast.get("gameId")
        if gid is not None and str(gid) not in game_times and forecast.get("tipoff"):
            game_times[str(gid)] = forecast["tipoff"]

    coverage = _coverage_from_context(context)
    boundary_reference_invalid = bool(
        context.get("boundaryRequestedRejected")
        and not context.get("boundaryRevisionId"))
    if boundary_reference_invalid:
        coverage["boundaryReferenceInvalid"] = True
        coverage["boundaryEvidenceReason"] = (
            context.get("boundaryEvidenceReason")
            or (context.get("boundarySelection") or {}).get("reason")
            or "BOUNDARY_REFERENCE_INVALID")
    coverage.update({
        "available": bool(context.get("available")),
        "reason": context.get("reason"),
        "periodPointInTime": as_of,
        "schemaVersion": WEEK_SCHEDULE_SCHEMA,
        "resolverVersion": PLAYER_WEEK_COUNTS_VERSION,
        "membershipVerified": any(bool(spell.get("verified")) for spell in spells),
        "proxyTeam": membership_meta.get("proxyTeam"),
        "proxyBasis": membership_meta.get("proxyBasis"),
        "lastPlayedTeam": membership_meta.get("lastPlayedTeam"),
        "snapshotTeam": membership_meta.get("snapshotTeam"),
        "teams": sorted({str(spell.get("teamId")) for spell in spells
                         if spell.get("teamId") is not None}),
    })

    aliases = context.get("teamAliases") or {}
    person_team = None
    if isinstance(person, dict):
        token = person.get("nbaTeamId") or person.get("team")
    else:
        token = None
    if token is not None:
        person_team = _canonical_team(token, aliases)

    all_played_rows = [
        row for row in normalized_rows
        if row.get("minutes") is not None and float(row.get("minutes") or 0) > 0
    ]
    row_team_by_game = {
        str(row["gameId"]): str(row["teamId"])
        for row in normalized_rows
        if row.get("gameId") is not None and row.get("teamId") is not None
    }

    output_weeks = []
    sorted_keys = sorted(requested, key=lambda key: (
        int(key) if str(key).isdigit() else 10**12,
        "" if str(key).isdigit() else str(key),
    ))
    for week_key in sorted_keys:
        week_key = str(week_key)
        week_rows = _dedupe_player_rows(rows_by_week.get(week_key, []))
        week_forecasts = forecasts_by_week.get(week_key, [])
        gaps = []
        reasons = []
        if not context.get("available"):
            gaps.append(context.get("reason") or "SCHEDULE_NOT_AVAILABLE")
        elif not spells:
            gaps.append("TEAM_MEMBERSHIP_UNAVAILABLE")
        if boundary_reference_invalid:
            reasons.append("BOUNDARY_REFERENCE_INVALID")
            gaps.append(coverage.get("boundaryEvidenceReason")
                        or "BOUNDARY_REFERENCE_INVALID")
        start_info = _week_start_info(context, week_key)
        week_start_day = start_info.get("startDate")
        week_start_at = start_info.get("startAt")
        week_end_day = start_info.get("endDate")
        week_end_at = start_info.get("endAt")
        assignment_verified_boundary = bool(
            start_info.get("verified")
            and (start_info.get("boundary") is not False
                 or start_info.get("source") not in (None, "week_key_date")))

        # Resolve every team game in this week for the player's verified/proxy
        # membership timeline.  Games with no player result/forecast are kept.
        resolved_games = {}
        ambiguous_ids = set()
        team_entries = {}
        duplicate_ids = set(str(item) for item in
                            (context.get("duplicateGameIds") or []))
        if context.get("available") and spells:
            candidate_teams = list(dict.fromkeys(
                [str(spell.get("teamId")) for spell in spells
                 if spell.get("teamId") is not None]))
            for team_id in candidate_teams:
                entry = ((context.get("teamWeeks") or {}).get(team_id) or {}).get(week_key)
                if entry is not None:
                    team_entries[team_id] = entry
                for team_week_data in ((context.get("teamWeeks") or {}).get(team_id)
                                       or {}).values():
                    for game in team_week_data.get("games") or ():
                        gid = str(game.get("gameId"))
                        if gid in duplicate_ids:
                            duplicate_ids.add(gid)
                if not entry:
                    continue
                for game in entry.get("games") or ():
                    gid = str(game.get("gameId"))
                    row_team = row_team_by_game.get(gid)
                    if row_team is not None:
                        if row_team != str(team_id):
                            continue
                        # The player's own represented row for this NBA game
                        # carries verified team identity even when its local
                        # date differs from the UTC-derived game date.
                        member, verified, basis = True, True, "observed_team_game_row"
                    else:
                        member, verified, basis = _membership_for_game(
                            team_id, game, spells, week_start_day, week_end_day)
                    if member is None:
                        ambiguous_ids.add(gid)
                        continue
                    if not member:
                        continue
                    record = {
                        "game": game,
                        "teamId": str(team_id),
                        "membershipVerified": bool(verified),
                        "membershipBasis": basis,
                        "weekAssignmentVerified": bool(game.get("weekAssignmentVerified")),
                    }
                    existing = resolved_games.get(gid)
                    if existing is None:
                        resolved_games[gid] = record
                    else:
                        old_rank = (int(existing["membershipVerified"]),
                                    int(existing["weekAssignmentVerified"]))
                        new_rank = (int(record["membershipVerified"]),
                                    int(record["weekAssignmentVerified"]))
                        if new_rank > old_rank:
                            resolved_games[gid] = record

        if duplicate_ids:
            week_duplicate_ids = sorted(
                gid for gid in duplicate_ids
                if gid in resolved_games or any(
                    gid in {str(game.get("gameId"))
                            for game in (entry.get("games") or ())}
                    for entry in team_entries.values()))
            if week_duplicate_ids:
                gaps.append("DUPLICATE_GAME_ID_DEDUPED")

        # Establish a verified zero-game week only when the schedule revision
        # covers the week (verified boundary) and the player's verified spell
        # covers both week boundaries for a known team.
        verified_zero = False
        if context.get("available") and spells and not resolved_games:
            known_teams = set(str(team) for team in (context.get("knownTeams") or []))
            for team_id, weeks in (context.get("teamWeeks") or {}).items():
                known_teams.add(str(team_id))
            if assignment_verified_boundary:
                for spell in spells:
                    team_id = str(spell.get("teamId"))
                    if not spell.get("verified"):
                        continue
                    if team_id not in known_teams:
                        continue
                    if _verified_membership_for_week(
                            team_id, week_start_day, week_end_day, spells):
                        verified_zero = True
                        break

        if ambiguous_ids:
            gaps.append("GAME_MEMBERSHIP_AMBIGUOUS")
        if context.get("available") and spells and not resolved_games and not verified_zero:
            spell_teams = {str(spell.get("teamId")) for spell in spells
                           if spell.get("teamId") is not None}
            if not any(team in team_entries for team in spell_teams):
                gaps.append("TEAM_SCHEDULE_COVERAGE_UNAVAILABLE")
                if not assignment_verified_boundary:
                    gaps.append("WEEK_BOUNDARY_UNAVAILABLE")
            else:
                gaps.append("NO_TEAM_GAMES_RESOLVED_FOR_WEEK")

        verified_ids = sorted(
            gid for gid, record in resolved_games.items()
            if record["membershipVerified"] and record["weekAssignmentVerified"])
        provisional_ids = sorted(
            gid for gid in resolved_games
            if gid not in set(verified_ids))
        scheduled_ids = sorted(resolved_games)
        if verified_zero:
            scheduled = 0
            schedule_verified = True
            provisional_scheduled = 0
        elif resolved_games:
            all_verified = not provisional_ids and not ambiguous_ids
            scheduled = len(scheduled_ids) if all_verified else None
            schedule_verified = True if all_verified else False
            provisional_scheduled = (len(provisional_ids)
                                     if provisional_ids else
                                     (None if ambiguous_ids else 0))
        else:
            scheduled = None
            schedule_verified = None
            provisional_scheduled = None
        if provisional_ids:
            if any(not resolved_games[gid]["membershipVerified"]
                   for gid in provisional_ids):
                gaps.append("TEAM_MEMBERSHIP_PROVISIONAL")
            if any(not resolved_games[gid]["weekAssignmentVerified"]
                   for gid in provisional_ids):
                gaps.append("WEEK_ASSIGNMENT_PROVISIONAL")
        if ambiguous_ids:
            gaps.append("GAME_MEMBERSHIP_AMBIGUOUS")

        # Game states and completion classification.
        state_by_gid = {}
        completed_ids = []
        future_ids = []
        in_progress_ids = []
        unresolved_ids = []
        unknown_tipoff_ids = []
        for gid, record in resolved_games.items():
            game = record["game"]
            state = _game_state(game, as_of)
            state_by_gid[gid] = state
            if state == "completed":
                completed_ids.append(gid)
            elif state == "future":
                future_ids.append(gid)
            elif state == "in_progress":
                in_progress_ids.append(gid)
            else:
                unresolved_ids.append(gid)
                if (game.get("verifiedTipoff") is None
                        and game.get("scheduledTipoff") is None
                        and game.get("tipoff") is None):
                    unknown_tipoff_ids.append(gid)
        completed_ids.sort()
        future_ids.sort()
        in_progress_ids.sort()
        unresolved_ids.sort()
        unknown_tipoff_ids.sort()

        # Represented player rows (deduplicated by NBA game ID).
        row_by_gid = {}
        for index, row in enumerate(week_rows):
            gid = row.get("gameId")
            key = str(gid) if gid is not None else f"__row_{index}"
            row_by_gid[key] = row

        played_ids = set()
        dnp_ids = set()
        missing_ids = set()
        unknown_outcome_ids = set()
        week_played_rows = []
        for key, row in row_by_gid.items():
            minutes = row.get("minutes", row.get("min"))
            try:
                minutes = float(minutes) if minutes is not None else None
            except (TypeError, ValueError):
                minutes = None
            status = str(row.get("status") or "").lower()
            if minutes is not None and minutes > 0:
                played_ids.add(key)
                week_played_rows.append(row)
            elif status in DNP_STATUSES:
                dnp_ids.add(key)
        if context.get("available") and resolved_games:
            for gid in completed_ids:
                row = row_by_gid.get(gid)
                if row is None:
                    if gid not in played_ids and gid not in dnp_ids:
                        missing_ids.add(gid)
                    continue
                if gid in played_ids or gid in dnp_ids:
                    continue
                missing_ids.add(gid)
                unknown_outcome_ids.add(gid)
            matched_played_ids = {gid for gid in played_ids if gid in resolved_games}
            unmatched_played_ids = {gid for gid in played_ids
                                    if gid not in resolved_games
                                    and not gid.startswith("__row_")}
            if unmatched_played_ids:
                gaps.append("REPRESENTED_GAME_NOT_IN_RESOLVED_TEAM_SCHEDULE")
        elif context.get("available") and verified_zero:
            for gid in played_ids:
                if not gid.startswith("__row_"):
                    gaps.append("REPRESENTED_GAME_NOT_IN_RESOLVED_TEAM_SCHEDULE")
                    break

        # Shared weekly-high eligibility/floor exactly as in history records.
        floor_detail = player_outputs.weekly_floor_details(
            all_played_rows, normalized_restrictions, week_key=week_key,
            week_start=week_start_day, week_start_at=week_start_at,
            row_times=game_times, row_weeks=row_week_map,
            variant="default", limit=player_outputs.PRIOR_PLAYED_GAMES)
        floor = floor_detail["floor"]
        eligible_rows, _, restricted_matches = (
            player_outputs.weekly_appearance_eligibility(
                week_played_rows, normalized_restrictions, floor))
        restricted_rows = restricted_matches
        qualifying_counter = {}
        for index, row in enumerate(eligible_rows):
            gid = row.get("gameId")
            key = str(gid) if gid is not None else f"__eligible_{index}"
            qualifying_counter.setdefault(key, row)
        qualifying_ids = sorted(qualifying_counter)
        qualifying = len(qualifying_ids)
        restricted_counter = {}
        for index, (row, _) in enumerate(restricted_rows):
            gid = row.get("gameId")
            key = str(gid) if gid is not None else f"__restricted_{index}"
            restricted_counter.setdefault(key, True)
        restricted_ids = sorted(restricted_counter)

        # Forecast counts: deduplicate by NBA game ID and keep usable rows.
        forecast_by_gid = {}
        for index, forecast in enumerate(week_forecasts):
            gid = forecast.get("gameId")
            key = str(gid) if gid is not None else f"__forecast_{index}"
            forecast_by_gid[key] = forecast
        eligible_forecast_ids = sorted(
            gid for gid, forecast in forecast_by_gid.items()
            if _forecast_is_usable(forecast))
        forecast_ids = sorted(forecast_by_gid)
        future_forecast_ids = sorted(
            gid for gid, forecast in forecast_by_gid.items()
            if _forecast_state(forecast, as_of) in ("future", "same_day"))

        assignment_sources = sorted({
            str(record["game"].get("weekAssignmentSource"))
            for record in resolved_games.values()
            if record["game"].get("weekAssignmentSource")
        } | {
            str(item.get("weekAssignmentSource"))
            for item in list(week_forecasts) + list(week_rows)
            if isinstance(item, dict) and item.get("weekAssignmentSource")
        })
        schedule_source = ("+".join(assignment_sources) if assignment_sources
                           else (context.get("source")
                                 if context.get("available") else None))
        team_ids = sorted({record["teamId"] for record in resolved_games.values()})

        # Week completeness and whether a historical weekly high may change.
        if current_week is not None and str(current_week) == week_key:
            reasons.append("CURRENT_WEEK_INCOMPLETE")
        if missing_ids:
            reasons.append("MISSING_COMPLETED_PLAYER_OUTCOMES")
        if in_progress_ids:
            reasons.append("GAME_IN_PROGRESS")
        if future_ids:
            reasons.append("SCHEDULED_FUTURE_GAME")
        if unresolved_ids:
            reasons.append("GAME_RESCHEDULE_OR_TIMING_UNRESOLVED")
        if unknown_tipoff_ids:
            reasons.append("GAME_TIPOFF_UNKNOWN")
        if not context.get("available") and future_forecast_ids:
            reasons.append("FUTURE_FORECAST_IN_WEEK")
        if resolved_games and schedule_verified is False:
            if any(not record["membershipVerified"]
                   for record in resolved_games.values()):
                reasons.append("TEAM_MEMBERSHIP_PROVISIONAL")
            if any(not record["weekAssignmentVerified"]
                   for record in resolved_games.values()):
                reasons.append("WEEK_ASSIGNMENT_PROVISIONAL")
        if ambiguous_ids:
            reasons.append("GAME_MEMBERSHIP_AMBIGUOUS")
        reasons = sorted(set(reasons))
        gaps = sorted(set(gaps))
        if not context.get("available"):
            week_complete = None
        elif not (resolved_games or verified_zero):
            week_complete = None
        else:
            week_complete = not reasons
        final_high_may_change = bool(
            set(reasons) & FINAL_HIGH_BLOCKING_REASONS)

        public_week = _week_output_key(week_key)
        row = {
            "week": public_week,
            "weekKey": week_key,
            "weekStart": week_start_day,
            "weekStartAt": week_start_at,
            "weekEnd": week_end_day,
            "weekEndAt": week_end_at,
            "team": team_ids[0] if len(team_ids) == 1 else None,
            "teams": team_ids,
            "scheduled": scheduled,
            "scheduledGames": scheduled,
            "provisionalScheduled": provisional_scheduled,
            "provisionalScheduledGames": provisional_scheduled,
            "verifiedScheduledGameIds": verified_ids,
            "provisionalScheduledGameIds": provisional_ids,
            "ambiguousGameIds": sorted(ambiguous_ids),
            "scheduledGameIds": scheduled_ids,
            "scheduleVerified": schedule_verified,
            "scheduleAvailable": bool(context.get("available")),
            "scheduleSource": schedule_source,
            "scheduleVersion": context.get("scheduleVersion"),
            "boundaryRevisionId": context.get("boundaryRevisionId"),
            "resolvedAsOf": context.get("resolvedAsOf") or as_of,
            "teamScheduledOneGame": ((scheduled == 1)
                                     if scheduled is not None else None),
            "completed": (len(completed_ids) if context.get("available")
                          and (resolved_games or verified_zero) else None),
            "completedGames": (len(completed_ids) if context.get("available")
                               and (resolved_games or verified_zero) else None),
            "completedGameIds": completed_ids,
            "played": len(played_ids),
            "playedGameIds": sorted(played_ids),
            "matchedPlayedGameIds": sorted(
                gid for gid in played_ids if gid in resolved_games),
            "unmatchedPlayedGameIds": sorted(
                gid for gid in played_ids
                if gid not in resolved_games and not gid.startswith("__row_")),
            "missed": len(dnp_ids),
            "verifiedDnp": len(dnp_ids),
            "verifiedDnpGameIds": sorted(dnp_ids),
            "missingOutcomes": (len(missing_ids)
                                if context.get("available")
                                and (resolved_games or verified_zero) else None),
            "missingCompletedOutcomeGameIds": sorted(missing_ids),
            "unknownOutcomeGameIds": sorted(unknown_outcome_ids),
            "qualifying": qualifying,
            "qualifyingGameIds": qualifying_ids,
            "restrictedAppearances": len(restricted_ids),
            "restrictedGameIds": restricted_ids,
            "scheduledFuture": (len(future_ids) if context.get("available")
                                and (resolved_games or verified_zero) else None),
            "scheduledFutureGameIds": future_ids,
            "inProgressGameIds": in_progress_ids,
            "unresolvedGameIds": unresolved_ids,
            "tipoffUnknownGameIds": unknown_tipoff_ids,
            "forecastGames": len(forecast_ids),
            "forecastGameIds": forecast_ids,
            "eligibleForecasts": len(eligible_forecast_ids),
            "eligibleForecastGameIds": eligible_forecast_ids,
            "futureForecastGameIds": future_forecast_ids,
            "minutesFloor": round(float(floor), 2),
            "minutesFloorUsualMinutes": (
                round(float(floor_detail["usualMinutes"]), 2)
                if floor_detail.get("usualMinutes") is not None else None),
            "minutesFloorPriorAppearances": floor_detail["priorAppearances"],
            "tentative": qualifying == 1,
            "singleQualifyingAppearance": qualifying == 1,
            "oneEligibleGameRemaining": len(eligible_forecast_ids) == 1,
            "assignmentSources": assignment_sources,
            "coverageGaps": gaps,
            "incomplete": bool(reasons),
            "incompleteReasons": reasons,
            "weekComplete": week_complete,
            "finalHighMayChange": final_high_may_change,
        }
        output_weeks.append(row)

    membership_output = {
        "verified": any(bool(spell.get("verified")) for spell in spells),
        "teams": sorted({str(spell.get("teamId")) for spell in spells
                         if spell.get("teamId") is not None}),
        "spells": [
            {key: value for key, value in spell.items() if key != "raw"}
            for spell in spells
        ],
        "tradeEvents": trade_events,
        "restrictions": normalized_restrictions,
        "lastPlayedTeam": membership_meta.get("lastPlayedTeam"),
        "snapshotTeam": membership_meta.get("snapshotTeam"),
        "proxyTeam": membership_meta.get("proxyTeam"),
        "proxyBasis": membership_meta.get("proxyBasis"),
        "personTeam": person_team,
    }
    return {
        "version": PLAYER_WEEK_COUNTS_VERSION,
        "schemaVersion": WEEK_SCHEDULE_SCHEMA,
        "playerId": pid,
        "asOf": as_of,
        "leagueId": context.get("leagueId"),
        "season": context.get("season"),
        "membership": membership_output,
        "coverage": coverage,
        "weekList": output_weeks,
        "weeks": {row["weekKey"]: row for row in output_weeks},
        "rowWeeks": row_week_map,
        "forecastWeeks": forecast_week_map,
        "gameTimes": game_times,
        "context": context,
    }


def schedule_info_for_week(week_row):
    """Convert a resolver week row to the weekly-high schedule contract."""
    return {
        "scheduledGames": week_row.get("scheduled"),
        "verified": week_row.get("scheduleVerified"),
        "source": week_row.get("scheduleSource"),
        "provisionalScheduledGames": week_row.get("provisionalScheduled"),
        "scheduledGameIds": list(week_row.get("scheduledGameIds") or []),
        "verifiedScheduledGameIds": list(week_row.get("verifiedScheduledGameIds") or []),
        "provisionalScheduledGameIds": list(
            week_row.get("provisionalScheduledGameIds") or []),
        "completedGameIds": list(week_row.get("completedGameIds") or []),
        "missingCompletedOutcomeGameIds": list(
            week_row.get("missingCompletedOutcomeGameIds") or []),
        "scheduledFutureGameIds": list(week_row.get("scheduledFutureGameIds") or []),
        "teamScheduledOneGame": week_row.get("teamScheduledOneGame"),
        "coverageGaps": list(week_row.get("coverageGaps") or []),
    }


def weekly_high_resolution(snapshot, pid, *, context=None, db=None, rows=None,
                           role_events=None, restrictions=None, as_of=None,
                           week_by_date=None, current_week=None, week_keys=None,
                           schedule_override=None):
    """Resolution bundle shared by player history and week-count lookups."""
    result = resolve_player_schedule(
        snapshot, pid, context=context, db=db, rows=rows,
        role_events=role_events, restrictions=restrictions, as_of=as_of,
        week_by_date=week_by_date, current_week=current_week,
        week_keys=week_keys, include_current_week=True,
        schedule_override=schedule_override)
    week_info = {}
    week_schedule = {}
    for row in result["weekList"]:
        key = str(row["weekKey"])
        week_info[key] = {
            "weekStart": row.get("weekStart"),
            "weekStartAt": row.get("weekStartAt"),
            "weekEnd": row.get("weekEnd"),
            "weekEndAt": row.get("weekEndAt"),
            "weekComplete": row.get("weekComplete"),
            "finalHighMayChange": row.get("finalHighMayChange"),
            "incompleteReasons": list(row.get("incompleteReasons") or []),
            "coverageGaps": list(row.get("coverageGaps") or []),
        }
        week_schedule[key] = schedule_info_for_week(row)
    return {
        "result": result,
        "weekInfo": week_info,
        "weekSchedule": week_schedule,
        "scheduleCoverage": result["coverage"],
    }


def build_compact_week_schedule(context, *, snapshot=None):
    """Build the compact full-week schedule payload saved in a snapshot."""
    snapshot = snapshot or {}
    if not context or not context.get("available"):
        reason = ((context or {}).get("reason") or "SCHEDULE_NOT_AVAILABLE")
        return {
            "schemaVersion": WEEK_SCHEDULE_SCHEMA,
            "version": WEEK_SCHEDULE_VERSION,
            "available": False,
            "reason": reason,
            "leagueId": (context or {}).get("leagueId") or snapshot.get("leagueId"),
            "season": (context or {}).get("season") or infer_snapshot_season(snapshot),
            "scheduleVersion": (context or {}).get("scheduleVersion")
            or snapshot.get("scheduleVersion"),
            "boundaryRevisionId": (context or {}).get("boundaryRevisionId"),
            "knownFrom": (context or {}).get("knownFrom"),
            "resolvedAsOf": (context or {}).get("resolvedAsOf") or snapshot.get("issuedAt"),
            "source": (context or {}).get("source"),
            "sourceKind": (context or {}).get("sourceKind"),
        }
    games_by_id = {}
    team_weeks = {}
    for team_id, weeks in sorted((context.get("teamWeeks") or {}).items()):
        team_map = {}
        for week_key, entry in sorted(
                (weeks or {}).items(),
                key=lambda item: (int(item[0]) if str(item[0]).isdigit() else 10**12,
                                  str(item[0]))):
            games = []
            for game in entry.get("games") or ():
                trimmed = _trim_game(game)
                games.append(trimmed)
                games_by_id.setdefault(str(trimmed.get("gameId")), trimmed)
            team_map[str(week_key)] = {
                "week": entry.get("week",
                                  int(week_key) if str(week_key).isdigit() else week_key),
                "games": games,
            }
        if team_map:
            team_weeks[str(team_id)] = team_map
    week_starts = {}
    for key, value in (context.get("weekStarts") or {}).items():
        week_starts[str(key)] = {
            field: value.get(field)
            for field in ("week", "startAt", "endAt", "startDate", "endDate",
                          "source", "verified", "revisionId", "boundary")
        }
    boundaries = []
    for row in context.get("boundaries") or ():
        boundaries.append({key: row.get(key) for key in (
            "week", "startAt", "endAt", "source", "verified", "revisionId",
            "leagueId", "season") if key in row})
    coverage = _coverage_from_context(context)
    coverage.update({
        "available": True,
        "reason": None,
        "sourceKind": context.get("sourceKind"),
        "leagueId": context.get("leagueId"),
        "season": context.get("season"),
        "scheduleVersion": context.get("scheduleVersion"),
        "boundaryRevisionId": context.get("boundaryRevisionId"),
        "knownFrom": context.get("knownFrom"),
        "resolvedAsOf": context.get("resolvedAsOf") or snapshot.get("issuedAt"),
        "source": context.get("source"),
        "provisional": bool(context.get("provisional", False)),
        "boundaryVerified": bool(context.get("boundaryVerified", False)),
        "gameCount": len(games_by_id),
        "teamCount": len(team_weeks),
        "duplicateGameIds": list(context.get("duplicateGameIds") or []),
    })
    return {
        "schemaVersion": WEEK_SCHEDULE_SCHEMA,
        "version": WEEK_SCHEDULE_VERSION,
        "available": True,
        "leagueId": (context.get("leagueId")
                     if context.get("leagueId") is not None
                     else snapshot.get("leagueId")),
        "season": context.get("season") or infer_snapshot_season(snapshot),
        "scheduleVersion": context.get("scheduleVersion")
        or snapshot.get("scheduleVersion"),
        "boundaryRevisionId": context.get("boundaryRevisionId"),
        "knownFrom": context.get("knownFrom"),
        "resolvedAsOf": context.get("resolvedAsOf") or snapshot.get("issuedAt"),
        "source": context.get("source"),
        "sourceKind": context.get("sourceKind"),
        "provisional": bool(context.get("provisional", False)),
        "boundaryVerified": bool(context.get("boundaryVerified", False)),
        "boundaries": boundaries,
        "weekStarts": week_starts,
        "teamWeeks": team_weeks,
        "teams": dict(context.get("teams") or {}),
        "knownTeams": list(context.get("knownTeams") or []),
        "duplicateGameIds": list(context.get("duplicateGameIds") or []),
        "coverage": coverage,
    }


def build_player_membership(pid, person, rows, events, context, *, as_of=None):
    """Build compact team-spell/restriction evidence for one snapshot player."""
    spells, normalized_rows, trade_events, meta = derive_team_spells(
        str(pid), person, rows or (), events or (), context, as_of=as_of)
    restrictions = _dedupe_restrictions(
        _normalize_restrictions(events or (), as_of))
    return {
        "person": person if isinstance(person, dict) else None,
        "spells": spells,
        "tradeEvents": trade_events,
        "restrictions": restrictions,
        "lastPlayedTeam": meta.get("lastPlayedTeam"),
        "snapshotTeam": meta.get("snapshotTeam"),
        "proxyTeam": meta.get("proxyTeam"),
        "proxyBasis": meta.get("proxyBasis"),
    }


def build_snapshot_week_schedule(context, *, snapshot=None, memberships=None):
    """Build the snapshot's compact ``weekSchedule`` payload."""
    compact = build_compact_week_schedule(context, snapshot=snapshot)
    if memberships:
        compact["playerMembership"] = memberships
    return compact
