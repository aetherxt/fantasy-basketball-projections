"""Chronological replay and predeclared gate for Task 6 weekly paths.

The independent played-game path remains the default.  This replay compares
it with the experimental shared-role weekly path on identical point-in-time
player-week cases and frozen strict-beat thresholds:

    python3 -m fantasy_projections.weekly_validation --db "$scratch"/task-6-.../db.sqlite3

The module reads the supplied database only.  Run it on a temporary copy of
the production database copied from the frozen baseline.  The predeclared
criteria and timestamps live in
``fixtures/task6/predeclared_criteria.json`` and were frozen before the
holdout was opened.  Holdout results are reported honestly; the published
default is not changed by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import calibration, game_sets, player_outputs, replay_origin, replay_targets, schedule as schedule_model, service, sources, weekly
from .context import TeamHistory
from .model import BONUSES, VERSION, forecast, make_profile, score, scoring_version

DEFAULT_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
                   "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8}
CRITERIA_PATH = Path(__file__).with_name("fixtures") / "task6" / "predeclared_criteria.json"

# Mirror of the frozen predeclaration.  The CLI verifies the artifact on disk
# matches these values before printing results.
WEEKLY_GATE = {
    "criteriaVersion": "task6-weekly-path-gate-1",
    "frozenAt": "2026-12-19T11:14:58Z",
    "developmentWeeks": [1, 2, 3, 4, 5, 6, 7],
    "developmentDates": {"from": "2026-10-20", "to": "2026-12-06"},
    "holdoutWeeks": [8, 9],
    "holdoutDates": {"from": "2026-12-07", "to": "2026-12-15"},
    "minPriorPlayedAppearancesBeforeWeekStart": 8,
    "deterministicCapPerWeek": 240,
    "minDevelopmentCases": 500,
    "minHoldoutCases": 200,
    "minHoldoutWeekBlocks": 2,
    "minCasesPerHoldoutWeek": 50,
    "minUsableCaseFraction": 0.95,
    "thresholdQuantiles": [0.50, 0.75, 0.85, 0.90],
    "referenceScoreToBeat": 22.0,
    "meaningfulBrierImprovementAbsolute": 0.002,
    "intervalConfidenceLevel": 0.95,
    "pairedWeekBlockBootstrapResamples": 2000,
    "pairedWeekBlockBootstrapSeed": 20261219,
    "crpsWorseningTolerance": 0.005,
    "roleCorrelation": 0.40,
    "weeklyPathDraws": 5000,
    "perGameForecastDraws": 320,
}
WEEKLY_VALIDATION_VERSION = "weekly-validation-1"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_predeclared(path=CRITERIA_PATH):
    value = json.loads(Path(path).read_text())
    cohort = value.get("cohort", {})
    coverage = value.get("minimumCoverage", {})
    metrics = value.get("metricsAndGate", {})
    path_models = value.get("pathModels", {})
    checks = [
        value.get("criteriaVersion") == WEEKLY_GATE["criteriaVersion"],
        value.get("frozenAt") == WEEKLY_GATE["frozenAt"],
        path_models.get("default") == "independent",
        path_models.get("challenger") == "shared_role",
        float(path_models.get("roleCorrelation", -1)) == WEEKLY_GATE["roleCorrelation"],
        path_models.get("weeklyPathDraws") == WEEKLY_GATE["weeklyPathDraws"],
        path_models.get("perGameForecastDraws") == WEEKLY_GATE["perGameForecastDraws"],
        cohort.get("developmentWeeks") == WEEKLY_GATE["developmentWeeks"],
        cohort.get("developmentDates") == WEEKLY_GATE["developmentDates"],
        cohort.get("holdoutWeeks") == WEEKLY_GATE["holdoutWeeks"],
        cohort.get("holdoutDates") == WEEKLY_GATE["holdoutDates"],
        cohort.get("minPriorPlayedAppearancesBeforeWeekStart")
        == WEEKLY_GATE["minPriorPlayedAppearancesBeforeWeekStart"],
        cohort.get("deterministicCapPerWeek") == WEEKLY_GATE["deterministicCapPerWeek"],
        coverage.get("developmentCases") == WEEKLY_GATE["minDevelopmentCases"],
        coverage.get("holdoutCases") == WEEKLY_GATE["minHoldoutCases"],
        coverage.get("holdoutWeekBlocks") == WEEKLY_GATE["minHoldoutWeekBlocks"],
        coverage.get("minCasesPerHoldoutWeek") == WEEKLY_GATE["minCasesPerHoldoutWeek"],
        coverage.get("minUsableCaseFraction") == WEEKLY_GATE["minUsableCaseFraction"],
        metrics.get("thresholdQuantiles") == list(WEEKLY_GATE["thresholdQuantiles"]),
        float(metrics.get("referenceScoreToBeat", -1)) == WEEKLY_GATE["referenceScoreToBeat"],
        metrics.get("meaningfulBrierImprovementAbsolute")
        == WEEKLY_GATE["meaningfulBrierImprovementAbsolute"],
        metrics.get("intervalConfidenceLevel") == WEEKLY_GATE["intervalConfidenceLevel"],
        metrics.get("pairedWeekBlockBootstrapResamples")
        == WEEKLY_GATE["pairedWeekBlockBootstrapResamples"],
        metrics.get("pairedWeekBlockBootstrapSeed")
        == WEEKLY_GATE["pairedWeekBlockBootstrapSeed"],
        metrics.get("crpsWorseningTolerance") == WEEKLY_GATE["crpsWorseningTolerance"],
    ]
    if not all(checks):
        raise ValueError("predeclared criteria artifact does not match frozen constants")
    return value


def _seed(text):
    return int(hashlib.sha256(str(text).encode()).hexdigest()[:16], 16)


def _crps(draws, actual):
    values = np.sort(np.asarray(draws, dtype=float))
    n = len(values)
    if not n:
        return None
    return float(np.abs(values - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, values) / (n * n))


def _quantiles(values):
    q = np.quantile(np.asarray(values, dtype=float), [.10, .25, .50, .75, .90])
    names = ("p10", "p25", "p50", "p75", "p90")
    return {name: round(float(value), 2) for name, value in zip(names, q)}, q


def connect_readonly(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _parse_ts(value):
    text = str(value).strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _default_grade_cutoff_info(db, explicit=None):
    return replay_targets.default_grade_cutoff(db, explicit=explicit)


def _schedule_membership_verified(schedule, issue_time):
    if not isinstance(schedule, dict) or not schedule.get("available", True):
        return False, "SCHEDULE_METADATA_UNAVAILABLE"
    resolution = schedule.get("resolution") or {}
    if "strictPointInTime" in resolution:
        verified = bool(resolution.get("strictPointInTime"))
        reason = None if verified else (
            (resolution.get("approximations")
             or ["UNVERIFIED_SCHEDULE_MEMBERSHIP"])[0])
        return verified, reason
    known = (schedule.get("knownFrom")
             or resolution.get("savedScheduleKnownFrom")
             or resolution.get("scheduleRevisionKnownFrom"))
    if not known:
        return False, "UNVERIFIED_SCHEDULE_MEMBERSHIP"
    try:
        if _parse_ts(known) > _parse_ts(issue_time):
            return False, "SCHEDULE_KNOWN_AFTER_ORIGIN"
    except (TypeError, ValueError):
        return False, "SCHEDULE_KNOWN_FROM_UNPARSEABLE"
    if schedule.get("postponedOrRescheduleUnresolved"):
        return False, "UNVERIFIED_RESCHEDULE_MEMBERSHIP"
    return True, None


def _default_league(db):
    """Return the league only when stored snapshots are unambiguous."""
    try:
        rows = db.execute("SELECT DISTINCT league FROM snapshots").fetchall()
    except sqlite3.Error:
        return None
    leagues = sorted({str(row[0]).strip() for row in rows
                      if row and row[0] is not None and str(row[0]).strip()})
    return leagues[0] if len(leagues) == 1 else None


def _read_task5_revision(db, *, origin=None):
    """Read the newest stored Task 5 NBA schedule revision known by origin.

    Delegates to the canonical NBA schedule selector so offset timestamp
    spellings, recurring A -> B -> A observations and simultaneous payload
    tie-breaking agree with refresh, history and resolver readers.
    """
    try:
        cutoff = replay_origin.iso_timestamp(origin) if origin is not None else None
        return schedule_model.latest_schedule_revision(db, cutoff=cutoff)
    except sqlite3.Error:
        return None


def _read_task5_boundaries(db, league, *, origin=None, season=None):
    """Read the scoped Task 5 boundary revision via the canonical resolver.

    League and season are filtered before the latest-revision choice so an
    older requested season remains visible even when a newer season revision
    exists for the same league.
    """
    if league is None:
        return None
    season_norm = None
    if season is not None and str(season).strip() != "":
        try:
            season_norm = schedule_model.normalize_season(season)
        except ValueError:
            return None
    cutoff = replay_origin.iso_timestamp(origin) if origin is not None else None
    try:
        revision = schedule_model.boundary_revision_for_cutoff(
            db, league=str(league), season=season_norm, cutoff=cutoff)
    except (sqlite3.Error, ValueError, TypeError):
        return None
    if not revision:
        return None
    return revision


def _saved_schedule_input(db):
    row = db.execute("SELECT body FROM inputs WHERE name='schedule'").fetchone()
    if not row:
        raise ValueError("baseline database has no saved schedule input")
    raw = service.unpack(row[0])
    if isinstance(raw, list):
        schedule_payload = raw[0]
        schedule_known_from = raw[1] if len(raw) > 1 else None
    else:
        schedule_payload = raw
        schedule_known_from = raw.get("meta", {}).get("time") if isinstance(raw, dict) else None
    return schedule_payload, schedule_known_from


def _saved_schedule_week_starts(db):
    """Provisional week starts from the saved schedule input only.

    Task 5 schedule/boundary revisions are applied later per origin.  Using
    the saved NBA week dates only to choose a chronological probe origin
    prevents a later boundary revision from moving an earlier week's origin.
    """
    try:
        payload, _ = _saved_schedule_input(db)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    games = []
    try:
        if "leagueSchedule" in payload:
            games, _ = sources.timetable(payload)
        else:
            for raw in payload.get("games") or []:
                game_id = str(raw.get("gameId") or raw.get("id") or "")
                if not game_id.startswith("002"):
                    continue
                day_text = raw.get("date") or str(
                    raw.get("tipoff") or raw.get("scheduledTipoff") or "")[:10]
                week = raw.get("week") or raw.get("weekNumber")
                if day_text and week:
                    games.append({"id": game_id, "date": day_text,
                                  "week": int(week)})
    except Exception:
        return {}
    starts = {}
    for game in games:
        if not str(game.get("id", "")).startswith("002") or not game.get("week"):
            continue
        day_text = game.get("date")
        if not day_text:
            continue
        try:
            day = date.fromisoformat(str(day_text)[:10])
        except ValueError:
            continue
        week = int(game["week"])
        if week not in starts or day < starts[week]:
            starts[week] = day
    return starts

def _schedule_row_from_revision(raw_game):
    game_id = str(raw_game.get("gameId") or raw_game.get("id"))
    tipoff = raw_game.get("tipoff") or raw_game.get("scheduledTipoff")
    date_text = raw_game.get("date")
    if tipoff and not date_text:
        date_text = str(tipoff)[:10]
    return {
        "id": game_id, "gameId": game_id,
        "date": date_text,
        "tipoff": tipoff,
        "scheduledTipoff": raw_game.get("scheduledTipoff") or tipoff,
        "verifiedTipoff": raw_game.get("verifiedTipoff"),
        "week": int(raw_game.get("week") or raw_game.get("weekNumber") or 0),
        "home": raw_game.get("home"),
        "away": raw_game.get("away"),
        "homeName": raw_game.get("homeName"),
        "awayName": raw_game.get("awayName"),
        "weekAssignmentSource": (raw_game.get("weekAssignmentSource")
                                 or "nba_schedule_week"),
        "weekAssignmentVerified": bool(raw_game.get("weekAssignmentVerified", False)),
        "postponed": bool(raw_game.get("postponed")),
        "rescheduled": bool(raw_game.get("rescheduled")),
        "weekNumber": raw_game.get("weekNumber", raw_game.get("week")),
    }


def _saved_schedule_payload(db):
    """Return ``(schedule_payload, known_from)`` when a saved input exists."""
    try:
        return _saved_schedule_input(db)
    except Exception:
        return None, None


def _parse_saved_schedule(payload):
    if not isinstance(payload, dict):
        return [], {}
    if "leagueSchedule" in payload:
        return sources.timetable(payload)
    games = []
    for raw in payload.get("games") or []:
        game_id = str(raw.get("gameId") or raw.get("id"))
        if not game_id.startswith("002"):
            continue
        row = _schedule_row_from_revision(raw)
        if row["week"]:
            games.append({**row, "id": game_id,
                          "home": row.get("home"),
                          "away": row.get("away")})
    return games, {str(k): v for k, v in (payload.get("teams") or {}).items()}


def _load_schedule(db, *, league=None, origin=None, season=None):
    origin_iso = replay_origin.iso_timestamp(origin) if origin is not None else None
    origin_dt = replay_origin.parse_timestamp(origin) if origin is not None else None
    league = league or _default_league(db)
    revision = _read_task5_revision(db, origin=origin)
    schedule_payload, schedule_known_from = _saved_schedule_payload(db)
    requested_season = None
    if season is not None and str(season).strip() != "":
        try:
            requested_season = schedule_model.normalize_season(season)
        except ValueError:
            requested_season = None
    effective_season = requested_season
    if effective_season is None and revision is not None:
        try:
            effective_season = schedule_model.normalize_season(
                revision.get("season"))
        except (ValueError, TypeError):
            effective_season = None
    if effective_season is None and isinstance(schedule_payload, dict):
        try:
            parsed_season = schedule_model.parse_nba_schedule(schedule_payload)
            season_year = str(parsed_season.get("seasonYear") or "").split("-")[0]
            if season_year:
                effective_season = schedule_model.normalize_season(season_year)
        except Exception:
            effective_season = None
    fixture_marker = (
        replay_targets.is_fixture_marked(schedule_payload)
        or replay_targets.is_fixture_marked(
            revision.get("payload") if isinstance(revision, dict) else None))
    revision_games = {}
    if revision:
        # A revision known at origin is a self-contained schedule vintage.
        # Do not merge later saved-schedule fields into its rows.
        for raw_game in revision["payload"].get("games") or []:
            game_id = str(raw_game.get("gameId") or raw_game.get("id"))
            if game_id.startswith("002"):
                revision_games[game_id] = raw_game
        merged = []
        seen = set()
        for game_id, raw_game in revision_games.items():
            row = _schedule_row_from_revision(raw_game)
            if not row["week"]:
                continue
            merged.append(row)
            seen.add(game_id)
        teams = {str(k): v for k, v in
                 (revision["payload"].get("teams") or {}).items()}
    else:
        if schedule_payload is None:
            raise ValueError("baseline database has no saved schedule input")
        base_games, saved_teams = _parse_saved_schedule(schedule_payload)
        regular = [dict(g) for g in base_games
                   if str(g["id"]).startswith("002") and g.get("week")]
        merged = []
        seen = set()
        for base in regular:
            game_id = str(base["id"])
            seen.add(game_id)
            merged.append({
                "id": game_id, "gameId": game_id,
                "date": base.get("date"), "tipoff": base.get("tipoff"),
                "scheduledTipoff": base.get("tipoff"), "verifiedTipoff": None,
                "week": int(base.get("week") or 0),
                "home": base.get("home"), "away": base.get("away"),
                "homeName": base.get("homeName"), "awayName": base.get("awayName"),
                "weekAssignmentSource": "nba_schedule_week",
                "weekAssignmentVerified": False,
                "postponed": False, "rescheduled": False,
                "weekNumber": base.get("week"),
            })
        teams = {str(k): v for k, v in (saved_teams or {}).items()}

    boundary_revision = _read_task5_boundaries(
        db, league, origin=origin, season=effective_season)
    boundaries = boundary_revision["boundaries"] if boundary_revision else []
    boundary_assignments = 0
    unresolved_reschedules = 0
    for game in merged:
        if boundaries:
            assignment = schedule_model.assign_game_week(
                {"week": game.get("week"),
                 "weekAssignmentSource": game.get("weekAssignmentSource"),
                 "weekAssignmentVerified": game.get("weekAssignmentVerified"),
                 "tipoff": game.get("tipoff"),
                 "verifiedTipoff": game.get("verifiedTipoff")},
                boundaries)
            if assignment.get("boundary") is not None:
                boundary_assignments += 1
            if assignment.get("week") is not None:
                game["week"] = int(assignment["week"])
            game["weekAssignmentSource"] = assignment["weekAssignmentSource"]
            game["weekAssignmentVerified"] = bool(assignment["weekAssignmentVerified"])
        effective_tipoff = game.get("verifiedTipoff") or game.get("tipoff")
        if ((game.get("postponed") or not game.get("scheduledTipoff"))
                and not game.get("verifiedTipoff")):
            unresolved_reschedules += 1
        game["effectiveTipoff"] = effective_tipoff
        game["timingVerified"] = bool(game.get("verifiedTipoff"))
        game["rescheduleUnresolved"] = bool(
            (game.get("postponed") or not game.get("scheduledTipoff"))
            and not game.get("verifiedTipoff"))

    regular = [g for g in merged if g.get("week")]
    schedule_by_id = {g["id"]: g for g in regular}
    week_starts = {}
    boundary_week_starts = {}
    if boundary_revision:
        for boundary in boundaries:
            start = schedule_model.parse_timestamp(
                boundary["startAt"], "boundary start")
            if start is not None:
                boundary_week_starts[int(boundary["week"])] = start.date()
    for week in range(1, 27):
        if week in boundary_week_starts:
            # Use the Task 5 matchup boundary start as the week cutoff. Saved
            # game dates are US local dates and can be one day earlier than
            # the UTC boundary that assigned the game to the week.
            week_starts[week] = boundary_week_starts[week]
            continue
        dates = [g["date"] for g in regular if g["week"] == week and g.get("date")]
        if dates:
            week_starts[week] = date.fromisoformat(min(dates))
    if boundary_revision:
        grouping = ("task5_schedule_resolver_boundaries"
                    if boundary_assignments else "task5_schedule_resolver_saved_week")
    elif revision:
        grouping = "task5_schedule_resolver_saved_nba_week"
    else:
        grouping = "provisional_saved_schedule_week"
    resolution_meta = {
        "grouping": grouping,
        "leagueId": str(league) if league is not None else None,
        "season": effective_season,
        "requestedSeason": requested_season,
        "scopeContractVersion": getattr(
            replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
            "c24-league-season-scope-1"),
        "savedScheduleKnownFrom": schedule_known_from,
        "scheduleRevisionId": revision["revisionId"] if revision else None,
        "scheduleRevisionSource": revision["source"] if revision else None,
        "scheduleRevisionKnownFrom": revision["knownFrom"] if revision else None,
        "boundaryRevisionId": boundary_revision["revisionId"] if boundary_revision else None,
        "boundaryRevisionKnownFrom": boundary_revision["knownFrom"] if boundary_revision else None,
        "boundaryRevisionSource": (boundary_revision.get("source")
                                   if boundary_revision else None),
        "boundaryObservedAt": (boundary_revision.get("observedAt")
                               if boundary_revision else None),
        "boundarySourceVersion": (boundary_revision.get("sourceVersion")
                                  if boundary_revision else None),
        "boundarySourceHash": (boundary_revision.get("sourceHash")
                               if boundary_revision else None),
        "boundaryPayloadHash": (boundary_revision.get("payloadHash")
                                if boundary_revision else None),
        "boundaryGaps": list(boundary_revision.get("gaps") or []
                             if boundary_revision else []),
        "boundaryProvisional": (boundary_revision.get("provisional")
                                if boundary_revision is not None else None),
        "boundaryReason": (None if boundary_revision is not None else
                           ("SEASON_REQUIRED_FOR_BOUNDARY_SELECTION"
                            if effective_season is None else
                            "NO_MATCHUP_BOUNDARY_REVISION_FOR_REQUESTED_SCOPE")),
        "boundariesVerified": (boundary_revision["verified"]
                               if boundary_revision is not None else None),
        "boundaryCount": len(boundaries),
        "boundaryAssignedGames": boundary_assignments,
        "revisionGamesOverlaid": len(revision_games),
        "scheduleSource": ("task5_schedule_revision" if revision
                           else "legacy_saved_schedule"),
        "resolvedGames": len(regular),
        "unresolvedReschedules": sum(1 for g in regular if g.get("rescheduleUnresolved")),
        "origin": origin_iso,
    }
    approximations = []
    strict_schedule = False
    if origin is not None:
        if revision is not None:
            known = replay_origin._optional_timestamp(revision["knownFrom"])
            if known is None:
                approximations.append("SCHEDULE_REVISION_KNOWN_FROM_UNPARSEABLE")
            elif known > origin_dt:
                approximations.append("SCHEDULE_REVISION_AFTER_ORIGIN")
            else:
                strict_schedule = True
            if boundary_revision is not None:
                known_boundary = replay_origin._optional_timestamp(
                    boundary_revision["knownFrom"])
                if known_boundary is not None and known_boundary > origin_dt:
                    approximations.append("BOUNDARY_REVISION_AFTER_ORIGIN")
                    strict_schedule = False
            else:
                try:
                    if effective_season is not None:
                        has_boundaries = bool(db.execute(
                            "SELECT 1 FROM matchup_week_boundaries b "
                            "JOIN schedule_revisions s ON s.revision_id=b.revision_id "
                            "WHERE b.league=? AND b.season=? LIMIT 1",
                            (str(league), str(effective_season))).fetchone())
                    else:
                        has_boundaries = bool(db.execute(
                            "SELECT 1 FROM matchup_week_boundaries b "
                            "JOIN schedule_revisions s ON s.revision_id=b.revision_id "
                            "WHERE b.league=? LIMIT 1", (str(league),)).fetchone())
                except sqlite3.Error:
                    has_boundaries = False
                if has_boundaries:
                    approximations.append("NO_BOUNDARY_REVISION_KNOWN_AT_ORIGIN")
                    strict_schedule = False
        else:
            if schedule_known_from:
                parsed_known = replay_origin._optional_timestamp(schedule_known_from)
                if parsed_known is None:
                    approximations.append("SAVED_SCHEDULE_KNOWN_FROM_UNPARSEABLE")
                elif parsed_known > origin_dt:
                    approximations.append("SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE")
                else:
                    strict_schedule = True
            else:
                approximations.append("SAVED_SCHEDULE_KNOWN_FROM_UNKNOWN")
            try:
                has_any = bool(db.execute(
                    "SELECT 1 FROM schedule_revisions WHERE kind='nba_schedule' LIMIT 1").fetchone())
            except sqlite3.Error:
                has_any = False
            if has_any:
                approximations.append("NO_SCHEDULE_REVISION_KNOWN_AT_ORIGIN")
                strict_schedule = False
            if boundary_revision is not None:
                known_boundary = replay_origin._optional_timestamp(
                    boundary_revision["knownFrom"])
                if known_boundary is not None and known_boundary > origin_dt:
                    approximations.append("BOUNDARY_REVISION_AFTER_ORIGIN")
                    strict_schedule = False
            else:
                try:
                    if effective_season is not None:
                        has_boundaries = bool(db.execute(
                            "SELECT 1 FROM matchup_week_boundaries b "
                            "JOIN schedule_revisions s ON s.revision_id=b.revision_id "
                            "WHERE b.league=? AND b.season=? LIMIT 1",
                            (str(league), str(effective_season))).fetchone())
                    else:
                        has_boundaries = bool(db.execute(
                            "SELECT 1 FROM matchup_week_boundaries b "
                            "JOIN schedule_revisions s ON s.revision_id=b.revision_id "
                            "WHERE b.league=? LIMIT 1", (str(league),)).fetchone())
                except sqlite3.Error:
                    has_boundaries = False
                if has_boundaries:
                    approximations.append("NO_BOUNDARY_REVISION_KNOWN_AT_ORIGIN")
                    strict_schedule = False
        resolution_meta["approximations"] = list(dict.fromkeys(approximations))
        resolution_meta["strictPointInTime"] = bool(strict_schedule)
    else:
        resolution_meta["approximations"] = []
        resolution_meta["strictPointInTime"] = False
    result = {
        "games": regular,
        "byId": schedule_by_id,
        "teams": teams,
        "weekStarts": week_starts,
        "knownFrom": revision["knownFrom"] if revision else schedule_known_from,
        "resolution": resolution_meta,
        "grouping": grouping,
    }
    if fixture_marker:
        result.update({
            "fixtureMarker": fixture_marker,
            "syntheticOnly": True,
            "contractFixtureOnly": ("contract" in str(fixture_marker).lower()),
            "diagnosticOnly": True,
            "evidenceKind": ("contract_fixture"
                             if "contract" in str(fixture_marker).lower()
                             else "diagnostic_fixture"),
        })
        result["resolution"] = {
            **resolution_meta, "fixtureMarker": fixture_marker,
            "diagnosticOnly": True}
    return result

def _load_config(db, origin=None, target_date=None, *, fallback_weights=None,
                 league=None, season=None, roster=None):
    """Resolve origin-known scoped league scoring and calibration configuration.

    C24: scoring selection delegates to the canonical scoped snapshot selector
    (requested league/season/roster, not an arbitrary newest cross-league
    snapshot).  ``origin`` is the common chronological information cutoff.  A
    calibration artifact is eligible only when its fit cutoff is strictly
    before the origin's known-date bound (and its availability is not after
    ``origin``).  When no eligible artifact exists the returned configuration
    is an explicitly labelled uncalibrated fallback, never a later stored
    vintage.  Calling without an origin returns scoring metadata for display
    but never selects a cutoff-unchecked calibration artifact.
    """
    from .model import scoring_version as compute_scoring_version
    fallback = {str(k): float(v) for k, v in (fallback_weights or DEFAULT_WEIGHTS).items()}
    origin_dt = replay_origin.parse_timestamp(origin) if origin is not None else None
    origin_iso = origin_dt.isoformat() if origin_dt is not None else None
    try:
        index = replay_origin.EvidenceIndex(db)
    except Exception:
        index = None
    selection = (
        index.select_snapshot_at(
            origin_iso, league=league, season=season, roster=roster,
            purpose="weekly_config", require_scoring=True)
        if index is not None else {
            "available": False, "snapshot": None,
            "reason": "SNAPSHOT_INDEX_UNAVAILABLE",
            "candidateRejections": {}})
    scoring = None
    snapshot_meta = {
        "issuedAt": None, "dataThrough": None, "modelVersion": None,
        "scoringVersion": None,
        "scoringSelectionReason": selection.get("reason"),
        "scoringCandidateRejections": selection.get("candidateRejections") or {},
    }
    scoring_source = None
    scoring_strict = False
    if selection.get("available"):
        chosen_payload = (selection["snapshot"].get("body") or {})
        weights = chosen_payload.get("scoringWeights")
        if weights:
            scoring = {str(key): float(value) for key, value in weights.items()}
            scoring_source = ("origin_snapshot" if origin is not None
                              else "latest_snapshot_display_only")
            scoring_strict = bool(
                origin is not None
                and (selection.get("provenance") or {}).get(
                    "strictPointInTime", True))
            provenance = selection.get("provenance") or {}
            snapshot_meta = {
                "issuedAt": (chosen_payload.get("issuedAt")
                             or selection["snapshot"].get("issued")),
                "dataThrough": chosen_payload.get("dataThrough"),
                "modelVersion": chosen_payload.get("modelVersion"),
                "scoringVersion": chosen_payload.get("scoringVersion"),
                "scoringSource": scoring_source,
                "scoringSourceClass": provenance.get("scoringSourceClass"),
                "scoringSourceIdentity": provenance.get(
                    "scoringSourceIdentity"),
                "scoringAvailability": provenance.get("scoringAvailability"),
                "scoringObservedAt": provenance.get("scoringObservedAt"),
                "scoringSourceVerified": bool(
                    provenance.get("scoringSourceVerified")),
                "scoringProvenanceStatus": provenance.get(
                    "scoringProvenanceStatus"),
                "scoringStrictPointInTime": scoring_strict,
                "scoringMode": provenance.get("source"),
                "configurationClass": (
                    provenance.get("configurationClass")
                    or "historical_origin_snapshot"),
                "scopeContractVersion": provenance.get(
                    "contractVersion", getattr(
                        replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
                        "c24-league-season-scope-1")),
                "leagueId": provenance.get("leagueId"),
                "season": provenance.get("season"),
                "snapshotSeason": provenance.get("snapshotSeason"),
                "seasonBasis": provenance.get("seasonBasis"),
                "seasonMatchedBy": provenance.get("seasonMatchedBy"),
                "seasonInferred": bool(provenance.get("seasonInferred")),
                "seasonProvisional": bool(provenance.get("seasonProvisional")),
                "rosterId": provenance.get("snapshotRosterId"),
                "requestedLeague": provenance.get("requestedLeague"),
                "requestedSeason": provenance.get("requestedSeason"),
                "requestedRoster": provenance.get("requestedRoster"),
                "rosterMatch": provenance.get("rosterMatch"),
                "snapshotDigest": provenance.get("snapshotDigest"),
                "snapshotRevision": provenance.get("snapshotRevision"),
                "observationDigest": provenance.get("observationDigest"),
                "scoringWeightsSha256": provenance.get(
                    "scoringWeightsSha256"),
                "scoringSelectionReason": None,
                "scoringCandidateRejections": (
                    provenance.get("candidateRejections") or {}),
            }
    if scoring is None:
        scoring = dict(fallback)
        scoring_source = ("weekly_default_league_weights_fallback" if origin is not None
                          else "default_weights_no_origin_snapshot")
        scoring_strict = False
        snapshot_meta["scoringSource"] = scoring_source
        snapshot_meta["scoringStrictPointInTime"] = scoring_strict
        snapshot_meta["scoringMode"] = (
            "predeclared_fallback" if origin is not None else "unavailable")
        snapshot_meta["configurationClass"] = (
            "predeclared_fallback_weights" if origin is not None else "unavailable")
        snapshot_meta["scopeContractVersion"] = getattr(
            replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
            "c24-league-season-scope-1")
        snapshot_meta["leagueId"] = None
        scoped_season = (replay_origin._scope_season(season)[0]
                         if hasattr(replay_origin, "_scope_season") else season)
        snapshot_meta["season"] = scoped_season
        snapshot_meta["seasonProvisional"] = False
        snapshot_meta["requestedLeague"] = league
        snapshot_meta["requestedSeason"] = season
        snapshot_meta["requestedRoster"] = roster
        snapshot_meta["scoringSelectionReason"] = selection.get("reason")
        snapshot_meta["scoringCandidateRejections"] = (
            selection.get("candidateRejections") or {})
    score_version = compute_scoring_version(scoring)
    if snapshot_meta is not None:
        snapshot_meta["scoringVersion"] = score_version
        if snapshot_meta.get("scoringSource") is None:
            snapshot_meta["scoringSource"] = scoring_source
        snapshot_meta["scoringStrictPointInTime"] = scoring_strict
        snapshot_meta["scoringWeightsSha256"] = replay_origin._scope_digest(
            {key: scoring[key] for key in sorted(scoring)})
    if origin is None:
        selection = {
            "available": False, "kind": "calibration",
            "reason": "ORIGIN_REQUIRED_FOR_CALIBRATION_CUTOFF",
            "candidates": [], "origin": None,
        }
    else:
        try:
            records = replay_origin.list_artifact_records(db)
        except Exception:
            records = []
        bound = replay_origin.known_date_bound(origin_iso, target_date, policy="strict")
        selection = replay_origin.select_artifact_from_records(
            records, kind="calibration", origin=origin_iso,
            target_date=target_date, policy="strict", model_version=VERSION,
            scoring_version_value=score_version, version=VERSION,
            allow_legacy=True, known_bound=bound,
            scope={"league": league, "season": season, "roster": roster,
                   "scoring_weights_sha256": (
                       (snapshot_meta or {}).get("scoringWeightsSha256")
                       or replay_origin._scope_digest(
                           {key: scoring[key] for key in sorted(scoring)}))})
    validation = None
    validation_key = None
    if selection.get("available"):
        payload = dict(selection.get("payload") or {})
        payload["_artifact"] = {
            "key": selection.get("key"),
            "fitCutoff": selection.get("fitCutoff"),
            "availableAt": selection.get("availableAt"),
            "legacy": selection.get("legacy"),
            "strictProspective": selection.get("strictProspective"),
            "approximationLabels": selection.get("approximationLabels") or [],
        }
        validation = payload
        validation_key = selection.get("key")
    else:
        validation = replay_origin.uncalibrated_config(
            model_version=VERSION, scoring_version_value=score_version,
            selection=selection,
            reason=selection.get("reason", "NO_ELIGIBLE_CALIBRATION_ARTIFACT"))
        validation_key = "uncalibrated_fallback:" + str(selection.get("reason"))
    if snapshot_meta is not None:
        snapshot_meta["calibrationSelection"] = selection
        snapshot_meta["calibrationKey"] = validation_key
        snapshot_meta["calibrationAvailable"] = bool(selection.get("available"))
        snapshot_meta["calibrationApproximation"] = bool(
            selection.get("available") and selection.get("approximation"))
        snapshot_meta["calibrationApproximationLabels"] = list(
            selection.get("approximationLabels") or [])
    return scoring, validation, validation_key, snapshot_meta


def _load_team_history(db):
    rows = [service.unpack(row[0]) for row in db.execute("SELECT body FROM team_games")]
    return TeamHistory(rows), len(rows)


def _load_final_rows(db, *, grade_cutoff=None, scoring_weights=None,
                     label_resolver=None):
    """Latest completed appearance rows used only for grading and thresholds.

    With ``label_resolver`` the selected A13a revision as-of the declared
    grading cutoff is annotated with observed availability/completion
    provenance; future or superseded bytes are never substituted.
    """
    rows = {}
    if label_resolver is not None:
        keys = set()
        try:
            for game, player in db.execute("SELECT game,player FROM appearances"):
                keys.add((str(game), str(player)))
            for game, player in db.execute(
                    "SELECT DISTINCT game,player FROM appearance_revisions"):
                keys.add((str(game), str(player)))
        except sqlite3.Error:
            pass
        for game, player in sorted(keys):
            label = label_resolver.label(game, player)
            row = label.get("record")
            if not isinstance(row, dict):
                continue
            row = dict(row)
            row["player"] = str(row.get("player", player))
            row["game"] = str(row.get("game", game))
            row["date"] = str(row.get("date", ""))[:10]
            row["_known_from"] = label.get("labelAvailableAt")
            row["_known_until"] = label.get("labelKnownUntil")
            row["_revisionId"] = label.get("labelRevisionId")
            row["_bodySha256"] = label.get("labelRevisionHash")
            row["_legacyBlank"] = bool(
                (label.get("appearance") or {}).get("legacyBlank"))
            row["_labelStatus"] = label.get("labelStatus")
            rows[(game, player)] = row
        return list(rows.values())
    for game, player, body, day, known_from in db.execute(
            "SELECT game,player,body,date,known_from FROM appearances"):
        row = service.unpack(body)
        row["player"] = str(row.get("player", player))
        row["game"] = str(row.get("game", game))
        row["date"] = str(row.get("date", day))[:10]
        row["_known_from"] = str(known_from) if known_from else None
        rows[(str(row["game"]), str(row["player"]))] = row
    return list(rows.values())


def _rows_before_cutoff(db, week_start, cutoff):
    """Point-in-time played rows known at the cutoff strictly before week."""
    day_text = week_start.isoformat()
    rows = {}
    for body, game, player, known_from in db.execute("""
        SELECT body, game, player, known_from FROM appearances
        WHERE date<? AND (known_from='' OR known_from<=?)
        """, (day_text, cutoff)):
        row = service.unpack(body)
        if float(row.get("min", 0) or 0) <= 0:
            continue
        key = (str(game), str(player))
        rows[key] = (known_from or "", row)
    for body, game, player, known_from in db.execute("""
        SELECT body, game, player, known_from FROM appearance_revisions
        WHERE date<? AND (known_from='' OR known_from<=?) AND known_until>?
        """, (day_text, cutoff, cutoff)):
        row = service.unpack(body)
        if float(row.get("min", 0) or 0) <= 0:
            continue
        key = (str(game), str(player))
        previous = rows.get(key)
        if previous is None or (known_from or "") >= previous[0]:
            rows[key] = (known_from or "", row)
    by_player = defaultdict(list)
    for _, row in rows.values():
        row["player"] = str(row["player"])
        by_player[row["player"]].append(row)
    for items in by_player.values():
        items.sort(key=lambda r: (str(r.get("date", "")), str(r.get("game", ""))))
    return by_player


def _frozen_thresholds(final_rows, scoring, *, grade_cutoff=None,
                       label_resolver=None):
    """Frozen threshold grid from authoritative eligible training outcomes.

    Provisional, legacy-diagnostic, pending, DNP, future/expired and corrupt
    rows are excluded from the grid and reported separately with labelled
    diagnostic sample values where computable.
    """
    cutoff_info = (
        replay_targets.normalize_grade_cutoff(grade_cutoff)
        if grade_cutoff is not None
        else replay_targets.normalize_grade_cutoff(None))
    values = []
    status_counts = Counter()
    reason_counts = Counter()
    diagnostic_samples = defaultdict(list)
    for row in final_rows:
        if str(row.get("date", "")) >= WEEKLY_GATE["developmentDates"]["from"]:
            continue
        try:
            minutes = float(row.get("min", 0) or 0)
        except (TypeError, ValueError):
            minutes = 0.0
        if label_resolver is not None:
            label = label_resolver.label(
                str(row.get("game")), str(row.get("player")),
                target_date=row.get("date"), prediction_origin=None)
        else:
            label = replay_targets.resolve_target_label(
                source_row=row, scoring_weights=scoring,
                grade_cutoff=(cutoff_info.get("value")
                              if grade_cutoff is not None else None),
                prediction_origin=None)
        status = label.get("labelStatus")
        status_counts[status] += 1
        for reason in ([label.get("reason")] if label.get("reason") else []) + list(
                label.get("reasons") or []):
            reason_counts[str(reason)] += 1
        if status == replay_targets.LABEL_AUTHORITATIVE:
            value = replay_targets._finite(label.get("labelValue"))
            if value is not None:
                values.append(value)
        else:
            value = replay_targets._finite(label.get("diagnosticValue"))
            if value is None:
                value = replay_targets._finite(label.get("provisionalFpts"))
            if value is not None and len(diagnostic_samples[status]) < 5:
                diagnostic_samples[status].append(value)
    grid = calibration.score_thresholds(values, tuple(WEEKLY_GATE["thresholdQuantiles"]))
    thresholds = list(dict.fromkeys([*grid, float(WEEKLY_GATE["referenceScoreToBeat"])]))
    return thresholds, {
        "grid": grid,
        "reference": float(WEEKLY_GATE["referenceScoreToBeat"]),
        "source": "authoritative eligible played-game actual FPTS strictly before "
                  f"development start {WEEKLY_GATE['developmentDates']['from']}, "
                  "plus reference threshold",
        "trainingGames": len(values),
        "excludedFromGrid": sum(
            count for status, count in status_counts.items()
            if status != replay_targets.LABEL_AUTHORITATIVE),
        "statusCounts": dict(sorted(status_counts.items())),
        "reasonCounts": dict(sorted(reason_counts.items())),
        "provisionalSampleValues": diagnostic_samples.get(
            replay_targets.LABEL_PROVISIONAL, []),
        "legacyDiagnosticSampleValues": diagnostic_samples.get(
            replay_targets.LABEL_LEGACY_DIAGNOSTIC, []),
        "sampleValuesByStatus": {
            str(key): list(value)
            for key, value in sorted(diagnostic_samples.items())},
        "gradeCutoff": cutoff_info.get("value"),
        "gradeCutoffAuthoritative": bool(cutoff_info.get("authoritativeCutoff")),
        "labelContractVersion": replay_targets.REPLAY_TARGET_CONTRACT_VERSION,
    }


def _candidate_cases(db, schedule, final_rows, checked_weeks, *, index=None,
                     week_evidence=None, week_schedules=None,
                     league=None, season=None, roster=None,
                     grade_cutoff=None, label_resolver=None,
                     diagnostic_only=False):
    """Select deterministic week-start player-week opportunities per week.

    Candidate membership, team identity and the requested team-game set come
    from the origin-known schedule/evidence at the week-start origin, *before*
    outcome attachment.  Actual outcome rows are attached only for grading
    and are reported separately as a conditional retrospective actual-played
    diagnostic selection (including legacy selection-reason counters).
    """
    if index is None and db is not None:
        index = replay_origin.EvidenceIndex(db)
    if week_evidence is None:
        week_evidence = {}
    rows_list = (list(final_rows.values()) if isinstance(final_rows, dict)
                 else list(final_rows or []))
    rows_index = replay_targets.rows_index(final_rows)
    selected_by_week = {}
    selection_stats = {}
    for week in sorted(checked_weeks):
        week_schedule = ((week_schedules or {}).get(week) or schedule)
        week_by_id = week_schedule.get("byId") or {}
        # Week membership is resolved from the schedule vintage known at this
        # week's own origin, never from a later schedule/boundary revision.
        week_by_game = {}
        for gid, game in week_by_id.items():
            try:
                game_week = int(game.get("week") or 0)
            except (TypeError, ValueError):
                game_week = 0
            week_by_game[str(gid)] = game_week if game_week else week
        week_start = week_schedule["weekStarts"].get(week) or schedule["weekStarts"][week]
        origin = replay_origin.origin_for_day(week_start)
        evidence = week_evidence.get(week)
        if evidence is None or evidence.get("origin") != origin:
            if index is None:
                raise ValueError("EvidenceIndex/db required for weekly candidates")
            evidence = index.evidence(
                origin, target_date=week_start, policy="strict",
                fallback_weights=DEFAULT_WEIGHTS,
                fallback_scoring_provenance="weekly_default_league_weights_fallback",
                calibration_mode="artifact_then_uncalibrated",
                include_team=True, include_role_events=True,
                include_injuries=True, include_schedule=True,
                league=league, season=season, roster=roster)
            week_evidence[week] = evidence
        teams_map = {str(k): str(v)
                     for k, v in (week_schedule.get("teams") or {}).items()}
        # Legacy diagnostic selection counters from the actual-played outcome
        # rows (never used to pick candidates).
        selection_game_set_reasons = Counter()
        actual_counts = Counter()
        for row in rows_list:
            try:
                if float(row.get("min", 0) or 0) <= 0:
                    continue
            except (TypeError, ValueError):
                continue
            row_week = week_by_game.get(str(row.get("game")))
            if row_week == week:
                actual_counts[str(row.get("player"))] += 1
        for _pid, count in actual_counts.items():
            if not 1 <= count <= 4:
                selection_game_set_reasons[
                    game_sets.REASON_GAME_COUNT_OUT_OF_RANGE
                    if count else game_sets.REASON_NO_SELECTED_GAMES] += 1
        prior_by_player = {
            str(pid): [row for row in rows
                       if float(row.get("min", 0) or 0) > 0
                       and str(row.get("date", ""))[:10] < week_start.isoformat()]
            for pid, rows in evidence["histories"].items()
        }
        schedule_verified, schedule_reason = _schedule_membership_verified(
            week_schedule, origin)
        schedule_fixture = replay_targets.is_fixture_marked(week_schedule)
        candidates = []
        for pid, prior_played in sorted(prior_by_player.items()):
            if len(prior_played) < WEEKLY_GATE["minPriorPlayedAppearancesBeforeWeekStart"]:
                continue
            prior_played = sorted(
                prior_played,
                key=lambda r: (str(r.get("date", "")), str(r.get("game", ""))))
            team_numeric = str(prior_played[-1].get("team"))
            team_abbr = teams_map.get(team_numeric)
            if not team_abbr:
                # Evidence/row fixtures may store abbreviations directly.
                if any(team_numeric in {str(game.get("home")),
                                        str(game.get("away"))}
                       for game in week_by_id.values()):
                    team_abbr = team_numeric
                else:
                    team_abbr = None
            selected_ids = []
            if team_abbr:
                for gid, game in sorted(week_by_id.items()):
                    if int(week_by_game.get(str(gid)) or week) != int(week):
                        continue
                    if team_abbr in {str(game.get("home")), str(game.get("away"))}:
                        selected_ids.append(str(gid))
            if not 1 <= len(selected_ids) <= 4:
                selection_game_set_reasons[
                    game_sets.REASON_GAME_COUNT_OUT_OF_RANGE
                    if selected_ids else game_sets.REASON_NO_SELECTED_GAMES] += 1
                continue
            digest = hashlib.sha256(f"{pid}:{week}".encode()).hexdigest()
            team_known_from = (prior_played[-1].get("_known_from")
                               or prior_played[-1].get("known_from")
                               or prior_played[-1].get("knownFrom")
                               or prior_played[-1].get("date"))
            candidates.append((digest, pid, team_abbr, team_numeric,
                               selected_ids, prior_played, team_known_from))
        candidates.sort(key=lambda item: (item[0], item[1]))
        capped = candidates[:WEEKLY_GATE["deterministicCapPerWeek"]]
        capped.sort(key=lambda item: (
            str((week_by_id.get(item[4][0]) or {}).get("date", "")),
            str(item[4][0]), item[1]))
        week_cases = []
        origin_fixture = (schedule_fixture
                          or replay_targets.is_fixture_marked(evidence))
        for (_digest, pid, team_abbr, team_numeric, selected_ids,
             prior_played, team_known_from) in capped:
            first_gid = selected_ids[0]
            case_id = replay_origin.case_id(
                origin, week_start, pid, first_gid)
            target_rows = [
                rows_index[(gid, pid)] for gid in selected_ids
                if (gid, pid) in rows_index]
            first_scheduled = week_by_id.get(first_gid) or {}
            tipoff = (first_scheduled.get("verifiedTipoff")
                      or first_scheduled.get("effectiveTipoff")
                      or first_scheduled.get("tipoff")
                      or first_scheduled.get("scheduledTipoff"))
            approx = list(dict.fromkeys(
                list((week_schedule.get("resolution") or {}).get(
                    "approximations") or [])
                + ([] if schedule_verified else [schedule_reason])
                + (["FIXTURE_DIAGNOSTIC_ONLY"] if origin_fixture else [])))
            opportunity = replay_targets.make_opportunity(
                case_id=case_id, scope="weekly_event", player_id=pid,
                target_date=week_start.isoformat(), prediction_origin=origin,
                league=(week_schedule.get("resolution") or {}).get("leagueId"),
                team=team_abbr, game_ids=selected_ids, week=week,
                tipoff=tipoff,
                opportunity_source=(
                    "pregame_origin_schedule_roster_revision"
                    if schedule_verified else "legacy_schedule_provisional"),
                opportunity_evidence={
                    "scheduleGrouping": (week_schedule.get("resolution") or {}).get(
                        "grouping") or week_schedule.get("grouping"),
                    "scheduleKnownFrom": week_schedule.get("knownFrom"),
                    "scheduleRevisionId": (week_schedule.get("resolution") or {}).get(
                        "scheduleRevisionId"),
                    "boundaryRevisionId": (week_schedule.get("resolution") or {}).get(
                        "boundaryRevisionId"),
                    "scheduleMembershipVerified": bool(schedule_verified),
                    "scheduleMembershipReason": schedule_reason,
                    "teamSource": "latest_prior_played_appearance_at_origin",
                    "teamKnownFrom": team_known_from,
                    "priorPlayedBeforeTarget": len(prior_played),
                    "originSource": evidence.get("source"),
                    "originBuilder": (evidence.get("provenance") or {}).get(
                        "originBuilder"),
                },
                authoritative=bool(schedule_verified and not origin_fixture
                                   and not diagnostic_only),
                diagnostic_only=bool(not schedule_verified or origin_fixture
                                     or diagnostic_only),
                approximation_labels=approx,
                requested_game_ids=selected_ids, eligible_game_ids=selected_ids,
                schedule_verified=bool(schedule_verified),
                schedule_known_after_origin=bool(
                    week_schedule.get("knownFrom")
                    and replay_origin.iso_timestamp(week_schedule.get("knownFrom"))
                    > replay_origin.iso_timestamp(origin)),
                team_source="latest_prior_played_appearance_at_origin",
                team_known_from=team_known_from,
                fixture_marker=(origin_fixture or None))
            target_labels = {}
            if label_resolver is not None:
                for gid in selected_ids:
                    scheduled = week_by_id.get(gid) or {}
                    target_day = str(
                        scheduled.get("date") or week_start.isoformat())[:10]
                    target_labels[gid] = label_resolver.label(
                        gid, pid, target_date=target_day,
                        prediction_origin=origin, case_id=case_id,
                        opportunity=opportunity, requested_game_id=gid,
                        fixture_markers=opportunity.get("fixtureMarker"))
            week_cases.append({
                "playerId": pid, "week": week, "weekStart": week_start.isoformat(),
                "targetRows": target_rows, "priorPlayed": prior_played,
                "origin": origin, "knownDateBound": evidence.get("knownDateBound"),
                "caseId": case_id,
                "requestedGameIds": list(selected_ids),
                "selectedGameIds": list(selected_ids),
                "opportunity": opportunity,
                "targetLabels": target_labels,
                "authoritativeOpportunity": bool(opportunity.get("authoritative")),
                "diagnosticOnly": bool(opportunity.get("diagnosticOnly")),
                "schedule": week_schedule,
            })
        selected_by_week[week] = week_cases
        selection_stats[week] = {
            "week": week,
            "weekStart": week_start.isoformat(),
            "origin": origin,
            "cutoff": origin,
            "knownDateBound": evidence.get("knownDateBound"),
            "eligiblePlayersBeforeCap": len(candidates),
            "selectedCases": len(week_cases),
            "scheduledOpportunities": len(candidates),
            "authoritativeOpportunities": sum(
                1 for case in week_cases
                if case.get("authoritativeOpportunity")),
            "diagnosticOpportunities": sum(
                1 for case in week_cases
                if not case.get("authoritativeOpportunity")),
            "scheduleMembershipVerified": bool(schedule_verified),
            "scheduleMembershipReason": schedule_reason,
            "priorAppearancesBeforeWeekStart": len(prior_by_player),
            "excludedGameSetReasons": dict(sorted(selection_game_set_reasons.items())),
            "actualPlayedOutcomeSelection": {
                "diagnosticOnly": True,
                "playersWithActualOutcomeRows": len(actual_counts),
                "note": ("Legacy actual-played outcome selection counters; "
                         "never define pregame opportunity membership."),
            },
        }
    return selected_by_week, selection_stats


def _evaluate_case(case, schedule, scoring, calibration_config, team_history, thresholds,
                   profile_cache, *, evidence=None, index=None, grade_cutoff=None,
                   label_lookup=None, diagnostic_only=False):
    pid = case["playerId"]
    week = case["week"]
    week_start = schedule["weekStarts"][week]
    origin = case.get("origin") or replay_origin.origin_for_day(week_start)
    target_rows = case.get("targetRows") or []
    prior_rows = case["priorPlayed"]
    row_by_game = {str(row.get("game")): row for row in target_rows
                   if isinstance(row, dict)}
    opportunity = case.get("opportunity") or None
    requested_raw = [str(gid) for gid in (
        case.get("requestedGameIds")
        or (opportunity or {}).get("gameIds")
        or [str(target.get("game")) for target in target_rows])]
    if not requested_raw:
        return {"usable": False, "reason": "NO_SELECTED_GAMES",
                "caseId": case.get("caseId"), "playerId": pid, "week": week}
    first_game_id = requested_raw[0]
    case_identifier = case.get("caseId") or replay_origin.case_id(
        origin, case.get("weekStart", week_start), pid, first_game_id)

    def _coverage_result_fields(entries, *, failure_reason=None,
                                selected_order=None):
        coverage = game_sets.coverage_from_entries(
            entries, source="implicit", week=week,
            requested_raw=requested_raw, selected_order=selected_order)
        if failure_reason is not None:
            coverage["weeklyEventUsable"] = False
            coverage["eventExclusionReason"] = failure_reason
            coverage["selectedGameIds"] = []
            coverage["distributionGameIds"] = []
            coverage["probabilityGameIds"] = []
            coverage["probabilityStatus"] = "unavailable"
            coverage["counts"] = {
                **coverage.get("counts", {}),
                "selected": 0, "distribution": 0, "probability": 0,
            }
        else:
            coverage["weeklyEventUsable"] = True
            coverage["eventExclusionReason"] = None
            coverage["eventExclusionReasonCode"] = None
        fields = game_sets.decision_coverage_fields(coverage)
        fields["gameSetCoverage"] = coverage
        return fields

    def _failure_result(reason, *, failed_index=None, failed_code=None,
                        failed_detail=None, extra=None):
        entries = []
        usable_ids = []
        for index, gid in enumerate(requested_raw):
            gid = str(gid)
            scheduled = schedule["byId"].get(gid)
            if failed_index is not None and index < failed_index:
                reason_code = game_sets.REASON_USABLE
                detail = "scheduled team game had a usable production forecast"
                usable_ids.append(gid)
            elif failed_index is not None and index == failed_index:
                reason_code = failed_code or reason.lower()
                detail = failed_detail or reason
            else:
                reason_code = game_sets.REASON_NOT_EVALUATED_AFTER_FAILURE
                detail = "not evaluated because an earlier requested game failed"
            entries.append(game_sets.make_entry(
                gid, reason_code, detail,
                schedule=scheduled,
                week=week,
                date=(str((scheduled or {}).get("date") or "")[:10] or None),
                basis=("assumes_playing" if reason_code == game_sets.REASON_USABLE
                       else None)))
        payload = {
            "usable": False, "reason": reason,
            "caseId": case_identifier, "playerId": pid, "week": week,
            "requestedGameIds": list(requested_raw),
            "authoritative": False, "diagnosticOnly": True,
            "opportunity": opportunity,
        }
        payload.update(_coverage_result_fields(
            entries, failure_reason=reason, selected_order=usable_ids))
        if extra:
            payload.update(extra)
        return payload

    def _early_team_failure(reason, coverage_code, detail):
        entries = [
            game_sets.make_entry(
                gid, coverage_code, detail, week=week,
                date=(str(((schedule["byId"].get(str(gid)) or {}).get("date"))
                          or (row_by_game.get(str(gid)) or {}).get("date")
                          or "")[:10] or None))
            for gid in requested_raw
        ]
        payload = {
            "usable": False, "reason": reason,
            "caseId": case_identifier, "playerId": pid, "week": week,
            "requestedGameIds": list(requested_raw),
            "authoritative": False, "diagnosticOnly": True,
            "opportunity": opportunity,
        }
        payload.update(_coverage_result_fields(
            entries, failure_reason=reason))
        return payload

    if evidence is None:
        team_rows = [row for rows in getattr(team_history, "by_team", {}).values()
                     for row in rows]
        fixture_index = replay_origin.EvidenceIndex.from_data(
            {pid: prior_rows}, team_rows, snapshots=[])
        evidence = fixture_index.evidence(
            origin, target_date=week_start, policy="strict",
            scoring_weights=scoring,
            scoring_provenance="weekly_default_league_weights_fallback",
            calibration_mode="none", include_team=True,
            include_role_events=False, include_injuries=False,
            include_schedule=True)
        evidence["calibration"] = calibration_config
        try:
            replay_origin.attach_production_models(
                fixture_index, evidence, fit_models=True,
                fit_mode="retrospective_block_start_prefix_fit")
        except Exception:
            pass
    schedule_meta = schedule.get("resolution") or {}
    # A saved schedule fetched after the origin is an approximation and must
    # not act as an authoritative pregame game-set/membership gate.  Only
    # schedules whose origin-known revision is strict point-in-time may
    # exclude a case via GAME_NOT_IN_SCHEDULE / SCHEDULE_TEAM_MISMATCH.
    schedule_gate_authoritative = bool(
        schedule_meta.get("strictPointInTime")
        if "strictPointInTime" in schedule_meta else True)
    if schedule_gate_authoritative:
        for early_index, gid in enumerate(requested_raw):
            if str(gid) not in schedule["byId"]:
                return _failure_result(
                    "GAME_NOT_IN_SCHEDULE", failed_index=early_index,
                    failed_code=game_sets.REASON_GAME_NOT_IN_SCHEDULE,
                    failed_detail="scheduled game metadata not found for game ID",
                    extra={"opportunity": opportunity})
    week_schedule_games = list(schedule.get("games") or [])
    if not week_schedule_games:
        week_schedule_games = list((schedule.get("byId") or {}).values())
    week_dates = set()
    for game in week_schedule_games:
        try:
            game_week = int(game.get("week") or week)
        except (TypeError, ValueError):
            game_week = week
        if game_week == int(week) and game.get("date"):
            week_dates.add(str(game.get("date"))[:10])
    for early_index, gid in enumerate(requested_raw):
        scheduled = schedule["byId"].get(str(gid))
        if not scheduled:
            continue
        if scheduled.get("postponed") or scheduled.get("rescheduleUnresolved"):
            return _failure_result(
                "reschedule_pending_verification", failed_index=early_index,
                failed_code=game_sets.REASON_RESCHEDULE_PENDING,
                failed_detail="scheduled game is postponed or has an unverified reschedule",
                extra={"opportunity": opportunity})
        scheduled_day = str(scheduled.get("date") or "")[:10]
        try:
            scheduled_week = int(scheduled.get("week") or week)
        except (TypeError, ValueError):
            scheduled_week = week
        if (scheduled_week != int(week)
                or (week_dates and scheduled_day and scheduled_day not in week_dates)):
            return _failure_result(
                "moved_outside_selected_week", failed_index=early_index,
                failed_code=game_sets.REASON_MOVED_OUTSIDE_WEEK,
                failed_detail="scheduled game date/week is outside the requested matchup week",
                extra={"opportunity": opportunity})
    target_identities = {}
    team_numeric = None
    for gid in requested_raw:
        gid = str(gid)
        row = row_by_game.get(gid) or {}
        scheduled = schedule["byId"].get(gid) or {}
        target_day = replay_origin._date(
            row.get("date") or scheduled.get("date") or week_start)
        identity = replay_origin.resolve_origin_identity(
            evidence, player_id=pid, game_id=gid,
            target_date=target_day.isoformat())
        origin_team = identity.get("team")
        if origin_team is None:
            reasons = list(identity.get("reasons") or ())
            reason = ("ORIGIN_ROSTER_AMBIGUOUS"
                      if "ORIGIN_ROSTER_AMBIGUOUS" in reasons
                      else (reasons[0] if reasons else "TEAM_UNAVAILABLE"))
            return _early_team_failure(
                reason, game_sets.REASON_TEAM_IDENTITY_UNAVAILABLE,
                "origin team identity could not be resolved")
        origin_team = str(origin_team)
        if team_numeric is not None and origin_team != team_numeric:
            return _early_team_failure(
                "TEAM_CHANGED_OR_ROSTER_UNAVAILABLE", game_sets.REASON_TEAM_CHANGED,
                "selected target games resolve to multiple teams")
        team_numeric = origin_team
        target_identities[gid] = (identity, target_day)
    team_abbr = (replay_origin._origin_team_abbr(evidence, team_numeric)
                 or (schedule.get("teams") or {}).get(team_numeric)
                 or (evidence.get("teamAbbrById") or {}).get(str(team_numeric)))
    if not team_abbr:
        # Fixture schedules may already store abbreviation team keys.
        if team_numeric in (evidence.get("teamDomain") or []):
            team_abbr = team_numeric
    if not team_abbr:
        return _early_team_failure(
            "TEAM_IDENTITY_UNAVAILABLE",
            game_sets.REASON_TEAM_IDENTITY_UNAVAILABLE,
            "player team identity could not be resolved from the schedule or evidence")
    path_games = []
    forecast_digest = {}
    forecast_draw_counts = {}
    per_game_forecast = {}
    case_provenance = []
    forecast_trace = {}
    # Forecast every fixed requested scheduled game conditional on playing
    # *before* outcome attachment.
    for target_index, gid in enumerate(requested_raw):
        game_id = str(gid)
        scheduled = schedule["byId"].get(game_id)
        if scheduled is None and schedule_gate_authoritative:
            return _failure_result(
                "GAME_NOT_IN_SCHEDULE", failed_index=target_index,
                failed_code=game_sets.REASON_GAME_NOT_IN_SCHEDULE,
                failed_detail="scheduled game metadata not found for game ID",
                extra={"opportunity": opportunity})
        identity, target_day = target_identities[game_id]
        if scheduled is not None and schedule_gate_authoritative:
            home_id = replay_origin.resolve_team_id(evidence, scheduled.get("home"))
            away_id = replay_origin.resolve_team_id(evidence, scheduled.get("away"))
            team_id = replay_origin.resolve_team_id(evidence, team_numeric)
            if (team_id not in {home_id, away_id}
                    and team_abbr not in {scheduled.get("home"), scheduled.get("away")}):
                return _failure_result(
                    "SCHEDULE_TEAM_MISMATCH", failed_index=target_index,
                    failed_code=game_sets.REASON_SCHEDULE_TEAM_MISMATCH,
                    failed_detail="scheduled game does not include the player's team",
                    extra={"opportunity": opportunity})
        opponent_numeric = identity.get("opponent")
        game = replay_origin.forecast_game_from_identity(
            identity, game_id=game_id, target_date=target_day.isoformat(),
            week=week)
        player = replay_origin.forecast_player_from_identity(identity, pid)
        trace = {}
        internal = {}
        result = replay_origin.production_forecast(
            evidence, player_id=pid, game=game, team=team_numeric,
            opponent=opponent_numeric, player=player, target_date=target_day,
            n=WEEKLY_GATE["perGameForecastDraws"],
            seed=replay_origin.deployment_seed(pid),
            calibration_config=calibration_config, profile_cache=profile_cache,
            trace=trace, internal=internal)
        forecast_trace[game_id] = trace
        if result.get("forecastBasis") != "assumes_playing" or not result.get("_draws"):
            basis = result.get("forecastBasis")
            if basis == "official_status_zero":
                fail_code = game_sets.REASON_OFFICIAL_STATUS_ZERO
                fail_detail = ("official Doubtful/Out zero rule; excluded from the "
                               "played-game draw distribution")
            elif basis == "unavailable":
                fail_code = game_sets.REASON_UNAVAILABLE
                fail_detail = "production forecast basis is unavailable"
            elif basis == "assumes_playing":
                fail_code = game_sets.REASON_ABSENT_DRAWS
                fail_detail = "assumes_playing forecast has no usable draws"
            else:
                fail_code = game_sets.REASON_FORECAST_UNAVAILABLE
                fail_detail = "production forecast basis is unavailable"
            return _failure_result(
                "FORECAST_UNAVAILABLE", failed_index=target_index,
                failed_code=fail_code, failed_detail=fail_detail,
                extra={"provenance": trace, "opportunity": opportunity,
                       "forecastDigest": forecast_digest})
        draws = np.asarray(result["_draws"], dtype=float)
        path_games.append({"gameId": game_id, "draws": draws})
        forecast_digest[game_id] = hashlib.sha256(draws.tobytes()).hexdigest()
        forecast_draw_counts[game_id] = int(draws.size)
        per_game_forecast[game_id] = {
            "gameId": game_id, "date": game["date"],
            "draws": draws,
            "pBeatsReferenceIfPlays": round(
                float(np.mean(draws > WEEKLY_GATE["referenceScoreToBeat"])), 5),
        }
        case_provenance.append({
            "gameId": game_id, "targetDate": target_day.isoformat(),
            "team": identity.get("team"),
            "teamSource": identity.get("teamSource"),
            "teamAvailability": identity.get("teamAvailability"),
            "opponent": identity.get("opponent"),
            "opponentSource": identity.get("opponentSource"),
            "homeAway": identity.get("homeAway"),
            "scheduledTipoff": identity.get("scheduledTipoff"),
            "scheduleAuthoritative": identity.get("scheduleAuthoritative"),
            "scheduleGateAuthoritative": schedule_gate_authoritative,
            "scheduleGroupingSource": schedule.get("grouping"),
            "scheduleReason": identity.get("scheduleReason"),
            "scheduleRevisionId": identity.get("scheduleRevisionId"),
            "matchupStatus": identity.get("matchupStatus"),
            "identityReasons": list(identity.get("reasons") or []),
            "identityVersion": identity.get("version"),
            "role": trace.get("role"), "closing": trace.get("closing"),
            "context": trace.get("context"), "injury": trace.get("injury"),
            "calibration": trace.get("calibration"),
            "roleModelApplied": trace.get("roleModelApplied"),
            "matchupApplied": trace.get("matchupApplied"),
            "closingApplied": trace.get("closingApplied"),
        })
    # Attach verified target labels at the declared exact grading cutoff after
    # all pregame forecasts have been fixed.
    target_labels = {}
    existing_labels = case.get("targetLabels") if isinstance(
        case.get("targetLabels"), dict) else {}
    for gid in requested_raw:
        gid = str(gid)
        if gid in existing_labels and isinstance(existing_labels[gid], dict):
            target_labels[gid] = existing_labels[gid]
            continue
        scheduled = schedule["byId"].get(gid) or {}
        row = row_by_game.get(gid)
        target_day = str(scheduled.get("date")
                         or (row or {}).get("date") or week_start)[:10]
        if label_lookup is not None:
            target_labels[gid] = label_lookup(
                gid, pid, target_date=target_day,
                prediction_origin=origin, case_id=case_identifier,
                opportunity=opportunity, requested_game_id=gid)
        else:
            target_labels[gid] = replay_targets.resolve_target_label(
                source_row=row, game_id=gid, player_id=pid,
                target_date=target_day, prediction_origin=origin,
                grade_cutoff=grade_cutoff, scoring_weights=scoring,
                case_id=case_identifier, requested_game_id=gid,
                opportunity=opportunity)
    missing, dnp, ambiguous, provisional = [], [], [], []
    played_values = {}
    for gid in requested_raw:
        gid = str(gid)
        label = target_labels.get(gid) or {}
        status = label.get("labelStatus")
        row = label.get("record") or row_by_game.get(gid)
        if status == replay_targets.LABEL_EXCLUDED_NONAPPEARANCE or (
                label.get("resultState") == "verified_dnp"):
            dnp.append(gid)
        elif status in (replay_targets.LABEL_AUTHORITATIVE,
                        replay_targets.LABEL_LEGACY_DIAGNOSTIC):
            value = replay_targets._finite(label.get("labelValue"))
            if value is None:
                value = replay_targets._finite(label.get("authoritativeFpts"))
            if value is None:
                ambiguous.append(gid)
            else:
                played_values[gid] = float(value)
        elif status == replay_targets.LABEL_PROVISIONAL:
            provisional.append(gid)
            ambiguous.append(gid)
        elif status == replay_targets.LABEL_PENDING and (
                label.get("labelEligibility")
                == replay_targets.ELIGIBILITY_PENDING_FINAL):
            missing.append(gid)
        else:
            ambiguous.append(gid)
    label_compact = {
        gid: replay_targets.compact_label(label)
        for gid, label in target_labels.items()}
    label_extra = {
        "caseId": case_identifier,
        "targetLabels": label_compact,
        "gradeCutoff": (
            next(iter(target_labels.values())).get("gradeCutoff")
            if target_labels else grade_cutoff),
        "forecastDigest": {
            "selectedGameIds": list(requested_raw),
            "perGameDrawSha256": dict(forecast_digest),
            "drawCounts": dict(forecast_draw_counts),
            "seed": replay_origin.deployment_seed(pid),
            "seedRule": "deployment_default_player_seed_shared_across_path_arms",
        },
        "opportunity": opportunity,
        "diagnosticValues": {
            gid: label.get("diagnosticValue")
            for gid, label in target_labels.items()
            if label.get("diagnosticValue") is not None},
        "provisionalGameIds": list(provisional),
    }
    if missing:
        return _failure_result(
            "pending_final",
            failed_index=next((i for i, gid in enumerate(requested_raw)
                               if str(gid) in missing), 0),
            failed_code=game_sets.REASON_PENDING_FINAL,
            failed_detail="no verified final target label is available at the cutoff",
            extra=label_extra)
    if dnp:
        return _failure_result(
            "selected_dnp_unverifiable",
            failed_index=next((i for i, gid in enumerate(requested_raw)
                               if str(gid) in dnp), 0),
            failed_code=game_sets.REASON_SELECTED_DNP_UNVERIFIABLE,
            failed_detail="selected game has a verified DNP/non-appearance result",
            extra=label_extra)
    if ambiguous:
        return _failure_result(
            "ambiguous_eligibility",
            failed_index=next((i for i, gid in enumerate(requested_raw)
                               if str(gid) in ambiguous), 0),
            failed_code=game_sets.REASON_AMBIGUOUS_ELIGIBILITY,
            failed_detail="final appearance status/eligibility is not authoritative",
            extra=label_extra)
    # Reschedule/team-change outcome checks after forecasts/labels.
    for gid in requested_raw:
        gid = str(gid)
        label = target_labels.get(gid) or {}
        row = label.get("record") or row_by_game.get(gid) or {}
        scheduled = schedule["byId"].get(gid) or {}
        scheduled_date = str(scheduled.get("date") or "")[:10]
        actual_date = str(row.get("date") or "")[:10]
        if scheduled_date and actual_date and scheduled_date != actual_date:
            return _failure_result(
                "reschedule_pending_verification",
                failed_index=requested_raw.index(gid),
                failed_code=game_sets.REASON_RESCHEDULE_PENDING,
                failed_detail="game appearance date differs from saved schedule date",
                extra=label_extra)
        if row.get("team") is not None and str(row.get("team")) != str(team_numeric):
            return _failure_result(
                "team_changed_or_roster_unavailable",
                failed_index=requested_raw.index(gid),
                failed_code=game_sets.REASON_TEAM_CHANGED,
                failed_detail="final appearance team differs from origin-known team",
                extra=label_extra)
    # Existing grading-only target identity check (never gates forecasts).
    for gid in requested_raw:
        gid = str(gid)
        row = (target_labels.get(gid) or {}).get("record") or row_by_game.get(gid)
        if not isinstance(row, dict):
            continue
        grading = replay_origin.resolve_grading_target(
            evidence, {**row, "player": pid}, player_id=pid)
        if not grading.get("usable"):
            reasons = grading.get("exclusionReasons") or ["TEAM_UNAVAILABLE"]
            return _failure_result(
                reasons[0], failed_index=requested_raw.index(gid),
                failed_detail="grading target identity is not eligible",
                extra=label_extra)
    actual_scores = [played_values[str(gid)] for gid in requested_raw]
    per_game = []
    for gid in requested_raw:
        gid = str(gid)
        forecast = per_game_forecast.get(gid) or {}
        actual = played_values.get(gid)
        per_game.append({
            "gameId": gid,
            "date": forecast.get("date"),
            "actualFpts": round(actual, 2) if actual is not None else None,
            "pBeatsReferenceIfPlays": forecast.get(
                "pBeatsReferenceIfPlays"),
            "targetLabelStatus": (target_labels.get(gid) or {}).get(
                "labelStatus"),
            "targetLabelRevisionId": (target_labels.get(gid) or {}).get(
                "labelRevisionId"),
            "targetOutcomeId": (target_labels.get(gid) or {}).get("outcomeId"),
        })
    all_labels_authoritative = all(
        (label or {}).get("labelStatus") == replay_targets.LABEL_AUTHORITATIVE
        for label in target_labels.values())
    fixture_marker = (
        replay_targets.is_fixture_marked(schedule)
        or replay_targets.is_fixture_marked(evidence)
        or bool((opportunity or {}).get("fixtureMarker")))
    membership_ok = (bool((opportunity or {}).get("authoritative"))
                     if opportunity is not None
                     else _schedule_membership_verified(schedule, origin)[0])
    authoritative = bool(
        membership_ok and all_labels_authoritative and not fixture_marker
        and not diagnostic_only)
    actual_max = max(actual_scores)
    arms = {}
    for arm, model_name in (("independent", "independent"), ("shared_role", "shared_role")):
        simulated = weekly.simulate_weekly_paths(
            path_games, WEEKLY_GATE["referenceScoreToBeat"], path_model=model_name,
            n_paths=WEEKLY_GATE["weeklyPathDraws"],
            role_correlation=WEEKLY_GATE["roleCorrelation"], week=week)
        if model_name == "independent":
            distribution = simulated["maxDistribution"]
            q_named = simulated["weeklyBest"]
            q_values = simulated.get("weeklyBestQuantileValues")
            if q_values is None:
                q_values = [float(q_named[name]) for name in
                            ("p10", "p25", "p50", "p75", "p90")]
            p_beat = {
                float(t): round(float(weekly.strict_beat_probability_from_distribution(
                    distribution, float(t))), 6)
                for t in thresholds
            }
            crps_value = weekly.crps_max_distribution(distribution, actual_max)
            probability_method = simulated.get(
                "probabilityMethod", weekly.INDEPENDENT_PROBABILITY_METHOD)
            quantile_convention = simulated.get("quantileConvention")
        else:
            samples = np.asarray(simulated["samples"], dtype=float)
            q_named, q_values = _quantiles(samples)
            p_beat = {float(t): round(float(np.mean(samples > float(t))), 6)
                      for t in thresholds}
            crps_value = _crps(samples, actual_max)
            probability_method = "seeded_gaussian_copula_paths"
            quantile_convention = "seeded_paths_linear_type7"
        brier = {float(t): round(float((p_beat[float(t)] - (actual_max > float(t))) ** 2), 6)
                 for t in thresholds}
        arms[arm] = {
            "pathModelVersion": simulated["pathModelVersion"],
            "probabilityMethod": probability_method,
            "weeklyBestQuantileConvention": quantile_convention,
            "weeklyBestIfPlays": q_named,
            "pBeatsByThreshold": {str(t): p_beat[float(t)] for t in thresholds},
            "brierByThreshold": {str(t): brier[float(t)] for t in thresholds},
            "brier": round(float(np.mean(list(brier.values()))), 6),
            "referenceBrier": brier[WEEKLY_GATE["referenceScoreToBeat"]],
            "crps": round(float(crps_value), 6),
            "coverage50": float(q_values[1] <= actual_max <= q_values[3]),
            "coverage80": float(q_values[0] <= actual_max <= q_values[4]),
            "width50": round(float(q_values[3] - q_values[1]), 4),
            "width80": round(float(q_values[4] - q_values[0]), 4),
            "pathDraws": int(simulated["pathDraws"]),
            "singleGameInherited": bool(simulated["singleGame"]),
            "roleCorrelation": simulated["roleCorrelation"],
        }
    coverage_entries = []
    selected_order = []
    for gid in requested_raw:
        game_id = str(gid)
        scheduled = schedule["byId"].get(game_id)
        row = (target_labels.get(game_id) or {}).get("record") or row_by_game.get(game_id)
        date_text = (str((scheduled or {}).get("date")
                         or (row or {}).get("date") or "")[:10] or None)
        coverage_entries.append(game_sets.make_entry(
            game_id, game_sets.REASON_USABLE,
            "scheduled team game has a usable production forecast",
            schedule=scheduled, week=week, date=date_text,
            basis="assumes_playing"))
        selected_order.append(game_id)
    first_date = None
    for gid in requested_raw:
        scheduled = schedule["byId"].get(str(gid)) or {}
        row = (target_labels.get(str(gid)) or {}).get("record") or row_by_game.get(str(gid)) or {}
        day = str(scheduled.get("date") or row.get("date") or "")[:10]
        if day and (first_date is None or day < first_date):
            first_date = day
    result = {
        "usable": True, "playerId": pid, "week": week,
        "caseId": case_identifier,
        "origin": origin,
        "date": first_date or str(week_start),
        "firstGameId": first_game_id,
        "selectedGames": len(requested_raw),
        "requestedGameIds": list(requested_raw),
        "selectedGameIds": list(requested_raw),
        "actualMaxFpts": round(actual_max, 4),
        "perGame": per_game,
        "arms": arms,
        "authoritative": bool(authoritative),
        "diagnosticOnly": not bool(authoritative),
        "targetLabels": label_compact,
        "gradeCutoff": label_extra.get("gradeCutoff"),
        "forecastDigest": label_extra.get("forecastDigest"),
        "opportunity": opportunity,
        "diagnosticValues": label_extra.get("diagnosticValues") or {},
        "scheduledGames": len(requested_raw),
        "expectedGames": len(requested_raw),
        "pairedBrierGainIndependentMinusShared": round(
            arms["independent"]["brier"] - arms["shared_role"]["brier"], 6),
        "pairedCrpsChangeSharedMinusIndependent": round(
            arms["shared_role"]["crps"] - arms["independent"]["crps"], 6),
        "provenance": {
            "caseId": case_identifier,
            "origin": origin,
            "knownDateBound": evidence.get("knownDateBound"),
            "scoringVersion": evidence.get("scoringVersion"),
            "modelVersion": evidence.get("modelVersion"),
            "calibration": trace.get("calibration"),
            "modelProvenance": evidence.get("modelProvenance"),
            "evidenceApproximations": evidence.get("approximations"),
            "evidenceUnavailable": evidence.get("unavailable"),
            "seedRule": "deployment_default_player_seed_shared_across_path_arms",
            "seed": replay_origin.deployment_seed(pid),
            "games": case_provenance,
            "targetLabelStatuses": {
                gid: (label or {}).get("labelStatus")
                for gid, label in target_labels.items()},
            "targetLabelRevisionIds": {
                gid: (label or {}).get("labelRevisionId")
                for gid, label in target_labels.items()},
            "targetOutcomeIds": {
                gid: (label or {}).get("outcomeId")
                for gid, label in target_labels.items()},
            "gradeCutoff": label_extra.get("gradeCutoff"),
            "scheduleMembershipVerified": membership_ok,
            "approximationLabels": list(dict.fromkeys(
                list((opportunity or {}).get("approximationLabels") or [])
                + [code for label in target_labels.values()
                   for code in ((label or {}).get("approximationLabels") or [])])),
            "fixtureMarker": fixture_marker or None,
        },
    }
    result.update(_coverage_result_fields(
        coverage_entries, selected_order=selected_order))
    return result


def _aggregate(cases, thresholds):
    if not cases:
        return {"n": 0}
    arms = {}
    for arm in ("independent", "shared_role"):
        rows = [case["arms"][arm] for case in cases]
        fields = ("brier", "referenceBrier", "crps", "coverage50", "width50",
                  "coverage80", "width80")
        summary = {"n": len(rows)}
        for field in fields:
            summary[field] = round(float(np.mean([row[field] for row in rows])), 6)
        summary["brierByThreshold"] = {
            str(t): round(float(np.mean([row["brierByThreshold"][str(t)] for row in rows])), 6)
            for t in thresholds
        }
        summary["meanSelectedGames"] = round(float(np.mean(
            [case["selectedGames"] for case in cases])), 4)
        summary["singleGameCases"] = sum(1 for case in cases if case["selectedGames"] == 1)
        arms[arm] = summary
    gains = [case["pairedBrierGainIndependentMinusShared"] for case in cases]
    crps_changes = [case["pairedCrpsChangeSharedMinusIndependent"] for case in cases]
    return {
        "n": len(cases),
        "independent": arms["independent"],
        "shared_role": arms["shared_role"],
        "paired": {
            "n": len(cases),
            "brierGainIndependentMinusShared": round(float(np.mean(gains)), 6),
            "crpsChangeSharedMinusIndependent": round(float(np.mean(crps_changes)), 6),
            "casesSharedBrierBetter": sum(1 for value in gains if value > 0),
            "casesEqualBrier": sum(1 for value in gains if value == 0),
            "casesSharedBrierWorse": sum(1 for value in gains if value < 0),
        },
    }


def _week_blocks(cases, thresholds, weeks):
    output = []
    for week in weeks:
        subset = [case for case in cases if case["week"] == week]
        if not subset:
            output.append({"week": week, "n": 0})
            continue
        aggregate = _aggregate(subset, thresholds)
        output.append({
            "week": week,
            "n": len(subset),
            "independentBrier": aggregate["independent"]["brier"],
            "sharedRoleBrier": aggregate["shared_role"]["brier"],
            "brierGainIndependentMinusShared": aggregate["paired"]["brierGainIndependentMinusShared"],
            "independentCrps": aggregate["independent"]["crps"],
            "sharedRoleCrps": aggregate["shared_role"]["crps"],
            "crpsChangeSharedMinusIndependent":
                aggregate["paired"]["crpsChangeSharedMinusIndependent"],
        })
    return output


def _week_block_bootstrap(cases, weeks, resamples, seed):
    by_week = defaultdict(list)
    for case in cases:
        by_week[case["week"]].append(case["pairedBrierGainIndependentMinusShared"])
    block_means = {week: float(np.mean(values))
                   for week, values in by_week.items() if values}
    available = sorted(block_means)
    if not available:
        return {"n": 0, "availableWeeks": [], "reason": "NO_HOLDOUT_CASES"}
    rng = np.random.default_rng(int(seed))
    draws = []
    for _ in range(int(resamples)):
        chosen = rng.choice(available, size=len(available), replace=True)
        draws.append(float(np.mean([block_means[week] for week in chosen])))
    lower = float(np.quantile(draws, 0.025))
    upper = float(np.quantile(draws, 0.975))
    point = float(np.mean([block_means[week] for week in available]))
    return {
        "n": int(resamples),
        "availableWeeks": [int(week) for week in available],
        "weekBlockMeans": {str(week): round(block_means[week], 6) for week in available},
        "pointEstimateIndependentMinusShared": round(point, 6),
        "lower": round(lower, 6),
        "upper": round(upper, 6),
        "confidenceLevel": WEEKLY_GATE["intervalConfidenceLevel"],
        "seed": int(seed),
        "resamples": int(resamples),
        "rule": "resample frozen holdout week blocks with replacement; percentile "
                "interval over block means of paired Brier gain",
    }


def _fixture_check():
    base = Path(__file__).with_name("fixtures") / "task6"
    schedule_path = base / "schedule.json"
    decisions_path = base / "decisions.json"
    schedule = weekly.schedule_fixture(schedule_path)
    decisions = weekly.decisions_fixture(decisions_path)
    evidence = player_outputs.fixture_evidence(schedule, decisions)
    task5_path = (Path(__file__).with_name("fixtures") / "task5"
                  / "schedule_contract.json")
    task5_import = None
    task5_resolution = None
    if task5_path.exists():
        import sqlite3 as _sqlite3
        memory = _sqlite3.connect(":memory:")
        try:
            schedule_model.migrate(memory)
            task5_import = schedule_model.load_fixture(
                memory, task5_path, league="1411448359499075584")
            resolved = schedule_model.resolve_game(
                memory, "1411448359499075584", "0022600805", actual=True)
            task5_resolution = {
                "gameId": resolved["gameId"],
                "week": resolved["week"],
                "weekAssignmentSource": resolved["weekAssignmentSource"],
                "weekAssignmentVerified": resolved["weekAssignmentVerified"],
                "timingVerified": resolved["timingVerified"],
                "rescheduleUnresolved": resolved["rescheduleUnresolved"],
                "gradingEligible": resolved["gradingEligible"],
            }
        finally:
            memory.close()
    return {
        "schedulePath": str(schedule_path),
        "scheduleSha256": _sha256(schedule_path),
        "decisionsPath": str(decisions_path),
        "decisionsSha256": _sha256(decisions_path),
        "evidence": evidence,
        "task5ScheduleFixture": {
            "path": str(task5_path),
            "sha256": _sha256(task5_path) if task5_path.exists() else None,
            "import": task5_import,
            "sampleResolution": task5_resolution,
        },
        "task4DecisionsFixture": {
            "path": str(decisions_path),
            "decisionCount": len(decisions),
            "pendingUnresolvedFinal": sum(
                1 for item in decisions
                if item.get("gradeStatus") == "pending"
                and (item.get("result") or {}).get("reason") == "FINAL_UNRESOLVED"),
            "decisionsWithWeeklyBest": sum(
                1 for item in decisions
                if "weeklyBestIfPlays" in (item.get("odds") or {})),
        },
        "note": "synthetic contract fixtures are regression-only; the historical gate "
                "grades point-in-time re-forecast player-week cases",
    }


def _load_decisions(db):
    """Read real Task 4 decision-log rows and summarize them for the replay."""
    try:
        from . import lock_in
        listed = lock_in.list_decisions(db)
    except sqlite3.Error as error:
        return {"available": False, "source": "lock_in_decisions",
                "reason": str(error), "decisionCount": 0, "decisions": []}
    decisions = listed.get("decisions") or []
    summary_rows = []
    coverage_status_counts = Counter()
    for decision in decisions:
        latest = decision.get("latestResult")
        odds = decision.get("odds") or {}
        saved_coverage = game_sets.coverage_from_odds(odds, decision)
        coverage_status_counts[saved_coverage.get("status") or "unknown"] += 1
        coverage_fields = game_sets.decision_coverage_fields(
            saved_coverage, include_selected=False)
        coverage_fields.pop("missingGameIds", None)
        entry = {
            "decisionId": decision.get("decisionId"),
            "leagueId": decision.get("leagueId"),
            "rosterId": decision.get("rosterId"),
            "playerId": decision.get("playerId"),
            "week": decision.get("week"),
            "decisionAt": decision.get("decisionAt"),
            "deadline": decision.get("deadline"),
            "gameIds": decision.get("gameIds"),
            "forecastIssuedAt": decision.get("forecastIssuedAt"),
            "scheduleVersion": decision.get("scheduleVersion"),
            "modelVersion": decision.get("modelVersion"),
            "scoringVersion": decision.get("scoringVersion"),
            "oddsScope": odds.get("scope"),
            "selectedGameIds": odds.get("selectedGameIds"),
            "pBeatsScoreIfPlaysSelectedGames": odds.get("pBeatsScoreIfPlaysSelectedGames"),
            "weeklyBestIfPlaysPresent": "weeklyBestIfPlays" in odds,
            "pathModelVersion": odds.get("pathModelVersion"),
            "probabilityMethod": odds.get("probabilityMethod"),
            "weeklyBestQuantileConvention": odds.get(
                "weeklyBestQuantileConvention"),
            **coverage_fields,
            "coverageStatus": saved_coverage.get("status"),
            "probabilityStatus": saved_coverage.get("probabilityStatus"),
            "gameSetCoverage": saved_coverage,
            "resultCount": len(decision.get("results") or []),
            "latestResult": ({key: latest.get(key) for key in
                              ("recordedAt", "gradeStatus", "reason", "beat")}
                             if isinstance(latest, dict) else None),
            "evidenceClass": decision.get("evidenceClass"),
            "timingClass": decision.get("timingClass"),
            "verificationStatus": decision.get("verificationStatus"),
            "authoritativeVerified": decision.get("authoritativeVerified"),
            "prospectiveEligible": decision.get("prospectiveEligible"),
            "authoritativeProspectiveEligible": decision.get(
                "authoritativeProspectiveEligible"),
            "excludedFromEvidence": decision.get("excludedFromEvidence"),
            "prospectiveSample": decision.get("prospectiveSample"),
        }
        summary_rows.append(entry)
    prospective_summary = (
        listed.get("prospectiveSample")
        or (listed.get("summary") or {}).get("prospectiveSample"))
    return {
        "available": True,
        "source": "lock_in_decisions",
        "decisionCount": len(decisions),
        "evidenceClassCounts": (listed.get("summary") or {}).get(
            "evidenceClassCounts"),
        "prospectiveSample": prospective_summary,
        "authoritativeProspectiveSampleSufficient": bool(
            ((prospective_summary or {}).get("authoritativeSample") or {}).get(
                "sufficient")),
        "authoritativeProspectiveEligibleCount": (
            ((listed.get("summary") or {}).get("evidenceProvenance") or {}).get(
                "authoritativePreOutcomeEligibleDecisions")),
        "gradedDecisions": sum(
            1 for row in summary_rows
            if (row.get("latestResult") or {}).get("gradeStatus") == "graded"),
        "pendingDecisions": sum(
            1 for row in summary_rows
            if (row.get("latestResult") or {}).get("gradeStatus") == "pending"),
        "excludedDecisions": sum(
            1 for row in summary_rows
            if (row.get("latestResult") or {}).get("gradeStatus") == "excluded"),
        "unresolvedFinalPending": sum(
            1 for row in summary_rows
            if (row.get("latestResult") or {}).get("gradeStatus") == "pending"
            and (row.get("latestResult") or {}).get("reason") == "FINAL_UNRESOLVED"),
        "decisionsWithWeeklyBest": sum(
            1 for row in summary_rows if row["weeklyBestIfPlaysPresent"]),
        "gameSetCoverage": {
            "schemaVersion": game_sets.COVERAGE_SCHEMA_VERSION,
            "semanticsVersion": game_sets.SEMANTICS_VERSION,
            "coverageStatusCounts": dict(sorted(coverage_status_counts.items())),
        },
        "summary": listed.get("summary"),
        "decisions": summary_rows,
    }


def replay(db, *, checked_weeks=None, league=None, season=None, roster=None,
           grade_cutoff=None, diagnostic_only=False):
    """Run the frozen weekly replay on all development and holdout weeks.

    The supplied read-only database is never modified.  Week-start
    opportunities and the requested/eligible team-game set come from the
    origin-known schedule/roster evidence before outcome attachment; verified
    target labels are attached at the declared exact grading cutoff.  Only
    authoritative-labelled, origin-known/verified-membership cases enter the
    authoritative gate cohort; provisional/legacy/pending/DNP/actual-played
    subsets remain distinctly labelled diagnostics and never count toward a
    genuine prospective Lock-In gate or future decision coverage.
    """
    criteria = load_predeclared()
    criteria_path = CRITERIA_PATH
    cutoff_info = _default_grade_cutoff_info(db, explicit=grade_cutoff)
    schedule = _load_schedule(db, league=league, season=season)
    decision_log = _load_decisions(db)
    all_weeks = (WEEKLY_GATE["developmentWeeks"] + WEEKLY_GATE["holdoutWeeks"]
                 if checked_weeks is None else sorted(int(w) for w in checked_weeks))
    dev_weeks = [w for w in all_weeks if w in WEEKLY_GATE["developmentWeeks"]]
    holdout_weeks = [w for w in all_weeks if w in WEEKLY_GATE["holdoutWeeks"]]
    index = replay_origin.EvidenceIndex(db)
    team_history, team_row_count = _load_team_history(db)
    week_evidence = {}
    week_context = {}
    week_schedules = {}
    provisional_starts = _saved_schedule_week_starts(db)
    for week in all_weeks:
        latest_start = (provisional_starts.get(week)
                        or schedule["weekStarts"].get(week))
        if latest_start is None:
            continue
        origin = replay_origin.origin_for_day(latest_start)
        week_schedule = _load_schedule(db, league=league, origin=origin,
                                       season=season)
        origin_start = week_schedule["weekStarts"].get(week)
        if origin_start is not None and origin_start < latest_start:
            # An origin-known boundary moved the week earlier; re-probe the
            # origin from that earlier start so no target-day game is prior.
            origin = replay_origin.origin_for_day(origin_start)
            week_schedule = _load_schedule(db, league=league, origin=origin,
                                           season=season)
        if week not in week_schedule["weekStarts"]:
            fallback = schedule if schedule["weekStarts"].get(week) else {
                **schedule,
                "weekStarts": {**schedule["weekStarts"], week: latest_start},
            }
            week_schedule = fallback
            week_schedule = {**week_schedule,
                             "resolution": {**week_schedule["resolution"],
                                            "approximations": list(dict.fromkeys(
                                                (week_schedule["resolution"].get("approximations") or [])
                                                + ["WEEK_MISSING_FROM_ORIGIN_SCHEDULE"]))}}
        week_schedules[week] = week_schedule
        week_start = week_schedule["weekStarts"].get(week, latest_start)
        week_scoring, week_calibration, week_validation_key, week_snapshot = _load_config(
            db, origin=origin, target_date=week_start,
            league=league, season=season, roster=roster)
        week_scoring_source = week_snapshot.get("scoringSource")
        if week_scoring_source == "origin_snapshot":
            evidence = index.evidence(
                origin, target_date=week_start, policy="strict",
                fallback_weights=week_scoring,
                fallback_scoring_provenance="weekly_default_league_weights_fallback",
                model_version=VERSION,
                calibration_mode="none",
                include_team=True, include_role_events=True,
                include_injuries=True, include_schedule=True,
                league=league, season=season, roster=roster)
        else:
            evidence = index.evidence(
                origin, target_date=week_start, policy="strict",
                scoring_weights=week_scoring,
                scoring_provenance=week_scoring_source,
                model_version=VERSION,
                scoring_version_value=week_snapshot.get("scoringVersion"),
                calibration_mode="none",
                include_team=True, include_role_events=True,
                include_injuries=True, include_schedule=True,
                league=league, season=season, roster=roster)
        evidence["calibration"] = week_calibration
        evidence["calibrationSelection"] = week_snapshot.get("calibrationSelection")
        try:
            replay_origin.attach_production_models(
                index, evidence, fit_models=True,
                fit_mode="retrospective_block_start_prefix_fit")
        except Exception as error:
            evidence["unavailable"].append({
                "evidence": "model_artifacts",
                "reason": f"MODEL_FIT_FAILED:{type(error).__name__}"})
        evidence["calibration"] = week_calibration
        week_evidence[week] = evidence
        week_context[week] = {
            "origin": origin,
            "weekStart": week_start.isoformat(),
            "knownDateBound": evidence.get("knownDateBound"),
            "scoring": week_scoring,
            "calibrationConfig": week_calibration,
            "calibrationKey": week_validation_key,
            "snapshot": week_snapshot,
            "scheduleResolution": week_schedule["resolution"],
            "provenance": {
                "origin": origin,
                "targetDate": week_start.isoformat(),
                "knownDateBound": evidence.get("knownDateBound"),
                "scoringVersion": evidence.get("scoringVersion"),
                "scoringProvenance": evidence.get("scoringProvenance"),
                "evidenceScope": evidence.get("evidenceScope"),
                "scopeContractVersion": getattr(
                    replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
                    "c24-league-season-scope-1"),
                "requestedLeague": league,
                "requestedSeason": season,
                "requestedRoster": roster,
                "calibrationKey": week_validation_key,
                "calibrationAvailable": bool(
                    week_snapshot.get("calibrationAvailable")),
                "calibrationApproximationLabels": list(
                    week_snapshot.get("calibrationApproximationLabels") or []),
                "scheduleGrouping": week_schedule["grouping"],
                "scheduleStrictPointInTime": week_schedule["resolution"].get(
                    "strictPointInTime"),
                "scheduleApproximations": list(
                    week_schedule["resolution"].get("approximations") or []),
                "evidenceApproximations": list(evidence.get("approximations") or []),
                "evidenceUnavailable": list(evidence.get("unavailable") or []),
                "modelProvenance": {
                    kind: {key: value for key, value in item.items()
                           if key != "selection"}
                    for kind, item in (evidence.get("modelProvenance") or {}).items()
                    if isinstance(item, dict)
                },
            },
        }
    first_ctx = week_context[min(week_context)] if week_context else None
    scoring = (first_ctx or {}).get("scoring") or {
        str(k): float(v) for k, v in DEFAULT_WEIGHTS.items()}
    calibration_config = (first_ctx or {}).get("calibrationConfig")
    validation_key = (first_ctx or {}).get("calibrationKey")
    snapshot_meta = dict((first_ctx or {}).get("snapshot") or {})
    base_label_resolver = replay_targets.TargetLabelResolver(
        db, scoring_weights=scoring,
        grade_cutoff=cutoff_info["value"],
        scoring_version=(snapshot_meta.get("scoringVersion")),
        model_version=VERSION)
    final_rows = _load_final_rows(
        db, grade_cutoff=cutoff_info["value"], scoring_weights=scoring,
        label_resolver=base_label_resolver)
    thresholds, threshold_meta = _frozen_thresholds(
        final_rows, scoring, grade_cutoff=cutoff_info["value"],
        label_resolver=base_label_resolver)
    week_resolvers = {}
    for week in all_weeks:
        ctx = week_context.get(week) or {}
        week_scoring = ctx.get("scoring") or scoring
        if week_scoring != scoring:
            week_resolvers[week] = replay_targets.TargetLabelResolver(
                db, scoring_weights=week_scoring,
                grade_cutoff=cutoff_info["value"],
                scoring_version=((ctx.get("snapshot") or {}).get(
                    "scoringVersion")),
                model_version=VERSION)
        else:
            week_resolvers[week] = base_label_resolver
    selected_by_week = {}
    selection_stats = {}
    for week in all_weeks:
        if week not in week_context:
            continue
        week_selected, week_stats = _candidate_cases(
            db, schedule, final_rows, [week], index=index,
            week_evidence=week_evidence, week_schedules=week_schedules,
            grade_cutoff=cutoff_info["value"],
            label_resolver=week_resolvers.get(week, base_label_resolver),
            diagnostic_only=diagnostic_only,
            league=league, season=season, roster=roster)
        selected_by_week.update(week_selected)
        selection_stats.update(week_stats)
    cases = []
    authoritative_cases = []
    diagnostic_cases = []
    diagnostic_records = []
    all_outcome_labels = []
    exclusions = Counter()
    per_week_usable = Counter()
    per_week_diagnostic = Counter()
    per_week_excluded = Counter()
    usable_coverage_status = Counter()
    excluded_coverage_status = Counter()
    excluded_coverage_reasons = Counter()
    for week in all_weeks:
        case_list = selected_by_week.get(week, [])
        profile_cache = {}
        ctx = week_context.get(week) or {}
        week_scoring = ctx.get("scoring") or scoring
        week_calibration = ctx.get("calibrationConfig", calibration_config)
        week_schedule = week_schedules.get(week) or schedule
        week_team_history = (week_evidence.get(week) or {}).get("teamHistory") or team_history
        week_resolver = week_resolvers.get(week, base_label_resolver)
        for case in case_list:
            result = _evaluate_case(
                case, week_schedule, week_scoring, week_calibration,
                week_team_history, thresholds, profile_cache,
                evidence=week_evidence.get(week), index=index,
                grade_cutoff=cutoff_info["value"],
                label_lookup=week_resolver.label,
                diagnostic_only=diagnostic_only)
            for label in (case.get("targetLabels") or {}).values():
                if isinstance(label, dict):
                    all_outcome_labels.append(label)
            for label in (result.get("targetLabels") or {}).values():
                if isinstance(label, dict) and not case.get("targetLabels"):
                    # Already compact labels in failure/success result when
                    # resolved inside _evaluate_case; keep counts via labels.
                    pass
            result_coverage = result.get("gameSetCoverage") or {}
            if result.get("usable"):
                cases.append(result)
                if result.get("authoritative"):
                    authoritative_cases.append(result)
                    per_week_usable[week] += 1
                else:
                    diagnostic_cases.append(result)
                    per_week_diagnostic[week] += 1
                usable_coverage_status[
                    result_coverage.get("status") or "unknown"] += 1
            else:
                exclusions[result.get("reason", "UNKNOWN")] += 1
                per_week_excluded[week] += 1
                excluded_coverage_status[
                    result_coverage.get("status") or "unknown"] += 1
                for code in result_coverage.get("reasonCodes") or []:
                    if code != game_sets.REASON_USABLE:
                        excluded_coverage_reasons[code] += 1
                diagnostic_records.append({
                    "caseId": result.get("caseId"),
                    "playerId": result.get("playerId"),
                    "week": week,
                    "reason": result.get("reason"),
                    "requestedGameIds": result.get("requestedGameIds") or [],
                    "targetLabels": result.get("targetLabels") or {},
                    "forecastDigest": result.get("forecastDigest"),
                    "diagnosticValues": result.get("diagnosticValues") or {},
                    "opportunity": result.get("opportunity"),
                    "authoritative": False,
                    "diagnosticOnly": True,
                })
    cases.sort(key=lambda c: (int(c["week"]), c["date"], c["firstGameId"], c["playerId"]))
    authoritative_cases.sort(
        key=lambda c: (int(c["week"]), c["date"], c["firstGameId"], c["playerId"]))
    diagnostic_cases.sort(
        key=lambda c: (int(c["week"]), c["date"], c["firstGameId"], c["playerId"]))
    development_cases = [case for case in authoritative_cases if case["week"] in dev_weeks]
    holdout_cases = [case for case in authoritative_cases if case["week"] in holdout_weeks]
    diagnostic_development = [case for case in diagnostic_cases if case["week"] in dev_weeks]
    diagnostic_holdout = [case for case in diagnostic_cases if case["week"] in holdout_weeks]
    selected_total = {
        "development": sum(selection_stats[w]["selectedCases"] for w in dev_weeks),
        "holdout": sum(selection_stats[w]["selectedCases"] for w in holdout_weeks),
        "all": sum(selection_stats[w]["selectedCases"] for w in all_weeks),
    }
    usable_fraction = {
        "development": (round(len(development_cases) / selected_total["development"], 5)
                        if selected_total["development"] else None),
        "holdout": (round(len(holdout_cases) / selected_total["holdout"], 5)
                    if selected_total["holdout"] else None),
        "all": round(len(authoritative_cases) / selected_total["all"], 5)
        if selected_total["all"] else None,
    }
    development = _aggregate(development_cases, thresholds)
    holdout = _aggregate(holdout_cases, thresholds)
    combined = _aggregate(authoritative_cases, thresholds)
    weeks_output = _week_blocks(authoritative_cases, thresholds, all_weeks)
    diagnostic_metrics = {
        "development": _aggregate(diagnostic_development, thresholds)
        if diagnostic_development else {"n": 0},
        "holdout": _aggregate(diagnostic_holdout, thresholds)
        if diagnostic_holdout else {"n": 0},
        "all": _aggregate(diagnostic_cases, thresholds)
        if diagnostic_cases else {"n": 0},
        "weekBlocks": _week_blocks(diagnostic_cases, thresholds, all_weeks),
    }
    bootstrap = (_week_block_bootstrap(
        holdout_cases, holdout_weeks,
        WEEKLY_GATE["pairedWeekBlockBootstrapResamples"],
        WEEKLY_GATE["pairedWeekBlockBootstrapSeed"]) if holdout_weeks else {"n": 0})
    holdout_week_counts = {week: per_week_usable[week] for week in holdout_weeks}
    coverage_checks = {
        "developmentCasesAtLeastMinimum": len(development_cases) >= WEEKLY_GATE["minDevelopmentCases"],
        "holdoutCasesAtLeastMinimum": len(holdout_cases) >= WEEKLY_GATE["minHoldoutCases"],
        "holdoutWeekBlocksAtLeastMinimum": len([w for w in holdout_weeks if per_week_usable[w] > 0])
        >= WEEKLY_GATE["minHoldoutWeekBlocks"],
        "minCasesPerHoldoutWeek": (min(holdout_week_counts.values())
                                   if holdout_week_counts else 0)
        >= WEEKLY_GATE["minCasesPerHoldoutWeek"],
        "holdoutUsableFractionAtLeastMinimum": (usable_fraction["holdout"] or 0)
        >= WEEKLY_GATE["minUsableCaseFraction"],
    }
    coverage_met = all(coverage_checks.values())
    usable_requested_game_count = 0
    usable_usable_game_count = 0
    usable_omitted_game_count = 0
    selection_excluded_reasons = Counter()
    for week in all_weeks:
        for code, count in (selection_stats.get(week, {}).get(
                "excludedGameSetReasons") or {}).items():
            selection_excluded_reasons[code] += count
    for case in cases:
        case_coverage = case.get("gameSetCoverage") or {}
        usable_requested_game_count += len(case_coverage.get("requestedGameIds") or [])
        usable_usable_game_count += len(case_coverage.get("usableGameIds") or [])
        usable_omitted_game_count += len(case_coverage.get("omittedGameIds") or [])
    game_set_coverage_summary = {
        "schemaVersion": game_sets.COVERAGE_SCHEMA_VERSION,
        "semanticsVersion": game_sets.SEMANTICS_VERSION,
        "usableCaseStatusCounts": dict(sorted(usable_coverage_status.items())),
        "excludedCaseStatusCounts": dict(sorted(excluded_coverage_status.items())),
        "usableRequestedGameCount": usable_requested_game_count,
        "usableUsableGameCount": usable_usable_game_count,
        "usableOmittedGameCount": usable_omitted_game_count,
        "excludedOmittedByReason": dict(sorted(excluded_coverage_reasons.items())),
        "selectionExcludedGameSetReasons": dict(
            sorted(selection_excluded_reasons.items())),
        "semantics": (
            "weekly cases carry the complete requested/eligible game set; "
            "rejected events expose requested IDs, per-game omission reasons and "
            "no subset distribution"),
    }
    brier_gain = holdout.get("paired", {}).get("brierGainIndependentMinusShared")
    crps_change = holdout.get("paired", {}).get("crpsChangeSharedMinusIndependent")
    brier_margin_met = bool(
        brier_gain is not None
        and brier_gain >= WEEKLY_GATE["meaningfulBrierImprovementAbsolute"])
    interval_supports_gain = bool(
        bootstrap.get("lower") is not None and bootstrap["lower"] > 0.0
        and bootstrap.get("pointEstimateIndependentMinusShared") is not None
        and bootstrap["pointEstimateIndependentMinusShared"]
        >= WEEKLY_GATE["meaningfulBrierImprovementAbsolute"])
    crps_within_tolerance = bool(
        crps_change is not None
        and crps_change <= WEEKLY_GATE["crpsWorseningTolerance"])
    fixture_marker = (replay_targets.is_fixture_marked(schedule)
                      or bool(diagnostic_only)
                      or any(replay_targets.is_fixture_marked(ev)
                             for ev in week_evidence.values()))
    weeks_with_evaluated = [
        week for week in all_weeks
        if (selection_stats.get(week) or {}).get("evaluated", 0)
        or (selection_stats.get(week) or {}).get("scheduledOpportunities", 0)]
    unverified_membership_weeks = [
        week for week in weeks_with_evaluated
        if not (selection_stats.get(week) or {}).get(
            "scheduleMembershipVerified", False)]
    authoritative_evidence_ok = bool(
        authoritative_cases and not fixture_marker
        and not unverified_membership_weeks)
    gate = {
        "authoritativeEvidence": {
            "passed": authoritative_evidence_ok,
            "authoritativeCaseCount": len(authoritative_cases),
            "diagnosticCaseCount": len(diagnostic_cases),
            "pendingDiagnosticRecordCount": len(diagnostic_records),
            "fixtureMarked": bool(fixture_marker),
            "diagnosticOnlyRun": bool(diagnostic_only),
            "unverifiedMembershipWeeks": [int(w) for w in unverified_membership_weeks],
            "rule": ("Gate metrics require at least one authoritative-labelled "
                     "case in origin-known verified schedule/roster "
                     "opportunities and non-fixture evidence."),
        },
        "coverage": {"passed": coverage_met, "checks": coverage_checks,
                     "holdoutWeekCases": {str(week): holdout_week_counts[week]
                                          for week in holdout_weeks},
                     "usableFraction": usable_fraction},
        "brierImprovement": {
            "passed": brier_margin_met,
            "holdoutGainIndependentMinusShared": brier_gain,
            "requiredAbsoluteMargin": WEEKLY_GATE["meaningfulBrierImprovementAbsolute"],
        },
        "pairedWeekBlockInterval": {
            "passed": interval_supports_gain,
            "lower": bootstrap.get("lower"),
            "upper": bootstrap.get("upper"),
            "pointEstimate": bootstrap.get("pointEstimateIndependentMinusShared"),
            "rule": "95% paired week-block bootstrap lower bound > 0 and point estimate "
                    "at least the predeclared Brier margin",
        },
        "crpsTolerance": {
            "passed": crps_within_tolerance,
            "sharedMinusIndependent": crps_change,
            "tolerance": WEEKLY_GATE["crpsWorseningTolerance"],
        },
    }
    passed = all(item["passed"] for item in gate.values())
    decision = {
        "gatePassed": passed,
        "promotedCandidate": "shared_role" if passed else None,
        "defaultPathModel": "independent",
        "defaultChangedByReplay": False,
        "challengerStatus": "promoted_candidate" if passed else "experimental",
        "reason": ("SHARED_ROLE_PASSED_PREDECLARED_GATE"
                   if passed else
                   "KEEP_INDEPENDENT_DEFAULT_SHARED_ROLE_EXPERIMENTAL_GATE_NOT_PASSED"),
        "failedChecks": [name for name, item in gate.items() if not item["passed"]],
    }
    return {
        "validationVersion": WEEKLY_VALIDATION_VERSION,
        "criteriaVersion": criteria["criteriaVersion"],
        "frozenAt": criteria["frozenAt"],
        "criteriaPath": str(criteria_path),
        "criteriaSha256": _sha256(criteria_path),
        "modelVersion": VERSION,
        "scoringVersion": snapshot_meta.get("scoringVersion") if snapshot_meta else None,
        "labelContractVersion": replay_targets.REPLAY_TARGET_CONTRACT_VERSION,
        "gradeCutoff": cutoff_info.get("value"),
        "gradeCutoffBoundary": cutoff_info.get("boundary"),
        "gradeCutoffSemantics": cutoff_info.get("semantics"),
        "gradeCutoffAuthoritative": bool(cutoff_info.get("authoritativeCutoff")),
        "gradeCutoffSource": cutoff_info.get("source"),
        "diagnosticOnlyRun": bool(diagnostic_only),
        "targetLabels": {
            "contractVersion": replay_targets.REPLAY_TARGET_CONTRACT_VERSION,
            "gradeCutoff": cutoff_info.get("value"),
            "gradeCutoffSource": cutoff_info.get("source"),
            "labelSource": "a13a_appearance_revision_store_as_of_grade_cutoff",
            "completionSource": "c09_completion_check_at_or_b2_final_completion_at",
            "authorityRule": (
                "Only authoritative-labelled outcomes in origin-known verified "
                "week-start opportunities count toward gate metrics; "
                "provisional/legacy/pending/DNP/unavailable/actual-played "
                "subsets are labelled diagnostics."),
        },
        "comparator": {
            "description": "point-in-time week-start re-forecasts using the published "
                           "forecast function and saved calibration configuration; saved "
                           "snapshot forecasts are retained separately for prospective grading",
            "calibrationConfigSource": validation_key,
            "scoringWeights": scoring,
            "bonuses": list(BONUSES),
            "perGameDraws": WEEKLY_GATE["perGameForecastDraws"],
            "savedSnapshot": snapshot_meta,
            "scheduleKnownFrom": schedule.get("knownFrom"),
            "teamGameRows": team_row_count,
            "scheduleGrouping": schedule["grouping"],
            "scheduleResolution": schedule["resolution"],
            "labelContractVersion": replay_targets.REPLAY_TARGET_CONTRACT_VERSION,
            "gradeCutoff": cutoff_info.get("value"),
            "perWeekOriginProvenance": {
                str(week): week_context[week]["provenance"]
                for week in week_context
            },
        },
        "pathModels": {
            "default": "independent",
            "independentVersion": weekly.INDEPENDENT_PATH_VERSION,
            "sharedRoleVersion": weekly.SHARED_ROLE_PATH_VERSION,
            "independentMethod": weekly.INDEPENDENT_PROBABILITY_METHOD,
            "independentProbabilityRule": "P(max draw > s) = 1 - prod_i "
                                          "count(draw_i <= s)/N_i with stable log product; no Monte Carlo sampling",
            "independentSingleGameQuantileConvention": (
                weekly.INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION),
            "independentMultiGameQuantileConvention": (
                weekly.INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION),
            "sharedRoleMethod": "seeded_gaussian_copula_paths",
            "roleCorrelation": WEEKLY_GATE["roleCorrelation"],
            "weeklyPathDraws": WEEKLY_GATE["weeklyPathDraws"],
            "weeklyPathDrawsAppliesTo": "shared_role_challenger_only",
            "singleGameRule": "one usable game inherits the game's conditional draw "
                              "distribution and exact beat probability with historical "
                              "linear type-7 quantiles",
        },
        "thresholds": {"values": thresholds, **threshold_meta},
        "cohort": criteria.get("cohort"),
        "cohortAuthority": {
            "prospectiveLockInGate": False,
            "countsTowardProspectiveLockInGate": False,
            "prospectiveClaimAllowed": False,
            "useC04PairedSavedEventsForProspectiveValidation": True,
            "authoritativeMembershipCohort": {
                "caseCount": len(authoritative_cases),
                "developmentCases": len(development_cases),
                "holdoutCases": len(holdout_cases),
                "membershipVerifiedWeeks": [
                    int(w) for w in weeks_with_evaluated
                    if w not in unverified_membership_weeks],
                "unverifiedMembershipWeeks": [int(w) for w in unverified_membership_weeks],
                "fixtureMarked": bool(fixture_marker),
                "diagnosticOnlyRun": bool(diagnostic_only),
            },
            "diagnosticCohort": {
                "usableDiagnosticCases": len(diagnostic_cases),
                "pendingAndExcludedDiagnosticRecords": len(diagnostic_records),
                "provisionalOrLegacyCaseCount": sum(
                    1 for case in diagnostic_cases
                    if any(
                        (label or {}).get("labelStatus") in {
                            replay_targets.LABEL_PROVISIONAL,
                            replay_targets.LABEL_LEGACY_DIAGNOSTIC}
                        for label in (case.get("targetLabels") or {}).values()
                        if isinstance(label, dict))),
            },
            "conditionalRetrospectiveActualPlayedSubset": {
                "caseIds": [case.get("caseId") for case in cases],
                "selectedGameSets": {
                    str(case.get("caseId")): list(
                        case.get("selectedGameIds") or [])
                    for case in cases[:100]},
                "counts": {
                    "usableCases": len(cases),
                    "authoritativeCases": len(authoritative_cases),
                    "diagnosticCases": len(diagnostic_cases),
                    "pendingAndExcludedRecords": len(diagnostic_records),
                    "excludedByReason": dict(sorted(exclusions.items())),
                },
                "censoring": {
                    "pendingOutcomes": sum(
                        count for reason, count in exclusions.items()
                        if reason in {"pending_final", "reschedule_pending_verification"}),
                    "selectedDnp": int(exclusions.get("selected_dnp_unverifiable", 0)),
                    "ambiguousOrProvisional": int(
                        exclusions.get("ambiguous_eligibility", 0)),
                    "excludedTotal": int(sum(exclusions.values())),
                },
                "selectionLimitation": (
                    "Historical week-start team-game set forecast conditional "
                    "on playing; completed events are censored by actual "
                    "player appearances (missing finals/DNP/provisional/"
                    "unavailable excluded). It cannot count toward a genuine "
                    "prospective Lock-In gate or certify future decision "
                    "coverage; use C04 paired saved events for that purpose."),
                "countsTowardProspectiveLockInGate": False,
                "prospectiveClaimAllowed": False,
            },
        },
        "sample": {
            "selectedCandidates": selected_total,
            "usableCases": {
                "development": len(development_cases),
                "holdout": len(holdout_cases),
                "all": len(authoritative_cases),
            },
            "authoritativeCases": {
                "development": len(development_cases),
                "holdout": len(holdout_cases),
                "all": len(authoritative_cases),
            },
            "diagnosticCases": {
                "development": len(diagnostic_development),
                "holdout": len(diagnostic_holdout),
                "all": len(diagnostic_cases),
            },
            "diagnosticRecords": len(diagnostic_records),
            "scheduledOpportunities": sum(
                (selection_stats.get(w) or {}).get("scheduledOpportunities", 0)
                for w in all_weeks),
            "usableFraction": usable_fraction,
            "exclusions": dict(sorted(exclusions.items())),
            "perWeek": [
                {**selection_stats[week],
                 "usableCases": per_week_usable[week],
                 "diagnosticCases": per_week_diagnostic[week],
                 "excludedCases": per_week_excluded[week],
                 "split": ("development" if week in dev_weeks else "holdout")}
                for week in all_weeks
            ],
            "players": len({case["playerId"] for case in authoritative_cases}),
            "dates": len({case["date"] for case in authoritative_cases}),
            "selectedGamesDistribution": {
                str(count): sum(
                    1 for case in authoritative_cases
                    if case["selectedGames"] == count)
                for count in (1, 2, 3, 4)
            },
            "holdoutSelectedGamesDistribution": {
                str(count): sum(
                    1 for case in holdout_cases
                    if case["selectedGames"] == count)
                for count in (1, 2, 3, 4)
            },
        },
        "metrics": {
            "development": development,
            "holdout": holdout,
            "all": combined,
            "weekBlocks": weeks_output,
            "diagnostic": diagnostic_metrics,
        },
        "labelSummary": replay_targets.summarize_labels(all_outcome_labels),
        "diagnosticRecordCount": len(diagnostic_records),
        "diagnosticRecords": diagnostic_records[:100],
        "caseManifest": [
            {
                "caseId": case.get("caseId"),
                "playerId": case.get("playerId"),
                "week": case.get("week"),
                "selectedGameIds": list(case.get("selectedGameIds") or []),
                "requestedGameIds": list(case.get("requestedGameIds") or []),
                "issueTime": case.get("origin"),
                "gradeCutoff": case.get("gradeCutoff"),
                "authoritative": bool(case.get("authoritative")),
                "diagnosticOnly": bool(case.get("diagnosticOnly")),
                "targetLabelStatuses": {
                    gid: (label or {}).get("labelStatus")
                    for gid, label in (case.get("targetLabels") or {}).items()
                    if isinstance(label, dict)},
                "targetLabelRevisionIds": {
                    gid: (label or {}).get("labelRevisionId")
                    for gid, label in (case.get("targetLabels") or {}).items()
                    if isinstance(label, dict)},
                "targetOutcomeIds": {
                    gid: (label or {}).get("outcomeId")
                    for gid, label in (case.get("targetLabels") or {}).items()
                    if isinstance(label, dict)},
                "forecastDigest": case.get("forecastDigest"),
                "opportunity": case.get("opportunity"),
                "provenance": {
                    "scheduleGrouping": (case.get("provenance") or {}).get(
                        "scheduleGrouping"),
                    "scheduleMembershipVerified": (case.get("provenance") or {}).get(
                        "scheduleMembershipVerified"),
                    "scheduleStrictPointInTime": (case.get("provenance") or {}).get(
                        "scheduleStrictPointInTime"),
                    "fixtureMarker": (case.get("provenance") or {}).get(
                        "fixtureMarker"),
                },
            }
            for case in cases
        ],
        "pairedWeekBlockBootstrap": bootstrap,
        "gate": gate,
        "decision": decision,
        "decisionLog": decision_log,
        "gameSetCoverage": game_set_coverage_summary,
        "fixtures": _fixture_check(),
        "limitations": [
            "Week grouping source: "
            f"{schedule['grouping']} "
            f"(scheduleRevision={schedule['resolution'].get('scheduleRevisionId')}, "
            f"boundaryRevision={schedule['resolution'].get('boundaryRevisionId')}, "
            f"boundariesVerified={schedule['resolution'].get('boundariesVerified')}); "
            "the Task 5 resolver is used when its revisions/boundaries are stored, "
            "otherwise the replay falls back to provisional saved-schedule NBA "
            "weekNumber grouping.",
            "Task 4 Lock-In decision-log rows are read and summarized separately; "
            "they do not enter the historical player-week gate cohort.",
            "The saved baseline appearance cutoff is 2026-12-15, so holdout week 9 is "
            "incomplete (Monday-Tuesday games only); week blocks are kept intact.",
            "Saved baseline snapshot forecasts begin 2026-12-17 with no completed outcomes; "
            "historical grading uses point-in-time re-forecasts rather than saved snapshot odds.",
            "Point-in-time team membership is recovered conservatively from prior played "
            "rows; cases whose selected-week team differs from the last prior played team "
            "are excluded as TEAM_CHANGED_OR_ROSTER_UNAVAILABLE.",
            "Each week is replayed at a chronological week-start origin through the "
            "shared origin/evidence builder: only appearance/team revisions active at "
            "that origin, league scoring known at that origin, and calibration artifacts "
            "with fit cutoff strictly before the origin known-date bound are eligible. "
            "When no archived calibration vintage exists an explicitly labelled "
            "uncalibrated fallback is used; role-HMM/closing/priors are fitted from the "
            "earlier origin-known data block (retrospective block-start prefix fit) and "
            "labelled as such.",
            "Shared-role paths preserve each game's marginal but impose one Gaussian-copula "
            "role/workload dependence with predeclared rho=0.40; single-game cases inherit "
            "the game distribution identically in both arms.",
            "Target outcomes are attached only through the shared verified replay "
            "target-label adapter at the declared grading cutoff; provisional, "
            "legacy-blank, pending, DNP, future/expired, corrupt and fixture-marked "
            "labels are excluded from authoritative gate metrics and reported "
            "separately as diagnostics.",
            "Week-start opportunities use the origin-known saved schedule/roster "
            "vintage. When no origin-known verified schedule/boundary revision "
            "exists, membership is diagnostic and cannot pass the authoritative "
            "cohort gate even though historical diagnostic metrics may be reported.",
            "The completed historical weekly cohort is a conditional retrospective "
            "actual-played subset censored by actual appearances; it cannot count "
            "toward genuine prospective Lock-In validation or future decision "
            "coverage. Use C04 paired saved events for prospective evidence.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--league", help="League ID for Task 5 boundary resolution")
    parser.add_argument("--season", help="Scoped season label (e.g. 2026)")
    parser.add_argument("--roster", help="Optional scoped Sleeper roster id")
    parser.add_argument("--checked-weeks", nargs="*", type=int,
                        help="Optional explicit week subset for bounded replays")
    parser.add_argument("--grade-cutoff",
                        help="Declared exact UTC grading cutoff for target labels")
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="Label all generated events diagnostic/non-authoritative")
    args = parser.parse_args(argv)
    db = connect_readonly(args.db)
    try:
        report = replay(
            db, checked_weeks=args.checked_weeks, league=args.league,
            season=args.season, roster=args.roster,
            grade_cutoff=args.grade_cutoff,
            diagnostic_only=args.diagnostic_only)
    finally:
        db.close()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
