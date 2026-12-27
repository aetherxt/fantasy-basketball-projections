"""Pregame teammate-absence feasibility pilot with strict evidence separation.

This evaluation-only module replaces the original postgame-conditioned pilot.
It has two deliberately separate stages:

* Pregame selection and feature construction
  (``collect_pregame_absence_cases`` and
  ``build_pregame_teammate_artifacts``) reads only archived injury reports
  whose ``report_time`` is at or before the fixed origin
  (scheduled tipoff minus three hours), point-in-time appearance history known
  by that origin, and prior team membership.  It never reads the target
  game's box-score outcome, verified DNP status, or final starter labels.
* Postgame verification and grading (``verify_absence_cases`` and
  ``grade_absence_outcomes``) joins ``player_game_status``, final five-starter
  metadata and local appearance outcomes.  Those fields only label cases and
  grade predictions; they never alter the pregame cohort, feature vector,
  pairings, draws or candidate predictions.

The module streams archive Parquet files inside ``sources.archive_files``
temporary storage (auto-deleted), or from an explicit local archive directory
containing ``fantasy-<table>-<season>.parquet`` files, and never writes to the
database or retains raw archive rows.

    python3 -m fantasy_projections.absence_pilot --db "$scratch"/p1-t6-run/db.sqlite3

The predeclared definitions and gate are constants below and in
``implementation/task-8-predeclaration-20261219-113903.md``; the corrected
source contract is also recorded in the Part I task 6 implementation report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import (form, injury_report_history, replay_labels as replay_labels_adapter,
               replay_origin, service, sources, thin_history, utc_order)
from .model import VERSION, make_profile, samples, score

DEFAULT_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
                   "to": -1.0, "fg3m": 0.5}
MODEL_NAMES = ("currentAbsenceBaseline", "roleAverageBaseline", "pooledAbsenceCandidate")

MAX_ADJUSTED_MINUTES = 48.0
MIN_ADJUSTED_MINUTES = 0.5
MAX_ADJUSTED_USAGE_RATE = 1.5
MAX_ADJUSTED_ASSIST_RATE = 0.75
MAX_ADJUSTED_COUNTS = {
    "ast": 30, "oreb": 20, "dreb": 30, "stl": 12, "blk": 15,
    "tov": 15, "pf": 6, "tf": 3, "ff": 3,
    "fga": 60, "fg3a": 30, "fta": 40,
}

ABSENCE_PILOT = {
    "version": "pooled-absence-pregame-2",
    "archiveSeason": 2027,
    "cutoffHoursBeforeTip": 3,
    "completedThrough": "2026-12-15",
    "holdoutBlock": {"start": "2026-12-01", "end": "2026-12-15"},
    "drawsPerForecast": 96,
    "ridgeAlpha": 5.0,
    "screen": {
        "minRecentSameTeamAppearances": 4,
        "minMedianMinutes": 24.0,
        "minUsagePer36": 15.0,
        "usageFormula": "FGA + 0.44 * FTA",
        "lookbackAppearances": 10,
    },
    "pregameOriginRule": (
        "latest archived injury_report row per player/team with report_time <= "
        "scheduled tipoff - 3 hours; target-game status, final starters and "
        "final box-score outcomes are not read"
    ),
    "pregameMembershipRule": (
        "reported team must equal the player's last prior local appearance team "
        "known by the origin; missing prior history and team mismatches remain unknown"
    ),
    "reportClassificationRule": (
        "latest report Out = reportedOut; earlier Out followed by a later non-Out "
        "row before the origin = reportWithdrawn; other listed statuses = reportedNotOut; "
        "no player row in a covered team report = notReported; team with no report "
        "rows before the origin = unknownSourceCoverage"
    ),
    "verificationRule": (
        "postgame player_game_status with same team, played=False, in_box_score=True "
        "and an existing local appearance outcome row with zero minutes; five final "
        "starters are verification/stratification metadata only"
    ),
    "highUsageScreen": "predeclared regular high-usage screen over prior same-team appearances known by origin",
    "requiredStartersPerTeamGame": 5,
    "primaryMetrics": ["minutesMedianMae", "usageRateMae", "assistRateMae",
                        "fptsCrps", "meanStrictBeatBrier"],
    "minHoldoutTeamGamesForGate": 30,
    "gateSubset": (
        "holdout verified-DNP confirmed high-usage absence teammate rows: team-games "
        "with >=1 pregame-designated high-usage absence verified DNP and five final "
        "starters; strict all-designated verified subset reported separately"),
    "verificationRuleDetail": (
        "verifiedDnpConfirmedAnyHighUsage = team-game with at least one pregame "
        "high-usage reported Out verified DNP and exactly five verified final "
        "starters (primary gate subset); verifiedDnpConfirmedAllHighUsage = "
        "team-game where every pregame high-usage reported Out case is verified DNP "
        "with five verified final starters (reported separately); reported Out "
        "players who appeared are flagged false positives and never dropped from "
        "the all-pregame-designated cohort"),
    "uncertainty": {"bootstrapResamples": 400, "clusterUnit": "team-game"},
    "adjustmentBounds": {
        "minMinutes": MIN_ADJUSTED_MINUTES,
        "maxMinutes": MAX_ADJUSTED_MINUTES,
        "maxUsageRate": MAX_ADJUSTED_USAGE_RATE,
        "maxAssistRate": MAX_ADJUSTED_ASSIST_RATE,
        "maxAdjustedCounts": dict(MAX_ADJUSTED_COUNTS),
    },
    "calibration": "uncalibrated_benchmark",
    "scoring": "saved league scoringWeights including Sleeper bonuses; strict FPTS > threshold",
    "gateRule": (
        "Promote only if the holdout verified-DNP confirmed high-usage absence subset has "
        ">=30 distinct team-games and the pooled candidate strictly improves "
        "minutesMedianMae, usageRateMae, assistRateMae, fptsCrps and meanStrictBeatBrier "
        "on that subset while not worsening overall holdout fptsCrps or meanStrictBeatBrier. "
        "Otherwise keep default and report INSUFFICIENT_HOLDOUT_SAMPLE when the minimum is unmet."
    ),
}


def _seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _utc(value):
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _day_start(value):
    day = _date(value)
    return datetime.combine(day, time.min, tzinfo=timezone.utc)


def _day_end(value):
    return replay_labels_adapter.day_end(value)


def _default_label_cutoff(store):
    completed = (store or {}).get("completedThrough") or ABSENCE_PILOT["completedThrough"]
    return _day_end(completed).isoformat()


def _default_fit_cutoff():
    return _day_start(ABSENCE_PILOT["holdoutBlock"]["start"]).isoformat()


def _canonical_case_id(origin, target_date, player_id, game_id):
    return f"{origin}|{target_date}|{player_id}|{game_id}"


def _resolve_row_at_cutoff(store, row, *, cutoff, scoring, db=None, source=None):
    """Resolve one artifact/graded target row's label at ``cutoff``."""
    game_id = row.get("game")
    player_id = row.get("playerId", row.get("player"))
    date_str = str(row.get("date", ""))[:10]
    origin = row.get("origin")
    resolved = replay_labels_adapter.resolve_record_at(
        db=db, store=store if db is None else None,
        game_id=game_id, player_id=player_id, as_of=cutoff)
    label = replay_labels_adapter.resolve_target_label(
        db=db, store=store if db is None else None,
        game_id=game_id, player_id=player_id, as_of=cutoff,
        scoring_weights=scoring, date=date_str, origin=origin,
        case_id=_canonical_case_id(origin, date_str, player_id, game_id),
        source=source)
    record = resolved.get("record")
    if record is None and isinstance(row.get("actualRow"), dict):
        record = row.get("actualRow")
    stat_targets = {
        stat: replay_labels_adapter.stat_target(label, record, stat, cutoff=cutoff)
        for stat in ("min", "usage", "assistRate")
    } if record is not None else {
        stat: replay_labels_adapter.stat_target(label, None, stat, cutoff=cutoff)
        for stat in ("min", "usage", "assistRate")}
    return label, stat_targets, record


def _crps(draws, actual):
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    if not n:
        return None
    return float(np.abs(x - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, x) / (n * n))


def _iter_parquet(path, batch_size=50000):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            yield row


def _origin_for(game, cutoff_hours=None):
    cutoff_hours = ABSENCE_PILOT["cutoffHoursBeforeTip"] if cutoff_hours is None else cutoff_hours
    return _utc(game["tipoff"]) - timedelta(hours=float(cutoff_hours))


def load_store(db, completed_through=None, *, origin=None, league=None,
               season=None, roster=None):
    """Load compact histories, point-in-time appearance versions and schedule.

    ``histories`` and ``appearanceIndex`` are the latest saved outcomes used
    only for postgame grading.  Pregame feature construction resolves
    ``appearanceVersions`` (current rows plus retained revisions) at each
    game's fixed origin so later corrections cannot rewrite earlier forecasts.
    Games come from the saved schedule through ``completed_through`` rather
    than from the final list of played games.

    With an explicit ``origin`` this returns the Task 5 point-in-time evidence
    store built by ``replay_origin.EvidenceIndex`` (origin-known appearances,
    team rows, schedule revisions and scoring).  Without an explicit origin it
    is an outcome/grading store with the predeclared default weights, never a
    later saved snapshot's scoring or a future revision.
    """
    completed_through = completed_through or ABSENCE_PILOT["completedThrough"]
    if origin is not None:
        index = replay_origin.EvidenceIndex(db)
        evidence = index.evidence(
            origin, target_date=None, policy="strict",
            fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=VERSION,
            calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True, include_injuries=True,
            include_schedule=True, league=league, season=season, roster=roster)
        histories = {str(player): list(rows)
                     for player, rows in (evidence.get("histories") or {}).items()}
        appearance_index = {(str(row.get("game")), str(pid)): row
                            for pid, rows in histories.items() for row in rows}
        scoring = {str(key): float(value) for key, value in
                   (evidence.get("scoring") or DEFAULT_WEIGHTS).items()}
        schedule_info = evidence.get("schedule") or {}
        played_game_ids = {str(row.get("game")) for rows in histories.values()
                           for row in rows if float(row.get("min", 0) or 0) > 0}
        games = []
        for raw in schedule_info.get("games") or []:
            gid = str(raw.get("id") or raw.get("gameId"))
            day = str(raw.get("date") or raw.get("effectiveTipoff")
                      or raw.get("tipoff") or "")[:10]
            if gid not in played_game_ids or not day or day > str(completed_through):
                continue
            game = dict(raw)
            game["id"] = gid
            game["date"] = day
            game["tipoff"] = (raw.get("effectiveTipoff") or raw.get("tipoff")
                              or raw.get("scheduledTipoff"))
            games.append(game)
        team_rows = list(evidence.get("teamRows") or [])
        pace = {}
        for row in team_rows:
            if row.get("pace"):
                pace[(str(row["game"]), str(row["team"]))] = float(row["pace"])
        appearances_known = {
            (str(row.get("game")), str(row.get("player"))):
                str(row.get("known_from") or row.get("knownFrom") or "")
            for rows in histories.values() for row in rows}
        return {
            "histories": histories,
            "appearanceIndex": appearance_index,
            "appearancesKnownFrom": appearances_known,
            "appearanceVersions": {},
            "teamRows": team_rows,
            "pace": pace,
            "scoring": scoring,
            "scoringProvenance": evidence.get("scoringProvenance") or {
                "source": "predeclared_default_fallback",
                "strictPointInTime": False},
            "evidenceScope": evidence.get("evidenceScope"),
            "requestedLeague": league,
            "requestedSeason": season,
            "requestedRoster": roster,
            "snapshotIssued": None,
            "games": games,
            "scheduleSource": {
                "source": schedule_info.get("source"),
                "revisionId": schedule_info.get("revisionId"),
                "knownFrom": schedule_info.get("knownFrom"),
                "strictProspective": schedule_info.get("strictProspective"),
                "available": schedule_info.get("available"),
                "boundaryRevisionId": schedule_info.get("boundaryRevisionId"),
                "boundarySource": schedule_info.get("boundarySource"),
                "boundaryObservedAt": schedule_info.get("boundaryObservedAt"),
                "boundarySourceVersion": schedule_info.get(
                    "boundarySourceVersion"),
                "boundarySourceHash": schedule_info.get("boundarySourceHash"),
                "boundaryVerified": schedule_info.get("boundaryVerified"),
                "boundaryProvisional": schedule_info.get("boundaryProvisional"),
                "boundaryReason": schedule_info.get("boundaryReason"),
                "calendarScope": schedule_info.get("calendarScope"),
            },
            "scheduleProvenance": schedule_info,
            "completedThrough": completed_through,
            "knownFromFiltered": True,
            "origin": replay_origin.iso_timestamp(origin),
            "knownDateBound": evidence.get("knownDateBound"),
            "approximations": list(evidence.get("approximations") or []),
            "unavailable": list(evidence.get("unavailable") or []),
            "evidenceSource": "historical_evidence_index_origin_snapshot",
        }
    histories = defaultdict(list)
    appearance_index = {}
    appearances_known = {}
    for body, game, player, known_from in db.execute(
            "SELECT body, game, player, known_from FROM appearances"):
        row = service.unpack(body)
        pid = str(row.get("player", player))
        row["player"] = pid
        histories[pid].append(row)
        appearance_index[(str(game), pid)] = row
        appearances_known[(str(game), pid)] = known_from or ""
    for rows in histories.values():
        rows.sort(key=lambda r: (str(r["date"]), str(r["game"])))

    versions = defaultdict(list)
    for body, game, player, known_from in db.execute(
            "SELECT body, game, player, known_from FROM appearances"):
        row = service.unpack(body)
        pid = str(row.get("player", player))
        row["player"] = pid
        versions[pid].append(_version_entry(
            row, str(game), pid, known_from or "", None, "current"))
    for body, game, player, known_until, known_from in db.execute(
            "SELECT body, game, player, known_until, known_from FROM appearance_revisions"):
        row = service.unpack(body)
        pid = str(row.get("player", player))
        row["player"] = pid
        versions[pid].append(_version_entry(
            row, str(game), pid, known_from or "", known_until or None, "revision"))

    team_rows = [service.unpack(row[0]) for row in db.execute("SELECT body FROM team_games")]
    pace = {}
    for row in team_rows:
        if row.get("pace"):
            pace[(str(row["game"]), str(row["team"]))] = float(row["pace"])
    weights = dict(DEFAULT_WEIGHTS)
    snapshot_issued = None
    try:
        clauses = []
        args = []
        if league is not None:
            clauses.append("league=?")
            args.append(str(league))
        if roster is not None:
            clauses.append("roster=?")
            args.append(str(roster))
        query = "SELECT issued FROM snapshots"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        saved_rows = db.execute(query, args).fetchall()
        # Order by parsed canonical UTC instant (shared utc_order helper),
        # not SQL text ordering.  Keep the selected original stored `issued`
        # identity as snapshotIssued; malformed/blank timestamps are skipped
        # and never promoted, and ties use deterministic stored-text order.
        valid_issued = [row[0] for row in saved_rows
                        if row and utc_order.parse_instant(row[0]) is not None]
        if valid_issued:
            ordered = utc_order.sort_rows_by_timestamp(
                valid_issued, lambda value: value, reverse=True)
            snapshot_issued = ordered[0]
    except sqlite3.Error:
        snapshot_issued = None
    scoring = {str(k): float(v) for k, v in weights.items()}
    schedule_row = db.execute("SELECT body FROM inputs WHERE name='schedule'").fetchone()
    schedule = service.unpack(schedule_row[0])[0] if schedule_row else None
    revision_count = None
    try:
        revision_count = db.execute("SELECT COUNT(*) FROM schedule_revisions").fetchone()[0]
    except sqlite3.Error:
        revision_count = None
    played_game_ids = {str(r["game"]) for rows in histories.values() for r in rows
                       if float(r.get("min", 0) or 0) > 0}
    games = []
    all_schedule_games = []
    if schedule:
        raw_games, _teams = sources.timetable(schedule)
        all_schedule_games = [g for g in raw_games if g["date"] <= completed_through]
        # The evaluation frame is the scheduled game set known through the
        # declared cutoff, not the set of games that eventually had a played
        # appearance.  Missing results are reported as verification coverage
        # gaps instead of being silently removed from the pregame frame.
        games = list(all_schedule_games)
    schedule_source = {
        "savedInput": bool(schedule),
        "scheduleRevisionCount": revision_count,
        "source": ("saved_inputs_schedule_no_revision_history"
                   if schedule and not revision_count else
                   "saved_inputs_schedule" if schedule else "missing_schedule_input"),
        "scheduledGamesThroughCutoff": len(all_schedule_games),
        "playedGameIdsInStore": len(played_game_ids),
        "revisionHistoryAvailable": bool(revision_count),
        "handoff": "Task 5 origin builder should inject origin-known schedule revisions "
                   "(schedule_provider/scheduleAtOrigin); the schedule.py resolver exists "
                   "but schedule_revisions is empty and the saved schedule input carries "
                   "no knownFrom revision history in this frozen track.",
    }
    return {
        "histories": dict(histories),
        "appearanceIndex": appearance_index,
        "appearancesKnownFrom": appearances_known,
        "appearanceVersions": dict(versions),
        "teamRows": team_rows,
        "pace": pace,
        "scoring": scoring,
        "scoringProvenance": {
            "source": "predeclared_default_fallback",
            "strictPointInTime": False,
        },
        "snapshotIssued": snapshot_issued,
        "games": games,
        "scheduleSource": schedule_source,
        "completedThrough": completed_through,
        "knownFromFiltered": False,
        "outcomesStore": "current_appearances_grading_only",
        "evidenceSource": "saved_current_outcomes_with_revision_sidecar",
    }


def _version_entry(row, game, player, known_from, known_until, source):
    return {
        "game": str(game),
        "date": str(row.get("date"))[:10],
        "row": row,
        "knownFrom": _utc(known_from) if known_from else None,
        "knownUntil": _utc(known_until) if known_until else None,
        "source": source,
        "player": str(player),
    }


def _entry_valid(entry, cutoff):
    known = entry.get("knownFrom")
    until = entry.get("knownUntil")
    if known is not None and _utc(known) > cutoff:
        return False
    if until is not None and _utc(until) <= cutoff:
        return False
    return True


def _resolve_prior_rows(store, pid, origin, target_date, target_game, history_provider=None):
    """Player rows strictly before target that were known at ``origin``."""
    if history_provider is not None:
        supplied = history_provider(str(pid), origin, str(target_date), str(target_game))
        # Even a misbehaving provider cannot inject target-day or later rows
        # into pregame features.
        rows = [row for row in (supplied or ())
                if row.get("date") is not None
                and str(row.get("date"))[:10] < str(target_date)[:10]]
    else:
        versions = (store.get("appearanceVersions") or {}).get(str(pid))
        if versions:
            latest = {}
            for entry in versions:
                day = str(entry.get("date", ""))[:10]
                if day >= str(target_date):
                    continue
                if (day, entry["game"]) >= (str(target_date), str(target_game)):
                    continue
                if not _entry_valid(entry, origin):
                    continue
                key = (entry["game"], day)
                rank = (entry.get("knownFrom") or datetime.min.replace(tzinfo=timezone.utc),
                        entry.get("source") == "current")
                previous = latest.get(key)
                if previous is None or rank >= previous[0]:
                    latest[key] = (rank, entry["row"])
            rows = [value[1] for value in latest.values()]
        else:
            fallback = []
            for row in store.get("histories", {}).get(str(pid), []):
                if not (str(row["date"]) < str(target_date)
                        and (str(row["date"]), str(row["game"])) < (
                            str(target_date), str(target_game))):
                    continue
                known_raw = (row.get("known_from") or row.get("knownFrom")
                             or row.get("_known_from") or row.get("_knownFrom"))
                if known_raw:
                    try:
                        if _utc(known_raw) > origin:
                            continue
                    except (TypeError, ValueError):
                        pass
                fallback.append(row)
            rows = fallback
    rows = sorted(rows, key=lambda r: (str(r["date"]), str(r["game"])))
    return rows


def _history_resolver(store, history_provider=None):
    cache = {}

    def resolve(pid, origin, target_date, target_game):
        key = (str(pid), origin, str(target_date), str(target_game))
        if key not in cache:
            cache[key] = _resolve_prior_rows(
                store, pid, origin, target_date, target_game, history_provider)
        return cache[key]

    return resolve


def histories_as_of(store, cutoff, before_date, history_provider=None, cache=None):
    """Return player histories known by ``cutoff`` with dates before ``before_date``.

    Used for frozen thresholds and role-average priors so they consume a
    chronologically earlier artifact rather than later corrections or holdout
    rows.  A Task 5 integration can inject ``store['historiesAtCutoff']`` or a
    ``history_provider``.
    """
    cutoff_dt = _utc(cutoff)
    before = str(_date(before_date))
    cache_key = ("histories_as_of", cutoff_dt.isoformat(), before, id(history_provider))
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    provider = store.get("historiesAtCutoff")
    if callable(provider):
        result = provider(cutoff_dt, before)
    elif history_provider is not None and callable(store.get("historiesForCutoff")):
        result = store["historiesForCutoff"](history_provider, cutoff_dt, before)
    else:
        versions = store.get("appearanceVersions") or {}
        if versions:
            result = {}
            for pid, entries in versions.items():
                latest = {}
                for entry in entries:
                    day = str(entry.get("date", ""))[:10]
                    if day >= before:
                        continue
                    if not _entry_valid(entry, cutoff_dt):
                        continue
                    key = (entry["game"], day)
                    rank = (entry.get("knownFrom") or datetime.min.replace(tzinfo=timezone.utc),
                            entry.get("source") == "current")
                    previous = latest.get(key)
                    if previous is None or rank >= previous[0]:
                        selected_row = dict(entry["row"])
                        if entry.get("knownFrom") is not None:
                            selected_row["known_from"] = _utc(
                                entry["knownFrom"]).isoformat()
                        if entry.get("knownUntil") is not None:
                            selected_row["known_until"] = _utc(
                                entry["knownUntil"]).isoformat()
                        latest[key] = (rank, selected_row)
                rows = sorted((value[1] for value in latest.values()),
                              key=lambda r: (str(r["date"]), str(r["game"])))
                if rows:
                    result[str(pid)] = rows
            # Players absent from appearanceVersions (e.g. injected synthetic
            # histories) still contribute known-before-cutoff rows.
            for pid, rows in (store.get("histories") or {}).items():
                if str(pid) in result:
                    continue
                selected = sorted(
                    (row for row in rows
                     if str(row["date"]) < before
                     and row.get("game") not in (None, "")
                     and row.get("date") is not None),
                    key=lambda r: (str(r["date"]), str(r["game"])))
                if selected:
                    result[str(pid)] = selected
        else:
            result = {}
            for pid, rows in store.get("histories", {}).items():
                selected = sorted(
                    (row for row in rows
                     if str(row["date"]) < before
                     and row.get("game") not in (None, "")
                     and (row.get("date") is not None)),
                    key=lambda r: (str(r["date"]), str(r["game"])))
                if selected:
                    result[str(pid)] = selected
    if cache is not None:
        cache[cache_key] = result
    return result


def high_usage_screen(prior_same_team_rows, min_recent=4, min_median_minutes=24.0,
                      min_usage_per36=15.0, lookback=10):
    """Predeclared regular high-usage teammate screen over prior same-team rows."""
    recent = sorted(prior_same_team_rows,
                    key=lambda r: (str(r["date"]), str(r["game"])))[-lookback:]
    if len(recent) < min_recent:
        return {"eligible": False, "reason": "TOO_FEW_SAME_TEAM_APPEARANCES",
                "recent": len(recent), "medianMinutes": None, "usagePer36": None}
    minutes = np.asarray([float(r.get("min", 0) or 0) for r in recent], dtype=float)
    median_minutes = float(np.median(minutes))
    total_minutes = float(minutes.sum())
    usage = sum(float(r.get("fga", 0) or 0) + 0.44 * float(r.get("fta", 0) or 0)
                for r in recent)
    usage_per36 = (usage / total_minutes * 36.0) if total_minutes > 0 else 0.0
    eligible = bool(median_minutes >= min_median_minutes and usage_per36 >= min_usage_per36)
    return {
        "eligible": eligible,
        "reason": "ELIGIBLE" if eligible else ("MEDIAN_MINUTES_BELOW" if median_minutes < min_median_minutes
                                                else "USAGE_PER36_BELOW"),
        "recent": len(recent), "medianMinutes": round(median_minutes, 3),
        "usagePer36": round(usage_per36, 3),
    }


def _games_for_pregame(store, completed_through, schedule_provider=None,
                       cutoff_hours=None):
    games = {str(g["id"]): g for g in store.get("games", [])
             if str(g["date"]) <= str(completed_through)}
    if schedule_provider is None:
        return games, {"applied": False, "source": "store_games"}
    resolved = {}
    omitted = 0
    for gid, game in games.items():
        origin = _origin_for(game, cutoff_hours)
        supplied = schedule_provider(game, origin)
        if supplied:
            revised = dict(supplied)
            revised.setdefault("id", gid)
            resolved[gid] = revised
        else:
            omitted += 1
    return resolved, {"applied": True, "source": "injected_schedule_provider",
                      "omittedGames": omitted}


def _ever_team_players(store):
    team_players = defaultdict(set)
    for pid, rows in (store.get("histories") or {}).items():
        for row in rows:
            if row.get("team") is not None:
                team_players[str(row.get("team"))].add(str(pid))
    # Versioned histories can contain players absent from the latest rows.
    for pid, entries in (store.get("appearanceVersions") or {}).items():
        for entry in entries:
            team = entry.get("row", {}).get("team")
            if team is not None:
                team_players[str(team)].add(str(pid))
    return team_players


def _team_ids_by_game(store, game_ids, games=None):
    mapping = defaultdict(set)
    for row in store.get("teamRows", []) or ():
        gid = str(row.get("game"))
        if gid in game_ids:
            mapping[gid].add(str(row.get("team")))
    for gid in game_ids:
        if mapping.get(gid):
            continue
        game = (games or {}).get(gid) or {}
        for field in ("home", "away", "homeTeam", "awayTeam"):
            value = game.get(field)
            if value not in (None, ""):
                mapping[gid].add(str(value))
    return mapping


def collect_pregame_absence_cases(store, *, completed_through=None, archive_season=None,
                                   archive_dir=None, history_provider=None,
                                   schedule_provider=None, cutoff_hours=None,
                                   report_provider=None, db=None):
    """Strict pregame selection from archived reports known by each origin.

    Reads only ``injury_report`` rows with ``report_time <= origin`` (and,
    when C08 durable edition fields are present, both ``publishedAt <= origin``
    and observed timestamp ``<= origin``), prior point-in-time team membership
    and prior workload/usage history.  It does not read or accept
    ``player_game_status``, final starter labels or the target game's outcome.

    ``report_provider(game, origin)`` is an optional Task 5 handoff hook that
    returns report rows from the historical report edition known at ``origin``.
    Rows returned with a ``report_time`` after ``origin`` are still discarded,
    so an imperfect provider cannot introduce future reports by accident.
    Durable C08 report-edition rows (with edition identity and recorded
    observed/published timing at or before origin) are marked authoritative
    origin evidence; legacy report_time-only archive/provider rows retain the
    previously intended explanatory behavior but are explicitly labelled
    non-authoritative legacy diagnostics with a coverage blocker.
    """
    completed_through = completed_through or ABSENCE_PILOT["completedThrough"]
    archive_season = int(archive_season or ABSENCE_PILOT["archiveSeason"])
    archive_dir = Path(archive_dir) if archive_dir is not None else None
    games, schedule_meta = _games_for_pregame(
        store, completed_through, schedule_provider, cutoff_hours)
    if not games:
        raise ValueError("No scheduled games through the declared cutoff")
    resolver = _history_resolver(store, history_provider)
    ever_team_players = _ever_team_players(store)
    reports_by_game = defaultdict(list)
    report_source = "archive_injury_report"
    durable_db_rows_by_game = {}
    durable_db_provenance = {}
    if db is not None and report_provider is None:
        try:
            has_durable = bool(db.execute(
                "SELECT 1 FROM injury_report_editions LIMIT 1").fetchone())
        except Exception:
            has_durable = False
        if has_durable:
            for gid, game in sorted(games.items()):
                origin = _origin_for(game, cutoff_hours)
                try:
                    injured, provenance = injury_report_history.replay_injuries_at(
                        db, origin.isoformat(), availability="strict",
                        include_legacy=False, game_id=gid)
                except Exception:
                    injured, provenance = {}, {}
                durable_db_provenance[gid] = provenance
                rows = []
                for (row_gid, player_id), entry in (injured or {}).items():
                    if str(row_gid) != str(gid):
                        continue
                    if entry.get("ambiguous"):
                        continue
                    status = entry.get("rawStatus") or entry.get("status")
                    if not status:
                        continue
                    published = (entry.get("publishedAt")
                                 or entry.get("statusPublishedAt"))
                    observed = entry.get("observedAt")
                    rows.append({
                        "game_id": gid, "player_id": player_id,
                        "team_id": entry.get("team"), "status": status,
                        "report_time": published, "publishedAt": published,
                        "observedAt": observed,
                        "editionId": entry.get("editionId"),
                        "editionIds": entry.get("editionIds") or [],
                        "source": entry.get("source"),
                        "reason": entry.get("detail"),
                        "detail": entry.get("detail"),
                        "_c08Durable": True,
                        "_c08Provenance": {
                            "derived": bool(entry.get("derived")),
                            "cleared": bool(entry.get("cleared")),
                            "legacy": bool(entry.get("legacy")),
                            "provenance": entry.get("provenance"),
                        },
                    })
                if rows:
                    durable_db_rows_by_game[gid] = rows
            if durable_db_rows_by_game:
                report_source = "c08_durable_injury_report_editions"
    if report_provider is not None:
        report_source = "injected_report_provider"
        for gid, game in sorted(games.items()):
            origin = _origin_for(game, cutoff_hours)
            for row in report_provider(game, origin) or ():
                item = dict(row)
                item_gid = str(item.get("game_id") or gid)
                if item_gid in games:
                    reports_by_game[item_gid].append(item)
    elif durable_db_rows_by_game:
        for gid, rows in durable_db_rows_by_game.items():
            reports_by_game[gid].extend(rows)
    else:
        with sources.archive_files(archive_season, archive_dir) as paths:
            if "injury_report" not in paths:
                raise ValueError("Injury report archive table is unavailable")
            for row in _iter_parquet(paths["injury_report"]):
                gid = str(row.get("game_id"))
                if gid in games:
                    reports_by_game[gid].append(row)

    team_ids_by_game = _team_ids_by_game(store, set(games), games)
    counts = defaultdict(int)
    status_counts = defaultdict(int)
    classification_counts = defaultdict(int)
    membership_counts = defaultdict(int)
    report_rows_after_origin = 0
    missing_report_time_rows = 0
    unknown_identity_reports = 0
    ambiguous_reports = 0
    report_rows_observed_after_origin = 0
    report_rows_durable_origin = 0
    report_rows_legacy_time_only = 0
    report_rows_observed_time_only = 0
    report_edition_ids = set()
    covered_team_games = set()
    unknown_coverage_team_games = set()
    latest_team_times = {}
    reported_out_items = []
    withdrawn_items = []
    reported_out_by_team = defaultdict(list)
    unknown_membership_reported_out_by_team = defaultdict(list)
    withdrawn_by_team = defaultdict(list)
    not_reported_by_team = defaultdict(int)
    high_cases = []
    high_by_team_game = defaultdict(list)

    def classify_report_row(row, origin):
        raw_time = row.get("report_time")
        published = row.get("publishedAt", row.get("published_at", raw_time))
        observed = row.get("observedAt", row.get("observed_at"))
        edition_id = (row.get("editionId") or row.get("reportEditionId")
                      or row.get("report_edition_id") or row.get("sourceEditionId"))
        if raw_time is None and published is None:
            return "missing_time", None, observed, edition_id
        if raw_time is not None and _utc(raw_time) > origin:
            return "published_after_origin", raw_time, observed, edition_id
        if published is not None and _utc(published) > origin:
            return "published_after_origin", raw_time or published, observed, edition_id
        if observed is not None and _utc(observed) > origin:
            return "observed_after_origin", raw_time or published, observed, edition_id
        if observed is not None and edition_id:
            return "durable_origin_edition", raw_time or published, observed, edition_id
        if observed is not None and not edition_id:
            return "observed_time_only_not_durable", raw_time or published, observed, edition_id
        return "legacy_report_time_only", raw_time or published, observed, edition_id

    for gid, game in sorted(games.items()):
        origin = _origin_for(game, cutoff_hours)
        game_rows = reports_by_game.get(gid, [])
        eligible = []
        for row in game_rows:
            provenance_status, raw_time, observed, edition_id = classify_report_row(
                row, origin)
            if provenance_status == "missing_time":
                missing_report_time_rows += 1
                continue
            if provenance_status == "published_after_origin":
                report_rows_after_origin += 1
                continue
            if provenance_status == "observed_after_origin":
                report_rows_observed_after_origin += 1
                continue
            item = dict(row)
            item["_effectiveReportTime"] = raw_time
            item["_reportProvenanceStatus"] = provenance_status
            item["_reportOriginAuthoritative"] = provenance_status == "durable_origin_edition"
            item["_reportPublishedAt"] = (row.get("publishedAt", row.get("published_at"))
                                          or raw_time)
            item["_reportObservedAt"] = observed
            item["_reportEditionId"] = edition_id
            if provenance_status == "durable_origin_edition":
                report_rows_durable_origin += 1
                if edition_id:
                    report_edition_ids.add(str(edition_id))
            elif provenance_status == "observed_time_only_not_durable":
                report_rows_observed_time_only += 1
            else:
                report_rows_legacy_time_only += 1
            eligible.append(item)
        counts["reportRowsForCompletedGames"] += len(game_rows)
        counts["reportRowsEligibleBeforeOrigin"] += len(eligible)
        if not eligible:
            counts["gamesWithoutReportBeforeOrigin"] += 1
            for team in team_ids_by_game.get(gid, ()):
                unknown_coverage_team_games.add((gid, str(team)))
            continue
        counts["gamesWithReportBeforeOrigin"] += 1
        team_rows = defaultdict(list)
        game_teams = {str(team) for team in team_ids_by_game.get(gid, ())}
        for row in eligible:
            pid = str(row.get("player_id") or "")
            team = str(row.get("team_id") or "")
            if not pid or not team:
                unknown_identity_reports += 1
                counts["eligibleRowsWithoutIdentity"] += 1
                continue
            if game_teams and team not in game_teams:
                counts["eligibleRowsTeamNotInGame"] += 1
                unknown_identity_reports += 1
                continue
            team_rows[team].append(row)
        if not team_rows:
            counts["gamesWithOnlyInvalidReportRows"] += 1
            for team in team_ids_by_game.get(gid, ()):
                unknown_coverage_team_games.add((gid, str(team)))
            continue
        for team, rows in sorted(team_rows.items()):
            covered_team_games.add((gid, team))
            counts["teamGamesWithReportBeforeOrigin"] += 1
            def _row_time(row):
                return _utc(row.get("_effectiveReportTime")
                            or row.get("report_time")
                            or row.get("publishedAt")
                            or row.get("published_at"))
            latest_time = max(_row_time(row) for row in rows)
            latest_team_times[(gid, team)] = latest_time
            by_player = defaultdict(list)
            for row in rows:
                by_player[str(row["player_id"])].append(row)
            for pid, p_rows in sorted(by_player.items()):
                ordered = sorted(p_rows, key=_row_time)
                newest_time = _row_time(ordered[-1])
                newest = [r for r in ordered if _row_time(r) == newest_time]
                statuses = {str(r.get("status") or "").strip().casefold()
                            for r in newest}
                if len(statuses) > 1:
                    ambiguous_reports += 1
                    status = None
                else:
                    status = str(newest[-1].get("status") or "").strip()
                raw_status = status if status is not None else "__AMBIGUOUS__"
                status_counts[raw_status] += 1
                earlier_out = any(
                    str(r.get("status") or "").strip().casefold() == "out"
                    and _row_time(r) < newest_time
                    for r in ordered)
                prior = resolver(pid, origin, game["date"], gid)
                if not prior:
                    membership = "noPriorHistory"
                elif str(prior[-1].get("team")) != team:
                    membership = "teamMismatch"
                else:
                    membership = "knownMember"
                membership_counts[membership] += 1
                newest_provenance = newest[-1]
                item = {
                    "game": gid, "player": pid, "team": team,
                    "gameDate": str(game["date"]),
                    "origin": origin.isoformat(),
                    "reportTime": newest_time.isoformat(),
                    "reason": newest[-1].get("reason"),
                    "detail": newest[-1].get("detail"),
                    "latestStatus": status,
                    "membership": membership,
                    "teamReportLatestTime": latest_time.isoformat(),
                    "reportProvenance": newest_provenance.get("_reportProvenanceStatus"),
                    "originEvidenceAuthoritative": bool(
                        newest_provenance.get("_reportOriginAuthoritative")),
                    "reportEditionId": newest_provenance.get("_reportEditionId"),
                    "publishedAt": newest_provenance.get("_reportPublishedAt"),
                    "observedAt": newest_provenance.get("_reportObservedAt"),
                }
                status_fold = status.strip().casefold() if isinstance(status, str) else None
                if status_fold == "out":
                    classification = "reportedOut"
                    if membership == "knownMember":
                        item["membershipKnown"] = True
                        reported_out_items.append(item)
                        reported_out_by_team[(gid, team)].append(item)
                        counts["reportedOutKnownMember"] += 1
                    else:
                        item["membershipKnown"] = False
                        unknown_membership_reported_out_by_team[(gid, team)].append(item)
                        counts[f"reportedOut_{membership}"] += 1
                        # Retained for coverage/audit; classificationCounts
                        # counts each eligible report row exactly once under
                        # 'reportedOut' and membershipCounts separates unknown
                        # membership.
                elif status is not None and status_fold in {
                        "available", "probable", "questionable", "doubtful"}:
                    if earlier_out:
                        classification = "reportWithdrawn"
                        withdrawn_copy = {
                            **item, "priorOutTime": min(
                                _row_time(r).isoformat() for r in ordered
                                if str(r.get("status") or "").strip().casefold() == "out")}
                        if membership == "knownMember":
                            counts["reportWithdrawnKnownMember"] += 1
                            withdrawn_by_team[(gid, team)].append(withdrawn_copy)
                        else:
                            counts[f"reportWithdrawn_{membership}"] += 1
                    else:
                        classification = "reportedNotOut"
                        counts["reportedNotOut"] += 1
                elif status is None:
                    classification = "unknownStatus"
                    counts["unknownStatusAmbiguous"] += 1
                else:
                    classification = "unknownStatus"
                    counts["unknownStatusOther"] += 1
                classification_counts[classification] += 1
                item["classification"] = classification
                if classification == "reportWithdrawn":
                    withdrawn_copy["classification"] = classification
                    withdrawn_items.append(withdrawn_copy)
                # keep the latest item list searchable for team-membership audit
                item["_prior"] = prior

            # Team report was covered before the origin, but players with
            # known prior same-team membership and no report row are
            # explicitly 'notReported' (unknown availability, not Out and not
            # confirmed available).  This never enters Out feature counts.
            for pid in sorted(ever_team_players.get(team, ())):
                if pid in by_player:
                    continue
                prior = resolver(pid, origin, game["date"], gid)
                if prior and str(prior[-1].get("team")) == team:
                    classification_counts["notReported"] += 1
                    counts["notReportedKnownMembers"] += 1
                    not_reported_by_team[(gid, team)] += 1

        # Teams with no eligible rows before the origin have unknown report
        # coverage rather than a silent assumption that everyone is available.
        for team in team_ids_by_game.get(gid, ()):
            team = str(team)
            if (gid, team) not in covered_team_games:
                unknown_coverage_team_games.add((gid, team))

    counts["reportRowsAfterOrigin"] = report_rows_after_origin
    counts["reportRowsObservedAfterOrigin"] = report_rows_observed_after_origin
    counts["reportRowsDurableOriginEligible"] = report_rows_durable_origin
    counts["reportRowsLegacyReportTimeOnly"] = report_rows_legacy_time_only
    counts["reportRowsObservedTimeOnlyNotDurable"] = report_rows_observed_time_only
    counts["missingReportTimeRows"] = missing_report_time_rows
    counts["unknownIdentityReports"] = unknown_identity_reports
    counts["ambiguousSameTimeReports"] = ambiguous_reports
    eligible_report_rows = (report_rows_durable_origin + report_rows_legacy_time_only
                            + report_rows_observed_time_only)
    origin_evidence_authoritative = bool(
        eligible_report_rows > 0
        and report_rows_durable_origin == eligible_report_rows
        and report_rows_legacy_time_only == 0
        and report_rows_observed_time_only == 0)
    if eligible_report_rows == 0:
        report_provenance_mode = "no_origin_eligible_report_rows"
        report_coverage_blocker = (
            "No report rows were eligible before the fixed pregame origin "
            "(missing timing, published/observed after origin, or no report).")
    elif origin_evidence_authoritative:
        report_provenance_mode = "c08_durable_origin_report_editions"
        report_coverage_blocker = None
    elif report_rows_observed_time_only:
        report_provenance_mode = "observed_time_only_fallback_not_durable"
        report_coverage_blocker = (
            "Report rows carry observed timing without durable C08 edition "
            "identity; treated as legacy origin feature fallback and not "
            "authoritative report-edition evidence.")
    else:
        report_provenance_mode = "legacy_report_time_only_fallback"
        report_coverage_blocker = (
            "Legacy report rows carry report_time only without durable C08 "
            "edition identity/observedAt history; retained as the previously "
            "intended explanatory fallback and explicitly non-authoritative "
            "(main injury_report_editions count=0).")
    report_provenance = {
        "mode": report_provenance_mode,
        "originEvidenceAuthoritative": origin_evidence_authoritative,
        "durableOriginReportRows": report_rows_durable_origin,
        "observedTimeOnlyRows": report_rows_observed_time_only,
        "legacyReportTimeOnlyRows": report_rows_legacy_time_only,
        "observedAfterOriginRowsExcluded": report_rows_observed_after_origin,
        "publishedAfterOriginRowsExcluded": report_rows_after_origin,
        "missingReportTimeRows": missing_report_time_rows,
        "editionIds": sorted(report_edition_ids),
        "source": report_source,
        "blocker": report_coverage_blocker,
    }
    counts["teamGamesWithReportBeforeOrigin"] = len(covered_team_games)
    all_team_games = {(gid, team) for gid, teams in team_ids_by_game.items() for team in teams}
    counts["teamGamesInEvaluationFrame"] = len(all_team_games)
    counts["teamGamesWithoutReportBeforeOrigin"] = len(
        all_team_games - covered_team_games) if all_team_games else None
    counts["unknownSourceCoverageTeamGames"] = (
        len(unknown_coverage_team_games) if all_team_games else None)

    # Screen known-member reported Out players using prior same-team rows
    # known by the origin and group high-usage cases without double counting.
    high_case_keys = set()
    for item in reported_out_items:
        gid, pid, team = item["game"], item["player"], item["team"]
        prior = item.get("_prior") or resolver(
            pid, _utc(item["origin"]), item["gameDate"], gid)
        prior_same_team = [
            r for r in prior
            if float(r.get("min", 0) or 0) > 0 and str(r.get("team")) == team
        ]
        screen = high_usage_screen(prior_same_team)
        counts["highUsageScreen_" + screen["reason"]] += 1
        item["screen"] = screen
        item["priorSameTeamAppearances"] = len(prior_same_team)
        clean_item = {k: v for k, v in item.items() if k != "_prior"}
        if screen["eligible"]:
            counts["pregameDesignatedAbsenceCases"] += 1
            high_cases.append(clean_item)
            high_by_team_game[(gid, team)].append(clean_item)
            high_case_keys.add((gid, team, pid))
        else:
            counts["reportedOutHighUsageRejected"] += 1
        item.pop("_prior", None)
    for item in withdrawn_items:
        item.pop("_prior", None)

    contexts = {}
    for (gid, team), absent_cases in sorted(high_by_team_game.items()):
        game = games[gid]
        all_out = reported_out_by_team[(gid, team)]
        reported_out_count = len(all_out)
        high_count = len(absent_cases)
        withdrawn_count = len(withdrawn_by_team.get((gid, team), ()))
        unknown_out_count = len(unknown_membership_reported_out_by_team.get((gid, team), ()))
        reason_counts = defaultdict(int)
        for item in absent_cases:
            reason_counts[str(item.get("reason"))] += 1
        contexts[(gid, team)] = {
            "game": gid, "team": team, "gameDate": str(game["date"]),
            "origin": _origin_for(game, cutoff_hours).isoformat(),
            "reportLatestTime": latest_team_times[(gid, team)].isoformat(),
            "reportedOutCount": reported_out_count,
            "highUsageAbsentCount": high_count,
            "otherReportedOutCount": reported_out_count - high_count,
            "unknownMembershipReportedOutCount": unknown_out_count,
            "allReportedOutForReportTeamCount": reported_out_count + unknown_out_count,
            "withdrawnCount": withdrawn_count,
            "notReportedKnownMemberCount": not_reported_by_team.get((gid, team), 0),
            "absentPlayers": sorted(x["player"] for x in absent_cases),
            "allReportedOutPlayers": sorted(x["player"] for x in all_out),
            "reasonCounts": dict(reason_counts),
            "reportCoverage": "teamReportCoveredBeforeOrigin",
        }
    counts["pregameDesignatedAbsenceGames"] = len({x["game"] for x in high_cases})
    counts["pregameDesignatedTeamGames"] = len(contexts)
    counts["multiHighUsageAbsentTeamGames"] = sum(
        1 for c in contexts.values() if c["highUsageAbsentCount"] > 1)
    counts["pregameDesignatedCases"] = len(high_cases)
    counts["coveredTeamGamesWithReportedOut"] = len(reported_out_by_team)
    counts["coveredTeamGamesWithoutKnownMemberReportedOut"] = (
        len(covered_team_games) - len(reported_out_by_team))

    for item in reported_out_items:
        item["highUsageDesignated"] = (
            item["game"], item["team"], item["player"]) in high_case_keys

    pregame_selection = {
        "completedGames": len(games),
        "gamesWithReportBeforeOrigin": counts.get("gamesWithReportBeforeOrigin", 0),
        "gamesWithoutReportBeforeOrigin": counts.get("gamesWithoutReportBeforeOrigin", 0),
        "teamGamesWithReportBeforeOrigin": counts.get("teamGamesWithReportBeforeOrigin", 0),
        "teamGamesWithoutReportBeforeOrigin": counts.get("teamGamesWithoutReportBeforeOrigin"),
        "teamGamesInEvaluationFrame": counts.get("teamGamesInEvaluationFrame", 0),
        "unknownSourceCoverageTeamGames": counts.get("unknownSourceCoverageTeamGames"),
        "coveredTeamGamesWithReportedOut": counts.get("coveredTeamGamesWithReportedOut", 0),
        "coveredTeamGamesWithoutKnownMemberReportedOut": counts.get(
            "coveredTeamGamesWithoutKnownMemberReportedOut", 0),
        "reportRowsForCompletedGames": counts.get("reportRowsForCompletedGames", 0),
        "reportRowsEligibleBeforeOrigin": counts.get("reportRowsEligibleBeforeOrigin", 0),
        "reportRowsAfterOrigin": counts.get("reportRowsAfterOrigin", 0),
        "reportRowsObservedAfterOrigin": counts.get(
            "reportRowsObservedAfterOrigin", 0),
        "reportRowsDurableOriginEligible": counts.get(
            "reportRowsDurableOriginEligible", 0),
        "reportRowsLegacyReportTimeOnly": counts.get(
            "reportRowsLegacyReportTimeOnly", 0),
        "reportRowsObservedTimeOnlyNotDurable": counts.get(
            "reportRowsObservedTimeOnlyNotDurable", 0),
        "originReportEvidenceAuthoritative": origin_evidence_authoritative,
        "reportProvenanceMode": report_provenance_mode,
        "missingReportTimeRows": counts.get("missingReportTimeRows", 0),
        "unknownIdentityReports": counts.get("unknownIdentityReports", 0),
        "eligibleRowsWithoutIdentity": counts.get("eligibleRowsWithoutIdentity", 0),
        "eligibleRowsTeamNotInGame": counts.get("eligibleRowsTeamNotInGame", 0),
        "ambiguousSameTimeReports": counts.get("ambiguousSameTimeReports", 0),
        "reportedOutDesignationsAllMemberships": len(reported_out_items) + sum(
            v for k, v in counts.items() if k.startswith("reportedOut_")),
        "reportedOutKnownMembers": counts.get("reportedOutKnownMember", 0),
        "reportedOutNoPriorHistory": counts.get("reportedOut_noPriorHistory", 0),
        "reportedOutTeamMismatch": counts.get("reportedOut_teamMismatch", 0),
        "reportWithdrawnCount": len(withdrawn_items),
        "reportWithdrawnKnownMembers": counts.get("reportWithdrawnKnownMember", 0),
        "reportedNotOut": counts.get("reportedNotOut", 0),
        "notReportedKnownMembers": counts.get("notReportedKnownMembers", 0),
        "unknownStatus": counts.get("unknownStatusAmbiguous", 0) + counts.get("unknownStatusOther", 0),
        "highUsageScreenReasons": {
            key.split("highUsageScreen_", 1)[1]: value
            for key, value in counts.items() if key.startswith("highUsageScreen_")
        },
        "pregameDesignatedAbsenceCases": len(high_cases),
        "pregameDesignatedAbsenceGames": counts.get("pregameDesignatedAbsenceGames", 0),
        "pregameDesignatedTeamGames": len(contexts),
        "multiHighUsageAbsentTeamGames": counts.get("multiHighUsageAbsentTeamGames", 0),
        "candidateCohortDefinition": (
            "reported Out at fixed pre-tip origin + known prior team membership + "
            "predeclared high-usage screen; no target DNP or final starter filter"),
    }
    return {
        "completedGames": len(games),
        "gamesWithReportBeforeOrigin": counts.get("gamesWithReportBeforeOrigin", 0),
        "gamesWithoutReportBeforeOrigin": counts.get("gamesWithoutReportBeforeOrigin", 0),
        "outDesignations": len(reported_out_items) + sum(
            v for k, v in counts.items() if k.startswith("reportedOut_")),
        "reportedOutDesignations": reported_out_items,
        "withdrawnCases": withdrawn_items,
        "latestStatusCounts": dict(status_counts),
        "classificationCounts": dict(classification_counts),
        "membershipCounts": dict(membership_counts),
        "screenReasons": pregame_selection["highUsageScreenReasons"],
        "teamGamesWithReportBeforeOrigin": len(covered_team_games),
        "coveredTeamGameKeys": sorted(
            f"{gid}:{team}" for gid, team in covered_team_games),
        "unknownSourceCoverageTeamGames": sorted(
            f"{gid}:{team}" for gid, team in unknown_coverage_team_games),
        "teamGamesInEvaluationFrame": counts.get("teamGamesInEvaluationFrame", 0),
        "pregameSelection": pregame_selection,
        "counts": dict(counts),
        "highUsageCases": high_cases,
        "contexts": contexts,
        "games": {gid: {"id": gid, "date": str(g["date"]), "tipoff": g.get("tipoff"),
                        "home": g.get("home"), "away": g.get("away")}
                  for gid, g in games.items()},
        "scheduleMeta": schedule_meta,
        "originRule": ABSENCE_PILOT["pregameOriginRule"],
        "reportSource": report_source,
        "reportProvenance": report_provenance,
        "reportCoverageBlocker": report_coverage_blocker,
        "historyProvenance": {
            "appearanceVersionsAvailable": bool(store.get("appearanceVersions")),
            "historyProviderInjected": history_provider is not None,
            "pointInTimeRule": "rows known at origin via appearance_revisions/current known_from; "
                               "later corrections and target outcomes excluded",
        },
    }


def _pregame_fingerprint_payload(pregame):
    selection = {
        key: value for key, value in pregame["pregameSelection"].items()
        if key not in {"reportRowsForCompletedGames", "reportRowsAfterOrigin",
                       "missingReportTimeRows"}}
    return {
        "selection": selection,
        "games": [
            {"id": gid, **{k: game.get(k) for k in (
                "date", "tipoff", "home", "away")}}
            for gid, game in sorted((pregame.get("games") or {}).items())
        ],
        "coveredTeamGameKeys": pregame.get("coveredTeamGameKeys", []),
        "unknownSourceCoverageTeamGames": pregame.get(
            "unknownSourceCoverageTeamGames", []),
        "designations": [
            {k: item.get(k) for k in (
                "game", "player", "team", "gameDate", "origin", "reportTime",
                "latestStatus", "membership", "classification",
                "highUsageDesignated", "priorSameTeamAppearances", "screen")}
            for item in sorted(pregame.get("reportedOutDesignations", []),
                               key=lambda x: (x["game"], x["team"], x["player"]))
        ],
        "contexts": [
            {"key": list(key), **{k: v for k, v in ctx.items()}}
            for key, ctx in sorted(pregame["contexts"].items())
        ],
        "cases": [
            {k: case.get(k) for k in (
                "game", "player", "team", "gameDate", "origin", "reportTime",
                "reason", "detail", "latestStatus", "membership", "classification",
                "screen", "priorSameTeamAppearances")}
            for case in sorted(pregame["highUsageCases"],
                               key=lambda x: (x["game"], x["team"], x["player"]))
        ],
        "withdrawn": [
            {k: item.get(k) for k in (
                "game", "player", "team", "gameDate", "origin", "reportTime",
                "latestStatus", "membership", "classification", "priorOutTime")}
            for item in sorted(pregame["withdrawnCases"],
                               key=lambda x: (x["game"], x["team"], x["player"]))
        ],
        "latestStatusCounts": pregame["latestStatusCounts"],
        "classificationCounts": pregame["classificationCounts"],
        "membershipCounts": pregame["membershipCounts"],
    }


def pregame_fingerprint(pregame):
    """Deterministic digest of all pregame cohort/selection artifacts."""
    payload = _pregame_fingerprint_payload(pregame)
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _artifact_fingerprint_payload(artifact_result):
    return [
        {
            "contextKey": list(row["contextKey"]),
            "game": row["game"], "team": row["team"], "date": row["date"],
            "playerId": row["playerId"], "origin": row["origin"],
            "seed": row["baselineSeed"],
            "features": row["features"],
            "featureVector": row["featureVector"],
            "lines": row["lines"],
            "priorPlayedCount": row["priorPlayedCount"],
            "priorRows": [
                {k: r.get(k) for k in (
                    "game", "date", "player", "team", "min", "fga", "fta", "ast",
                    "starter", "status")}
                for r in row["priorRowsBefore"]
            ],
        }
        for row in sorted(artifact_result.get("artifacts", []),
                          key=lambda x: (x["game"], x["team"], x["playerId"]))
    ]


def artifact_fingerprint(artifact_result):
    """Deterministic digest of pregame features, seeds and paired baseline draws."""
    payload = _artifact_fingerprint_payload(artifact_result)
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _default_baseline_lines(prior_rows, target, team, draws, seed):
    profile = make_profile(prior_rows, team, _date(target["date"]))
    if profile is None:
        return None, None
    lines = samples(profile, seed, draws, mode="quarter", matchup=None,
                    historical_weight=0, count_stats=())
    return profile, lines


def _prediction_means(lines):
    minutes = float(np.median([float(line.get("min", 0) or 0) for line in lines]))
    usage = float(np.mean([_line_rates(line)[0] for line in lines]))
    assist = float(np.mean([_line_rates(line)[1] for line in lines]))
    return {"minutes": minutes, "usage": usage, "assist": assist}


def build_pregame_teammate_artifacts(store, pregame, *, draws=None,
                                     baseline_forecast=None, history_provider=None):
    """Construct recipient features and paired draws solely from pregame evidence.

    Recipient teammates are players whose latest prior team membership known
    by the origin is the context team, who have a prior played profile and were
    not reported Out at the origin.  Target-game outcomes, final starters and
    status rows are not consulted.  ``baseline_forecast`` is an optional Task 5
    handoff hook ``(prior_rows, target, team, draws, seed) -> (profile, lines)``
    for supplying the production-equivalent forecast at the same origin.
    """
    draws = int(draws or ABSENCE_PILOT["drawsPerForecast"])
    if draws <= 0:
        raise ValueError("draws must be positive")
    resolver = _history_resolver(store, history_provider)
    ever_team_players = _ever_team_players(store)

    artifacts = []
    skipped = defaultdict(int)
    contexts_with_artifacts = set()
    per_context_counts = defaultdict(int)
    for key in sorted(pregame["contexts"]):
        gid, team = key
        context = pregame["contexts"][key]
        origin = _utc(context["origin"])
        date_str = context["gameDate"]
        absent_set = set(context["allReportedOutPlayers"])
        # deterministic ordering of candidate recipients
        for pid in sorted(ever_team_players.get(team, ())):
            if pid in absent_set:
                skipped["reportedOutAbsent"] += 1
                continue
            prior = resolver(pid, origin, date_str, gid)
            if not prior:
                skipped["noPriorHistory"] += 1
                continue
            if str(prior[-1].get("team")) != team:
                skipped["currentTeamMismatch"] += 1
                continue
            prior_played = [r for r in prior if float(r.get("min", 0) or 0) > 0]
            if not prior_played:
                skipped["noPriorPlayed"] += 1
                continue
            target = {"game": gid, "date": date_str, "team": team}
            seed = _seed_for(
                f"absence-pregame:{pid}:{gid}:{ABSENCE_PILOT['version']}")
            if baseline_forecast is None:
                profile, lines = _default_baseline_lines(
                    prior, target, team, draws, seed)
            else:
                built = baseline_forecast(prior, target, team, draws, seed)
                if isinstance(built, tuple) and len(built) == 2:
                    profile, lines = built
                else:
                    profile, lines = (built, built) if built is not None else (None, None)
            if profile is None or lines is None or not list(lines):
                skipped["noBaselineProfile"] += 1
                continue
            lines = list(lines)
            last_starter = 0.0
            last_starter_known = False
            latest_played = prior_played[-1]
            if isinstance(latest_played.get("starter"), bool):
                last_starter = 1.0 if latest_played["starter"] else 0.0
                last_starter_known = True
            prediction = _prediction_means(lines)
            features = {
                "baselineMinutes": prediction["minutes"],
                "baselineUsage": prediction["usage"],
                "baselineAssist": prediction["assist"],
                "lastStarter": last_starter,
                "lastStarterKnown": last_starter_known,
                "otherReportedOutCount": float(context["otherReportedOutCount"]),
                "highUsageAbsentCount": float(context["highUsageAbsentCount"]),
                "reportedOutCount": float(context["reportedOutCount"]),
            }
            row = {
                "contextKey": key,
                "game": gid, "team": team, "date": date_str,
                "playerId": pid,
                "origin": context["origin"],
                "target": target,
                "features": features,
                "featureVector": _vector_from_features(features),
                "lines": lines,
                "baselineSeed": seed,
                "priorRowsBefore": prior,
                "priorPlayedCount": len(prior_played),
                "lastStarterKnown": last_starter_known,
                "priorTeam": str(prior[-1].get("team")),
            }
            artifacts.append(row)
            contexts_with_artifacts.add(key)
            per_context_counts[key] += 1

    summary = {
        "pregameRecipientRows": len(artifacts),
        "pregameRecipientTeamGames": len(contexts_with_artifacts),
        "pregameDesignatedTeamGames": len(pregame["contexts"]),
        "contextsWithoutRecipientArtifacts": len(pregame["contexts"]) - len(contexts_with_artifacts),
        "multiHighUsageAbsentContextsWithArtifacts": sum(
            1 for key in contexts_with_artifacts
            if pregame["contexts"][key]["highUsageAbsentCount"] > 1),
        "skipped": dict(skipped),
        "lastStarterUnknownRows": sum(
            1 for row in artifacts if not row["lastStarterKnown"]),
        "drawsPerForecast": draws,
    }
    return {"artifacts": artifacts, "summary": summary, "perContextCounts": dict(per_context_counts)}


def _vector_from_features(features):
    return [float(features["baselineMinutes"]),
            float(features["baselineUsage"]),
            float(features["lastStarter"]),
            float(features.get("otherReportedOutCount",
                               features.get("otherAbsentCount", 0.0))),
            float(features.get("highUsageAbsentCount", 0.0))]


def _feature_vector(row):
    # [baseline minutes, baseline usage rate, last prior starter label,
    # other pregame reported-out teammates, high-usage reported-out teammates]
    return _vector_from_features(row["features"])


def _line_rates(line):
    minutes = float(line.get("min", 0) or 0)
    if minutes <= 0:
        return 0.0, 0.0
    usage = (float(line.get("fga", 0) or 0) + 0.44 * float(line.get("fta", 0) or 0)) / minutes
    assist = float(line.get("ast", 0) or 0) / minutes
    return usage, assist


def _line_metrics(lines, actual_row, scoring, thresholds, reference, *,
                  target_label=None, stat_targets=None):
    minutes = np.asarray([float(line.get("min", 0) or 0) for line in lines], dtype=float)
    usage_rates = np.asarray([_line_rates(line)[0] for line in lines], dtype=float)
    assist_rates = np.asarray([_line_rates(line)[1] for line in lines], dtype=float)
    fpts = np.sort(np.asarray([score(line, scoring) for line in lines], dtype=float))
    if target_label is None:
        known_from = None
        if isinstance(actual_row, dict):
            known_from = actual_row.get("known_from", actual_row.get("knownFrom"))
        target_label = replay_labels_adapter.classify_label(
            actual_row, as_of=(replay_labels_adapter.day_end(
                str(actual_row.get("date", ""))[:10] or "1970-01-01")).isoformat(),
            scoring_weights=scoring, game_id=actual_row.get("game"),
            player_id=actual_row.get("player"), date=actual_row.get("date"),
            known_from=known_from)
    if stat_targets is None:
        stat_targets = {
            stat: replay_labels_adapter.stat_target(
                target_label, actual_row, stat, cutoff=target_label.get("asOf"))
            for stat in ("min", "usage", "assistRate")
        }
    stat_authorities = {stat: item.get("authority") for stat, item in stat_targets.items()}
    stat_valid = {stat: bool(item.get("valid")) and bool(item.get("eligible"))
                  for stat, item in stat_targets.items()}
    actual_minutes = (float(stat_targets["min"]["value"])
                      if stat_valid.get("min") and stat_targets["min"].get("value") is not None
                      else None)
    actual_usage = (float(stat_targets["usage"]["value"])
                    if stat_valid.get("usage") and stat_targets["usage"].get("value") is not None
                    else None)
    actual_assist = (float(stat_targets["assistRate"]["value"])
                     if stat_valid.get("assistRate")
                     and stat_targets["assistRate"].get("value") is not None
                     else None)
    authoritative_fpts = bool(target_label.get("authoritative")) and \
        target_label.get("authoritativeFpts") is not None
    actual_fpts = float(target_label["authoritativeFpts"]) if authoritative_fpts else None
    q10, q25, q50, q75, q90 = np.quantile(fpts, [.10, .25, .50, .75, .90])
    beat = None
    if actual_fpts is not None:
        beat = {float(th): float((float((fpts > th).mean()) - float(actual_fpts > th)) ** 2)
                for th in thresholds}
    result = {
        "minutesMedianMae": (float(abs(float(np.median(minutes)) - actual_minutes))
                             if actual_minutes is not None else None),
        "usageRateMae": (float(abs(float(usage_rates.mean()) - actual_usage))
                         if actual_usage is not None else None),
        "assistRateMae": (float(abs(float(assist_rates.mean()) - actual_assist))
                          if actual_assist is not None else None),
        "fptsCrps": _crps(fpts, actual_fpts) if actual_fpts is not None else None,
        "fptsMedianMae": (float(abs(q50 - actual_fpts))
                          if actual_fpts is not None else None),
        "coverage50": (float(q25 <= actual_fpts <= q75)
                       if actual_fpts is not None else None),
        "coverage80": (float(q10 <= actual_fpts <= q90)
                       if actual_fpts is not None else None),
        "width80": float(q90 - q10),
        "meanStrictBeatBrier": (float(np.mean(list(beat.values())))
                                if beat is not None else None),
        "referenceStrictBeatBrier": (beat[float(reference)]
                                     if beat is not None else None),
        "beatBrier": beat,
        "predictedReferenceBeatProbability": float((fpts > reference).mean()),
        "actualBeatReference": (float(actual_fpts > reference)
                                if actual_fpts is not None else None),
        "nDraws": len(fpts),
        "fptsAuthoritative": authoritative_fpts,
        "fptsUnavailableReason": (None if authoritative_fpts else
                                  (target_label.get("reason")
                                   or target_label.get("labelStatus"))),
        "targetLabelStatus": target_label.get("labelStatus"),
        "targetLabelReason": target_label.get("reason"),
        "statTargetAuthorities": stat_authorities,
        "diagnosticFpts": target_label.get("diagnosticFpts"),
        "computedFpts": target_label.get("computedFpts"),
    }
    return result


def _baseline_prediction_record(lines, actual_row, scoring, *,
                                target_label=None, stat_targets=None):
    prediction = _prediction_means(lines)
    if stat_targets is None:
        if target_label is None:
            known_from = (actual_row.get("known_from", actual_row.get("knownFrom"))
                          if isinstance(actual_row, dict) else None)
            target_label = replay_labels_adapter.classify_label(
                actual_row, as_of=(replay_labels_adapter.day_end(
                    str(actual_row.get("date", ""))[:10] or "1970-01-01")).isoformat(),
                scoring_weights=scoring,
                game_id=actual_row.get("game") if isinstance(actual_row, dict) else None,
                player_id=actual_row.get("player") if isinstance(actual_row, dict) else None,
                date=actual_row.get("date") if isinstance(actual_row, dict) else None,
                known_from=known_from)
        stat_targets = {
            stat: replay_labels_adapter.stat_target(
                target_label, actual_row, stat, cutoff=target_label.get("asOf"))
            for stat in ("min", "usage", "assistRate")
        }
    def valid_value(stat):
        item = stat_targets.get(stat) or {}
        if item.get("valid") and item.get("eligible") and item.get("value") is not None:
            return float(item["value"])
        return None
    actual_minutes = valid_value("min")
    actual_usage = valid_value("usage")
    actual_assist = valid_value("assistRate")
    return {
        "minutes": prediction["minutes"],
        "usage": prediction["usage"],
        "assist": prediction["assist"],
        "deltaMinutes": (actual_minutes - prediction["minutes"]
                         if actual_minutes is not None else None),
        "deltaUsage": (actual_usage - prediction["usage"]
                       if actual_usage is not None else None),
        "deltaAssist": (actual_assist - prediction["assist"]
                        if actual_assist is not None else None),
        "statTargetValid": {
            "min": actual_minutes is not None,
            "usage": actual_usage is not None,
            "assistRate": actual_assist is not None,
        },
    }


def _finite_delta(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def adjust_absence_line(line, delta_minutes, delta_usage_rate, delta_assist_rate, *,
                        minutes_cap=None):
    """Apply shrunk pooled teammate deltas to one sampled line safely.

    Minutes stay within plausible bounds, usage/assist rates are bounded, and
    shooting/count identities remain valid for canonical scoring (including
    Sleeper bonuses). Negative minutes, non-finite deltas, or
    negative/implausibly large count volumes are never allocated.
    """
    result = dict(line)
    d_min = _finite_delta(delta_minutes)
    d_usage = _finite_delta(delta_usage_rate)
    d_assist = _finite_delta(delta_assist_rate)
    old_min = float(line.get("min", 0) or 0)
    new_min = max(MIN_ADJUSTED_MINUTES, old_min + d_min)
    if old_min <= MAX_ADJUSTED_MINUTES:
        new_min = min(new_min, MAX_ADJUSTED_MINUTES)
    else:
        new_min = min(new_min, old_min)
    if minutes_cap is not None:
        new_min = min(new_min, max(MIN_ADJUSTED_MINUTES, float(minutes_cap)))
    old_fga = max(0.0, float(line.get("fga", 0) or 0))
    old_fg3a = min(old_fga, max(0.0, float(line.get("fg3a", 0) or 0)))
    old_fta = max(0.0, float(line.get("fta", 0) or 0))
    old_ast = max(0.0, float(line.get("ast", 0) or 0))
    old_attempts = old_fga + 0.44 * old_fta
    if old_min > 0:
        old_usage_rate = old_attempts / old_min
        old_assist_rate = old_ast / old_min
    else:
        old_usage_rate = 0.0
        old_assist_rate = 0.0
    new_usage_rate = min(MAX_ADJUSTED_USAGE_RATE,
                         max(0.0, old_usage_rate + d_usage))
    target_attempts = new_usage_rate * new_min
    factor = (target_attempts / old_attempts) if old_attempts > 0 else 1.0
    new_fga = min(MAX_ADJUSTED_COUNTS["fga"],
                  max(0, int(round(old_fga * factor))))
    new_fta = min(MAX_ADJUSTED_COUNTS["fta"],
                  max(0, int(round(old_fta * factor))))
    new_fg3a = min(new_fga, MAX_ADJUSTED_COUNTS["fg3a"],
                   max(0, int(round(old_fg3a * factor))))
    # Keep each component's observed make rate while updating volume.
    fg_pct = min(1.0, (max(0.0, float(line.get("fgm", 0) or 0)) / old_fga)
                 if old_fga > 0 else 0.0)
    fg3_pct = min(1.0, (max(0.0, float(line.get("fg3m", 0) or 0)) / old_fg3a)
                  if old_fg3a > 0 else 0.0)
    ft_pct = min(1.0, (max(0.0, float(line.get("ftm", 0) or 0)) / old_fta)
                 if old_fta > 0 else 0.0)
    new_fgm = min(new_fga, max(0, int(round(new_fga * fg_pct))))
    new_fg3m = min(new_fga, new_fgm, new_fg3a,
                   max(0, int(round(new_fg3a * fg3_pct))))
    new_ftm = min(new_fta, max(0, int(round(new_fta * ft_pct))))
    new_pts = 2 * (new_fgm - new_fg3m) + 3 * new_fg3m + new_ftm
    new_assist_rate = min(MAX_ADJUSTED_ASSIST_RATE,
                          max(0.0, old_assist_rate + d_assist))
    new_ast = min(MAX_ADJUSTED_COUNTS["ast"],
                  max(0, int(round(new_assist_rate * new_min))))
    ratio = (new_min / old_min) if old_min > 0 else 1.0

    def scaled_count(stat):
        raw = max(0.0, float(line.get(stat, 0) or 0))
        value = max(0, int(round(raw * ratio)))
        return min(MAX_ADJUSTED_COUNTS[stat], value)

    result.update({
        "min": round(float(new_min), 2),
        "fgm": int(new_fgm), "fga": int(new_fga),
        "fg3m": int(new_fg3m), "fg3a": int(new_fg3a),
        "ftm": int(new_ftm), "fta": int(new_fta),
        "pts": int(new_pts),
        "ast": int(new_ast),
        "oreb": scaled_count("oreb"), "dreb": scaled_count("dreb"),
        "stl": scaled_count("stl"), "blk": scaled_count("blk"),
        "tov": scaled_count("tov"), "pf": scaled_count("pf"),
        "tf": scaled_count("tf"), "ff": scaled_count("ff"),
    })
    return result


def _fit_ridge(train_rows, target_key, alpha=None):
    alpha = float(ABSENCE_PILOT["ridgeAlpha"] if alpha is None else alpha)
    if not train_rows:
        return None
    X = np.asarray([_feature_vector(row) for row in train_rows], dtype=float)
    y = np.asarray([row["prediction"][target_key] for row in train_rows], dtype=float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    Z = np.column_stack([np.ones(len(X)), (X - mean) / scale])
    penalty = np.eye(Z.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(Z.T @ Z + penalty, Z.T @ y)
    return {"mean": mean, "scale": scale, "coef": coef, "target": target_key,
            "n": len(train_rows), "alpha": alpha}


def _ridge_predict(model, rows):
    if model is None:
        return np.zeros(len(rows), dtype=float)
    X = np.asarray([_feature_vector(row) for row in rows], dtype=float)
    Z = np.column_stack([np.ones(len(X)), (X - model["mean"]) / model["scale"]])
    return Z @ model["coef"]


def _fit_models(records, alpha=None):
    return {
        "deltaMinutes": _fit_ridge(records, "deltaMinutes", alpha),
        "deltaUsage": _fit_ridge(records, "deltaUsage", alpha),
        "deltaAssist": _fit_ridge(records, "deltaAssist", alpha),
    }


def frozen_thresholds(histories, scoring, start, reference=22.0,
                      quantiles_tuple=(.50, .75, .85, .90), *, cutoff=None,
                      source=None, sample_limit=20):
    cutoff = cutoff or _day_start(start).isoformat()
    return replay_labels_adapter.frozen_threshold_labels(
        histories, scoring, cutoff, reference=reference,
        quantiles=quantiles_tuple, source=source,
        sample_limit=sample_limit, case_id_prefix="absence-threshold")


def _valid_metric(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _aggregate_metrics(metric_rows, field_names):
    if not metric_rows:
        return {"n": 0}
    result = {"n": len(metric_rows), "metricCounts": {}}
    for field in field_names:
        values = [float(r[field]) for r in metric_rows
                  if field in r and _valid_metric(r[field])]
        result["metricCounts"][field] = len(values)
        result[field] = round(float(np.mean(values)), 5) if values else None
    return result


def _as_bool(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no", ""}:
            return False
        return None
    try:
        return bool(value)
    except (TypeError, ValueError):
        return None


def verify_absence_cases(store, pregame, *, archive_season=None, archive_dir=None,
                         verification_provider=None):
    """Postgame-only verification of pregame-designated reported Out cases.

    Joins ``player_game_status`` and local appearance outcomes solely to label
    cases and confirm/refute the reported absence. It never filters, reweights
    or modifies the pregame cohort/contexts returned by
    ``collect_pregame_absence_cases``.
    """
    archive_season = int(archive_season or ABSENCE_PILOT["archiveSeason"])
    archive_dir = Path(archive_dir) if archive_dir is not None else None
    games = pregame.get("games") or {}
    game_ids = {str(gid) for gid in games}
    status_rows_by_game = defaultdict(list)
    if verification_provider is not None:
        verification_source = "injected_verification_provider"
        for gid, game in sorted(games.items()):
            for row in verification_provider(game) or ():
                item = dict(row)
                item_gid = str(item.get("game_id") or gid)
                if item_gid in game_ids:
                    status_rows_by_game[item_gid].append(item)
    else:
        verification_source = "archive_player_game_status"
        with sources.archive_files(archive_season, archive_dir) as paths:
            if "player_game_status" not in paths:
                raise ValueError("Player game status archive table is unavailable")
            for row in _iter_parquet(paths["player_game_status"]):
                gid = str(row.get("game_id"))
                if gid in game_ids:
                    status_rows_by_game[gid].append(row)

    status_lookup = {}
    ambiguous_status = set()
    starter_members = defaultdict(set)
    status_row_count = 0
    teams_with_status = set()
    for gid, rows in status_rows_by_game.items():
        by_player = defaultdict(list)
        for row in rows:
            status_row_count += 1
            team = str(row.get("team_id") or "")
            if team:
                teams_with_status.add((gid, team))
            pid = str(row.get("player_id") or "")
            if not pid:
                continue
            by_player[pid].append(row)
        for pid, p_rows in by_player.items():
            signatures = {
                (str(r.get("team_id") or ""), _as_bool(r.get("played")),
                 _as_bool(r.get("in_box_score")), _as_bool(r.get("starter")))
                for r in p_rows}
            if len(signatures) > 1:
                ambiguous_status.add((gid, pid))
                continue
            ordered = sorted(p_rows, key=lambda r: (
                str(r.get("status") or ""), str(r.get("reason") or ""),
                str(r.get("comment") or "")))
            row = ordered[-1]
            status_lookup[(gid, pid)] = row
            team = str(row.get("team_id") or "")
            if (team and _as_bool(row.get("starter")) is True
                    and _as_bool(row.get("in_box_score")) is True):
                starter_members[(gid, team)].add(pid)

    local_index = store.get("appearanceIndex") or {}
    local_outcome_team_mismatch_global = None

    def team_starter_ids(gid, team):
        return sorted(starter_members.get((gid, team), set()))

    def verify_item(item):
        gid = str(item["game"])
        pid = str(item["player"])
        team = str(item["team"])
        local = local_index.get((gid, pid))
        starter_ids = team_starter_ids(gid, team)
        team_has_five = len(starter_ids) == 5
        status = status_lookup.get((gid, pid))
        if (gid, pid) in ambiguous_status:
            verification = "ambiguousStatus"
            status = None
        elif status is None:
            verification = "missingStatus"
        elif str(status.get("team_id") or "") != team:
            verification = "teamMismatch"
        else:
            played = _as_bool(status.get("played"))
            in_box = _as_bool(status.get("in_box_score"))
            if played is True:
                if local is not None and str(local.get("team") or "") != team:
                    verification = "localOutcomeTeamMismatch"
                elif (local is not None
                      and float(local.get("min", 0) or 0) <= 0):
                    verification = "statusOutcomeContradiction"
                else:
                    verification = "reportedOutAppeared"
            elif played is False and in_box is True:
                if local is None:
                    verification = "missingLocalAppearanceOutcome"
                elif str(local.get("team") or "") != team:
                    verification = "localOutcomeTeamMismatch"
                elif float(local.get("min", 0) or 0) > 0:
                    verification = "statusOutcomeContradiction"
                else:
                    verification = "verifiedDnp"
            elif played is False:
                verification = "dnpNotInBoxScore"
            else:
                verification = "unknownPlayedStatus"
        local_minutes = None
        if local is not None and local.get("min") is not None:
            local_minutes = float(local.get("min", 0) or 0)
        return {
            "game": gid, "player": pid, "team": team,
            "gameDate": item.get("gameDate"), "origin": item.get("origin"),
            "reportTime": item.get("reportTime"),
            "reason": item.get("reason"), "detail": item.get("detail"),
            "latestStatus": item.get("latestStatus"),
            "membership": item.get("membership"),
            "classification": item.get("classification"),
            "highUsageDesignated": bool(item.get("highUsageDesignated")),
            "screen": item.get("screen"),
            "verification": verification,
            "verifiedDnp": verification == "verifiedDnp",
            "reportedOutAppeared": verification == "reportedOutAppeared",
            "localOutcomePresent": local is not None,
            "localOutcomeTeam": (str(local.get("team")) if local is not None
                                 and local.get("team") is not None else None),
            "localMinutes": local_minutes,
            "statusTeam": (str(status.get("team_id")) if status is not None
                           and status.get("team_id") is not None else None),
            "statusPlayed": (_as_bool(status.get("played"))
                             if status is not None else None),
            "statusInBoxScore": (_as_bool(status.get("in_box_score"))
                                 if status is not None else None),
            "statusStarter": (_as_bool(status.get("starter"))
                              if status is not None else None),
            "statusLabel": (status.get("status") if status is not None else None),
            "teamVerifiedStarters": len(starter_ids),
            "teamVerifiedStarterIds": starter_ids,
            "teamHasFiveStarters": team_has_five,
            "verifiedDnpAndFiveStarters": (
                verification == "verifiedDnp" and team_has_five),
        }

    high_cases = list(pregame.get("highUsageCases") or [])
    high_keys = {(str(x["game"]), str(x["team"]), str(x["player"]))
                 for x in high_cases}
    designations = list(pregame.get("reportedOutDesignations") or [])
    if not designations:
        designations = high_cases
    verification_records = []
    seen = set()
    for item in designations:
        rec = verify_item(item)
        rec["highUsageDesignated"] = bool(
            rec["highUsageDesignated"]
            or (rec["game"], rec["team"], rec["player"]) in high_keys)
        verification_records.append(rec)
        seen.add((rec["game"], rec["team"], rec["player"]))
    for item in high_cases:
        key = (str(item["game"]), str(item["team"]), str(item["player"]))
        if key not in seen:
            rec = verify_item(item)
            rec["highUsageDesignated"] = True
            verification_records.append(rec)
            seen.add(key)
    verification_records.sort(key=lambda r: (r["game"], r["team"], r["player"]))
    verification_by_key = {
        (r["game"], r["team"], r["player"]): r for r in verification_records}
    high_records = [r for r in verification_records if r["highUsageDesignated"]]

    team_ids = _team_ids_by_game(store, game_ids, games)
    all_team_games = {(gid, str(team)) for gid, teams in team_ids.items()
                      for team in teams}
    universe_team_games = all_team_games or {
        (gid, team) for (gid, _pid), row in status_lookup.items()
        if str(row.get("team_id") or "")
        for team in [str(row.get("team_id"))]}

    contexts = {}
    for key, ctx in (pregame.get("contexts") or {}).items():
        gid, team = str(key[0]), str(key[1])
        starter_ids = team_starter_ids(gid, team)
        team_has_five = len(starter_ids) == 5
        ctx_cases = [x for x in high_cases
                     if str(x["game"]) == gid and str(x["team"]) == team]
        ctx_keys = [(str(x["game"]), str(x["team"]), str(x["player"]))
                    for x in ctx_cases]
        ctx_records = [verification_by_key[k] for k in ctx_keys
                       if k in verification_by_key]
        counts = defaultdict(int)
        for rec in ctx_records:
            counts[rec["verification"]] += 1
        verified_count = counts.get("verifiedDnp", 0)
        appeared_count = counts.get("reportedOutAppeared", 0)
        all_ctx_records = [r for r in verification_records
                           if r["game"] == gid and r["team"] == team]
        all_ctx_counts = defaultdict(int)
        for rec in all_ctx_records:
            all_ctx_counts[rec["verification"]] += 1
        any_appeared_count = all_ctx_counts.get("reportedOutAppeared", 0)
        all_verified = bool(ctx_records and len(ctx_records) == len(ctx_cases)
                            and verified_count == len(ctx_cases))
        contexts[key] = {
            "game": gid, "team": team,
            "gameDate": ctx.get("gameDate"), "origin": ctx.get("origin"),
            "highUsageAbsentCount": ctx.get("highUsageAbsentCount"),
            "teamHasAnyStatusRows": (gid, team) in teams_with_status,
            "teamStatusCoverage": (
                "statusRowsPresent" if (gid, team) in teams_with_status
                else "missingStatusCoverage"),
            "teamVerifiedStarters": len(starter_ids),
            "teamVerifiedStarterIds": starter_ids,
            "teamHasFiveStarters": team_has_five,
            "highUsageCaseVerificationCounts": dict(sorted(counts.items())),
            "allReportedOutVerificationCounts": dict(sorted(all_ctx_counts.items())),
            "verifiedDnpCount": verified_count,
            "reportedOutAppearedCount": appeared_count,
            "anyReportedOutAppearedCount": any_appeared_count,
            "allHighUsageCasesVerifiedDnp": all_verified,
            # Primary verified-DNP subset follows the predeclared gate text:
            # at least one pregame-designated high-usage absence verified DNP
            # and five verified final starters.  The strict all-designated
            # subset is reported separately and never substituted silently.
            "verifiedDnpConfirmed": bool(team_has_five and verified_count > 0),
            "verifiedDnpConfirmedAny": bool(team_has_five and verified_count > 0),
            "verifiedDnpConfirmedAll": bool(team_has_five and all_verified),
            "highUsageReportedOutAppeared": bool(appeared_count > 0),
            "reportedOutAppeared": bool(any_appeared_count > 0),
            "caseVerification": [
                {k: rec.get(k) for k in (
                    "game", "player", "team", "verification", "statusPlayed",
                    "statusInBoxScore", "statusStarter", "statusLabel",
                    "localOutcomePresent", "localMinutes",
                    "verifiedDnpAndFiveStarters")}
                for rec in ctx_records
            ],
        }

    all_verification_counts = defaultdict(int)
    for rec in verification_records:
        all_verification_counts[rec["verification"]] += 1
    high_verification_counts = defaultdict(int)
    for rec in high_records:
        high_verification_counts[rec["verification"]] += 1
    pregame_out_keys = {
        (str(item["game"]), str(item["team"]), str(item["player"]))
        for item in [*(pregame.get("reportedOutDesignations") or []),
                     *high_cases]
    }
    postgame_dnp_keys = set()
    for (gid, pid), status_row in status_lookup.items():
        if (gid, pid) in ambiguous_status:
            continue
        if (_as_bool(status_row.get("played")) is False
                and _as_bool(status_row.get("in_box_score")) is True):
            team = str(status_row.get("team_id") or "")
            if team:
                postgame_dnp_keys.add((str(gid), team, str(pid)))
    postgame_only_dnp_keys = sorted(postgame_dnp_keys - pregame_out_keys)
    team_games_with_five = sum(
        1 for team_game in universe_team_games
        if len(starter_members.get(team_game, set())) == 5)
    summary = {
        "verificationSource": verification_source,
        "verificationTiming": "postgame_status_and_local_outcome_only_not_pregame_feature",
        "pregameReportedOutDesignationKeys": len(pregame_out_keys),
        "postgameStatusDnpPlayers": len(postgame_dnp_keys),
        "postgameOnlyDnpPlayersNotReportedOutBeforeOrigin": len(
            postgame_only_dnp_keys),
        "postgameOnlyDnpPlayerSamples": [
            {"game": gid, "team": team, "player": pid}
            for gid, team, pid in postgame_only_dnp_keys[:20]],
        "pregameKnownReportedOutVerifiedDnpCases": sum(
            1 for rec in verification_records
            if rec["verification"] == "verifiedDnp"),
        "gamesInFrame": len(games),
        "statusRowsForFrame": status_row_count,
        "teamGamesInEvaluationFrame": len(universe_team_games),
        "teamGamesWithAnyStatusRows": len(teams_with_status),
        "teamGamesMissingStatusCoverage": (
            len(universe_team_games - teams_with_status)
            if universe_team_games else None),
        "ambiguousStatusPlayers": len(ambiguous_status),
        "teamGamesWithFiveVerifiedStarters": team_games_with_five,
        "reportedOutKnownMemberDesignations": len(verification_records),
        "allReportedOutVerificationCounts": dict(sorted(all_verification_counts.items())),
        "highUsageDesignatedCases": len(high_records),
        "highUsageVerificationCounts": dict(sorted(high_verification_counts.items())),
        "highUsageVerifiedDnpCases": high_verification_counts.get("verifiedDnp", 0),
        "highUsageVerifiedDnpAndFiveStartersCases": sum(
            1 for r in high_records if r["verifiedDnpAndFiveStarters"]),
        "highUsageReportedOutAppearedFalsePositiveCases": (
            high_verification_counts.get("reportedOutAppeared", 0)),
        "pregameDesignatedContexts": len(contexts),
        "contextsWithVerifiedDnpConfirmedAnyHighUsage": sum(
            1 for c in contexts.values() if c["verifiedDnpConfirmedAny"]),
        "contextsWithVerifiedDnpConfirmedAllHighUsage": sum(
            1 for c in contexts.values() if c["verifiedDnpConfirmedAll"]),
        "contextsWithHighUsageReportedOutAppeared": sum(
            1 for c in contexts.values()
            if c["highUsageReportedOutAppeared"]),
        "contextsWithAnyReportedOutAppeared": sum(
            1 for c in contexts.values() if c["reportedOutAppeared"]),
        "contextsWithFiveVerifiedStarters": sum(
            1 for c in contexts.values() if c["teamHasFiveStarters"]),
        "contextsMissingStatusCoverage": sum(
            1 for key in contexts
            if universe_team_games and key not in teams_with_status),
    }
    return {
        "records": verification_records,
        "highUsageCases": high_records,
        "contexts": contexts,
        "summary": summary,
    }


def grade_absence_outcomes(store, pregame, artifacts, verification, *,
                           label_cutoff=None, db=None, source=None,
                           completion_check=None, completion_hook=None):
    """Postgame grading join for pregame artifact recipient rows.

    Keeps every pregame-designated context in the graded frame. Rows without a
    local outcome are reported as skipped gaps; teammate DNP rows are not
    scored as zero because forecasts are conditional on playing. Verification
    tags are added for reporting subsets only and never alter artifact rows.

    Target outcomes are resolved at the declared ``label_cutoff`` through the
    canonical C16/C09 label adapter: future/expired/corrupt/unknown targets are
    excluded with explicit reasons, provisional or legacy diagnostics remain
    visible in the diagnostic sample but never enter authoritative FPTS
    metrics, and individually verified minutes/usage/assist targets stay
    separate from full fantasy-score authority.
    """
    scoring = store["scoring"]
    appearance_index = store.get("appearanceIndex") or {}
    pregame_contexts = pregame.get("contexts") or {}
    verification_contexts = (verification or {}).get("contexts") or {}
    cutoff = label_cutoff or store.get("labelCutoff") or _default_label_cutoff(store)
    rows = []
    excluded_rows = []
    skipped = defaultdict(int)
    label_counts = defaultdict(int)
    reason_counts = defaultdict(int)
    postgame_only_dnp = 0
    for artifact in sorted(artifacts.get("artifacts", []),
                           key=lambda r: (r["game"], r["team"], r["playerId"])):
        gid, team, pid = (str(artifact["game"]), str(artifact["team"]),
                          str(artifact["playerId"]))
        actual_current = appearance_index.get((gid, pid))
        if actual_current is None:
            skipped["missingLocalAppearanceOutcome"] += 1
            continue
        date_str = str(artifact.get("date", ""))[:10]
        origin = artifact.get("origin")
        case_id = _canonical_case_id(origin, date_str, pid, gid)
        resolved = replay_labels_adapter.resolve_record_at(
            db=db, store=store if db is None else None, game_id=gid,
            player_id=pid, as_of=cutoff)
        label = replay_labels_adapter.resolve_target_label(
            db=db, store=store if db is None else None, game_id=gid,
            player_id=pid, as_of=cutoff, scoring_weights=scoring,
            date=date_str, origin=origin, case_id=case_id, source=source,
            completion_check=completion_check, completion_hook=completion_hook)
        actual = resolved.get("record") if resolved.get("record") is not None else actual_current
        status = label.get("labelStatus")
        label_counts[status] += 1
        resolution_status = resolved.get("resolutionStatus")
        if resolution_status in {
                "future_after_fit_cutoff", "unavailable_expired_revision",
                "unavailable_corrupt", "missing"}:
            reason_key = {
                "future_after_fit_cutoff": "targetKnownAfterCutoff",
                "unavailable_expired_revision": "targetRevisionExpired",
                "unavailable_corrupt": "targetUnavailableCorrupt",
                "missing": "targetMissingRevision",
            }[resolution_status]
            skipped[reason_key] += 1
            reason_counts[label.get("reason") or resolution_status] += 1
            excluded_rows.append({
                "caseId": case_id, "game": gid, "team": team,
                "playerId": pid, "date": date_str, "origin": origin,
                "reason": label.get("reason") or resolution_status,
                "resolutionStatus": resolution_status,
                "labelStatus": status,
                "labelRevisionId": label.get("labelRevisionId"),
                "labelAvailableAt": label.get("labelAvailableAt"),
            })
            continue
        if str(actual.get("team") or "") != team:
            skipped["outcomeTeamMismatch"] += 1
            continue
        verification_info = label.get("appearanceVerification") or {}
        nonplayed = bool(verification_info.get("verifiedDnp")) or \
            (verification_info.get("state") == "verified_dnp") or \
            float(actual.get("min", 0) or 0) <= 0
        if nonplayed:
            skipped["teammateDidNotPlay"] += 1
            postgame_only_dnp += 1
            reason_counts[label.get("reason") or "DOCUMENTED_NONAPPEARANCE_STATUS"] += 1
            excluded_rows.append({
                "caseId": case_id, "game": gid, "team": team,
                "playerId": pid, "date": date_str, "origin": origin,
                "reason": label.get("reason") or "DOCUMENTED_NONAPPEARANCE_STATUS",
                "resolutionStatus": resolution_status,
                "labelStatus": status,
                "postgameOnlyDnp": True,
                "labelRevisionId": label.get("labelRevisionId"),
            })
            continue
        stat_targets = {
            stat: replay_labels_adapter.stat_target(
                label, actual, stat, cutoff=cutoff)
            for stat in ("min", "usage", "assistRate")
        }
        prediction = _baseline_prediction_record(
            artifact["lines"], actual, scoring, target_label=label,
            stat_targets=stat_targets)
        ctx_info = verification_contexts.get(artifact["contextKey"], {})
        context = pregame_contexts.get(artifact["contextKey"], {})
        high_count = int(context.get("highUsageAbsentCount") or 0)
        verified_any = bool(ctx_info.get("verifiedDnpConfirmedAny"))
        appeared = bool(ctx_info.get("reportedOutAppeared"))
        row = dict(artifact)
        row.update({
            "actualRow": actual,
            "targetLabel": label,
            "statTargets": stat_targets,
            "authoritativeFptsEligible": bool(label.get("authoritative")),
            "diagnosticFpts": label.get("diagnosticFpts"),
            "prediction": prediction,
            "contextVerification": ctx_info,
            "verifiedDnpConfirmed": verified_any,
            "verifiedDnpConfirmedAny": verified_any,
            "verifiedDnpConfirmedAll": bool(
                ctx_info.get("verifiedDnpConfirmedAll")),
            "reportedOutAppeared": appeared,
            "highUsageReportedOutAppeared": bool(
                ctx_info.get("highUsageReportedOutAppeared")),
            "multiHighUsageAbsent": high_count > 1,
            "unverifiedCoverage": not verified_any and not appeared,
        })
        if not label.get("authoritative"):
            reason_counts[label.get("reason") or str(status)] += 1
        rows.append(row)
    tag_counts = {
        "verifiedDnpConfirmedAnyHighUsage": sum(
            1 for r in rows if r["verifiedDnpConfirmedAny"]),
        "verifiedDnpConfirmedAllHighUsage": sum(
            1 for r in rows if r["verifiedDnpConfirmedAll"]),
        "reportedOutAppeared": sum(1 for r in rows if r["reportedOutAppeared"]),
        "highUsageReportedOutAppeared": sum(
            1 for r in rows if r["highUsageReportedOutAppeared"]),
        "multiHighUsageAbsent": sum(1 for r in rows if r["multiHighUsageAbsent"]),
        "unverifiedCoverage": sum(1 for r in rows if r["unverifiedCoverage"]),
    }
    gradeable_contexts = {r["contextKey"] for r in rows}
    all_contexts = set(pregame_contexts)
    return {
        "rows": rows,
        "excludedRows": excluded_rows,
        "skipped": dict(skipped),
        "summary": {
            "artifactRows": len(artifacts.get("artifacts", [])),
            "gradeablePlayedTeammateRows": len(rows),
            "authoritativeFptsRows": sum(
                1 for r in rows if r.get("authoritativeFptsEligible")),
            "diagnosticNonAuthoritativeRows": sum(
                1 for r in rows if not r.get("authoritativeFptsEligible")),
            "gradeableTeamGames": len(gradeable_contexts),
            "gradeableGames": len({r["game"] for r in rows}),
            "pregameDesignatedTeamGames": len(all_contexts),
            "pregameDesignatedTeamGamesWithGradeableRows": len(
                all_contexts & gradeable_contexts),
            "pregameDesignatedTeamGamesWithoutGradeableRows": len(
                all_contexts - gradeable_contexts),
            "excludedTargetEvidenceRows": len(excluded_rows),
            "postgameOnlyDnpTeammateRows": postgame_only_dnp,
            "labelStatusCounts": dict(sorted(label_counts.items())),
            "labelReasonCounts": dict(sorted(reason_counts.items())),
            "labelCutoff": replay_labels_adapter.parse_cutoff(cutoff)["value"],
            "labelAdapterVersion": replay_labels_adapter.ADAPTER_VERSION,
            "taggedRows": tag_counts,
            "skipped": dict(skipped),
        },
    }


def _candidate_deltas(row, models):
    if not models:
        return 0.0, 0.0, 0.0
    return (float(_ridge_predict(models.get("deltaMinutes"), [row])[0]),
            float(_ridge_predict(models.get("deltaUsage"), [row])[0]),
            float(_ridge_predict(models.get("deltaAssist"), [row])[0]))


def candidate_lines_for_artifact(row, models):
    """Return candidate adjusted draws from one artifact row and fitted models.

    Depends only on pregame artifact fields/predictions and pre-holdout fitted
    coefficients, never on the target outcome, verified DNP or final starters.
    """
    model_keys = ("deltaMinutes", "deltaUsage", "deltaAssist")
    if not models or all(models.get(key) is None for key in model_keys):
        return [dict(line) for line in row["lines"]]
    d_min, d_usage, d_assist = _candidate_deltas(row, models)
    return [adjust_absence_line(line, d_min, d_usage, d_assist)
            for line in row["lines"]]


def _role_average_lines(prior_rows, target, team, seed, draws, scoring,
                        prior_pool, pace=None):
    if prior_pool is None:
        return None
    target_day = _date(target["date"])
    rows = [r for r in prior_rows
            if (str(r.get("date")), str(r.get("game"))) < (
                str(target["date"]), str(target.get("game") or ""))]
    try:
        obs = [o for o in form.prepare_observations(
            rows, pace or {}, strict_before=target_day) if o.get("played")]
    except Exception:
        obs = []
    cohort = (thin_history._assign_cohort_any(obs, prior_pool.get("priors"))
              if obs else None)
    try:
        return thin_history.role_average_draws(
            prior_pool, cohort, seed, draws, scoring)
    except Exception:
        return None


METRIC_FIELDS = (
    "minutesMedianMae", "usageRateMae", "assistRateMae", "fptsCrps",
    "fptsMedianMae", "coverage50", "coverage80", "width80",
    "meanStrictBeatBrier", "referenceStrictBeatBrier",
)
PRIMARY_FIELDS = tuple(ABSENCE_PILOT["primaryMetrics"])


def _role_seed(player_id, game):
    return _seed_for(
        f"absence-role-average:{player_id}:{game}:{ABSENCE_PILOT['version']}")


def _evaluate_artifact_rows(rows, *, models, scoring, thresholds, reference,
                            prior_pool, draws, pace):
    records = []
    for row in sorted(rows, key=lambda r: (
            r["date"], r["game"], r["team"], r["playerId"])):
        target_label = row.get("targetLabel")
        stat_targets = row.get("statTargets")
        if target_label is None:
            target_label = replay_labels_adapter.classify_label(
                row["actualRow"], as_of=_day_end(row["date"]).isoformat(),
                scoring_weights=scoring, game_id=row["game"],
                player_id=row["playerId"], date=row["date"],
                origin=row.get("origin"),
                known_from=row["actualRow"].get("known_from")
                if isinstance(row.get("actualRow"), dict) else None)
        if stat_targets is None:
            stat_targets = {
                stat: replay_labels_adapter.stat_target(
                    target_label, row.get("actualRow"), stat,
                    cutoff=target_label.get("asOf"))
                for stat in ("min", "usage", "assistRate")}
        base_metrics = _line_metrics(
            row["lines"], row["actualRow"], scoring, thresholds, reference,
            target_label=target_label, stat_targets=stat_targets)
        role_lines = _role_average_lines(
            row["priorRowsBefore"], row["target"], row["team"],
            _role_seed(row["playerId"], row["game"]), draws, scoring,
            prior_pool, pace)
        role_metrics = (_line_metrics(role_lines, row["actualRow"], scoring,
                                      thresholds, reference,
                                      target_label=target_label,
                                      stat_targets=stat_targets)
                        if role_lines is not None else None)
        candidate_lines = candidate_lines_for_artifact(row, models)
        candidate_metrics = _line_metrics(
            candidate_lines, row["actualRow"], scoring, thresholds, reference,
            target_label=target_label, stat_targets=stat_targets)
        records.append({
            "contextKey": row["contextKey"],
            "game": row["game"], "team": row["team"], "date": row["date"],
            "playerId": row["playerId"],
            "authoritativeFptsEligible": bool(
                target_label.get("authoritative")),
            "targetLabelStatus": target_label.get("labelStatus"),
            "targetLabelReason": target_label.get("reason"),
            "verifiedDnpConfirmed": bool(row.get("verifiedDnpConfirmed")),
            "verifiedDnpConfirmedAny": bool(row.get("verifiedDnpConfirmedAny")),
            "verifiedDnpConfirmedAll": bool(row.get("verifiedDnpConfirmedAll")),
            "reportedOutAppeared": bool(row.get("reportedOutAppeared")),
            "highUsageReportedOutAppeared": bool(
                row.get("highUsageReportedOutAppeared")),
            "multiHighUsageAbsent": bool(row.get("multiHighUsageAbsent")),
            "unverifiedCoverage": bool(row.get("unverifiedCoverage")),
            "roleAverageAvailable": role_metrics is not None,
            "metrics": {
                "currentAbsenceBaseline": base_metrics,
                "roleAverageBaseline": role_metrics,
                "pooledAbsenceCandidate": candidate_metrics,
            },
        })
    return records


def _arm_aggregate(records, arm, fields):
    selected = [r["metrics"][arm] for r in records
                if r["metrics"].get(arm) is not None]
    return _aggregate_metrics(selected, fields)


def _paired_deltas(records, arm_a, arm_b, fields):
    matched = [r for r in records
               if r["metrics"].get(arm_a) is not None
               and r["metrics"].get(arm_b) is not None]
    if not matched:
        return {"n": 0}
    result = {"n": len(matched), "fieldN": {}}
    for field in fields:
        diffs = [float(r["metrics"][arm_a][field]) - float(r["metrics"][arm_b][field])
                 for r in matched
                 if _valid_metric(r["metrics"][arm_a].get(field))
                 and _valid_metric(r["metrics"][arm_b].get(field))]
        result["fieldN"][field] = len(diffs)
        result[field] = round(float(np.mean(diffs)), 5) if diffs else None
    return result


def _bootstrap_paired(records, arm_a, arm_b, fields, *, resamples=None,
                      seed_text=""):
    resamples = int(resamples or ABSENCE_PILOT["uncertainty"]["bootstrapResamples"])
    matched = [r for r in records
               if r["metrics"].get(arm_a) is not None
               and r["metrics"].get(arm_b) is not None]
    if not matched:
        return {"n": 0, "clusters": 0, "resamples": resamples,
                "point": {}, "ci95": {}, "probabilityLessThanZero": {}}
    clusters = defaultdict(list)
    for row in matched:
        clusters[row["contextKey"]].append(row)
    keys = sorted(clusters, key=lambda key: tuple(str(x) for x in key))
    n_clusters = len(keys)
    rng = np.random.default_rng(_seed_for(
        f"absence-bootstrap:{arm_a}:{arm_b}:{seed_text}"))
    picks = rng.integers(0, n_clusters, size=(resamples, n_clusters))
    result = {
        "n": len(matched), "clusters": n_clusters, "resamples": resamples,
        "point": {}, "ci95": {}, "probabilityLessThanZero": {},
        "fieldN": {},
    }
    for field in fields:
        sums = np.zeros(n_clusters, dtype=float)
        counts = np.zeros(n_clusters, dtype=float)
        for index, key in enumerate(keys):
            cluster_rows = clusters[key]
            valid = [row for row in cluster_rows
                     if _valid_metric(row["metrics"][arm_a].get(field))
                     and _valid_metric(row["metrics"][arm_b].get(field))]
            counts[index] = len(valid)
            sums[index] = sum(
                float(row["metrics"][arm_a][field])
                - float(row["metrics"][arm_b][field]) for row in valid)
        total_count = float(counts.sum())
        result["fieldN"][field] = int(total_count)
        if total_count <= 0:
            result["point"][field] = None
            result["ci95"][field] = [None, None]
            result["probabilityLessThanZero"][field] = None
            continue
        boot_counts = counts[picks].sum(axis=1)
        safe_counts = np.where(boot_counts > 0, boot_counts, 1.0)
        values = sums[picks].sum(axis=1) / safe_counts
        valid_mask = boot_counts > 0
        low, high = np.quantile(values[valid_mask], [.025, .975])
        result["point"][field] = round(float(sums.sum() / total_count), 5)
        result["ci95"][field] = [round(float(low), 5), round(float(high), 5)]
        result["probabilityLessThanZero"][field] = round(
            float((values[valid_mask] < 0).mean()), 3)
    return result


def _subset_report(records, *, label):
    arms = {name: _arm_aggregate(records, name, METRIC_FIELDS)
            for name in MODEL_NAMES}
    paired = {
        "candidateMinusCurrentBaseline": _paired_deltas(
            records, "pooledAbsenceCandidate", "currentAbsenceBaseline",
            METRIC_FIELDS),
        "candidateMinusRoleAverageBaseline": _paired_deltas(
            records, "pooledAbsenceCandidate", "roleAverageBaseline",
            METRIC_FIELDS),
        "roleAverageMinusCurrentBaseline": _paired_deltas(
            records, "roleAverageBaseline", "currentAbsenceBaseline",
            METRIC_FIELDS),
    }
    uncertainty = {
        "candidateMinusCurrentBaseline": _bootstrap_paired(
            records, "pooledAbsenceCandidate", "currentAbsenceBaseline",
            PRIMARY_FIELDS, seed_text=label + ":cand-current"),
        "candidateMinusRoleAverageBaseline": _bootstrap_paired(
            records, "pooledAbsenceCandidate", "roleAverageBaseline",
            PRIMARY_FIELDS, seed_text=label + ":cand-role"),
    }
    authoritative = [r for r in records if r.get("authoritativeFptsEligible")]
    return {
        "label": label,
        "rows": len(records),
        "authoritativeFptsRows": len(authoritative),
        "authoritativeFptsTeamGames": len(
            {r["contextKey"] for r in authoritative}),
        "diagnosticRows": len(records) - len(authoritative),
        "teamGames": len({r["contextKey"] for r in records}),
        "games": len({r["game"] for r in records}),
        "players": len({r["playerId"] for r in records}),
        "rowsWithRoleAverageComparator": sum(
            1 for r in records if r.get("roleAverageAvailable")),
        "arms": arms,
        "paired": paired,
        "pairedBootstrap95Primary": uncertainty,
    }


def _holdout_subset_records(records, holdout_start, holdout_end):
    holdout = [r for r in records
               if holdout_start <= str(r["date"]) <= holdout_end]
    return {
        "allPregameDesignated": holdout,
        "verifiedDnpConfirmedAnyHighUsage": [
            r for r in holdout if r["verifiedDnpConfirmedAny"]],
        "verifiedDnpConfirmedAllHighUsage": [
            r for r in holdout if r["verifiedDnpConfirmedAll"]],
        "reportedOutAppearedFalsePositive": [
            r for r in holdout if r["reportedOutAppeared"]],
        "highUsageReportedOutAppearedFalsePositive": [
            r for r in holdout if r["highUsageReportedOutAppeared"]],
        "multiHighUsageAbsent": [
            r for r in holdout if r["multiHighUsageAbsent"]],
        "unverifiedCoverage": [
            r for r in holdout if r["unverifiedCoverage"]],
    }


def _chronological_loo_records(rows, *, scoring, thresholds, reference,
                               prior_pool, draws, pace, store=None, db=None,
                               source=None):
    by_date = defaultdict(list)
    for row in rows:
        by_date[str(row["date"])].append(row)
    records = []
    for day in sorted(by_date):
        fit_cutoff = _day_start(day).isoformat()
        training = []
        for candidate in rows:
            if not (str(candidate["date"]) < day):
                continue
            fit_label, fit_stats, fit_record = _resolve_row_at_cutoff(
                store, candidate, cutoff=fit_cutoff, scoring=scoring,
                db=db, source=source)
            fit_record = fit_record if fit_record is not None else candidate.get("actualRow")
            prediction = _baseline_prediction_record(
                candidate["lines"], fit_record, scoring,
                target_label=fit_label, stat_targets=fit_stats)
            if any(prediction.get(key) is None
                   for key in ("deltaMinutes", "deltaUsage", "deltaAssist")):
                continue
            training.append({**candidate, "fitLabel": fit_label,
                             "fitPrediction": prediction,
                             "prediction": prediction})
        models = _fit_models(training) if training else None
        for row in sorted(by_date[day], key=lambda r: (
                r["game"], r["team"], r["playerId"])):
            target_label = row.get("targetLabel")
            stat_targets = row.get("statTargets")
            if target_label is None:
                target_label = replay_labels_adapter.classify_label(
                    row["actualRow"], as_of=_day_end(row["date"]).isoformat(),
                    scoring_weights=scoring, game_id=row["game"],
                    player_id=row["playerId"], date=row["date"],
                    origin=row.get("origin"),
                    known_from=row["actualRow"].get("known_from")
                    if isinstance(row.get("actualRow"), dict) else None)
            if stat_targets is None:
                stat_targets = {
                    stat: replay_labels_adapter.stat_target(
                        target_label, row.get("actualRow"), stat,
                        cutoff=target_label.get("asOf"))
                    for stat in ("min", "usage", "assistRate")}
            base_metrics = _line_metrics(
                row["lines"], row["actualRow"], scoring, thresholds, reference,
                target_label=target_label, stat_targets=stat_targets)
            role_lines = _role_average_lines(
                row["priorRowsBefore"], row["target"], row["team"],
                _role_seed(row["playerId"], row["game"]), draws, scoring,
                prior_pool, pace)
            role_metrics = (_line_metrics(role_lines, row["actualRow"], scoring,
                                          thresholds, reference,
                                          target_label=target_label,
                                          stat_targets=stat_targets)
                            if role_lines is not None else None)
            candidate_lines = candidate_lines_for_artifact(row, models)
            candidate_metrics = _line_metrics(
                candidate_lines, row["actualRow"], scoring, thresholds, reference,
                target_label=target_label, stat_targets=stat_targets)
            records.append({
                "contextKey": row["contextKey"],
                "game": row["game"], "team": row["team"], "date": row["date"],
                "playerId": row["playerId"],
                "authoritativeFptsEligible": bool(
                    target_label.get("authoritative")),
                "targetLabelStatus": target_label.get("labelStatus"),
                "targetLabelReason": target_label.get("reason"),
                "verifiedDnpConfirmed": bool(row.get("verifiedDnpConfirmed")),
                "verifiedDnpConfirmedAny": bool(row.get("verifiedDnpConfirmedAny")),
                "verifiedDnpConfirmedAll": bool(row.get("verifiedDnpConfirmedAll")),
                "reportedOutAppeared": bool(row.get("reportedOutAppeared")),
                "highUsageReportedOutAppeared": bool(
                    row.get("highUsageReportedOutAppeared")),
                "multiHighUsageAbsent": bool(row.get("multiHighUsageAbsent")),
                "unverifiedCoverage": bool(row.get("unverifiedCoverage")),
                "roleAverageAvailable": role_metrics is not None,
                "metrics": {
                    "currentAbsenceBaseline": base_metrics,
                    "roleAverageBaseline": role_metrics,
                    "pooledAbsenceCandidate": candidate_metrics,
                },
            })
    return records


def _evaluate_overall_holdout(store, graded_rows, *, models, scoring,
                              thresholds, reference, prior_pool, draws,
                              holdout_start, holdout_end, max_overall_cases,
                              history_provider=None, baseline_forecast=None,
                              db=None, label_cutoff=None, source=None):
    pace = store.get("pace") or {}
    histories = store.get("histories") or {}
    resolver = _history_resolver(store, history_provider)
    games_by_id = {str(g["id"]): g for g in (store.get("games") or [])}
    cutoff = label_cutoff or store.get("labelCutoff") or _default_label_cutoff(store)
    holdout_match = {}
    for row in graded_rows:
        if holdout_start <= str(row["date"]) <= holdout_end:
            holdout_match[(str(row["game"]), str(row["playerId"]))] = row
    records = []
    diagnostic_records = []
    skipped = defaultdict(int)
    processed = 0
    attempted = 0
    stop = False
    for pid in sorted(histories):
        rows = histories[pid]
        played = sorted(
            (r for r in rows if float(r.get("min", 0) or 0) > 0),
            key=lambda r: (str(r["date"]), str(r["game"])))
        for actual in played:
            date_str = str(actual["date"])
            if not (holdout_start <= date_str <= holdout_end):
                continue
            if max_overall_cases and attempted >= max_overall_cases:
                stop = True
                break
            attempted += 1
            gid = str(actual["game"])
            team = str(actual.get("team") or "")
            game = games_by_id.get(gid)
            origin = (_origin_for(game) if game and game.get("tipoff")
                      else _day_start(date_str))
            prior = resolver(pid, origin, date_str, gid)
            prior_played = [r for r in prior if float(r.get("min", 0) or 0) > 0]
            if not prior_played:
                skipped["noPriorPlayed"] += 1
                continue
            match = holdout_match.get((gid, pid))
            target = {"game": gid, "date": date_str, "team": team}
            if match is not None:
                base_lines = match["lines"]
                seed = match["baselineSeed"]
                role_lines = _role_average_lines(
                    match["priorRowsBefore"], match["target"], match["team"],
                    _role_seed(pid, gid), draws, scoring, prior_pool, pace)
                candidate_lines = candidate_lines_for_artifact(match, models)
                target_label = match.get("targetLabel")
                stat_targets = match.get("statTargets")
                eval_record = match.get("actualRow")
            else:
                seed = _seed_for(
                    f"absence-overall:{pid}:{gid}:{ABSENCE_PILOT['version']}")
                if baseline_forecast is None:
                    profile, base_lines = _default_baseline_lines(
                        prior, target, team, draws, seed)
                else:
                    built = baseline_forecast(prior, target, team, draws, seed)
                    if isinstance(built, tuple) and len(built) == 2:
                        profile, base_lines = built
                    else:
                        profile, base_lines = (
                            (built, built) if built is not None else (None, None))
                if profile is None or base_lines is None or not list(base_lines):
                    skipped["noBaselineProfile"] += 1
                    continue
                base_lines = list(base_lines)
                role_lines = _role_average_lines(
                    prior, target, team, _role_seed(pid, gid), draws, scoring,
                    prior_pool, pace)
                candidate_lines = base_lines
                target_label = None
                stat_targets = None
                eval_record = actual
            if target_label is None:
                resolved = replay_labels_adapter.resolve_record_at(
                    db=db, store=store if db is None else None,
                    game_id=gid, player_id=pid, as_of=cutoff)
                if resolved.get("record") is not None:
                    eval_record = resolved["record"]
                probe = {"game": gid, "playerId": pid, "date": date_str,
                         "origin": origin, "actualRow": eval_record}
                target_label, stat_targets, eval_record = _resolve_row_at_cutoff(
                    store, probe, cutoff=cutoff, scoring=scoring, db=db,
                    source=source)
                if eval_record is None:
                    eval_record = actual
            if not target_label.get("authoritative"):
                skipped["nonAuthoritativeTargetLabel"] += 1
                diagnostic_records.append({
                    "game": gid, "team": team, "date": date_str,
                    "playerId": pid,
                    "targetLabelStatus": target_label.get("labelStatus"),
                    "targetLabelReason": target_label.get("reason"),
                    "adjustedByAbsenceCandidate": match is not None,
                })
                continue
            base_metrics = _line_metrics(
                base_lines, eval_record, scoring, thresholds, reference,
                target_label=target_label, stat_targets=stat_targets)
            role_metrics = (_line_metrics(role_lines, eval_record, scoring,
                                          thresholds, reference,
                                          target_label=target_label,
                                          stat_targets=stat_targets)
                            if role_lines is not None else None)
            candidate_metrics = _line_metrics(
                candidate_lines, eval_record, scoring, thresholds, reference,
                target_label=target_label, stat_targets=stat_targets)
            records.append({
                "contextKey": (gid, team),
                "game": gid, "team": team, "date": date_str,
                "playerId": pid,
                "authoritativeFptsEligible": True,
                "adjustedByAbsenceCandidate": match is not None,
                "roleAverageAvailable": role_metrics is not None,
                "metrics": {
                    "currentAbsenceBaseline": base_metrics,
                    "roleAverageBaseline": role_metrics,
                    "pooledAbsenceCandidate": candidate_metrics,
                },
            })
            processed += 1
        if stop:
            break
    return {
        "records": records,
        "diagnosticRecords": diagnostic_records,
        "nRows": processed,
        "attemptedRows": attempted,
        "skipped": dict(skipped),
        "adjustedRows": sum(1 for r in records
                            if r["adjustedByAbsenceCandidate"]),
    }


def task5_handoff_status(store, pregame=None):
    schedule_meta = store.get("scheduleSource") or {}
    return {
        "status": "AVAILABLE_DATA_AUDIT_WITH_TASK5_HANDOFF_HOOKS",
        "blocker": (
            "The frozen track includes schedule.py resolution helpers, but no "
            "corrected Part I task 5 production-equivalent replay/origin "
            "artifact builder is present, and schedule_revisions is empty so "
            "the saved schedule input has no knownFrom revision history. The "
            "local archive also provides live row-level injury_report and "
            "player_game_status tables rather than historical report-edition/"
            "submission snapshots or production-equivalent task 5 forecast "
            "artifacts. Results from this bounded replay are diagnostic and "
            "cannot complete the predeclared promotion gate."),
        "schedule": schedule_meta,
        "archiveTablesUsed": ["injury_report", "player_game_status"],
        "archiveLimitations": [
            "injury_report rows carry report_time but no edition/submission revision identity; historical report editions and missing-submission flags must come from the task 5 artifact/cutoff harness or a report_provider handoff.",
            "player_game_status is postgame row-level status, not a pregame status edition snapshot; it is used only in verify_absence_cases and grading.",
            "Live archive state may change between runs; rerun after task 5 integration on a fresh temporary DB copy.",
        ],
        "requiredRerun": [
            "Inject production-equivalent pregame forecast baseline via baseline_forecast(prior_rows, target, team, draws, seed).",
            "Inject origin-known schedule revisions via schedule_provider(game, origin) and report editions via report_provider(game, origin).",
            "Inject point-in-time history snapshots via history_provider or store['historiesAtCutoff'] for frozen thresholds and role priors.",
            "Run on the new untouched post-integration holdout block with the complete predeclared gate (>=30 holdout verified-DNP confirmed high-usage team-games, strict improvement on all primary metrics vs no-adjustment baseline, no worsening overall holdout CRPS/beat Brier, and report role-average comparator).",
        ],
        "hooks": {
            "report_provider": (
                "collect_pregame_absence_cases(..., report_provider=callable): "
                "report_provider(game, origin) returns report rows from the "
                "historical edition known at origin; rows with report_time > origin "
                "are still discarded."),
            "verification_provider": (
                "verify_absence_cases(..., verification_provider=callable): "
                "verification_provider(game) returns postgame player_game_status rows."),
            "history_provider": (
                "history_provider(player_id, origin, target_date, target_game) -> "
                "prior rows known at origin strictly before target."),
            "frozen_history_artifacts": (
                "store['historiesAtCutoff'](cutoff_datetime, before_date) or "
                "store['historiesForCutoff'](history_provider, cutoff, before_date) "
                "for thresholds and role priors."),
            "schedule_provider": (
                "schedule_provider(game, origin) -> revised scheduled game known at origin."),
            "baseline_forecast": (
                "baseline_forecast(prior_rows, target, team, draws, seed) -> "
                "(profile, lines) production-equivalent Task 5 forecast."),
            "role_prior_provider": (
                "replay(..., role_prior_provider=callable(cutoff, before_date) -> "
                "prior_pool or (prior_pool, metadata))."),
        },
    }


def collect_absence_join(store, *, completed_through=None, archive_season=None,
                         archive_dir=None, history_provider=None,
                         schedule_provider=None, cutoff_hours=None,
                         report_provider=None, verification_provider=None,
                         evidence_for=None):
    """Two-stage compatibility entry point with no postgame cohort filtering.

    Pregame selection is finished before any status/local outcome is read.
    Verification is returned in a separate ``verification`` section and is
    never used to alter pregame contexts or features.  When Task 5
    ``evidence_for(date_text)`` is supplied, the origin-known schedule tipoff
    is used instead of a later saved/rescheduled game tipoff.
    """
    if evidence_for is not None and schedule_provider is None:
        def schedule_provider(saved_game, origin):
            try:
                case_schedule = (evidence_for(
                    str(saved_game.get("date", ""))[:10]) or {}).get("schedule") or {}
                for candidate in case_schedule.get("games") or []:
                    candidate_id = str(candidate.get("id") or candidate.get("gameId"))
                    saved_id = str(saved_game.get("id") or saved_game.get("gameId"))
                    if candidate_id != saved_id:
                        continue
                    known_tip = (candidate.get("effectiveTipoff")
                                 or candidate.get("tipoff")
                                 or candidate.get("scheduledTipoff"))
                    if known_tip:
                        return {**saved_game, "tipoff": known_tip}
            except Exception:
                pass
            return saved_game
    pregame = collect_pregame_absence_cases(
        store, completed_through=completed_through,
        archive_season=archive_season, archive_dir=archive_dir,
        history_provider=history_provider, schedule_provider=schedule_provider,
        cutoff_hours=cutoff_hours, report_provider=report_provider)
    verification = verify_absence_cases(
        store, pregame, archive_season=archive_season, archive_dir=archive_dir,
        verification_provider=verification_provider)
    selection = pregame["pregameSelection"]
    return {
        "pregame": pregame,
        "verification": verification,
        "completedGames": pregame["completedGames"],
        "gamesWithReportBeforeOrigin": pregame["gamesWithReportBeforeOrigin"],
        "gamesWithoutReportBeforeOrigin": pregame["gamesWithoutReportBeforeOrigin"],
        "outDesignations": pregame["outDesignations"],
        "reportedOutDesignations": pregame["outDesignations"],
        "pregameDesignatedAbsenceCases": selection["pregameDesignatedAbsenceCases"],
        "pregameDesignatedAbsenceGames": selection["pregameDesignatedAbsenceGames"],
        "pregameDesignatedAbsenceTeamGames": selection["pregameDesignatedTeamGames"],
        "highUsageCases": pregame["highUsageCases"],
        "contexts": pregame["contexts"],
        "pregameSelection": selection,
        "verificationSummary": verification["summary"],
        "verificationContexts": verification["contexts"],
    }


def _fit_role_prior_pool(store, cutoff_date, history_provider=None,
                         role_prior_provider=None, cache=None):
    before = str(_date(cutoff_date))
    key = (before, id(history_provider), id(role_prior_provider))
    if cache is not None and key in cache:
        return cache[key]
    if role_prior_provider is not None:
        supplied = role_prior_provider(_day_start(before), before)
        if isinstance(supplied, tuple) and len(supplied) == 2:
            pool, meta = supplied
        else:
            pool, meta = supplied, {"source": "injected_role_prior_provider"}
        result = (pool, dict(meta or {}, source="injected_role_prior_provider"))
    else:
        try:
            histories = histories_as_of(
                store, _day_start(before), before,
                history_provider=history_provider)
            pool = thin_history.fit_prior_pool(
                histories, before, store.get("pace") or {})
            result = (pool, {
                "source": "thin_history.fit_prior_pool_before_block",
                "through": before,
                "playersInPool": len(histories),
            })
        except Exception as exc:
            result = (None, {
                "source": "unavailable",
                "through": before,
                "error": f"{type(exc).__name__}: {exc}",
            })
    if cache is not None:
        cache[key] = result
    return result


def _decide_gate(gate_records, overall_report):
    """Evaluate the predeclared release gate without mutating any candidate."""
    gate_team_games = len({r["contextKey"] for r in gate_records})
    gate_strict_team_games = len({
        r["contextKey"] for r in gate_records if r.get("verifiedDnpConfirmedAll")})
    gate_base = _arm_aggregate(
        gate_records, "currentAbsenceBaseline", PRIMARY_FIELDS)
    gate_candidate = _arm_aggregate(
        gate_records, "pooledAbsenceCandidate", PRIMARY_FIELDS)
    gate_role = _arm_aggregate(
        gate_records, "roleAverageBaseline", PRIMARY_FIELDS)
    overall_base = overall_report["allPlayedWithPriorHistory"]["arms"][
        "currentAbsenceBaseline"]
    overall_candidate = overall_report["allPlayedWithPriorHistory"]["arms"][
        "pooledAbsenceCandidate"]
    if gate_team_games < ABSENCE_PILOT["minHoldoutTeamGamesForGate"]:
        passed = False
        gate_reason = "INSUFFICIENT_HOLDOUT_SAMPLE"
        deltas = {}
        role_deltas = {}
    elif gate_records and gate_base.get("n", 0) > 0:
        deltas = {}
        for field in PRIMARY_FIELDS:
            if (_valid_metric(gate_candidate.get(field))
                    and _valid_metric(gate_base.get(field))):
                deltas[field] = round(
                    float(gate_candidate[field] - gate_base[field]), 5)
            else:
                deltas[field] = None
        role_deltas = {}
        if gate_role.get("n", 0) > 0:
            for field in PRIMARY_FIELDS:
                if (_valid_metric(gate_role.get(field))
                        and _valid_metric(gate_candidate.get(field))):
                    role_deltas[field] = round(
                        float(gate_candidate[field] - gate_role[field]), 5)
        overall_ok = bool(
            overall_candidate.get("n", 0) > 0
            and _valid_metric(overall_candidate.get("fptsCrps"))
            and _valid_metric(overall_base.get("fptsCrps"))
            and _valid_metric(overall_candidate.get("meanStrictBeatBrier"))
            and _valid_metric(overall_base.get("meanStrictBeatBrier"))
            and float(overall_candidate["fptsCrps"])
            <= float(overall_base["fptsCrps"])
            and float(overall_candidate["meanStrictBeatBrier"])
            <= float(overall_base["meanStrictBeatBrier"]))
        passed = bool(
            deltas and all(_valid_metric(v) and v < 0
                           for v in deltas.values()) and overall_ok)
        gate_reason = ("CANDIDATE_PASSED_PREDECLARED_ABSENCE_GATE"
                       if passed
                       else "CANDIDATE_DOES_NOT_STRICTLY_IMPROVE_ALL_PRIMARY_METRICS")
    else:
        passed = False
        gate_reason = "NO_HOLDOUT_VERIFIED_DNP_CONFIRMED_ABSENCE_CASES"
        deltas = {}
        role_deltas = {}
    return {
        "passed": bool(passed),
        "promotedCandidate": "pooledAbsenceCandidate" if passed else None,
        "candidateActive": bool(passed),
        "defaultModelChangedByReplay": False,
        "reason": gate_reason,
        "holdoutVerifiedDnpConfirmedTeamGames": gate_team_games,
        "holdoutVerifiedDnpConfirmedAnyHighUsageTeamGames": gate_team_games,
        "holdoutVerifiedDnpConfirmedAllHighUsageTeamGames": gate_strict_team_games,
        "minHoldoutTeamGamesRequired": ABSENCE_PILOT["minHoldoutTeamGamesForGate"],
        "gateSubsetDefinition": ABSENCE_PILOT["gateSubset"],
        "holdoutDeltasCandidateMinusBaseline": deltas,
        "holdoutDeltasCandidateMinusRoleAverage": role_deltas,
        "roleAverageGateDiagnostic": (
            "All primary metrics candidate-minus-roleAverage < 0: "
            + str(bool(role_deltas and all(v < 0 for v in role_deltas.values())))),
    }


def replay(db_or_store, *, draws=None, max_overall_cases=0, reference=22.0,
           archive_season=None, archive_dir=None, history_provider=None,
           schedule_provider=None, baseline_forecast=None, report_provider=None,
           verification_provider=None, role_prior_provider=None,
           league=None, season=None, roster=None,
           label_cutoff=None, fit_cutoff=None, db=None):
    draws = int(draws or ABSENCE_PILOT["drawsPerForecast"])
    if draws <= 0:
        raise ValueError("draws must be positive")
    if not math.isfinite(float(reference)):
        raise ValueError("reference must be finite")
    db_conn = db_or_store if isinstance(db_or_store, sqlite3.Connection) else db
    store = (load_store(db_or_store, league=league, season=season, roster=roster)
             if isinstance(db_or_store, sqlite3.Connection) else db_or_store)
    archive_season = int(archive_season or ABSENCE_PILOT["archiveSeason"])
    scoring = store["scoring"]
    pace = store.get("pace") or {}
    holdout_start = ABSENCE_PILOT["holdoutBlock"]["start"]
    holdout_end = ABSENCE_PILOT["holdoutBlock"]["end"]
    label_cutoff = (label_cutoff or store.get("labelCutoff")
                    or _default_label_cutoff(store))
    label_cutoff_info = replay_labels_adapter.parse_cutoff(label_cutoff)
    fit_cutoff = fit_cutoff or _day_start(holdout_start).isoformat()
    fit_cutoff_info = replay_labels_adapter.parse_cutoff(fit_cutoff)
    store = dict(store, labelCutoff=label_cutoff_info["value"])

    pregame = collect_pregame_absence_cases(
        store, archive_season=archive_season, archive_dir=archive_dir,
        history_provider=history_provider, schedule_provider=schedule_provider,
        report_provider=report_provider, db=db_conn)
    pregame_fp = pregame_fingerprint(pregame)
    verification = verify_absence_cases(
        store, pregame, archive_season=archive_season, archive_dir=archive_dir,
        verification_provider=verification_provider)
    artifacts = build_pregame_teammate_artifacts(
        store, pregame, draws=draws, baseline_forecast=baseline_forecast,
        history_provider=history_provider)
    artifact_fp = artifact_fingerprint(artifacts)
    graded = grade_absence_outcomes(
        store, pregame, artifacts, verification, label_cutoff=label_cutoff,
        db=db_conn, source=pregame.get("reportSource"))
    graded_rows = graded["rows"]

    context_dates = [str(ctx.get("gameDate")) for ctx in pregame["contexts"].values()
                     if ctx.get("gameDate")]
    earliest_eval = min(context_dates, default=holdout_start)
    history_cache = {}
    pilot_histories = histories_as_of(
        store, _day_start(earliest_eval), earliest_eval,
        history_provider=history_provider, cache=history_cache)
    holdout_histories = histories_as_of(
        store, _day_start(holdout_start), holdout_start,
        history_provider=history_provider, cache=history_cache)
    pilot_threshold_cutoff = _day_start(earliest_eval).isoformat()
    holdout_threshold_cutoff = _day_start(holdout_start).isoformat()
    thresholds_pilot, threshold_meta_pilot = frozen_thresholds(
        pilot_histories, scoring, earliest_eval, reference,
        cutoff=pilot_threshold_cutoff, source=pregame.get("reportSource"))
    thresholds_holdout, threshold_meta_holdout = frozen_thresholds(
        holdout_histories, scoring, holdout_start, reference,
        cutoff=holdout_threshold_cutoff, source=pregame.get("reportSource"))
    prior_pool_cache = {}
    pilot_pool, pilot_pool_meta = _fit_role_prior_pool(
        store, earliest_eval, history_provider, role_prior_provider,
        prior_pool_cache)
    if str(earliest_eval) == str(holdout_start):
        holdout_pool, holdout_pool_meta = pilot_pool, pilot_pool_meta
    else:
        holdout_pool, holdout_pool_meta = _fit_role_prior_pool(
            store, holdout_start, history_provider, role_prior_provider,
            prior_pool_cache)

    train_rows = [r for r in graded_rows if str(r["date"]) < holdout_start]
    holdout_graded_rows = [r for r in graded_rows
                           if holdout_start <= str(r["date"]) <= holdout_end]
    post_holdout_rows = [r for r in graded_rows
                         if str(r["date"]) > holdout_end]
    training_fit_rows = []
    training_fit_excluded = defaultdict(int)
    training_label_counts = defaultdict(int)
    for row in train_rows:
        fit_label, fit_stats, fit_record = _resolve_row_at_cutoff(
            store, row, cutoff=fit_cutoff, scoring=scoring, db=db_conn,
            source=pregame.get("reportSource"))
        training_label_counts[fit_label.get("labelStatus")] += 1
        if fit_record is None:
            training_fit_excluded["targetResolutionMissing"] += 1
            continue
        prediction = _baseline_prediction_record(
            row["lines"], fit_record, scoring, target_label=fit_label,
            stat_targets=fit_stats)
        if any(prediction.get(key) is None
               for key in ("deltaMinutes", "deltaUsage", "deltaAssist")):
            training_fit_excluded["statTargetUnavailable"] += 1
            continue
        if not fit_label.get("authoritative"):
            training_fit_excluded["nonAuthoritativeFptsFitLabel"] += 1
        training_fit_rows.append({**row, "fitLabel": fit_label,
                                  "fitPrediction": prediction,
                                  "prediction": prediction})
    models = _fit_models(training_fit_rows)
    holdout_records = _evaluate_artifact_rows(
        holdout_graded_rows, models=models, scoring=scoring,
        thresholds=thresholds_holdout, reference=reference,
        prior_pool=holdout_pool, draws=draws, pace=pace)
    holdout_subsets = _holdout_subset_records(
        holdout_records, holdout_start, holdout_end)
    holdout_report = {
        name: _subset_report(records, label=f"holdout:{name}")
        for name, records in holdout_subsets.items()
    }

    loo_records = _chronological_loo_records(
        graded_rows, scoring=scoring, thresholds=thresholds_pilot,
        reference=reference, prior_pool=pilot_pool, draws=draws, pace=pace,
        store=store, db=db_conn, source=pregame.get("reportSource"))
    loo_subsets = {
        "allPregameDesignated": loo_records,
        "developmentBeforeHoldout": [
            r for r in loo_records if str(r["date"]) < holdout_start],
        "holdoutDiagnostic": [
            r for r in loo_records
            if holdout_start <= str(r["date"]) <= holdout_end],
        "verifiedDnpConfirmedAnyHighUsage": [
            r for r in loo_records if r["verifiedDnpConfirmedAny"]],
        "verifiedDnpConfirmedAllHighUsage": [
            r for r in loo_records if r["verifiedDnpConfirmedAll"]],
        "reportedOutAppearedFalsePositive": [
            r for r in loo_records if r["reportedOutAppeared"]],
        "highUsageReportedOutAppearedFalsePositive": [
            r for r in loo_records if r["highUsageReportedOutAppeared"]],
        "multiHighUsageAbsent": [
            r for r in loo_records if r["multiHighUsageAbsent"]],
        "unverifiedCoverage": [
            r for r in loo_records if r["unverifiedCoverage"]],
    }
    loo_report = {
        name: _subset_report(records, label=f"chronological_loo:{name}")
        for name, records in loo_subsets.items()
    }

    overall_eval = _evaluate_overall_holdout(
        store, graded_rows, models=models, scoring=scoring,
        thresholds=thresholds_holdout, reference=reference,
        prior_pool=holdout_pool, draws=draws,
        holdout_start=holdout_start, holdout_end=holdout_end,
        max_overall_cases=max_overall_cases,
        history_provider=history_provider, baseline_forecast=baseline_forecast,
        db=db_conn, label_cutoff=label_cutoff,
        source=pregame.get("reportSource"))
    overall_records = overall_eval["records"]
    overall_report = {
        "allPlayedWithPriorHistory": _subset_report(
            overall_records, label="overallHoldout:allPlayedWithPriorHistory"),
        "candidateAdjustedRows": _subset_report(
            [r for r in overall_records if r["adjustedByAbsenceCandidate"]],
            label="overallHoldout:candidateAdjustedRows"),
        "nRows": overall_eval["nRows"],
        "attemptedRows": overall_eval.get("attemptedRows"),
        "diagnosticRows": len(overall_eval.get("diagnosticRecords") or []),
        "diagnosticSample": (overall_eval.get("diagnosticRecords") or [])[:20],
        "adjustedRows": overall_eval["adjustedRows"],
        "skipped": overall_eval["skipped"],
    }

    gate_records = [
        row for row in holdout_subsets["verifiedDnpConfirmedAnyHighUsage"]
        if row.get("authoritativeFptsEligible")]
    gate = _decide_gate(gate_records, overall_report)
    gate["holdoutAllPregameDesignatedTeamGames"] = len({
        r["contextKey"] for r in holdout_subsets["allPregameDesignated"]})
    gate["gateCohortDefinition"] = (
        "holdout verified-DNP confirmed high-usage rows with authoritative "
        "FPTS target labels only; provisional/legacy/DNP/future/expired rows "
        "are excluded from gate counts and metrics")
    gate["authoritativeEvidenceRequired"] = True
    gate["realEvidenceBound"] = False
    gate["candidateActivationAllowed"] = False
    gate["evidenceClassification"] = (
        "contract_fixture_in_memory_not_real_evidence"
        if db_conn is None else
        "historical_retrospective_replay_not_real_evidence")
    gate["gateRecordsExcludedNonAuthoritative"] = len(
        holdout_subsets["verifiedDnpConfirmedAnyHighUsage"]) - len(gate_records)
    gate_team_games = gate["holdoutVerifiedDnpConfirmedTeamGames"]
    gate_strict_team_games = gate["holdoutVerifiedDnpConfirmedAllHighUsageTeamGames"]

    holdout_game_ids = {
        gid for gid, game in (pregame.get("games") or {}).items()
        if holdout_start <= str(game.get("date")) <= holdout_end}
    all_holdout_team_games = {
        (gid, str(team))
        for gid, teams in _team_ids_by_game(
            store, holdout_game_ids, pregame.get("games")).items()
        for team in teams}
    unknown_holdout = sorted(
        entry for entry in pregame.get("unknownSourceCoverageTeamGames", [])
        if str(entry).split(":", 1)[0] in holdout_game_ids)
    unknown_holdout_keys = {
        tuple(str(entry).split(":", 1)) for entry in unknown_holdout}
    covered_holdout = all_holdout_team_games - unknown_holdout_keys
    games_with_covered_report = {gid for gid, _team in covered_holdout}
    verif_contexts = verification["contexts"]
    holdout_verified_cases = [
        rec for rec in verification["highUsageCases"]
        if holdout_start <= str(rec.get("gameDate")) <= holdout_end]
    holdout_coverage = {
        "holdoutGamesInFrame": len(holdout_game_ids),
        "holdoutTeamGamesInFrame": len(all_holdout_team_games),
        "holdoutTeamGamesWithReportBeforeOrigin": len(covered_holdout),
        "holdoutTeamGamesWithoutReportBeforeOrigin": len(
            all_holdout_team_games & unknown_holdout_keys),
        "holdoutGamesWithAtLeastOneCoveredTeamReport": len(games_with_covered_report),
        "holdoutGamesWithNoCoveredTeamReport": len(
            holdout_game_ids - games_with_covered_report),
        "holdoutGamesWithAtLeastOnePregameDesignatedContext": len({
            k[0] for k in pregame["contexts"] if str(k[0]) in holdout_game_ids}),
        "holdoutPregameDesignatedCases": sum(
            1 for case in pregame["highUsageCases"]
            if holdout_start <= str(case["gameDate"]) <= holdout_end),
        "holdoutPregameDesignatedTeamGames": sum(
            1 for key, ctx in pregame["contexts"].items()
            if holdout_start <= str(ctx["gameDate"]) <= holdout_end),
        "holdoutPregameDesignatedCasesByVerification": {
            name: sum(1 for rec in holdout_verified_cases
                      if rec["verification"] == name)
            for name in sorted({r["verification"] for r in holdout_verified_cases})
        },
        "holdoutVerifiedDnpConfirmedCases": sum(
            1 for rec in holdout_verified_cases
            if rec["verifiedDnpAndFiveStarters"]),
        "holdoutReportedOutAppearedFalsePositiveCases": sum(
            1 for rec in holdout_verified_cases
            if rec["verification"] == "reportedOutAppeared"),
        "holdoutVerifiedDnpConfirmedTeamGames": gate_team_games,
        "holdoutVerifiedDnpConfirmedAnyHighUsageTeamGames": gate_team_games,
        "holdoutVerifiedDnpConfirmedAllHighUsageTeamGames": gate_strict_team_games,
        "holdoutUnknownSourceCoverageTeamGames": len(unknown_holdout),
        "holdoutUnknownSourceCoverageSamples": unknown_holdout[:20],
        "holdoutContextsMissingAnyStatusRows": sum(
            1 for key, ctx in verif_contexts.items()
            if str(key[0]) in holdout_game_ids
            and not ctx.get("teamHasAnyStatusRows", True)),
        "holdoutContextsMissingFiveVerifiedStarters": sum(
            1 for key, ctx in verif_contexts.items()
            if str(key[0]) in holdout_game_ids
            and not ctx.get("teamHasFiveStarters")),
    }
    sample = {
        "pregameDesignatedAbsenceCases": pregame["pregameSelection"][
            "pregameDesignatedAbsenceCases"],
        "pregameDesignatedAbsenceGames": pregame["pregameSelection"][
            "pregameDesignatedAbsenceGames"],
        "pregameDesignatedAbsenceTeamGames": pregame["pregameSelection"][
            "pregameDesignatedTeamGames"],
        "pregameRecipientRows": artifacts["summary"]["pregameRecipientRows"],
        "pregameRecipientTeamGames": artifacts["summary"]["pregameRecipientTeamGames"],
        "gradeablePlayedTeammateRows": graded["summary"][
            "gradeablePlayedTeammateRows"],
        "gradeableTeamGames": graded["summary"]["gradeableTeamGames"],
        "developmentGradedRows": len(train_rows),
        "developmentTeamGames": len({r["contextKey"] for r in train_rows}),
        "holdoutGradedRows": len(holdout_graded_rows),
        "holdoutTeamGames": len({r["contextKey"] for r in holdout_graded_rows}),
        "holdoutVerifiedDnpConfirmedAnyHighUsageRows": len(holdout_subsets[
            "verifiedDnpConfirmedAnyHighUsage"]),
        "holdoutVerifiedDnpConfirmedAllHighUsageRows": len(holdout_subsets[
            "verifiedDnpConfirmedAllHighUsage"]),
        "holdoutVerifiedDnpConfirmedTeamGames": gate_team_games,
        "holdoutVerifiedDnpConfirmedAnyHighUsageTeamGames": gate_team_games,
        "holdoutVerifiedDnpConfirmedAllHighUsageTeamGames": gate_strict_team_games,
        "holdoutReportedOutAppearedRows": len(holdout_subsets[
            "reportedOutAppearedFalsePositive"]),
        "holdoutHighUsageReportedOutAppearedRows": len(holdout_subsets[
            "highUsageReportedOutAppearedFalsePositive"]),
        "postHoldoutGradedRows": len(post_holdout_rows),
        "overallHoldoutRows": overall_eval["nRows"],
        "overallAdjustedRows": overall_eval["adjustedRows"],
        "drawsPerForecast": draws,
        "skippedArtifactRows": artifacts["summary"]["skipped"],
        "skippedGradedRows": graded["skipped"],
        "skippedOverallHoldout": overall_eval["skipped"],
        "authoritativeFptsGradedRows": graded["summary"].get(
            "authoritativeFptsRows", 0),
        "diagnosticNonAuthoritativeGradedRows": graded["summary"].get(
            "diagnosticNonAuthoritativeRows", 0),
        "excludedTargetEvidenceRows": graded["summary"].get(
            "excludedTargetEvidenceRows", 0),
        "labelCutoff": label_cutoff_info["value"],
        "fitCutoff": fit_cutoff_info["value"],
        "holdoutAuthoritativeFptsRows": holdout_report[
            "allPregameDesignated"].get("authoritativeFptsRows", 0),
        "holdoutGateAuthoritativeRows": len(gate_records),
        "holdoutGateRecordsExcludedNonAuthoritative": gate[
            "gateRecordsExcludedNonAuthoritative"],
        "developmentFitRowsUsed": len(training_fit_rows),
        "developmentFitRowsExcluded": dict(sorted(training_fit_excluded.items())),
    }
    evidence_classification = (
        "contract_fixture_in_memory_not_real_evidence"
        if db_conn is None else
        "historical_retrospective_replay_not_real_evidence")
    label_evidence = {
        "adapterVersion": replay_labels_adapter.ADAPTER_VERSION,
        "labelContractVersion": replay_labels_adapter.LABEL_CONTRACT_VERSION,
        "labelCutoff": label_cutoff_info,
        "fitCutoff": fit_cutoff_info,
        "thresholdCutoffs": {
            "pilot": pilot_threshold_cutoff,
            "holdout": holdout_threshold_cutoff,
        },
        "labelStatusCounts": graded["summary"].get("labelStatusCounts", {}),
        "labelReasonCounts": graded["summary"].get("labelReasonCounts", {}),
        "excludedTargetEvidence": graded.get("excludedRows", [])[:50],
        "excludedTargetEvidenceCount": len(graded.get("excludedRows", [])),
        "trainingLabelStatusCounts": dict(sorted(training_label_counts.items())),
        "trainingFitExcluded": dict(sorted(training_fit_excluded.items())),
        "trainingFitRowsUsed": len(training_fit_rows),
        "trainingFitRowsWithAuthoritativeFpts": sum(
            1 for row in training_fit_rows
            if (row.get("fitLabel") or {}).get("authoritative")),
        "thresholds": {
            "pilot": {
                "trainingGames": threshold_meta_pilot.get("trainingGames"),
                "excludedTrainingRows": threshold_meta_pilot.get(
                    "excludedTrainingRows"),
                "labelCounts": threshold_meta_pilot.get("labelCounts"),
                "exclusionReasons": threshold_meta_pilot.get(
                    "exclusionReasons"),
                "diagnosticSample": threshold_meta_pilot.get(
                    "diagnosticSample"),
                "authority": threshold_meta_pilot.get("authority"),
                "coverageBlocker": threshold_meta_pilot.get(
                    "coverageBlocker"),
            },
            "holdout": {
                "trainingGames": threshold_meta_holdout.get("trainingGames"),
                "excludedTrainingRows": threshold_meta_holdout.get(
                    "excludedTrainingRows"),
                "labelCounts": threshold_meta_holdout.get("labelCounts"),
                "exclusionReasons": threshold_meta_holdout.get(
                    "exclusionReasons"),
                "diagnosticSample": threshold_meta_holdout.get(
                    "diagnosticSample"),
                "authority": threshold_meta_holdout.get("authority"),
                "coverageBlocker": threshold_meta_holdout.get(
                    "coverageBlocker"),
            },
        },
        "diagnosticSample": [
            {
                "game": row.get("game"), "playerId": row.get("playerId"),
                "date": row.get("date"),
                "labelStatus": (row.get("targetLabel") or {}).get("labelStatus"),
                "reason": (row.get("targetLabel") or {}).get("reason"),
                "diagnosticFpts": row.get("diagnosticFpts"),
                "computedFpts": (row.get("targetLabel") or {}).get(
                    "computedFpts"),
            }
            for row in sorted(graded_rows,
                              key=lambda r: (r["date"], r["game"], r["playerId"]))
            if not row.get("authoritativeFptsEligible")
        ][:20],
        "postgameVerificationSeparate": (
            verification["summary"].get("verificationTiming")
            == "postgame_status_and_local_outcome_only_not_pregame_feature"),
        "pregameKnownReportedOutDesignations": verification["summary"].get(
            "pregameReportedOutDesignationKeys"),
        "postgameOnlyDnpTeammateRows": graded["summary"].get(
            "postgameOnlyDnpTeammateRows"),
        "postgameOnlyDnpStatusPlayers": verification["summary"].get(
            "postgameOnlyDnpPlayersNotReportedOutBeforeOrigin"),
        "evidenceClassification": evidence_classification,
        "realEvidenceBound": False,
        "candidateActivationAllowed": False,
        "coverageBlockers": [
            blocker for blocker in (
                pregame.get("reportCoverageBlocker"),
                (threshold_meta_holdout or {}).get("coverageBlocker"),
                (threshold_meta_pilot or {}).get("coverageBlocker"),
                None if db_conn is None else
                "Historical replay evidence is retrospective and does not "
                "constitute genuine prospective holdout evidence.",
                "Current main DB has 0 durable injury_report_editions rows; "
                "archive report_time-only fallback is diagnostic."
                if db_conn is not None else None,
            ) if blocker
        ],
    }
    return {
        "version": ABSENCE_PILOT["version"],
        "predeclaration": ABSENCE_PILOT,
        "pregameFingerprint": pregame_fp,
        "artifactFingerprint": artifact_fp,
        "provenance": {
            "archiveSeason": archive_season,
            "reportSource": pregame.get("reportSource"),
            "verificationSource": verification["summary"]["verificationSource"],
            "history": pregame.get("historyProvenance"),
            "schedule": pregame.get("scheduleMeta"),
            "reportProvenance": pregame.get("reportProvenance"),
            "rolePriorPool": {
                "development": pilot_pool_meta,
                "holdout": holdout_pool_meta,
            },
            "snapshotIssued": store.get("snapshotIssued"),
            "scoringVersion": hashlib.sha256(json.dumps(
                sorted(scoring.items()), sort_keys=True).encode()).hexdigest()[:16],
            "scheduleSource": store.get("scheduleSource"),
            "labelAdapterVersion": replay_labels_adapter.ADAPTER_VERSION,
            "labelContractVersion": replay_labels_adapter.LABEL_CONTRACT_VERSION,
            "labelCutoff": label_cutoff_info["value"],
            "fitCutoff": fit_cutoff_info["value"],
            "evidenceClassification": evidence_classification,
            "realEvidenceBound": False,
            "candidateActivationAllowed": False,
            "task5Handoff": task5_handoff_status(store, pregame),
        },
        "labelEvidence": label_evidence,
        "pregameSelection": pregame["pregameSelection"],
        "pregameCounts": pregame["counts"],
        "pregameClassificationCounts": pregame["classificationCounts"],
        "pregameMembershipCounts": pregame["membershipCounts"],
        "pregameLatestStatusCounts": pregame["latestStatusCounts"],
        "withdrawnCases": pregame["withdrawnCases"],
        "verificationSummary": verification["summary"],
        "verificationContexts": {
            f"{key[0]}:{key[1]}": ctx
            for key, ctx in sorted(verification["contexts"].items())
        },
        "artifactSummary": artifacts["summary"],
        "gradeSummary": graded["summary"],
        "sample": sample,
        "holdoutCoverage": holdout_coverage,
        "thresholds": {
            "holdout": {"values": thresholds_holdout, **threshold_meta_holdout},
            "pilot": {"values": thresholds_pilot, **threshold_meta_pilot},
        },
        "holdoutSubsets": holdout_report,
        "allSeasonChronologicalLeaveOneTeamGameOut": loo_report,
        "overallHoldout": overall_report,
        "gateDecision": gate,
        "unknownHandling": (
            "Reports missing before the origin, teams with no eligible report rows "
            "(unknown source coverage), players absent from a covered team report "
            "(not reported), report rows without identity or conflicting same-time "
            "status, reported Out players whose prior local team membership is "
            "missing or mismatched (including unverified trades), players without "
            "prior played history, missing status rows/box-score DNP evidence, "
            "missing local outcomes, and teams without five verified final starters "
            "remain unknown or are segregated in postgame verification subsets; "
            "they never determine pregame feature counts or candidate selection."
        ),
    }


def connect_readonly(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=ABSENCE_PILOT["drawsPerForecast"])
    parser.add_argument("--max-overall-cases", type=int, default=0)
    parser.add_argument("--reference", type=float, default=22.0)
    parser.add_argument("--archive-dir", type=Path, default=None,
                        help="optional local directory of fantasy-<table>-<season>.parquet files")
    parser.add_argument("--league", help="Scoped league ID")
    parser.add_argument("--season", help="Scoped season label")
    parser.add_argument("--roster", help="Optional scoped roster id")
    parser.add_argument("--label-cutoff", default=None,
                        help="exact UTC grade/label cutoff (default end of completedThrough UTC day)")
    parser.add_argument("--fit-cutoff", default=None,
                        help="exact UTC threshold/training fit cutoff")
    args = parser.parse_args(argv)
    if args.draws <= 0:
        raise ValueError("draws must be positive")
    if not math.isfinite(args.reference):
        raise ValueError("reference must be finite")
    db = connect_readonly(args.db)
    try:
        report = replay(db, draws=args.draws,
                        max_overall_cases=args.max_overall_cases,
                        reference=args.reference,
                        archive_dir=args.archive_dir,
                        league=args.league, season=args.season,
                        roster=args.roster,
                        label_cutoff=args.label_cutoff,
                        fit_cutoff=args.fit_cutoff)
    finally:
        db.close()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()