"""Opt-in scorecard draw retention and forecast-revision protection.

Pruning is deliberately **off by default**. Callers opt in with an explicit
retention window in days (API argument, CLI flag, or the
``FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS`` environment variable). The
window starts at the saved game tipoff, so full forecast draws are retained
through the game and the review period after it.

Maintenance replaces the full simulation draws stored in ``scorecard_inputs``
with an empty compressed list and records ``draws_expired_at``. It keeps the
compact revision/status metadata needed for lead-time selection, status
exclusions, pending finals, frozen threshold grids and grid evidence. Compact
fitting history (``appearances``, ``appearance_revisions``,
``appearance_coverage``, ``team_games``) is never deleted by this module.

When task 4's ``lock_in_decisions``/``lock_in_decision_results`` tables exist,
pending decisions protect their exact forecast revision from draw expiry and
their saved snapshot from the rolling snapshot window. If an exact revision is
already gone, ``revision_status()`` reports the contract error code
``FORECAST_REVISION_EXPIRED`` with its issue time while the original decision
log stays readable.

Compact historical input revisions (appearance/team/feature/opportunity/closing/
role/schedule inputs and frozen artifacts) are **never** expired by this
module's draw or snapshot maintenance.  Their separate, lossless-by-default
retention and protection-pin audit lives in :mod:`input_retention` and is
exposed through ``expire_compact_inputs()`` / ``compact_input_coverage()``
below and the opt-in ``maintenance --input-retention-days`` CLI path.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import warnings as warnings_module
import zlib

from . import snapshot_identity
from . import utc_order

ENV_RETENTION_DAYS = "FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS"
FORECAST_REVISION_EXPIRED = "FORECAST_REVISION_EXPIRED"
FORECAST_REVISION_MISSING = "FORECAST_REVISION_MISSING"
# Proposed live window documented in the task report; never applied implicitly.
PROPOSED_LIVE_RETENTION_DAYS = 14
EMPTY_DRAWS = gzip.compress(json.dumps([], separators=(",", ":")).encode(),
                            compresslevel=4, mtime=0)


def _now(value=None):
    if value is None:
        return datetime.now(timezone.utc).replace(microsecond=0)
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("now must be an ISO timestamp or datetime")
    if parsed.tzinfo is None:
        raise ValueError("now needs an explicit timezone")
    return parsed.astimezone(timezone.utc).replace(microsecond=0)


def _parse_ts(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _validate_days(value, label="retention_days"):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number of days")
    try:
        days = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a finite number of days") from None
    if not math.isfinite(days) or days < 0:
        raise ValueError(f"{label} must be a non-negative finite number of days")
    return days


def resolve_retention_days(explicit=None, env=None):
    """Return the opted-in window in days, or ``None`` when pruning is off.

    An explicit argument wins. Otherwise the
    ``FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS`` environment variable is
    read. Unset/empty means off; invalid values raise ``ValueError`` instead of
    silently enabling pruning with a surprising window.
    """
    if explicit is not None:
        return _validate_days(explicit)
    source = os.environ if env is None else env
    raw = source.get(ENV_RETENTION_DAYS)
    if raw is None or not str(raw).strip():
        return None
    return _validate_days(raw, label=ENV_RETENTION_DAYS)


def ensure_schema(db):
    """Idempotent migration for draw-expiry, histogram evidence and grade audit.

    ``threshold_stats`` stores compact fixed-threshold probabilities from the
    original issue so task 13 attainment statistics survive full-draw expiry.
    Older databases receive both nullable columns; existing rows are preserved
    and repeated runs are no-ops.
    """
    if not db.execute("""SELECT 1 FROM sqlite_master
                         WHERE type='table' AND name='scorecard_inputs'""").fetchone():
        return
    from .scorecard_migrations import migrate as migrate_scorecard
    migrate_scorecard(db)


def _table_columns(db, table):
    try:
        return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    except sqlite3.Error:
        return set()


def _row_value(row, *names):
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def _walk_payload(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            yield payload, key, value
            yield from _walk_payload(value)
    elif isinstance(payload, list):
        for item in payload:
            yield from _walk_payload(item)


def _decode_json_value(value):
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            value = bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(value, str):
        return None
    stripped = value.lstrip()
    if not stripped.startswith(("{", "[")):
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _find_payload_value(payload, names):
    """Find the first non-empty value for any key name in a nested payload."""
    for container, key, value in _walk_payload(payload):
        if key in names and value not in (None, "", [], {}):
            return value
    return None


def _decision_references(row, columns):
    """Extract forecast IDs, game IDs and optional metadata from a decision row."""
    references = {
        "forecastIds": set(),
        "gameIds": set(),
        "league": _row_value(row, "league", "league_id", "leagueId"),
        "roster": _row_value(row, "roster", "roster_id", "rosterId"),
        "player": _row_value(row, "player", "player_id", "playerId",
                             "nba_player_id", "nbaPlayerId"),
        "issued": _parse_ts(_row_value(
            row, "issued_at", "issuedAt", "forecast_issued_at", "forecastIssuedAt",
            "snapshot_issued_at", "snapshotIssuedAt")),
    }
    direct_forecast_id = _row_value(row, "forecast_id", "forecastId")
    if direct_forecast_id:
        references["forecastIds"].add(str(direct_forecast_id))
    payloads = []
    tokens = ("forecastId", "forecast_id", '"gameId"', '"game_id"',
              "issuedAt", "issued_at")
    for name in columns:
        value = row.get(name)
        if isinstance(value, (dict, list)):
            payloads.append(value)
            continue
        if isinstance(value, (bytes, bytearray)):
            try:
                value = bytes(value).decode("utf-8")
            except UnicodeDecodeError:
                continue
        if not isinstance(value, str):
            continue
        if any(token in value for token in tokens):
            decoded = _decode_json_value(value)
            if decoded is not None:
                payloads.append(decoded)
    for payload in payloads:
        for container, key, value in _walk_payload(payload):
            if key in ("forecastId", "forecast_id") and value not in (None, ""):
                references["forecastIds"].add(str(value))
            if key in ("gameId", "game_id") and value not in (None, ""):
                references["gameIds"].add(str(value))
        if references["league"] is None:
            value = _find_payload_value(payload, ("league", "league_id", "leagueId"))
            if value not in (None, "", [], {}):
                references["league"] = value
        if references["roster"] is None:
            value = _find_payload_value(payload, ("roster", "roster_id", "rosterId"))
            if value not in (None, "", [], {}):
                references["roster"] = value
        if references["player"] is None:
            value = _find_payload_value(
                payload, ("player", "player_id", "playerId", "nba_player_id", "nbaPlayerId"))
            if value not in (None, "", [], {}):
                references["player"] = value
        if references["issued"] is None:
            value = _find_payload_value(
                payload, ("issuedAt", "issued_at", "forecastIssuedAt",
                          "forecast_issued_at", "snapshotIssuedAt", "snapshot_issued_at"))
            references["issued"] = _parse_ts(value)
    return references


def _result_grade(row, columns, grade_column, excluded):
    if grade_column is not None:
        value = row.get(grade_column)
        if value not in (None, ""):
            return value
    for name in sorted(columns):
        if name in excluded:
            continue
        value = row.get(name)
        if value is None:
            continue
        if isinstance(value, (str, bytes, bytearray)):
            text = value
            if isinstance(text, (bytes, bytearray)):
                try:
                    text = bytes(text).decode("utf-8")
                except UnicodeDecodeError:
                    continue
            if not any(token in text for token in (
                    "gradeStatus", "grade_status", '"status"', "recordedAt", "recorded_at")):
                continue
        decoded = _decode_json_value(value)
        if isinstance(decoded, dict):
            found = _find_payload_value(
                decoded, ("gradeStatus", "grade_status", "status"))
            if found is not None:
                return found
    return None


def _result_recorded(row, columns, recorded_column, excluded):
    if recorded_column is not None:
        return row.get(recorded_column)
    for name in sorted(columns):
        if name in excluded:
            continue
        value = row.get(name)
        decoded = _decode_json_value(value)
        if isinstance(decoded, dict):
            found = _find_payload_value(
                decoded, ("recordedAt", "recorded_at", "finalizedAt", "finalized_at"))
            if found is not None:
                return found
    return None


def _pending_decision_ids(db, decision_id_column, warnings=None):
    """Decision IDs whose latest result is pending or that have no result yet."""
    results_columns = _table_columns(db, "lock_in_decision_results")
    result_id_column = next((name for name in ("decision_id", "decisionId")
                             if name in results_columns), None)
    grade_column = next((name for name in ("grade_status", "gradeStatus", "status")
                         if name in results_columns), None)
    recorded_column = next((name for name in ("recorded_at", "recordedAt",
                                              "finalized_at", "finalizedAt")
                            if name in results_columns), None)
    # B07 separates the evidence cutoff from the true execution/recording
    # timestamp.  Latest-result selection on the explicitly recorded cutoff
    # prevents a later-recorded historical replay from superseding a pending
    # authoritative current grade; legacy rows fall back to recorded_at.
    cutoff_column = ("finalization_cutoff"
                     if "finalization_cutoff" in results_columns else None)
    latest = {}
    if results_columns and result_id_column is not None:
        selected_columns = sorted(results_columns)
        query = "SELECT " + ",".join(f'"{name}"' for name in selected_columns)
        query += " FROM lock_in_decision_results"
        if recorded_column:
            query += f' ORDER BY "{recorded_column}"'
        try:
            ordered_rows = []
            for sequence, values in enumerate(db.execute(query), 1):
                row = dict(zip(selected_columns, values))
                decision_id = row.get(result_id_column)
                if decision_id is None:
                    continue
                grade = _result_grade(row, selected_columns, grade_column, {result_id_column})
                recorded_raw = _result_recorded(
                    row, selected_columns, recorded_column, {result_id_column})
                recorded_dt = _parse_ts(recorded_raw)
                cutoff_raw = row.get(cutoff_column) if cutoff_column else None
                cutoff_dt = _parse_ts(cutoff_raw)
                if cutoff_dt is None:
                    cutoff_dt = recorded_dt
                # Compare parsed UTC instants rather than raw SQL text; raw
                # strings and insertion sequence only break exact ties.
                sort_key = (
                    cutoff_dt.timestamp() if cutoff_dt is not None else float("-inf"),
                    recorded_dt.timestamp() if recorded_dt is not None else float("-inf"),
                    "" if cutoff_raw is None else str(cutoff_raw),
                    "" if recorded_raw is None else str(recorded_raw),
                    sequence,
                )
                ordered_rows.append((sort_key, str(decision_id),
                                     str(grade or "").strip().casefold()))
            ordered_rows.sort(key=lambda item: item[0])
            for sort_key, key, grade in ordered_rows:
                latest[key] = (sort_key, grade)
        except sqlite3.Error as error:
            latest = {}
            if warnings is not None:
                warnings.append(str(error))
    elif results_columns and warnings is not None:
        warnings.append("lock_in_decision_results has no decision id column; "
                        "all decisions treated as pending")
    pending = set()
    try:
        rows = db.execute(f'SELECT "{decision_id_column}" FROM lock_in_decisions').fetchall()
    except sqlite3.Error as error:
        if warnings is not None:
            warnings.append(str(error))
        return pending
    for (decision_id,) in rows:
        key = str(decision_id)
        if not results_columns or result_id_column is None:
            pending.add(key)
            continue
        if key not in latest:
            pending.add(key)
            continue
        _, grade = latest[key]
        if grade not in {"graded", "excluded"}:
            pending.add(key)
    return pending


def pending_decision_protections(db):
    """Introspect task 4 decision tables and return protected revision evidence.

    Reads either snake_case or camelCase columns, and JSON payload columns
    containing the saved odds/inputs (including ``games[]`` with ``gameId``
    and ``forecastId``). Pending means the decision has no result row yet or
    its latest appended result has a grade status other than ``graded`` or
    ``excluded``. Missing tables are reported as unsupported, not an error.
    """
    protection = {
        "supported": False,
        "pendingDecisions": 0,
        "pendingDecisionIds": [],
        "forecastIds": set(),
        "revisionKeys": set(),
        "playerIssuedKeys": set(),
        "snapshotRefs": set(),
        "inputRefs": set(),
        "warnings": [],
    }
    decision_columns = _table_columns(db, "lock_in_decisions")
    if not decision_columns:
        return protection
    decision_id_column = next((name for name in ("decision_id", "decisionId", "id")
                               if name in decision_columns), None)
    if decision_id_column is None:
        protection["warnings"].append("lock_in_decisions has no decision id column")
        return protection
    protection["supported"] = True
    pending = _pending_decision_ids(db, decision_id_column, protection["warnings"])
    if not pending:
        return protection
    protection["pendingDecisionIds"] = sorted(pending)
    columns = sorted(decision_columns)
    try:
        rows = db.execute(
            "SELECT " + ",".join(f'"{name}"' for name in columns) +
            " FROM lock_in_decisions").fetchall()
    except sqlite3.Error as error:
        protection["warnings"].append(str(error))
        return protection
    for values in rows:
        row = dict(zip(columns, values))
        decision_id = str(row.get(decision_id_column))
        if decision_id not in pending:
            continue
        protection["pendingDecisions"] += 1
        references = _decision_references(row, columns)
        protection["forecastIds"].update(references["forecastIds"])
        league, roster, player = (references["league"], references["roster"],
                                  references["player"])
        issued = references["issued"]
        if issued is not None:
            if league is not None and roster is not None:
                protection["snapshotRefs"].add((str(league), str(roster), issued))
                if not references["forecastIds"] and player is None:
                    # A minimal pending decision may store only the saved
                    # revision reference; protect every input at that origin.
                    protection["inputRefs"].add((str(league), str(roster), issued))
            if league is not None and roster is not None and player is not None:
                protection["playerIssuedKeys"].add(
                    (str(league), str(roster), str(player), issued))
            if league is not None and roster is not None and player is not None:
                for game_id in references["gameIds"]:
                    protection["revisionKeys"].add(
                        (str(league), str(roster), str(player), game_id, issued))
    return protection


def _input_protected(row, protection):
    forecast_id = row.get("forecast_id")
    if forecast_id is not None and str(forecast_id) in protection["forecastIds"]:
        return True
    league = str(row.get("league")) if row.get("league") is not None else None
    roster = str(row.get("roster")) if row.get("roster") is not None else None
    player = str(row.get("player")) if row.get("player") is not None else None
    game = str(row.get("game")) if row.get("game") is not None else None
    issued = _parse_ts(row.get("issued_at"))
    if issued is None:
        return False
    if (league, roster, issued) in protection["inputRefs"]:
        return True
    if (league, roster, player, issued) in protection["playerIssuedKeys"]:
        return True
    if (league, roster, player, game, issued) in protection["revisionKeys"]:
        return True
    return False


def _snapshot_has_forecast_ids(body, forecast_ids):
    if not forecast_ids or body is None:
        return False
    try:
        raw = gzip.decompress(body)
    except (OSError, EOFError, TypeError, zlib.error):
        raw = body if isinstance(body, (bytes, bytearray)) else b""
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError, UnicodeDecodeError):
        payload = None
    if payload is not None:
        for _, key, value in _walk_payload(payload):
            if key in ("forecastId", "forecast_id") and str(value) in forecast_ids:
                return True
        return False
    for forecast_id in forecast_ids:
        pattern = (rb'"(?:forecastId|forecast_id)"\s*:\s*"'
                   + re.escape(forecast_id.encode()) + rb'"')
        if re.search(pattern, raw):
            return True
    return False


def _snapshot_protected(league, roster, issued, body, protection):
    if not protection["snapshotRefs"] and not protection["forecastIds"]:
        return False
    issued_dt = _parse_ts(issued)
    if (str(league), str(roster), issued_dt) in protection["snapshotRefs"]:
        return True
    return _snapshot_has_forecast_ids(body, protection["forecastIds"])


def _confirmed_canceled_games(db):
    """Optional hook for a confirmed-canceled games table.

    Pending forecasts are retained indefinitely by default. If integration
    adds a table named ``confirmed_canceled_games`` with a game identifier
    column (``game``, ``game_id`` or ``gameId``), those game IDs may expire
    after the review window. Missing or malformed tables are ignored
    conservatively.
    """
    columns = _table_columns(db, "confirmed_canceled_games")
    if not columns:
        return set()
    column = next((name for name in ("game", "game_id", "gameId") if name in columns), None)
    if column is None:
        return set()
    status_column = next((name for name in ("status", "state", "confirmation_status")
                          if name in columns), None)
    query = f'SELECT "{column}"'
    if status_column:
        query += f',"{status_column}"'
    query += f' FROM confirmed_canceled_games WHERE "{column}" IS NOT NULL'
    try:
        rows = db.execute(query).fetchall()
    except sqlite3.Error:
        return set()
    if not status_column:
        return {str(row[0]) for row in rows}
    confirmed = {"", "confirmed", "confirmed_canceled", "confirmed canceled",
                 "canceled", "cancelled", "confirmed_cancelled", "canceled_confirmed"}
    return {str(row[0]) for row in rows
            if str(row[1] or "").strip().casefold() in confirmed}


def _appearance_min(db, game, player, cache):
    key = (str(game), str(player))
    if key in cache:
        return cache[key]
    row = db.execute("SELECT body FROM appearances WHERE game=? AND player=?",
                     (str(game), str(player))).fetchone()
    if row is None:
        value = None
    else:
        try:
            value = float(json.loads(gzip.decompress(row[0])).get("min", 0) or 0)
        except (OSError, EOFError, TypeError, ValueError, zlib.error):
            value = 0.0
    cache[key] = value
    return value


def _appearance_evidence_state(db, game, player, weights, cache, *, as_of=None,
                               appearance_resolver=None):
    """Classify the as-of final with the shared C09/A17a evidence contract.

    Retention protection must not treat unknown/corrupt evidence or blocked
    final completion as a known nonappearance or a gradeable played result.
    Returns ``(result_state, authoritative, provisional)``. Missing/corrupt
    rows and completion-blocked revisions keep their draws protected.
    """
    from . import final_resolution
    from . import grading_evidence
    key = (str(game), str(player), json.dumps(weights or {}, sort_keys=True),
           None if as_of is None else str(as_of))
    if key in cache:
        return cache[key]
    cutoff = as_of if as_of is not None else service_utc_iso()
    try:
        selection = final_resolution.resolve_grading_evidence_at(
            db, game_ids=[str(game)], player_id=str(player),
            as_of=cutoff, scoring_weights=weights,
            appearance_resolver=appearance_resolver)
    except Exception:  # corrupt/undecodable evidence is never DNP
        state = ("corrupt_contradictory", False, False)
        cache[key] = state
        return state
    if not selection.get("gradingAllowed"):
        result_state = selection.get("resultState") or "missing_final"
        if result_state not in {"missing_final", "unknown_incomplete"}:
            result_state = "unknown_incomplete"
        state = (result_state, False, False)
    else:
        classification = selection.get("classification") or {}
        result_state = classification.get("resultState") or "missing_final"
        authoritative = grading_evidence.is_authoritative_played(classification)
        provisional = grading_evidence.is_provisional_played(classification)
        state = (result_state, authoritative, provisional)
    cache[key] = state
    return state


def service_utc_iso():
    from .service import utc
    return utc().isoformat()


def _graded_revision_keys(db, league, roster=None):
    """Existing graded scorecard revisions; None if the table is unavailable."""
    columns = _table_columns(db, "scorecard_records")
    required = {"league", "roster", "player", "game", "scoring_version",
                "model_version", "issued_at"}
    if not required.issubset(columns):
        return None
    query = """SELECT league,roster,player,game,scoring_version,model_version,issued_at
               FROM scorecard_records"""
    clauses = []
    args = []
    if league is not None:
        clauses.append("league=?")
        args.append(str(league))
    if roster is not None:
        clauses.append("roster=?")
        args.append(str(roster))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    try:
        return {tuple(str(value) for value in row) for row in db.execute(query, args)}
    except sqlite3.Error:
        return None


def _revision_key(row):
    return (str(row["league"]), str(row["roster"]), str(row["player"]),
            str(row["game"]), str(row["scoring_version"]),
            str(row["model_version"]), str(row["issued_at"]))


def _table_count(db, table):
    if not _table_columns(db, table):
        return 0
    try:
        return db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    except sqlite3.Error:
        return 0


def _preserved_counts(db):
    return {
        "appearances": _table_count(db, "appearances"),
        "appearanceRevisions": _table_count(db, "appearance_revisions"),
        "appearanceCoverage": _table_count(db, "appearance_coverage"),
        "teamGames": _table_count(db, "team_games"),
        "scorecardRecords": _table_count(db, "scorecard_records"),
        "scorecardThresholds": _table_count(db, "scorecard_thresholds"),
        "scorecardGridEvidence": _table_count(db, "scorecard_grid_evidence"),
        "snapshots": _table_count(db, "snapshots"),
    }


def _summary_base(days, now_dt, cutoff, dry_run, league, roster):
    return {
        "dryRun": bool(dry_run),
        "applied": bool(not dry_run),
        "retentionDays": days,
        "evaluatedAt": now_dt.isoformat(),
        "cutoff": cutoff.isoformat(),
        "scope": {"league": str(league) if league is not None else None,
                  "roster": str(roster) if roster is not None else None},
        "totalInputs": 0,
        "nonPlayingStatusInputsRetained": 0,
        "withinWindowInputs": 0,
        "alreadyExpiredInputs": 0,
        "pendingInputsProtected": 0,
        "unknownEvidenceInputsProtected": 0,
        "corruptEvidenceInputsProtected": 0,
        "ungradedInputsProtected": 0,
        "decisionProtectedInputs": 0,
        "confirmedCanceledInputs": 0,
        "invalidTipoffInputs": 0,
        "expiredInputs": 0,
        "expiredDrawBytes": 0,
        "wouldExpireInputs": 0,
        "wouldExpireDrawBytes": 0,
        "retainedFullDrawInputs": 0,
        "protectedForecastIds": 0,
        "pendingDecisions": 0,
        "pendingDecisionIds": [],
        "decisionProtectionSupported": False,
        "decisionProtectionWarnings": [],
        "wouldWriteEvidenceInputs": 0,
        "wouldRegradeKnownFinals": 0,
        "evidenceRowsWritten": 0,
        "evidenceRowsRepaired": 0,
        "knownFinalsEvaluated": 0,
        "gradesUpdated": 0,
        "gradesRemoved": 0,
        "gradesRemovedProvisional": 0,
        "gradesRemovedUnknownEvidence": 0,
        "gradesInvalidated": 0,
        "gradesUnchanged": 0,
        "provisionalSummaries": 0,
        "pendingEvidenceInputs": 0,
        "invalidDistributionInputsProtected": 0,
        "distributionEvidenceRows": 0,
        "gradeAuditRows": 0,
    }


def _maintenance_revision(db, row, input_cache, schedule_cache, *, as_of=None):
    """Return the resolved compact-input revision for one expiring row."""
    from . import scorecard as sc
    cache_key = (str(row["league"]), str(row["roster"]))
    if cache_key not in input_cache:
        revisions = sc._input_revisions(db, row["league"], row["roster"])
        input_cache[cache_key] = {
            sc._revision_evidence_key(revision): revision for revision in revisions}
    row_key = (str(row["league"]), str(row["roster"]), str(row["player"]),
               str(row["game"]), str(row["scoring_version"]),
               str(row["model_version"]), str(row["issued_at"]))
    revision = input_cache[cache_key].get(row_key)
    if revision is not None:
        return revision
    try:
        weights = json.loads(row["scoring_weights"])
    except (TypeError, ValueError):
        weights = {}
    try:
        draws = unpack(row["draws"])
    except (TypeError, ValueError, EOFError, OSError, zlib.error):
        draws = None
    revision = {
        "league": row["league"], "roster": str(row["roster"]),
        "player": str(row["player"]), "game": str(row["game"]),
        "date": row["date"], "week": row["week"],
        "scoringVersion": row["scoring_version"], "modelVersion": row["model_version"],
        "scoringWeights": weights, "forecastId": row["forecast_id"],
        "issuedAt": row["issued_at"], "tipoff": row["tipoff"],
        "leadHours": (float(row["lead_hours"])
                      if row["lead_hours"] is not None else None),
        "forecastBasis": row["forecast_basis"], "draws": draws,
        "drawsExpired": False, "drawsExpiredAt": None,
        "projectedFpts": None, "quantiles": None, "source": "input",
    }
    sc._resolve_grading_revision(db, row["league"], revision,
                                 cache=schedule_cache, as_of=as_of)
    return revision


def _maintenance_thresholds(db, league, scoring_version, cache):
    from . import scorecard as sc
    key = (str(league), str(scoring_version))
    if key not in cache:
        try:
            meta = sc._threshold_metadata(db, str(league), scoring=str(scoring_version))
        except sqlite3.Error:
            meta = []
        cache[key] = meta[0]["scores"] if meta else None
    return cache[key]


def run_maintenance(db, *, retention_days=None, now=None, dry_run=False,
                    league=None, roster=None):
    """Expire full forecast draws older than an explicit retention window.

    The window is measured from each saved forecast's ``tipoff``. Rows with a
    pending final (no appearance row yet and not listed in the optional
    ``confirmed_canceled_games`` table), rows whose played final has not yet
    been graded, and rows referenced by pending Lock-In decisions are preserved
    indefinitely. Before an eligible row's draws are removed, exact compact
    empirical FPTS histogram evidence is persisted and known final results are
    regraded (or invalidated with an explicit audit record) transactionally on
    the same connection. Rows already expired are untouched; repeated runs are
    idempotent. Revision, status, quantile, threshold, grid and fitting-history
    tables are never modified except replacing ``scorecard_inputs.draws`` and
    recording ``draws_expired_at`` plus the task 4 evidence/audit rows.

    ``dry_run=True`` reports counts and compressed draw bytes without writing
    (including without migrating an older database). The caller owns the
    transaction and should commit after a non-dry run.
    """
    days = resolve_retention_days(retention_days)
    if days is None:
        raise ValueError(
            "retention_days is required for maintenance; pruning is off by default "
            f"(pass a value or set {ENV_RETENTION_DAYS})")
    now_dt = _now(now)
    cutoff = now_dt - timedelta(days=days)
    columns = _table_columns(db, "scorecard_inputs")
    if columns and not dry_run:
        # Ensure the expiry marker, evidence and audit tables are present even
        # when only an older draws_expired_at column already existed.
        ensure_schema(db)
        columns = _table_columns(db, "scorecard_inputs")
    summary = _summary_base(days, now_dt, cutoff, dry_run, league, roster)
    summary["preserved"] = _preserved_counts(db)
    if not columns:
        summary["expiredDrawInputs"] = 0
        summary["distributionEvidenceRows"] = _table_count(
            db, "scorecard_distribution_evidence")
        summary["gradeAuditRows"] = _table_count(db, "scorecard_grade_audit")
        return summary
    if "draws_expired_at" in columns:
        expired_select = "draws_expired_at"
    else:
        # Dry-run on a legacy schema must stay strictly read-only.
        expired_select = "NULL AS draws_expired_at"
    protection = pending_decision_protections(db)
    canceled_games = _confirmed_canceled_games(db)
    graded_keys = _graded_revision_keys(db, league, roster)
    base_query = """SELECT league,roster,player,game,date,week,scoring_version,model_version,
                           forecast_id,issued_at,tipoff,lead_hours,forecast_basis,quantiles,
                           draws,{expired},scoring_weights
                    FROM scorecard_inputs
                    WHERE forecast_basis='assumes_playing'""".format(expired=expired_select)
    args = []
    if league is not None:
        base_query += " AND league=?"
        args.append(str(league))
    if roster is not None:
        base_query += " AND roster=?"
        args.append(str(roster))
    base_query += " ORDER BY league,roster,player,game,issued_at"
    names = ("league", "roster", "player", "game", "date", "week", "scoring_version",
             "model_version", "forecast_id", "issued_at", "tipoff", "lead_hours",
             "forecast_basis", "quantiles", "draws", "draws_expired_at",
             "scoring_weights")
    rows = [dict(zip(names, values)) for values in db.execute(base_query, args)]
    status_query = """SELECT COUNT(*) FROM scorecard_inputs
                      WHERE forecast_basis!='assumes_playing'"""
    status_args = []
    if league is not None:
        status_query += " AND league=?"
        status_args.append(str(league))
    if roster is not None:
        status_query += " AND roster=?"
        status_args.append(str(roster))
    summary.update({
        "totalInputs": len(rows),
        "nonPlayingStatusInputsRetained": db.execute(status_query, status_args).fetchone()[0],
        "protectedForecastIds": len(protection["forecastIds"]),
        "pendingDecisions": protection["pendingDecisions"],
        "pendingDecisionIds": protection["pendingDecisionIds"],
        "decisionProtectionSupported": protection["supported"],
        "decisionProtectionWarnings": list(protection["warnings"]),
    })
    appearance_cache = {}
    schedule_cache = {}
    input_cache = {}
    threshold_cache = {}
    appearance_resolver = None
    updates = []
    if not dry_run:
        from . import scorecard as sc
        appearance_resolver = sc._new_appearance_resolver(db)
        db.execute("SAVEPOINT p1t4_maintenance")
    try:
        for row in rows:
            if row["draws_expired_at"] is not None:
                summary["alreadyExpiredInputs"] += 1
                continue
            tipoff = _parse_ts(row["tipoff"])
            if tipoff is None:
                summary["invalidTipoffInputs"] += 1
                continue
            if tipoff > cutoff:
                summary["withinWindowInputs"] += 1
                continue
            if _input_protected(row, protection):
                summary["decisionProtectedInputs"] += 1
                continue
            try:
                row_weights = json.loads(row.get("scoring_weights") or "{}")
            except (TypeError, ValueError):
                row_weights = {}
            if not isinstance(row_weights, dict):
                row_weights = {}
            result_state, authoritative, provisional = _appearance_evidence_state(
                db, row["game"], row["player"], row_weights, appearance_cache,
                as_of=now_dt.isoformat(),
                appearance_resolver=appearance_resolver)
            final_min = 0.0 if result_state == "verified_dnp" else (
                1.0 if result_state == "verified_played" else None)
            if result_state == "missing_final":
                if str(row["game"]) not in canceled_games:
                    summary["pendingInputsProtected"] += 1
                    continue
                summary["confirmedCanceledInputs"] += 1
                final_min = 0.0
            elif result_state == "unknown_incomplete":
                # Unknown/incomplete status or minutes is pending, never a
                # verified DNP: keep the raw draws until evidence is corrected.
                summary["unknownEvidenceInputsProtected"] += 1
                summary["pendingInputsProtected"] += 1
                continue
            elif result_state == "corrupt_contradictory":
                summary["corruptEvidenceInputsProtected"] += 1
                summary["pendingInputsProtected"] += 1
                continue
            elif result_state == "verified_played" and authoritative and (
                    graded_keys is None or _revision_key(row) not in graded_keys):
                # A played final that exists but has not yet been graded must
                # keep its draws until update_scorecard records the grade.
                # Provisional unverified-discipline revisions are handled by
                # the explicit provisional summary path and may expire once
                # compact distribution evidence is retained.
                summary["ungradedInputsProtected"] += 1
                continue
            draw_len = len(row["draws"] or b"")
            if dry_run:
                summary["wouldExpireInputs"] += 1
                summary["wouldExpireDrawBytes"] += draw_len
                if draw_len:
                    summary["wouldWriteEvidenceInputs"] += 1
                if final_min is not None:
                    summary["wouldRegradeKnownFinals"] += 1
                continue
            revision = _maintenance_revision(
                db, row, input_cache, schedule_cache, as_of=now_dt.isoformat())
            evidence_ready = True
            raw_draws = revision.get("draws")
            if raw_draws is None or (hasattr(raw_draws, "__len__") and not len(raw_draws)):
                raw_draws = None
            if raw_draws is None and draw_len:
                try:
                    parsed_draws = sc.unpack(row["draws"])
                except (TypeError, ValueError, EOFError, OSError, zlib.error):
                    parsed_draws = None
                if parsed_draws:
                    try:
                        import numpy as np
                        raw_draws = np.asarray(parsed_draws, dtype=float)
                    except (TypeError, ValueError):
                        raw_draws = None
            if raw_draws is not None and len(raw_draws):
                try:
                    info = sc._store_distribution_evidence(
                        db, revision, raw_draws, now=now_dt)
                except (TypeError, ValueError):
                    info = None
                if info is None:
                    evidence_ready = False
                elif info["changed"]:
                    summary["evidenceRowsWritten"] += 1
                    if info["repaired"]:
                        summary["evidenceRowsRepaired"] += 1
            else:
                # No raw draws available to compact: only expire when exact
                # stored histogram evidence already exists and validates.
                existing_evidence, _, _ = sc._load_distribution_evidence(db, revision)
                if existing_evidence is None:
                    evidence_ready = False
            if not evidence_ready:
                # Do not destroy the only copy of a distribution that could not
                # be compacted into exact histogram evidence.
                summary["invalidDistributionInputsProtected"] += 1
                continue
            if final_min is not None:
                thresholds = _maintenance_thresholds(
                    db, row["league"], row["scoring_version"], threshold_cache)
                existing = sc._fetch_grade_record_for_revision(db, revision)
                state = sc._grade_revision_state(
                    db, revision, thresholds, existing_record=existing,
                    as_of=now_dt.isoformat(),
                    appearance_resolver=appearance_resolver)
                detail = sc._grade_state_detail(state)
                detail["maintenanceRegrade"] = True
                changed = sc._persist_revision_state(
                    db, revision, state, existing, now=now_dt, detail=detail)
                summary["knownFinalsEvaluated"] += 1
                status = state.get("status")
                if status == "graded":
                    if changed:
                        summary["gradesUpdated"] += 1
                    else:
                        summary["gradesUnchanged"] += 1
                elif status == "provisional":
                    summary["provisionalSummaries"] += 1
                    if changed:
                        summary["gradesRemovedProvisional"] += 1
                elif status == "pending_evidence":
                    summary["pendingEvidenceInputs"] += 1
                    if changed:
                        summary["gradesRemovedUnknownEvidence"] += 1
                elif status == "unavailable":
                    if changed:
                        summary["gradesInvalidated"] += 1
                elif status in {"excluded_nonappearance", "excluded_timing"}:
                    if changed:
                        summary["gradesRemoved"] += 1
            updates.append((EMPTY_DRAWS, now_dt.isoformat(), row["league"], row["roster"],
                            row["player"], row["game"], row["scoring_version"],
                            row["model_version"], row["issued_at"]))
            summary["expiredInputs"] += 1
            summary["expiredDrawBytes"] += draw_len
        if updates:
            db.executemany("""UPDATE scorecard_inputs SET draws=?, draws_expired_at=?
                              WHERE league=? AND roster=? AND player=? AND game=?
                                AND scoring_version=? AND model_version=? AND issued_at=?
                                AND draws_expired_at IS NULL""", updates)
        if not dry_run:
            db.execute("RELEASE SAVEPOINT p1t4_maintenance")
    except Exception:
        if not dry_run:
            db.execute("ROLLBACK TO SAVEPOINT p1t4_maintenance")
            db.execute("RELEASE SAVEPOINT p1t4_maintenance")
        raise
    if dry_run:
        expired_total = summary["alreadyExpiredInputs"]
        summary["expiredDrawInputsIfApplied"] = (summary["alreadyExpiredInputs"]
                                                 + summary["wouldExpireInputs"])
        summary["retainedFullDrawInputsIfApplied"] = max(
            0, summary["totalInputs"] - summary["expiredDrawInputsIfApplied"])
    else:
        expired_total = summary["alreadyExpiredInputs"] + summary["expiredInputs"]
    summary["expiredDrawInputs"] = expired_total
    summary["retainedFullDrawInputs"] = max(0, summary["totalInputs"] - expired_total)
    summary["distributionEvidenceRows"] = _table_count(
        db, "scorecard_distribution_evidence")
    summary["gradeAuditRows"] = _table_count(db, "scorecard_grade_audit")
    return summary

def _snapshot_body_digest(body):
    """Deterministic digest of a stored snapshot body."""
    from . import revision_store
    try:
        return revision_store.body_digest(body)
    except Exception:
        raw = bytes(body) if isinstance(body, (bytes, bytearray, memoryview)) else b""
        return hashlib.sha256(raw).hexdigest()


def snapshot_timestamp_inventory(db, league=None, roster=None):
    """Return retained snapshot rows with parsed canonical UTC instants.

    Invalid/unparseable timestamps are kept in ``invalid`` with explicit
    warnings; they never enter the chronological order used for deletion.
    Equivalent offset spellings share one canonical instant but retain their
    exact stored ``issued`` identity.
    """
    inventory = {
        "rows": [], "valid": [], "invalid": [], "warnings": [],
        "earliest": None, "latest": None,
    }
    if not _table_columns(db, "snapshots"):
        return inventory
    query = "SELECT league,roster,issued,body FROM snapshots"
    clauses = []
    args = []
    if league is not None:
        clauses.append("league=?")
        args.append(str(league))
    if roster is not None:
        clauses.append("roster=?")
        args.append(str(roster))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    try:
        raw_rows = db.execute(query, args).fetchall()
    except sqlite3.Error:
        return inventory
    valid = []
    invalid = []
    for league_id, roster_id, issued, body in raw_rows:
        item = {
            "league": str(league_id) if league_id is not None else None,
            "roster": str(roster_id) if roster_id is not None else None,
            "issued": issued, "body": body,
            "instant": utc_order.parse_instant(issued),
        }
        if item["instant"] is None:
            invalid.append(item)
            inventory["warnings"].append(
                f"snapshot {league_id}/{roster_id} has unparseable issued "
                f"timestamp {issued!r}; retained until resolved")
        else:
            valid.append(item)
    valid.sort(key=lambda item: (item["instant"], str(item["issued"])),
               reverse=True)
    invalid.sort(key=lambda item: str(item["issued"]), reverse=True)
    inventory["valid"] = valid
    inventory["invalid"] = invalid
    inventory["rows"] = valid + invalid
    if valid:
        inventory["earliest"] = min(item["instant"] for item in valid)
        inventory["latest"] = max(item["instant"] for item in valid)
    return inventory


def _record_snapshot_conflict_once(db, league, roster, existing, incoming,
                                   resolution="equivalent_timestamp_payload_conflict_retained",
                                   detail=None):
    """Record an explicit snapshot identity conflict if supported."""
    if not _table_columns(db, "publication_conflicts"):
        return False
    candidate_issued = str(incoming["issued"])
    existing_issued = str(existing["issued"])
    try:
        found = db.execute(
            """SELECT 1 FROM publication_conflicts
               WHERE league=? AND roster=? AND candidate_issued=?
                 AND existing_issued=? AND resolution=?""",
            (str(league), str(roster), candidate_issued,
             existing_issued, resolution)).fetchone()
        if found:
            return False
        from . import revision_store
        revision_store.record_publication_conflict(
            db, league=str(league), roster=str(roster),
            candidate_issued=candidate_issued,
            existing_issued=existing_issued,
            existing_sha256=_snapshot_body_digest(existing["body"]),
            incoming_sha256=_snapshot_body_digest(incoming["body"]),
            resolution=resolution,
            detail=(detail or
                    ("legacy snapshots share one canonical UTC instant with "
                     "different immutable payloads; both retained")))
        return True
    except sqlite3.Error:
        return False


def prune_snapshots(db, league, roster, keep=24):
    """Apply the rolling snapshot window while protecting pending decisions.

    Rows are ordered by their actual canonical UTC instant, not raw SQL text,
    and equivalent offset spellings count as one immutable revision identity
    (both stored keys are kept together).  Unparseable timestamps and
    conflicting equivalent-instant payloads are preserved with explicit
    warnings; conflicting rows also get an audit entry when supported.
    """
    keep = int(keep)
    if keep < 1:
        raise ValueError("keep must be at least 1")
    protection = pending_decision_protections(db)
    result = {
        "deleted": 0, "protected": 0, "protectedIssued": [],
        "retained": 0,
        "pendingDecisions": protection["pendingDecisions"],
        "pendingDecisionIds": list(protection["pendingDecisionIds"]),
        "decisionProtectionSupported": protection["supported"],
        "decisionProtectionWarnings": list(protection["warnings"]),
        "warnings": [],
        "invalidIssued": [],
        "conflictingIssued": [],
        "identityConflicts": [],
        "retainedBeyondWindow": [],
    }
    if not _table_columns(db, "snapshots"):
        return result
    inventory = snapshot_timestamp_inventory(db, league=league, roster=roster)
    result["warnings"].extend(inventory["warnings"])
    result["invalidIssued"] = [
        item["issued"] for item in inventory["invalid"]]
    valid = inventory["valid"]
    total_rows = len(valid) + len(inventory["invalid"])
    groups = {}
    for item in valid:
        groups.setdefault(item["instant"], []).append(item)
    ordered_instants = sorted(groups, reverse=True)
    keep_instants = set(ordered_instants[:keep])

    # D16: use the shared canonical identity resolver for conflict and
    # ineligible (row/payload timestamp disagreement, malformed body) groups so
    # retention preserves every conflicting stored body and audit history.
    identity_resolution = snapshot_identity.resolve_snapshot_rows(
        db, league=str(league), roster=str(roster))
    identity_groups = {
        group["instant"]: group for group in identity_resolution["groups"]}
    conflict_groups = {}
    for instant, items in groups.items():
        items_sorted = sorted(items, key=lambda item: str(item["issued"]))
        digests = {_snapshot_body_digest(item["body"]) for item in items_sorted}
        identity_group = identity_groups.get(instant)
        identity_conflict = bool(
            identity_group is not None
            and (identity_group["status"] != "eligible"
                 or identity_group.get("skippedRows")))
        if len(digests) > 1 or identity_conflict:
            reason = ((identity_group or {}).get("reason")
                      or ("equivalent_timestamp_payload_conflict"
                          if len(digests) > 1 else None)
                      or "snapshot_identity_conflict")
            conflict_groups[instant] = items_sorted
            result["conflictingIssued"].extend(
                item["issued"] for item in items_sorted)
            result["identityConflicts"].append({
                "issued": sorted(str(item["issued"]) for item in items_sorted),
                "canonicalInstant": instant.isoformat(),
                "reason": reason,
                "status": ((identity_group or {}).get("status")
                           or ("conflict" if len(digests) > 1
                               else "ineligible")),
            })
            result["warnings"].append(
                f"snapshots {league}/{roster} at canonical instant "
                f"{instant.isoformat()} have an identity conflict "
                f"({reason}); retained all conflicting legacy rows")
            if len(digests) > 1:
                for extra in items_sorted[1:]:
                    _record_snapshot_conflict_once(
                        db, league, roster, items_sorted[0], extra)
            elif len(items_sorted) == 1:
                _record_snapshot_conflict_once(
                    db, league, roster, items_sorted[0], items_sorted[0],
                    resolution="snapshot_identity_conflict_retained",
                    detail=(
                        "snapshot identity conflict/ineligible row retained "
                        f"with its exact stored key and body ({reason})"))
            else:
                for extra in items_sorted[1:]:
                    _record_snapshot_conflict_once(
                        db, league, roster, items_sorted[0], extra,
                        resolution="snapshot_identity_conflict_retained",
                        detail=(
                            "snapshot identity conflict/ineligible rows "
                            f"retained ({reason})"))

    to_delete = []
    for instant in ordered_instants:
        if instant in keep_instants:
            continue
        items = sorted(groups[instant], key=lambda item: str(item["issued"]),
                       reverse=True)
        for item in items:
            issued = item["issued"]
            if instant in conflict_groups:
                result["retainedBeyondWindow"].append(issued)
                continue
            if _snapshot_protected(league, roster, issued, item["body"],
                                   protection):
                result["protectedIssued"].append(issued)
                result["retainedBeyondWindow"].append(issued)
                continue
            to_delete.append(issued)
    if to_delete:
        db.execute("SAVEPOINT c22_prune_snapshots")
        try:
            for issued in to_delete:
                db.execute(
                    """DELETE FROM snapshots
                       WHERE league=? AND roster=? AND issued=?""",
                    (str(league), str(roster), issued))
            db.execute("RELEASE SAVEPOINT c22_prune_snapshots")
        except Exception:
            db.execute("ROLLBACK TO SAVEPOINT c22_prune_snapshots")
            db.execute("RELEASE SAVEPOINT c22_prune_snapshots")
            raise
    result["deleted"] = len(to_delete)
    result["protected"] = len(result["protectedIssued"])
    result["retained"] = total_rows - result["deleted"]
    for warning in result["warnings"]:
        warnings_module.warn(warning, stacklevel=2)
    return result


def revision_status(db, league, roster, issued_at, forecast_id=None):
    """Report whether an exact forecast revision is retained or expired.

    Task 4's ``lock-in record``/``lock-in finalize`` can use this to fail with
    ``FORECAST_REVISION_EXPIRED`` and its ``issuedAt`` when an exact snapshot is
    gone, while the original decision log remains readable. Retained compact
    input metadata is reported separately from full draw availability.
    """
    issued_dt = _parse_ts(issued_at)
    if issued_dt is None:
        raise ValueError("issuedAt needs an explicit timezone")
    issued_text = issued_dt.isoformat()
    requested = str(forecast_id) if forecast_id is not None else None
    if _table_columns(db, "snapshots"):
        # D16: exact revision availability uses the shared canonical snapshot
        # identity resolver so a conflicted/ineligible retained row reports a
        # specific status instead of "available".
        resolution = snapshot_identity.resolve_snapshot_rows(
            db, league=str(league), roster=str(roster))
        selection = snapshot_identity.select_snapshot(
            resolution, requested_issued_at=issued_dt, allow_fallback=False,
            purpose="retention_revision_status")
        if selection["available"]:
            identity = selection["identity"]
            available = {
                "status": "available", "code": None, "source": "snapshot",
                "issuedAt": issued_text, "snapshotRetained": True,
                "retainedMetadata": True, "drawsExpired": False,
                "snapshotResolution": selection.get("resolution"),
                "equivalentStoredKeys": list(
                    identity.get("equivalentStoredKeys") or []),
                "selectedStoredIssued": identity["representativeStoredIssued"],
            }
            if requested is None:
                return {**available, "forecastIdPresent": None}
            if _snapshot_has_forecast_ids(identity["bodyBytes"], {requested}):
                return {**available, "forecastIdPresent": True}
            return {**available, "status": "missing",
                    "code": FORECAST_REVISION_MISSING,
                    "error": FORECAST_REVISION_MISSING,
                    "forecastIdPresent": False,
                    "message": ("The saved snapshot at issuedAt is retained, but it does "
                                "not contain the requested forecastId revision.")}
        if selection["status"] in ("unavailable_conflict",
                                   "unavailable_ineligible"):
            kind = ("conflict" if selection["status"] == "unavailable_conflict"
                    else "ineligible")
            code = selection.get("code") or snapshot_identity.SNAPSHOT_IDENTITY_CONFLICT
            return {
                "status": kind, "code": code, "error": code,
                "source": "snapshot_identity", "issuedAt": issued_text,
                "snapshotRetained": True, "forecastId": requested,
                "retainedMetadata": False, "drawsExpired": False,
                "forecastIdPresent": None,
                "identityStatus": selection.get("identityStatus"),
                "detail": selection.get("detail"),
                "snapshotResolution": selection.get("resolution"),
                "message": ("The saved snapshot at issuedAt is retained but is "
                            f"{kind} under snapshot identity rules: {code}"),
            }
    metadata_rows = []
    input_columns = _table_columns(db, "scorecard_inputs")
    if input_columns:
        expired_column = ("draws_expired_at" if "draws_expired_at" in input_columns
                          else "NULL")
        for forecast, basis, expired_at, issued in db.execute(
                f"""SELECT forecast_id,forecast_basis,{expired_column},issued_at
                    FROM scorecard_inputs WHERE league=? AND roster=?""",
                (str(league), str(roster))):
            if _parse_ts(issued) != issued_dt:
                continue
            if requested is not None and str(forecast) != requested:
                continue
            metadata_rows.append((forecast, basis, expired_at))
    playing = [row for row in metadata_rows if row[1] == "assumes_playing"]
    draws_expired = bool(playing) and all(row[2] is not None for row in playing)
    retained_metadata = bool(metadata_rows)
    return {
        "status": "expired",
        "code": FORECAST_REVISION_EXPIRED,
        "error": FORECAST_REVISION_EXPIRED,
        "source": "expired",
        "issuedAt": issued_text,
        "snapshotRetained": False,
        "forecastId": requested,
        "retainedMetadata": retained_metadata,
        "metadataRows": len(metadata_rows),
        "drawsExpired": draws_expired,
        "message": ("Forecast revision expired; the original decision log remains readable. "
                    "Request a refresh or select a retained revision."),
    }


# ---------------------------------------------------------------------------
# Compact historical input retention (A13c) — separate opt-in path

def compact_input_coverage(db, **kwargs):
    """Report compact historical input coverage/expiry (see input_retention)."""
    from . import input_retention
    return input_retention.compact_input_coverage(db, **kwargs)


def expire_compact_inputs(db, **kwargs):
    """Opt-in compact historical input expiry (off by default; audited)."""
    from . import input_retention
    return input_retention.expire_compact_inputs(db, **kwargs)


def resolve_compact_input_retention_days(explicit=None, env=None):
    from . import input_retention
    return input_retention.resolve_retention_days(explicit, env=env)
