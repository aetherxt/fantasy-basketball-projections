"""Versioned opportunity features from archive play-by-play.

The archive ``game_events`` table contains enough information for two
opportunity feature groups that are observable without a second provider:

* opponent live-ball turnovers for steals;
* opponent near-rim field-goal attempts for blocks.

Rebound chances and potential assists are not available in the credited
play-by-play feed, so the per-minute Gamma-Poisson baseline is retained for
rebounds and assists.

Raw Parquet files are read through ``sources.archive_files`` in its temporary
directory. Only compact, versioned feature rows and metadata are written to the
local SQLite database.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sqlite3
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import numpy as np

from . import feature_revisions
from . import sources

FEATURE_VERSION = "opportunity-events-1"
MODEL_VERSION = "opportunity-rates-1"
SOURCE = "billmill-nba-archive:game_events+team_game_logs+player_game_logs"

LIVE_BALL_TURNOVER_SUBTYPES = frozenset({"bad pass", "lost ball"})
NEAR_RIM_DISTANCE_FEET = 4
STEAL_CREDIT = re.compile(r"\bSTEAL \(\d+ STL\)\s*$", re.I)
BLOCK_CREDIT = re.compile(r"\bBLOCK \(\d+ BLK\)\s*$", re.I)

STAT_CONFIG = {
    "stl": {
        # In the player's own team-game row ``feature`` is the opponent's
        # live-ball turnovers per opponent possession; for a future target
        # ``teamFeature`` is the opponent's own committed rate.
        "feature": "opponentLiveBallTurnoversPer100",
        "teamFeature": "liveBallTurnoversCommittedPer100",
        "description": "opponent live-ball turnovers per 100 possessions",
        "defaultOpportunityRate": 0.10,
        "defaultMinutesRate": 0.90,
    },
    "blk": {
        "feature": "opponentNearRimFgaPer100",
        "teamFeature": "nearRimFgaPer100",
        "description": "opponent near-rim field-goal attempts per 100 possessions",
        "defaultOpportunityRate": 0.035,
        "defaultMinutesRate": 0.50,
    },
}

ROLE_BUCKETS = ("starter_heavy", "starter_rotation", "bench_heavy",
                "bench_rotation", "bench_limited")
PRIOR_SHAPE = 3.0
COHORT_PRIOR_EXPOSURE = {"opportunity": 40.0, "minutes": 4.0}
MIN_ROLE_HISTORY = 3
ROLLING_WINDOW = 15
ROLLING_LOOKBACK_DAYS = 60
MIN_OPPONENT_GAMES = 5

REBOUND_ASSIST_BLOCKER = {
    "reboundChances": {
        "available": False,
        "reason": ("game_events action_type Rebound rows are credited rebounds only "
                   "(one row per credited rebound) with shot x/y coordinates, not "
                   "player-level rebound-chance or tracking data. Team missed shots "
                   "would be a team exposure, not an individual player opportunity."),
        "baselineRetained": "offensive/defensive rebounds: current per-minute Gamma-Poisson",
    },
    "potentialAssists": {
        "available": False,
        "reason": ("game_events has no Pass action rows; assists appear only as "
                   "'(Passer N AST)' suffixes on Made Shot descriptions, with no "
                   "passes to missed shots or tracking data for potential assists."),
        "baselineRetained": "assists: current per-minute Gamma-Poisson",
    },
}


def _pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4, mtime=0)


def _unpack(value):
    return json.loads(gzip.decompress(value))


def _utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def _utc_iso(value=None):
    if value is None:
        return _utc_now().isoformat()
    if isinstance(value, str):
        text = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
    elif isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        raise ValueError("invalid timestamp")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def _date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def availability_timestamp(day):
    """Conservative post-game availability timestamp for a game date.

    A late West Coast game can finish after 04:00 UTC the next day, so a date's
    features become available at noon UTC the following day. Date-level replay
    origins on the game date itself therefore cannot use that game's events.
    """
    observed = _date(day)
    return (observed + timedelta(days=1)).isoformat() + "T12:00:00+00:00"


def _cutoff_timestamp(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(value, date):
        # Date-only cutoffs cover the whole calendar day for compatibility with
        # the role/knownFrom API, but a same-day game's availableFrom is still
        # the following day at noon UTC and is therefore excluded.
        return datetime(value.year, value.month, value.day, 23, 59, 59,
                        tzinfo=timezone.utc)
    text = str(value)
    if len(text) <= 10:
        d = date.fromisoformat(text[:10])
        return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=timezone.utc)
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_timestamp(value):
    return _cutoff_timestamp(value)


def definitions():
    return {
        "featureVersion": FEATURE_VERSION,
        "modelVersion": MODEL_VERSION,
        "source": SOURCE,
        "sourceTables": ["game_events", "team_game_logs", "player_game_logs"],
        "liveBallTurnoverDefinition": (
            "A Turnover event with sub_type 'Bad Pass' or 'Lost Ball'. "
            "Out-of-bounds variants, offensive fouls, travels, shot-clock and "
            "other dead-ball violations are excluded. Explicit archive STEAL "
            "credit rows confirm the same action-level event."
        ),
        "liveBallTurnoverSubtypes": sorted(LIVE_BALL_TURNOVER_SUBTYPES),
        "nearRimShotDefinition": (
            "A field-goal event (is_field_goal true) with shot_distance <= 4 feet; "
            "made and missed attempts both count as opportunities."
        ),
        "nearRimDistanceFeet": NEAR_RIM_DISTANCE_FEET,
        "availabilityRule": (
            "observation date + 1 day at 12:00:00+00:00 (conservative post-game "
            "UTC timestamp); replay filters available_from <= cutoff."
        ),
        "blockedFeatures": REBOUND_ASSIST_BLOCKER,
    }


def classify_turnover(sub_type, paired_steal=False):
    """Return 'live_ball', 'dead_ball', or None for a non-turnover subtype."""
    if paired_steal:
        return "live_ball"
    if sub_type is None:
        return None
    normalized = str(sub_type).strip().lower()
    if not normalized:
        return None
    return "live_ball" if normalized in LIVE_BALL_TURNOVER_SUBTYPES else "dead_ball"


def _is_turnover(action_type):
    return str(action_type or "").strip().lower() == "turnover"


def _team_game_fields(row):
    game = str(row.get("game_id") or row.get("game") or "")
    team = str(row.get("team_id") or row.get("team") or "")
    opponent = str(row.get("opp_team_id") or row.get("opponent") or "")
    day = row.get("game_date") or row.get("date")
    if not game or not team or not opponent or day is None:
        return None
    try:
        date_str = _date(day).isoformat()
    except (ValueError, TypeError):
        return None
    poss = row.get("poss", row.get("possessions"))
    try:
        poss = float(poss) if poss is not None else None
    except (TypeError, ValueError):
        poss = None
    return {
        "game": game, "team": team, "opponent": opponent, "date": date_str,
        "possessions": poss,
        "boxScoreSteals": row.get("stl"),
        "boxScoreBlocks": row.get("blk"),
        "boxScoreTurnovers": row.get("tov"),
        "boxScoreFga": row.get("fga"),
        "boxScoreFgm": row.get("fgm"),
        "season": row.get("season"),
    }


def derive_event_features(events, team_games, *, cutoff=None, computed_at=None,
                          return_evidence=False):
    """Derive compact team-game opportunity features from archive rows.

    ``events`` may be any iterable of game-event dictionaries; ``team_games``
    may contain raw ``team_game_logs`` rows or compact team-game rows. The
    function never writes raw rows anywhere.
    """
    computed = _utc_iso(computed_at)
    cutoff_day = _date(cutoff) if cutoff is not None else None
    normalized_games = []
    game_lookup = {}
    for row in team_games:
        fields = _team_game_fields(row)
        if fields is None:
            continue
        if cutoff_day is not None and _date(fields["date"]) > cutoff_day:
            continue
        normalized_games.append(fields)
        game_lookup[(fields["game"], fields["team"])] = fields

    counts = defaultdict(lambda: defaultdict(int))
    raw_events = 0
    fg_events = 0
    missing_distance = 0
    for row in events:
        raw_events += 1
        game = str(row.get("game_id") or "")
        team = str(row.get("team_id") or "")
        if not game or not team:
            continue
        action = str(row.get("action_type") or "").strip()
        subtype = row.get("sub_type")
        description = row.get("description") or ""
        if _is_turnover(action):
            klass = classify_turnover(subtype)
            key = (game, team)
            if klass == "live_ball":
                counts[key]["liveBallTurnoversCommitted"] += 1
            elif klass == "dead_ball":
                counts[key]["deadBallTurnoversCommitted"] += 1
        if not action.strip():
            if STEAL_CREDIT.search(description):
                counts[(game, team)]["stealsCredited"] += 1
            elif BLOCK_CREDIT.search(description):
                counts[(game, team)]["blocksCredited"] += 1
        if bool(row.get("is_field_goal")):
            fg_events += 1
            distance = row.get("shot_distance")
            if distance is None:
                missing_distance += 1
            else:
                try:
                    near = float(distance) <= NEAR_RIM_DISTANCE_FEET
                except (TypeError, ValueError):
                    near = False
                if near:
                    counts[(game, team)]["nearRimFga"] += 1
                    if str(row.get("shot_result") or "").strip().lower() == "made":
                        counts[(game, team)]["nearRimFgm"] += 1

    features = []
    for own in normalized_games:
        game, team, opponent = own["game"], own["team"], own["opponent"]
        opp = game_lookup.get((game, opponent))
        own_counts = counts.get((game, team), {})
        opp_counts = counts.get((game, opponent), {})
        own_poss = own.get("possessions")
        opp_poss = opp.get("possessions") if opp is not None else own_poss
        if own_poss is not None and own_poss <= 0:
            own_poss = None
        if opp_poss is not None and opp_poss <= 0:
            opp_poss = None
        own_poss_denom = opp_poss if opp_poss is not None else own_poss
        own_live = int(own_counts.get("liveBallTurnoversCommitted", 0))
        own_dead = int(own_counts.get("deadBallTurnoversCommitted", 0))
        own_near = int(own_counts.get("nearRimFga", 0))
        own_near_made = int(own_counts.get("nearRimFgm", 0))
        opp_live = int(opp_counts.get("liveBallTurnoversCommitted", 0))
        opp_near = int(opp_counts.get("nearRimFga", 0))

        def rate(count, denom):
            if denom is None or denom <= 0:
                return None
            return round(100.0 * count / denom, 5)

        feature = {
            "featureVersion": FEATURE_VERSION,
            "source": SOURCE,
            "game": game,
            "team": team,
            "opponent": opponent,
            "date": own["date"],
            "observedDate": own["date"],
            "availableFrom": availability_timestamp(own["date"]),
            "computedAt": computed,
            "season": own.get("season"),
            "teamPossessions": own_poss,
            "opponentPossessions": opp_poss,
            "liveBallTurnoversCommitted": own_live,
            "deadBallTurnoversCommitted": own_dead,
            "stealsCredited": int(own_counts.get("stealsCredited", 0)),
            "blocksCredited": int(own_counts.get("blocksCredited", 0)),
            "nearRimFga": own_near,
            "nearRimFgm": own_near_made,
            "nearRimFgaMissed": max(0, own_near - own_near_made),
            "opponentLiveBallTurnovers": opp_live,
            "opponentNearRimFga": opp_near,
            "liveBallTurnoversCommittedPer100": rate(own_live, own_poss),
            "nearRimFgaPer100": rate(own_near, own_poss),
            "opponentLiveBallTurnoversPer100": rate(opp_live, own_poss_denom),
            "opponentNearRimFgaPer100": rate(opp_near, own_poss_denom),
            "boxScoreSteals": own.get("boxScoreSteals"),
            "boxScoreBlocks": own.get("boxScoreBlocks"),
            "boxScoreTurnovers": own.get("boxScoreTurnovers"),
            "boxScoreFga": own.get("boxScoreFga"),
            "boxScoreFgm": own.get("boxScoreFgm"),
        }
        features.append(feature)
    features.sort(key=lambda item: (item["date"], item["game"], item["team"]))
    if not return_evidence:
        return features
    dates = [f["date"] for f in features]
    evidence = {
        "rawEventRows": raw_events,
        "fieldGoalEvents": fg_events,
        "fieldGoalsMissingShotDistance": missing_distance,
        "turnoverEvents": sum(f["liveBallTurnoversCommitted"] + f["deadBallTurnoversCommitted"]
                              for f in features),
        "liveBallTurnovers": sum(f["liveBallTurnoversCommitted"] for f in features),
        "deadBallTurnovers": sum(f["deadBallTurnoversCommitted"] for f in features),
        "nearRimFieldGoals": sum(f["nearRimFga"] for f in features),
        "explicitStealCredits": sum(f["stealsCredited"] for f in features),
        "explicitBlockCredits": sum(f["blocksCredited"] for f in features),
        "teamGameRows": len(normalized_games),
        "featureRows": len(features),
        "games": len({f["game"] for f in features}),
        "dateMin": min(dates) if dates else None,
        "dateMax": max(dates) if dates else None,
    }
    return features, evidence


def ensure_schema(db):
    db.executescript("""
      CREATE TABLE IF NOT EXISTS opportunity_features (
        game TEXT NOT NULL, team TEXT NOT NULL, date TEXT NOT NULL,
        feature_version TEXT NOT NULL, available_from TEXT NOT NULL,
        source TEXT NOT NULL, computed_at TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(game, team, feature_version)
      ) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS opportunity_features_team_available
        ON opportunity_features(team, available_from);
      CREATE INDEX IF NOT EXISTS opportunity_features_date
        ON opportunity_features(date);
      CREATE TABLE IF NOT EXISTS inputs (
        name TEXT PRIMARY KEY, body BLOB NOT NULL
      ) WITHOUT ROWID;
    """)


def store_features(db, features, *, replace=True, verified_backdated=False,
                   source=None, available_basis=None, evidence_quality=None,
                   retrospective_approximation=None, definition_key=None,
                   commit=True):
    """Store opportunity features as append-only point-in-time revisions.

    The legacy ``opportunity_features`` table keeps the current newest row for
    backward compatibility; the sidecar ``feature_revisions`` store preserves
    every nonoverlapping availability interval and uses the shared resolver.
    """
    ensure_schema(db)
    feature_revisions.ensure_ready(db)
    input_rows = list(features)
    selected = input_rows
    if not replace:
        # Preserve legacy INSERT OR IGNORE behavior: an existing logical row
        # for (game, team, feature_version) ignores later inputs.
        existing = {
            (str(game), str(team), str(version))
            for game, team, version in db.execute(
                "SELECT game, team, feature_version FROM opportunity_features")
        }
        try:
            existing.update(
                (str(game), str(subject), str(version))
                for game, subject, version in db.execute(
                    "SELECT game,subject,feature_version FROM feature_revisions "
                    "WHERE kind=?", (feature_revisions.OPPORTUNITY,)))
        except Exception:
            pass
        filtered = []
        for feature in input_rows:
            key = (str(feature["game"]), str(feature["team"]),
                   str(feature.get("featureVersion") or FEATURE_VERSION))
            if key in existing:
                continue
            existing.add(key)
            filtered.append(feature)
        selected = filtered

    def legacy_writer(connection, plan):
        rows = []
        for item in plan["accepted"]:
            if not item.get("_legacy_update"):
                continue
            body = dict(item["body"])
            rows.append((
                str(item["game"]), str(item["subject"]),
                str(item["date"] or body.get("date") or ""),
                str(item["feature_version"]), str(item["available_from"]),
                str(item["source"]),
                str(item["computed_at"] or _utc_now()),
                _pack(body),
            ))
        if rows:
            connection.executemany(
                "INSERT OR REPLACE INTO opportunity_features VALUES (?,?,?,?,?,?,?,?)",
                rows)

    feature_revisions.save_feature_revisions(
        db, feature_revisions.OPPORTUNITY, selected,
        default_version=FEATURE_VERSION, default_source=SOURCE,
        verified_backdated=verified_backdated, source=source,
        available_basis=available_basis, evidence_quality=evidence_quality,
        retrospective_approximation=retrospective_approximation,
        definition_key=definition_key, legacy_writer=legacy_writer,
        legacy_wrapper="opportunity", commit=commit)
    return len(input_rows)


def load_features(db, *, as_of=None, version=FEATURE_VERSION, team=None, opponent=None,
                  source=None, definition_key=None, all_sources=False):
    """Load compact features available no later than ``as_of``.

    Reads through the shared nonoverlapping feature-revision resolver, so a
    later availability correction never removes an earlier as-of row.  Raw
    legacy rows inserted without the writer remain readable and are explicitly
    flagged as legacy/proxy evidence.
    """
    try:
        resolver = feature_revisions.FeatureRevisionResolver(
            db, kinds=(feature_revisions.OPPORTUNITY,),
            feature_version=version, source=source,
            definition_key=definition_key)
        entries = resolver.resolved_series(
            feature_revisions.OPPORTUNITY, as_of=as_of,
            feature_version=version, source=source,
            definition_key=definition_key, all_sources=all_sources)
    except Exception as error:  # missing table on an old read-only database
        if "no such table" in str(error).lower():
            return []
        raise
    result = []
    for entry in entries:
        body = entry["body"]
        if team is not None and str(body.get("team", entry.get("subject"))) != str(team):
            continue
        if opponent is not None and str(body.get("opponent")) != str(opponent):
            continue
        result.append(body)
    result.sort(key=lambda item: (str(item.get("date", "")), str(item.get("game", "")),
                                  str(item.get("team", ""))))
    return result


def load_feature_history(db, game, team, *, version=FEATURE_VERSION, source=None,
                         definition_key=None):
    return feature_revisions.feature_history(
        db, feature_revisions.OPPORTUNITY, game, str(team),
        feature_version=version, source=source, definition_key=definition_key)


def resolve_feature(db, game, team, as_of=None, *, version=FEATURE_VERSION,
                    source=None, definition_key=None):
    return feature_revisions.resolve_feature_at(
        db, feature_revisions.OPPORTUNITY, game, str(team), as_of=as_of,
        feature_version=version, source=source, definition_key=definition_key)


def store_feature_metadata(db, season, evidence, *, computed_at=None, cutoff=None):
    ensure_schema(db)
    payload = {
        "featureVersion": FEATURE_VERSION,
        "source": SOURCE,
        "season": season,
        "computedAt": _utc_iso(computed_at),
        "cutoff": _date(cutoff).isoformat() if cutoff is not None else None,
        "evidence": evidence,
        "definitions": definitions(),
    }
    db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
               (f"opportunity_features:{FEATURE_VERSION}:{season}", _pack(payload)))
    db.commit()
    return payload


def _parquet_rows(path, columns, *, predicate=None):
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    available = set(parquet.schema_arrow.names)
    selected = [column for column in columns if column in available]
    for batch in parquet.iter_batches(columns=selected, batch_size=24_000):
        for row in batch.to_pylist():
            if predicate is None or predicate(row):
                yield row


def derive_features_from_paths(paths, *, cutoff=None, computed_at=None,
                               regular_season_only=True):
    """Read temporary archive Parquet paths and derive compact features."""
    if "team_game_logs" not in paths or "game_events" not in paths:
        raise ValueError("archive paths need team_game_logs and game_events")
    cutoff_day = _date(cutoff) if cutoff is not None else None
    team_rows = []
    team_columns = ["game_id", "team_id", "opp_team_id", "game_date", "season", "poss",
                    "stl", "blk", "tov", "fga", "fgm", "pace", "off_rating", "def_rating"]
    for row in _parquet_rows(paths["team_game_logs"], team_columns):
        game = str(row.get("game_id") or "")
        if regular_season_only and not game.startswith("002"):
            continue
        day = row.get("game_date")
        if day is None:
            continue
        if cutoff_day is not None and _date(day) > cutoff_day:
            continue
        team_rows.append(row)
    allowed_games = {str(row["game_id"]) for row in team_rows}
    event_columns = ["game_id", "team_id", "person_id", "period", "time", "action_type",
                     "sub_type", "description", "shot_result", "is_field_goal",
                     "shot_value", "shot_distance", "pts", "action_number"]
    events = _parquet_rows(
        paths["game_events"], event_columns,
        predicate=lambda row: str(row.get("game_id") or "") in allowed_games)
    return derive_event_features(events, team_rows, cutoff=cutoff, computed_at=computed_at,
                                 return_evidence=True)


def extract_archive_features(db, seasons, *, cutoff=None, computed_at=None, archive_dir=None):
    """Import derived opportunity features for archive seasons into ``db``."""
    computed = _utc_iso(computed_at)
    ensure_schema(db)
    outputs = []
    for season in seasons:
        with sources.archive_files(int(season), archive_dir) as paths:
            if "team_game_logs" not in paths or "game_events" not in paths:
                outputs.append({"season": int(season), "status": "unavailable",
                                "error": "archive tables missing"})
                continue
            features, evidence = derive_features_from_paths(
                paths, cutoff=cutoff, computed_at=computed)
        # Re-importing a season appends/updates point-in-time revisions rather
        # than deleting earlier legacy rows; prior observed history is never
        # destroyed by a repeated archive extraction. Season end year maps to
        # the NBA game-id season code (e.g. 2027 -> 00226...).
        code = f"002{(int(season) - 1) % 100:02d}%"
        extracted_games = {str(feature["game"]) for feature in features}
        existing_games = {
            str(row[0]) for row in db.execute(
                "SELECT game FROM opportunity_features WHERE feature_version=? AND game LIKE ?",
                (FEATURE_VERSION, code))
        }
        if cutoff is not None:
            cutoff_day = _date(cutoff).isoformat()
            stale_games = {
                str(game) for (game, day) in db.execute(
                    "SELECT game,date FROM opportunity_features WHERE feature_version=? AND game LIKE ? AND date>?",
                    (FEATURE_VERSION, code, cutoff_day))
            } - extracted_games
        else:
            stale_games = set()
        stored = store_features(db, features)
        if stale_games:
            # Explicitly preserve expired evidence rather than silently
            # deleting rows written by an earlier wider extraction.
            feature_revisions.expire_sidecar_where(
                db, feature_revisions.OPPORTUNITY, version=FEATURE_VERSION,
                reason="opportunity_archive_tighter_cutoff",
                predicate=lambda row: str(row.get("game")) in stale_games)
            db.execute(
                "DELETE FROM opportunity_features WHERE feature_version=? AND game LIKE ? AND date>?",
                (FEATURE_VERSION, code, cutoff_day))
            db.commit()
        metadata = store_feature_metadata(db, int(season), evidence, computed_at=computed,
                                          cutoff=cutoff)
        outputs.append({
            "season": int(season), "status": "ok", "featureRows": stored,
            "evidence": evidence, "computedAt": computed,
            "cutoff": metadata.get("cutoff"),
        })
    return {"featureVersion": FEATURE_VERSION, "source": SOURCE,
            "computedAt": computed, "seasons": outputs,
            "totalFeatureRows": sum(item.get("featureRows", 0) for item in outputs)}


def available_features(features, as_of=None):
    if as_of is None:
        return list(features)
    cutoff = _parse_timestamp(as_of)
    return [feature for feature in features
            if _parse_timestamp(feature.get("availableFrom")) <= cutoff]


def rolling_team_rates(features, team, as_of=None, window=ROLLING_WINDOW,
                       lookback_days=None):
    """Average a team's own pregame opportunity rates over recent available games."""
    team = str(team)
    cutoff = _parse_timestamp(as_of) if as_of is not None else None
    earliest = (cutoff.date() - timedelta(days=int(lookback_days))).isoformat() \
        if cutoff is not None and lookback_days is not None else None
    rows = []
    for feature in features:
        if str(feature.get("team")) != team:
            continue
        if cutoff is not None and _parse_timestamp(feature.get("availableFrom")) > cutoff:
            continue
        if earliest is not None and str(feature.get("date", "")) < earliest:
            continue
        rows.append(feature)
    rows.sort(key=lambda item: (item["date"], item["game"]))
    rows = rows[-window:] if window else rows
    if not rows:
        return None
    def average(key):
        values = [feature.get(key) for feature in rows if feature.get(key) is not None]
        return round(float(np.mean(values)), 5) if values else None
    return {
        "team": team,
        "games": len(rows),
        "through": rows[-1]["date"],
        "window": window,
        "lookbackDays": lookback_days,
        "availableFromMax": max(feature["availableFrom"] for feature in rows),
        "liveBallTurnoversCommittedPer100": average("liveBallTurnoversCommittedPer100"),
        "nearRimFgaPer100": average("nearRimFgaPer100"),
    }


def role_bucket(rows):
    """Pregame role bucket from recent played games only."""
    played = [row for row in rows if float(row.get("min", 0) or 0) > 0]
    if not played:
        return "bench_limited"
    played = sorted(played, key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))[-8:]
    usual = float(median([float(row.get("min", 0) or 0) for row in played]))
    starts = [row.get("starter") for row in played if isinstance(row.get("starter"), bool)]
    start_rate = (sum(starts) / len(starts)) if starts else None
    if start_rate is not None and start_rate >= .5:
        return "starter_heavy" if usual >= 28 else "starter_rotation"
    if usual >= 24:
        return "bench_heavy"
    if usual >= 18:
        return "bench_rotation"
    return "bench_limited"


def build_observations(histories, features, stats=("stl", "blk")):
    """Build player-game exposure/event observations with point-in-time role.

    ``histories`` maps player IDs to appearance rows and ``features`` are the
    compact team-game feature dictionaries. Role buckets for each historical
    game are computed from that player's strictly earlier played rows. The
    recorded event is the player's actual box-score count and the concurrent
    team-game feature is the realized opponent opportunity exposure, which is
    only exposed to a replay after its conservative availability timestamp.
    """
    lookup = {(str(feature["game"]), str(feature["team"])): feature for feature in features}
    observations = {stat: [] for stat in stats}
    for pid, rows in histories.items():
        played = sorted((row for row in rows if float(row.get("min", 0) or 0) > 0),
                        key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
        for index, row in enumerate(played):
            if index < MIN_ROLE_HISTORY:
                continue
            game = str(row.get("game"))
            team = str(row.get("team") or "")
            opponent = str(row.get("opponent") or "")
            feature = lookup.get((game, team))
            if feature is None:
                continue
            prior = played[max(0, index - 8):index]
            bucket = role_bucket(prior)
            minutes = float(row.get("min", 0) or 0)
            for stat in stats:
                cfg = STAT_CONFIG[stat]
                opportunity = feature.get(cfg["feature"])
                if opportunity is None or opportunity <= 0:
                    continue
                exposure = float(opportunity) * (minutes / 48.0)
                observations[stat].append({
                    "player": str(pid), "game": game, "date": str(row.get("date")),
                    "team": team, "opponent": opponent,
                    "roleBucket": bucket, "minutes": minutes,
                    "opportunityPer100": float(opportunity), "exposure": exposure,
                    "event": int(row.get(stat, 0) or 0),
                    "featureAvailableFrom": feature["availableFrom"],
                })
    return observations


def filter_observations(observations, *, as_of=None, before_date=None):
    cutoff = _parse_timestamp(as_of) if as_of is not None else None
    before = _date(before_date).isoformat() if before_date is not None else None
    result = []
    for observation in observations:
        if before is not None and str(observation["date"]) >= before:
            continue
        if cutoff is not None and _parse_timestamp(observation["featureAvailableFrom"]) > cutoff:
            continue
        result.append(observation)
    return result


def _exposure_for(observation, basis):
    if basis == "opportunity":
        return float(observation["exposure"])
    if basis == "minutes":
        return float(observation.get("minutes", 0.0)) / 48.0
    raise ValueError("basis must be opportunity or minutes")


def posterior_rate(observations, player, role, stat, *, basis="opportunity",
                   prior_shape=PRIOR_SHAPE, cohort_prior_exposure=None):
    """Empirical-Bayes Gamma-Poisson rate from exposure and role-pooled outcomes.

    ``basis='opportunity'`` uses opponent opportunity exposure; ``basis='minutes'``
    is the retained per-minute baseline with exposure in 48-minute units.
    """
    if stat not in STAT_CONFIG:
        raise ValueError("unsupported opportunity stat: " + str(stat))
    if basis not in {"opportunity", "minutes"}:
        raise ValueError("basis must be opportunity or minutes")
    cfg = STAT_CONFIG[stat]
    if cohort_prior_exposure is None:
        cohort_prior_exposure = COHORT_PRIOR_EXPOSURE[basis]
    default_rate = (cfg["defaultOpportunityRate"] if basis == "opportunity"
                    else cfg["defaultMinutesRate"])
    player_obs = [o for o in observations if str(o["player"]) == str(player)]
    player_events = sum(o["event"] for o in player_obs)
    player_exposure = sum(_exposure_for(o, basis) for o in player_obs)
    cohort_obs = [o for o in observations
                  if o["roleBucket"] == role and str(o["player"]) != str(player)]
    if not cohort_obs:
        cohort_obs = [o for o in observations if str(o["player"]) != str(player)]
    if cohort_obs:
        events = sum(o["event"] for o in cohort_obs)
        exposure = sum(_exposure_for(o, basis) for o in cohort_obs)
        cohort_rate = ((events + cohort_prior_exposure * default_rate)
                       / (exposure + cohort_prior_exposure))
    else:
        cohort_rate = default_rate
    cohort_rate = max(float(cohort_rate), 1e-9)
    shape = player_events + prior_shape
    rate = player_exposure + prior_shape / cohort_rate
    return {
        "stat": stat,
        "basis": basis,
        "shape": float(shape),
        "rate": float(rate),
        "meanRate": float(shape / rate),
        "cohortRate": float(cohort_rate),
        "playerEvents": int(player_events),
        "playerExposure": float(player_exposure),
        "playerObservations": len(player_obs),
        "cohortObservations": len(cohort_obs),
        "priorShape": float(prior_shape),
        "roleBucket": role,
    }


def rolling_opportunity(features, opponent, stat, as_of, *, window=ROLLING_WINDOW,
                        min_games=MIN_OPPONENT_GAMES,
                        lookback_days=ROLLING_LOOKBACK_DAYS):
    """Return a pregame opponent opportunity rate available at ``as_of``."""
    if stat not in STAT_CONFIG:
        raise ValueError("unsupported opportunity stat: " + str(stat))
    cfg = STAT_CONFIG[stat]
    rolling = rolling_team_rates(features, opponent, as_of=as_of, window=window,
                                 lookback_days=lookback_days)
    if rolling is None or rolling["games"] < min_games:
        return None
    value = rolling.get(cfg["teamFeature"])
    if value is None:
        return None
    return {
        "team": str(opponent), "stat": stat, "feature": cfg["teamFeature"],
        "ratePer100": float(value), "games": rolling["games"],
        "window": rolling["window"], "lookbackDays": rolling["lookbackDays"],
        "through": rolling["through"],
        "availableFromMax": rolling["availableFromMax"],
    }


def forecast_rare_event(observations, features, *, player, opponent, stat, role,
                        minutes_draws, origin, before_date, seed, window=ROLLING_WINDOW,
                        min_opponent_games=MIN_OPPONENT_GAMES,
                        lookback_days=ROLLING_LOOKBACK_DAYS, training_observations=None):
    """Produce paired per-minute baseline and opportunity count draws.

    All training observations must be strictly before the target date and have
    an availability timestamp no later than ``origin``. Target exposure uses
    the opponent's rolling opportunity rate from features available at
    ``origin``, never the target game's own event features.
    """
    if stat not in STAT_CONFIG:
        raise ValueError("unsupported opportunity stat: " + str(stat))
    minutes = np.asarray(minutes_draws, dtype=float)
    if not len(minutes) or np.any(minutes < 0):
        raise ValueError("minutes_draws must be a non-empty non-negative array")
    training = (training_observations if training_observations is not None
                else filter_observations(observations, as_of=origin, before_date=before_date))
    baseline_post = posterior_rate(training, player, role, stat, basis="minutes")
    baseline_draws = opportunity_draws(
        baseline_post["shape"], baseline_post["rate"], minutes / 48.0,
        np.random.default_rng([int(seed), 1]))
    rolling = rolling_opportunity(features, opponent, stat, as_of=origin,
                                  window=window, min_games=min_opponent_games,
                                  lookback_days=lookback_days)
    opportunity_post = posterior_rate(training, player, role, stat, basis="opportunity")
    if rolling is None:
        return {
            "stat": stat, "roleBucket": role,
            "baseline": {"posterior": baseline_post, "draws": baseline_draws,
                         "exposureBasis": "minutes/48"},
            "opportunity": None,
            "rollingOpportunity": None,
            "reason": "INSUFFICIENT_OPPONENT_FEATURE_HISTORY",
        }
    exposures = minutes / 48.0 * rolling["ratePer100"]
    opportunity_draws_result = opportunity_draws(
        opportunity_post["shape"], opportunity_post["rate"], exposures,
        np.random.default_rng([int(seed), 2]))
    return {
        "stat": stat, "roleBucket": role,
        "baseline": {"posterior": baseline_post, "draws": baseline_draws,
                     "exposureBasis": "minutes/48"},
        "opportunity": {"posterior": opportunity_post,
                        "draws": opportunity_draws_result,
                        "exposureBasis": "opponentOpportunityRatePer100*minutes/48",
                        "meanExposure": float(np.mean(exposures))},
        "rollingOpportunity": rolling,
        "reason": None,
    }


def opportunity_draws(shape, rate, exposures, rng):
    """Draw Gamma-Poisson counts for a posterior rate over exposure draws."""
    exposures = np.asarray(exposures, dtype=float)
    if shape <= 0 or rate <= 0:
        raise ValueError("shape and rate must be positive")
    if np.any(exposures < 0):
        raise ValueError("exposures cannot be negative")
    gamma_rate = rng.gamma(float(shape), 1.0 / float(rate), size=len(exposures))
    return rng.poisson(exposures * gamma_rate)


def rare_event_metrics(draws, actual):
    values = np.asarray(draws, dtype=float)
    if not len(values):
        return None
    p1 = float((values >= 1).mean())
    p2 = float((values >= 2).mean())
    y1 = int(actual >= 1)
    y2 = int(actual >= 2)
    return {
        "pAtLeastOne": p1, "pAtLeastTwo": p2,
        "brierAtLeastOne": (p1 - y1) ** 2, "brierAtLeastTwo": (p2 - y2) ** 2,
        "logScoreAtLeastOne": _binary_log_score(p1, y1),
        "logScoreAtLeastTwo": _binary_log_score(p2, y2),
    }


def _binary_log_score(probability, outcome, eps=1e-6):
    p = min(max(float(probability), eps), 1.0 - eps)
    return float(-(outcome * math.log(p) + (1 - outcome) * math.log(1 - p)))


def probability_scores(probabilities, outcomes, eps=1e-6):
    p = np.clip(np.asarray(probabilities, dtype=float), eps, 1.0 - eps)
    y = np.asarray(outcomes, dtype=float)
    if not len(p) or len(p) != len(y):
        raise ValueError("probabilities and outcomes must be non-empty and equal length")
    return {
        "n": int(len(p)),
        "brier": float(np.mean((p - y) ** 2)),
        "logScore": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def count_crps(draws, actual):
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    if not n:
        return None
    return float(np.abs(x - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, x) / (n * n))


def calibration_table(probabilities, outcomes, bins=5):
    """Reliability bins and calibration-in-the-large for binary probabilities."""
    p = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    y = np.asarray(outcomes, dtype=float)
    if not len(p) or len(p) != len(y):
        raise ValueError("probabilities and outcomes must be non-empty and equal length")
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        count = int(mask.sum())
        if count:
            rows.append({
                "bin": f"[{low:.2f},{high:.2f}{']' if index == bins - 1 else ')'}",
                "n": count, "meanPredicted": float(p[mask].mean()),
                "observedRate": float(y[mask].mean()),
                "absCalibrationGap": float(abs(p[mask].mean() - y[mask].mean())),
            })
        else:
            rows.append({"bin": f"[{low:.2f},{high:.2f}{']' if index == bins - 1 else ')'}",
                         "n": 0, "meanPredicted": None, "observedRate": None,
                         "absCalibrationGap": None})
    return {
        "n": int(len(p)), "meanPredicted": float(p.mean()),
        "observedRate": float(y.mean()),
        "calibrationInTheLarge": float(p.mean() - y.mean()),
        "bins": rows,
    }


def support_inspection(features=()):
    feature_rows = list(features)
    return {
        "featureVersion": FEATURE_VERSION,
        "source": SOURCE,
        "availableFeatureGroups": {
            "liveBallTurnovers": {
                "available": True,
                "definition": definitions()["liveBallTurnoverDefinition"],
                "featureRows": len(feature_rows),
                "featureRowsWithNonZeroEvents": sum((f.get("liveBallTurnoversCommitted") or 0) > 0
                                                     for f in feature_rows),
            },
            "nearRimFieldGoals": {
                "available": True,
                "definition": definitions()["nearRimShotDefinition"],
                "featureRows": len(feature_rows),
                "featureRowsWithNonZeroEvents": sum((f.get("nearRimFga") or 0) > 0
                                                     for f in feature_rows),
            },
        },
        "unavailableFeatureGroups": REBOUND_ASSIST_BLOCKER,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract compact versioned opportunity features from the public NBA archive "
                    "into a SQLite database. Raw Parquet is streamed from a temporary directory.")
    parser.add_argument("--db", type=Path, required=True,
                        help="SQLite database path (use a temporary copy for replay validation)")
    parser.add_argument("--seasons", type=int, nargs="+", default=[2027],
                        help="Archive season end years, e.g. 2027 for 2026-27")
    parser.add_argument("--cutoff", default=None,
                        help="Optional YYYY-MM-DD observation cutoff; later games are not imported")
    parser.add_argument("--archive-dir", type=Path, default=None,
                        help="Optional directory with fantasy-<table>-<season>.parquet files")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error(f"database does not exist: {args.db}")
    db = sqlite3.connect(args.db)
    try:
        report = extract_archive_features(
            db, args.seasons, cutoff=args.cutoff, archive_dir=args.archive_dir)
    finally:
        db.close()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
