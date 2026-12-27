"""Point-in-time schedule revisions, matchup-week boundaries and grading resolution.

The module owns the idempotent migration for ``schedule_revisions`` and
``matchup_week_boundaries``.  NBA schedule content identity (``payloadHash`` /
``contentId``) is separate from an observation's effective availability
(``knownFrom``) and ingestion time (``recordedAt``): duplicate imports and
retries at the same instant deduplicate, while recurring content (A -> B -> A)
is retained as distinct immutable observations with stable alternate revision
IDs.  Schedule lookups always use the newest observation known at the exact
UTC cutoff timestamp (offset spellings normalized; simultaneous conflicting
payloads tie-break deterministically while retaining both rows).  Verified
actual starts are only accepted from an explicit official field; otherwise
resolution reports a scheduled-time fallback and leaves timing unverified.
Sleeper matchup boundaries must be imported explicitly (for example from a
local transcription of the league matchup calendar); no calendar fallback is
labelled verified.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from datetime import timezone as dt_timezone
from pathlib import Path

from . import import_integrity, revision_store

VERIFIED_BOUNDARY_SOURCES = frozenset({"sleeper_matchup_calendar"})
OFFICIAL_START_SOURCES = frozenset({
    "nba_official_record", "nba_official_schedule", "nba_official_final",
})
VERIFIED_IDENTITY_SOURCES = OFFICIAL_START_SOURCES | frozenset({
    "sleeper_verified", "sleeper_matchup_calendar",
})
CANCELLED_STATUSES = frozenset({"C", "CANC", "CANCELLED", "CANCELED"})


def _preserve_eligibility_flag(value):
    if isinstance(value, dict):
        return dict(value)
    if value is None:
        return None
    return bool(value)
BKA_WEEK_SPAN_SOURCE = "bka_league_week_span"
PROVISIONAL_SOURCES = frozenset({
    "synthetic_local_fixture", "contract_fixture", "sleeper_calendar_fallback",
    "sleeper_matchup_boundaries_transcription", BKA_WEEK_SPAN_SOURCE,
})
BOUNDARY_ASSIGNMENT_SOURCES = frozenset({
    "sleeper_matchup_boundaries", "sleeper_matchup_boundaries_provisional",
    "bka_league_week_span_provisional",
})
CANCELED_MARKERS = frozenset({"C", "CANCELED", "CANCELLED"})
BOUNDARY_AVAILABILITY_CONTRACT_VERSION = "d03-boundary-availability-1"
BOUNDARY_PUBLICATION_VERIFICATION_CONTRACT_VERSION = (
    "d03-boundary-publication-verification-1")
PUBLICATION_VERIFICATION_REQUIRED_KEYS = (
    "structurallyValid", "independentVerified", "sourceRecordId",
    "artifactDigest", "publishedAt", "observedAt", "verifiedAt",
    "method", "blockers", "fixtureOnly")


def boundary_assignment_source(source, verified=False):
    """Label for week assignments/context derived from boundary rows.

    Only allowlisted Sleeper calendar rows can be verified and keep the
    historical ``sleeper_matchup_boundaries`` label.  Third-party BKA
    observations stay explicitly provisional and carry a source-distinct
    label; all other provisional sources retain the historical label.
    """
    if verified:
        return "sleeper_matchup_boundaries"
    if str(source or "").strip() == BKA_WEEK_SPAN_SOURCE:
        return "bka_league_week_span_provisional"
    return "sleeper_matchup_boundaries_provisional"


def _pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4, mtime=0)


def _unpack(value):
    return json.loads(gzip.decompress(value))


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def normalize_season(value):
    """Normalize ``2026``, ``2026-27`` and ``2026-2027`` to the start year."""
    if value is None:
        return None
    text = str(value).strip()
    match = re.match(r"^(\d{4})(?:-\d{2,4})?$", text)
    if not match:
        raise ValueError(f"Invalid season: {value!r}")
    return match.group(1)


def parse_timestamp(value, label="timestamp"):
    """Parse a timezone-qualified timestamp and normalize it to UTC."""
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
        except ValueError as error:
            raise ValueError(f"{label} must be an ISO timestamp: {value!r}") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} needs an explicit timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def utc_text(value, label="timestamp"):
    parsed = parse_timestamp(value, label)
    return parsed.isoformat() if parsed is not None else None


def _offset_label(moment):
    """Explicit UTC-offset label derived from a timezone-qualified timestamp."""
    offset = moment.utcoffset()
    if offset is None:
        return None
    seconds = int(offset.total_seconds())
    if seconds == 0:
        return "UTC"
    sign = "+" if seconds >= 0 else "-"
    seconds = abs(seconds)
    return f"UTC{sign}{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}"


def _validate_timezone(value, label="timezone"):
    """Validate an explicit IANA zone name or UTC offset label."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty explicit timezone")
    name = value.strip()
    if name.upper() in {"UTC", "Z"} or re.fullmatch(r"(?:UTC)?[+-]\d{2}:?\d{2}", name, re.IGNORECASE):
        return name
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(name)
    except Exception as error:
        raise ValueError(f"{label} is not a recognized timezone: {value!r}") from error
    return name


def ordered_boundaries(boundaries):
    """Return boundary rows ordered by start timestamp, then week."""
    return sorted(boundaries or [], key=lambda row: (
        parse_timestamp(row.get("startAt"), "boundary startAt"), int(row["week"])))


def boundary_gaps(rows):
    """Describe uncovered intervals between sorted contiguous-ish boundaries."""
    ordered = ordered_boundaries(rows)
    gaps = []
    for previous, current in zip(ordered, ordered[1:]):
        previous_end = parse_timestamp(previous["endAt"], "boundary endAt")
        current_start = parse_timestamp(current["startAt"], "boundary startAt")
        if current_start > previous_end:
            gaps.append({
                "afterWeek": int(previous["week"]),
                "beforeWeek": int(current["week"]),
                "startAt": previous_end.isoformat(),
                "endAt": current_start.isoformat(),
                "seconds": int((current_start - previous_end).total_seconds()),
            })
    return gaps


def season_for_timestamp(value):
    parsed = parse_timestamp(value)
    if parsed is None:
        return None
    return str(parsed.year if parsed.month >= 7 else parsed.year - 1)


def migrate(db):
    """Create task 5 tables idempotently.

    Safe to call on every connection open and against an existing database.
    Uses individual statements so an already-open transaction (for example
    maintenance persisting evidence and regrading finals before draw expiry)
    is not implicitly committed by ``executescript``.
    """
    db.execute("""CREATE TABLE IF NOT EXISTS schedule_revisions (
        revision_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        source TEXT NOT NULL,
        known_from TEXT NOT NULL,
        season TEXT NOT NULL,
        payload_hash TEXT NOT NULL,
        payload BLOB NOT NULL,
        recorded_at TEXT NOT NULL
      ) WITHOUT ROWID""")
    db.execute("""CREATE INDEX IF NOT EXISTS schedule_revisions_lookup
        ON schedule_revisions(kind, season, known_from)""")
    db.execute("""CREATE TABLE IF NOT EXISTS matchup_week_boundaries (
        league TEXT NOT NULL,
        season TEXT NOT NULL,
        week INTEGER NOT NULL CHECK(week > 0),
        start_at TEXT NOT NULL,
        end_at TEXT NOT NULL,
        source TEXT NOT NULL,
        verified INTEGER NOT NULL CHECK(verified IN (0, 1)),
        revision_id TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        PRIMARY KEY(league, season, revision_id, week)
      ) WITHOUT ROWID""")
    db.execute("""CREATE INDEX IF NOT EXISTS matchup_week_boundaries_lookup
        ON matchup_week_boundaries(league, season, revision_id)""")
    return db


def _owns_transaction(db):
    """Yield whether a schedule write owns its transaction.

    A commit-suppressing proxy (``revision_store.deferred_commit``) or an
    already-open enclosing transaction/savepoint keeps commit and rollback
    ownership with the caller so compound imports remain atomic.  Standalone
    library calls on a plain connection still commit as before.
    """
    return (isinstance(db, sqlite3.Connection)
            and not bool(getattr(db, "in_transaction", False)))


@contextmanager
def _atomic_schedule_write(db, name):
    """Run one schedule store inside an atomic savepoint.

    Standalone calls on a plain connection commit when the savepoint is
    released.  Calls inside an enclosing transaction (or supplied a
    commit-suppressing proxy) join that transaction.  If a proxy is supplied
    without an enclosing transaction, begin one so releasing the savepoint
    leaves commit/rollback to the transaction owner instead of publishing
    through the outer savepoint.
    """
    owns_transaction = _owns_transaction(db)
    started_transaction = False
    if not owns_transaction and not bool(getattr(db, "in_transaction", False)):
        db.execute("BEGIN")
        started_transaction = True
    try:
        with import_integrity.unit_savepoint(db, name):
            yield
    except BaseException:
        if started_transaction:
            try:
                db.rollback()
            except Exception:
                pass
        raise
    else:
        if owns_transaction:
            import_integrity.commit_own_transaction(db)


def normalize_boundaries(boundaries, *, league=None, season=None, default_source=None,
                         default_verified=False, require_verified_source=True,
                         timezone=None, allow_gaps=False):
    """Validate and normalize boundary rows.

    Checks positive weeks, unique week numbers, timezone-qualified
    timestamps normalized to UTC, start < end, start-inclusive /
    end-exclusive intervals, and rejects overlaps. Gaps between observed
    weeks are rejected unless ``allow_gaps=True`` explicitly declares them
    intentional (for example an all-star break).  Each row preserves the
    original input timestamp strings and an explicit timezone label alongside
    the normalized UTC boundaries.
    """
    if boundaries is None:
        boundaries = []
    if not isinstance(boundaries, list):
        raise ValueError("boundaries must be a list")
    if timezone is not None:
        timezone = _validate_timezone(timezone)
    season_norm = normalize_season(season) if season is not None else None
    rows = []
    seen_weeks = set()
    for index, raw in enumerate(boundaries):
        if not isinstance(raw, dict):
            raise ValueError("each boundary must be an object")
        raw_week = raw.get("week")
        if isinstance(raw_week, bool):
            raise ValueError(f"boundary {index} week must be a positive integer")
        try:
            week = int(raw_week)
        except (TypeError, ValueError) as error:
            raise ValueError(f"boundary {index} week must be a positive integer") from error
        if week <= 0 or str(raw_week).strip() != str(week):
            if not (isinstance(raw_week, int) and week > 0):
                raise ValueError(f"boundary {index} week must be a positive integer")
        if week in seen_weeks:
            raise ValueError(f"duplicate week {week} in boundaries")
        seen_weeks.add(week)
        start_raw = raw.get("startAt", raw.get("start_at"))
        end_raw = raw.get("endAt", raw.get("end_at"))
        start = parse_timestamp(start_raw, f"week {week} startAt")
        end = parse_timestamp(end_raw, f"week {week} endAt")
        if start is None or end is None:
            raise ValueError(f"week {week} needs startAt and endAt timestamps")
        if start >= end:
            raise ValueError(f"week {week} startAt must be before endAt")
        row_league = raw.get("leagueId", raw.get("league"))
        if league is not None and row_league is not None and str(row_league) != str(league):
            raise ValueError(f"week {week} belongs to another league")
        row_season = raw.get("season")
        if season_norm is not None and row_season is not None and normalize_season(row_season) != season_norm:
            raise ValueError(f"week {week} belongs to another season")
        source = raw.get("source") or default_source
        if not source:
            raise ValueError(f"week {week} needs a source")
        verified = raw.get("verified")
        verified = bool(default_verified) if verified is None else bool(verified)
        # A verified request (including a payload/CLI override on rows that
        # explicitly say False) can never bless a non-allowlisted source.
        if ((bool(default_verified) or verified) and require_verified_source
                and source not in VERIFIED_BOUNDARY_SOURCES):
            raise ValueError(
                f"week {week} cannot be verified from source {source!r}; "
                "verified boundaries require an explicit transcribed Sleeper matchup calendar")
        row_timezone = (raw.get("timezone") or raw.get("tz") or timezone
                        or _offset_label(start))
        row_timezone = _validate_timezone(row_timezone, f"week {week} timezone")
        rows.append({
            "week": week, "startAt": start.isoformat(), "endAt": end.isoformat(),
            "source": str(source), "verified": verified,
            "leagueId": str(row_league) if row_league is not None else (str(league) if league else None),
            "season": normalize_season(row_season) if row_season is not None else season_norm,
            "timezone": row_timezone.strip(),
            "inputStartAt": start_raw.isoformat() if isinstance(start_raw, datetime) else str(start_raw).strip(),
            "inputEndAt": end_raw.isoformat() if isinstance(end_raw, datetime) else str(end_raw).strip(),
        })
    rows.sort(key=lambda row: (row["startAt"], row["week"]))
    for previous, current in zip(rows, rows[1:]):
        if parse_timestamp(current["startAt"]) < parse_timestamp(previous["endAt"]):
            raise ValueError(
                f"boundary overlap between weeks {previous['week']} and {current['week']}")
        if (parse_timestamp(current["startAt"]) > parse_timestamp(previous["endAt"])
                and not allow_gaps):
            raise ValueError(
                f"boundary gap between weeks {previous['week']} and {current['week']}")
    return rows


validate_boundaries = normalize_boundaries


ALIAS_OLD_KEYS = ("fromGameId", "oldGameId", "from", "originalGameId",
                  "replacesGameId")
ALIAS_TARGET_KEYS = ("toGameId", "newGameId", "replacementGameId", "gameId",
                     "to", "new")


def _alias_entry_value(entry, keys):
    for key in keys:
        value = entry.get(key)
        if value is None or isinstance(value, bool):
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _iter_schedule_alias_claims(payload, *, strict=False):
    """Yield canonical ``(old_id, target_id, entry, container_key)`` claims.

    Both mapping forms (``{old: {"toGameId": new}}`` or ``{old: new}``) and
    list forms are accepted.  Structural errors are reported in strict import
    validation and skipped when reading legacy payloads.
    """
    if not isinstance(payload, dict):
        return
    for key in ("gameIdAliases", "identityAliases", "gameIdReplacements"):
        raw = payload.get(key)
        if raw is None:
            continue
        if isinstance(raw, dict):
            for old, value in raw.items():
                old_text = str(old).strip()
                if not old_text:
                    if strict:
                        raise ValueError(f"{key} alias has an empty old gameId")
                    continue
                entries = []
                if isinstance(value, dict):
                    entries.append(value)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        if isinstance(item, dict):
                            entries.append(item)
                        elif strict:
                            raise ValueError(
                                f"{key} alias for {old_text} must contain objects")
                elif value is not None and not isinstance(value, bool):
                    entries.append({"toGameId": value})
                elif strict:
                    raise ValueError(f"{key} alias for {old_text} needs a target")
                if strict and not entries:
                    raise ValueError(f"{key} alias for {old_text} needs a target")
                for entry in entries:
                    target = _alias_entry_value(entry, ALIAS_TARGET_KEYS)
                    if target is None:
                        if strict:
                            raise ValueError(
                                f"{key} alias for {old_text} needs a target gameId")
                        continue
                    yield old_text, target, entry, key
        elif isinstance(raw, (list, tuple)):
            for index, item in enumerate(raw):
                if not isinstance(item, dict):
                    if strict:
                        raise ValueError(f"{key}[{index}] must be an object")
                    continue
                old = _alias_entry_value(item, ALIAS_OLD_KEYS)
                if old is None:
                    if strict:
                        raise ValueError(f"{key}[{index}] needs an old gameId")
                    continue
                target = _alias_entry_value(item, ALIAS_TARGET_KEYS)
                if target is None:
                    if strict:
                        raise ValueError(
                            f"{key}[{index}] for {old} needs a target gameId")
                    continue
                yield old, target, item, key
        elif strict:
            raise ValueError(f"{key} must be an object or list")


def _team_identity_sides(game):
    """Return home/away ``(teamId, tricode)`` pairs for identity checks."""
    sides = []
    for id_key, name_key in (("homeTeamId", "home"), ("awayTeamId", "away")):
        raw_id = game.get(id_key)
        raw_name = game.get(name_key)
        team_id = (str(raw_id).strip().upper()
                   if raw_id not in (None, "") else None)
        name = (str(raw_name).strip().upper()
                if raw_name not in (None, "") else None)
        if team_id is None and name is None:
            return None
        sides.append((team_id, name))
    return sides


def _side_identity_conflict(first, second):
    first_id, first_name = first
    second_id, second_name = second
    # Team IDs are authoritative when both rows provide them; otherwise fall
    # back to the team tricode when both rows provide one.
    if first_id is not None and second_id is not None:
        return first_id != second_id
    if first_name is not None and second_name is not None:
        return first_name != second_name
    return False


def _team_identity_conflict(first, second):
    """Return True only when two rows provably name different matchups."""
    first_sides = _team_identity_sides(first)
    second_sides = _team_identity_sides(second)
    if first_sides is None or second_sides is None:
        return False
    direct = any(_side_identity_conflict(left, right)
                 for left, right in zip(first_sides, second_sides))
    swapped = any(_side_identity_conflict(left, right)
                  for left, right in zip(first_sides, reversed(second_sides)))
    return direct and swapped


def _validate_duplicate_game_identities(games, *, label="schedule"):
    """Reject duplicate game IDs that name different team matchups.

    Exact repeated rows and same-matchup duplicate rows (the existing
    reschedule representation deduplicated later by player-schedule readers)
    remain accepted.  Same-matchup rows with differing content are also
    reported as an unverified identity conflict by the canonical reader
    instead of selecting one by array order.
    """
    by_id = {}
    for game in games or []:
        if not isinstance(game, dict):
            raise ValueError(f"{label} games must be objects")
        gid = str(game.get("gameId"))
        existing = by_id.get(gid)
        if existing is None:
            by_id[gid] = [game]
            continue
        existing.append(game)
        if (_canonical(existing[0]) != _canonical(game)
                and _team_identity_conflict(existing[0], game)):
            raise ValueError(
                f"conflicting duplicate gameId {gid} in one {label} payload")


def _validate_schedule_identity(payload):
    """Validate canonical normalized game identifiers and alias targets."""
    games = payload.get("games") or []
    _validate_duplicate_game_identities(games, label="schedule")
    games_by_id = {}
    for game in games:
        gid = str(game.get("gameId"))
        games_by_id.setdefault(gid, game)
    for old, target, _entry, key in _iter_schedule_alias_claims(payload,
                                                                strict=True):
        if target not in games_by_id:
            raise ValueError(
                f"{key} alias {old} -> {target} references no game in the payload")
    for game in games:
        replacement = game.get("replacesGameId")
        if replacement is None:
            continue
        replacement_text = str(replacement).strip()
        if not replacement_text:
            raise ValueError(
                f"game {game.get('gameId')} has an empty replacesGameId")
        if replacement_text == str(game.get("gameId")):
            raise ValueError(
                f"game {game.get('gameId')} cannot replace itself")


def _schedule_replacement_candidates(payload, requested, *,
                                     include_replaces=True):
    """Return ``(game, alias_entry)`` replacements claimed for ``requested``."""
    requested = str(requested)
    games = payload.get("games") or []
    games_by_id = {}
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("gameId")
        if gid is not None:
            games_by_id.setdefault(str(gid), game)
    result = []
    for old, target, entry, _key in _iter_schedule_alias_claims(payload):
        if old != requested:
            continue
        game = games_by_id.get(target)
        if game is not None:
            result.append((game, entry))
    if include_replaces:
        for game in games:
            if not isinstance(game, dict):
                continue
            replacement = game.get("replacesGameId")
            if replacement is not None and str(replacement) == requested:
                result.append((game, None))
    return result


def _payload_mentions_game(payload, game_id):
    game_id = str(game_id)
    games = payload.get("games") or []
    games_by_id = {}
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("gameId")
        if gid is not None:
            if str(gid) == game_id:
                return True
            games_by_id.setdefault(str(gid), game)
        replacement = game.get("replacesGameId")
        if replacement is not None and str(replacement) == game_id:
            return True
    for old, target, _entry, _key in _iter_schedule_alias_claims(payload):
        if old == game_id and target in games_by_id:
            return True
    return False


def _matching_schedule_seasons(db, game_id, *, cutoff=None):
    """Return ordered seasons whose cutoff-visible payloads mention game_id."""
    if not _schedule_table_exists(db, "schedule_revisions"):
        return []
    query = ("SELECT season,payload FROM schedule_revisions "
             "WHERE kind='nba_schedule'")
    args = []
    if cutoff is not None:
        query += " AND known_from<=?"
        args.append(utc_text(cutoff, "cutoff"))
    seasons = set()
    for season, raw_payload in db.execute(query, args):
        try:
            payload = _unpack(raw_payload)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        if not _payload_mentions_game(payload, str(game_id)):
            continue
        try:
            season_text = normalize_season(season or payload.get("season"))
        except ValueError:
            season_text = season or payload.get("season")
        if season_text:
            seasons.add(str(season_text))
    return sorted(seasons)


def parse_nba_schedule(raw, *, source="nba_official_schedule", allow_verified=True):
    """Parse an NBA league schedule payload, preserving IDs and postponed games.

    ``gameId`` is always kept as a string so leading zeros survive.  Games with
    a postponement marker or missing scheduled tipoff are retained with their
    status rather than dropped.  ``verifiedTipoff`` is only populated when the
    source payload itself carries an explicit official actual-start field.
    """
    if not isinstance(raw, dict) or "leagueSchedule" not in raw:
        raise ValueError("NBA schedule payload lacks leagueSchedule")
    league_schedule = raw["leagueSchedule"]
    games = []
    teams = {}
    postponed_status = {}
    for group in league_schedule.get("gameDates") or []:
        for item in group.get("games") or []:
            game_id = str(item.get("gameId", ""))
            if not game_id.startswith("002"):
                continue
            for side in ("homeTeam", "awayTeam"):
                team = item.get(side) or {}
                if team.get("teamId") is not None:
                    teams[str(team["teamId"])] = team.get("teamTricode")
            raw_tipoff = item.get("gameDateTimeUTC") or item.get("gameDateTimeEst")
            tipoff = parse_timestamp(raw_tipoff, f"game {game_id} tipoff") if raw_tipoff else None
            proposed_verified = (item.get("verifiedTipoff")
                                 or item.get("actualStartUTC")
                                 or item.get("verifiedStartUTC"))
            verified_raw = proposed_verified if allow_verified else None
            verified = None
            verification_suppressed = bool(not allow_verified and proposed_verified)
            if verified_raw:
                if source not in OFFICIAL_START_SOURCES:
                    raise ValueError(
                        f"game {game_id} verifiedTipoff requires an official record source; got {source!r}")
                verified = parse_timestamp(verified_raw, f"game {game_id} verifiedTipoff")
            status_text = str(item.get("postponedStatus") or "")
            marker = status_text.strip().upper()
            status_label = str(item.get("gameStatusText") or "").strip().lower()
            status_upper = status_label.upper()
            postponed = marker in {"P", "POSTPONED"} or bool(item.get("postponed"))
            cancelled = (marker in CANCELLED_STATUSES
                         or "CANCEL" in status_upper
                         or status_label in {"cancelled", "canceled", "cancelled game", "canceled game"}
                         or bool(item.get("cancelled") or item.get("canceled")))
            rescheduled = marker in {"R", "RESCHEDULED"} or bool(item.get("rescheduled"))
            canceled = (marker in CANCELED_MARKERS or "CANCEL" in status_label
                        or bool(item.get("canceled") or item.get("cancelled")))
            game_day = str(item.get("gameDateEst") or "")[:10]
            if not game_day and tipoff is not None:
                game_day = tipoff.date().isoformat()
            week_raw = item.get("weekNumber")
            try:
                week = int(week_raw) if week_raw is not None else 0
            except (TypeError, ValueError):
                week = 0
            home = item.get("homeTeam") or {}
            away = item.get("awayTeam") or {}
            scheduled_tipoff = tipoff.isoformat() if tipoff is not None else None
            game = {
                "gameId": game_id,
                "week": week,
                "weekNumber": week,
                "date": game_day or None,
                "tipoff": scheduled_tipoff,
                "scheduledTipoff": scheduled_tipoff,
                "verifiedTipoff": verified.isoformat() if verified is not None else None,
                "status": int(item.get("gameStatus") or 0),
                "statusText": item.get("gameStatusText"),
                "postponedStatus": status_text,
                "postponed": postponed,
                "rescheduled": rescheduled,
                "cancelled": cancelled,
                "canceled": cancelled,
                "replacesGameId": (str(item.get("replacesGameId"))
                                   if item.get("replacesGameId") is not None else None),
                "identityVerified": item.get("identityVerified"),
                "identitySource": item.get("identitySource"),
                "identityEvidence": item.get("identityEvidence"),
                "weeklyEligibilityVerified": _preserve_eligibility_flag(
                    item.get("weeklyEligibilityVerified")),
                "weeklyEligibilitySource": item.get("weeklyEligibilitySource"),
                "weeklyEligibilityEvidence": item.get("weeklyEligibilityEvidence"),
                "authoritativeWeeklyEligibility": item.get("authoritativeWeeklyEligibility"),
                "weeklyEligibilityConfirmed": item.get("weeklyEligibilityConfirmed"),
                "movedGameRemainedEligible": item.get("movedGameRemainedEligible"),
                "decisionWeekEligible": item.get("decisionWeekEligible"),
                "home": home.get("teamTricode"),
                "away": away.get("teamTricode"),
                "homeName": f"{home.get('teamCity', '')} {home.get('teamName', '')}".strip(),
                "awayName": f"{away.get('teamCity', '')} {away.get('teamName', '')}".strip(),
                "homeTeamId": str(home["teamId"]) if home.get("teamId") is not None else None,
                "awayTeamId": str(away["teamId"]) if away.get("teamId") is not None else None,
                "weekAssignmentSource": "nba_schedule_week",
                "weekAssignmentVerified": False,
                "source": source,
            }
            if verification_suppressed:
                game["verifiedTipoffSuppressed"] = True
            games.append(game)
            postponed_status[game_id] = status_text
    if not games:
        raise ValueError("NBA regular-season schedule has no regular-season games")
    nba_weeks = []
    seen_weeks = set()
    for row in league_schedule.get("weeks") or []:
        try:
            number = int(row.get("weekNumber"))
        except (TypeError, ValueError):
            continue
        if number in seen_weeks:
            continue
        seen_weeks.add(number)
        start = parse_timestamp(row.get("startDate"), f"NBA week {number} start")
        end = parse_timestamp(row.get("endDate"), f"NBA week {number} end")
        nba_weeks.append({"week": number,
                          "startAt": start.isoformat() if start else None,
                          "endAt": end.isoformat() if end else None})
    season_year = league_schedule.get("seasonYear")
    season = normalize_season(season_year) if season_year else None
    games.sort(key=lambda game: (game["tipoff"] or "", game["gameId"]))
    payload = {
        "season": season,
        "seasonYear": season_year,
        "source": source,
        "games": games,
        "teams": teams,
        "nbaWeeks": nba_weeks,
    }
    for key in ("gameIdAliases", "identityAliases", "gameIdReplacements"):
        aliases = raw.get(key) if isinstance(raw, dict) else None
        if aliases is None and isinstance(league_schedule, dict):
            aliases = league_schedule.get(key)
        if aliases is not None:
            payload[key] = aliases
    _validate_schedule_identity(payload)
    return payload


def forecastable_games(parsed):
    """Games usable for predictive refresh (scheduled, not postponed, with time)."""
    games = []
    for game in parsed.get("games") or []:
        marker = str(game.get("postponedStatus") or "").strip().upper()
        status_label = str(game.get("statusText") or "").strip().upper()
        postponed = bool(game.get("postponed")) or marker in {"P", "POSTPONED"}
        canceled = (bool(game.get("canceled") or game.get("cancelled"))
                    or marker in CANCELLED_STATUSES or "CANCEL" in status_label)
        if postponed or canceled or not game.get("tipoff"):
            continue
        games.append({
            "id": str(game["gameId"]),
            "date": game.get("date"),
            "tipoff": game.get("tipoff") or game.get("verifiedTipoff"),
            "week": int(game.get("week") or 0),
            "home": game.get("home"),
            "away": game.get("away"),
            "homeName": game.get("homeName"),
            "awayName": game.get("awayName"),
            "status": int(game.get("status") or 0),
            "verifiedTipoff": game.get("verifiedTipoff"),
            "scheduledTipoff": game.get("scheduledTipoff") or game.get("tipoff"),
            "postponed": False,
            "rescheduled": False,
            "weekAssignmentSource": game.get("weekAssignmentSource") or "nba_schedule_week",
            "weekAssignmentVerified": bool(game.get("weekAssignmentVerified", False)),
            "source": game.get("source"),
        })
    return games


def normalize_schedule_games(games, *, source="synthetic_local_fixture", season=None,
                             allow_verified=True):
    """Normalize contract-shaped or previously normalized schedule games."""
    season_norm = normalize_season(season) if season is not None else None
    result = []
    for index, raw in enumerate(games or []):
        if not isinstance(raw, dict):
            raise ValueError(f"game {index} must be an object")
        game_id = raw.get("gameId", raw.get("game_id", raw.get("id")))
        if game_id is None or str(game_id).strip() == "":
            raise ValueError(f"game {index} lacks gameId")
        game_id = str(game_id)
        week_raw = raw.get("week", raw.get("weekNumber"))
        if isinstance(week_raw, bool):
            raise ValueError(f"game {game_id} week must be an integer")
        try:
            week = int(week_raw) if week_raw is not None else 0
        except (TypeError, ValueError) as error:
            raise ValueError(f"game {game_id} week must be an integer") from error
        scheduled_raw = raw.get("scheduledTipoff", raw.get("tipoff"))
        scheduled = parse_timestamp(scheduled_raw, f"game {game_id} tipoff") if scheduled_raw else None
        verified_raw = raw.get("verifiedTipoff")
        verification_suppressed = bool(
            raw.get("verifiedTipoffSuppressed")
            or (verified_raw and not allow_verified))
        verified = None
        if verified_raw and allow_verified:
            verified = parse_timestamp(verified_raw, f"game {game_id} verifiedTipoff")
        if verified is not None:
            verified_source = raw.get("verifiedTipoffSource") or source
            if verified_source not in OFFICIAL_START_SOURCES:
                raise ValueError(
                    f"game {game_id} verifiedTipoff requires an official record source; "
                    f"got {verified_source!r}")
        game_day = raw.get("date")
        if not game_day:
            base = verified or scheduled
            game_day = base.date().isoformat() if base is not None else None
        assignment_source = raw.get("weekAssignmentSource") or (
            "schedule_input" if week else "unknown")
        status_text = raw.get("postponedStatus") or ""
        marker = str(status_text).strip().upper() or str(
            raw.get("statusText") or "").strip().upper()
        status_label = str(raw.get("statusText") or "").strip().lower()
        status_upper = status_label.upper()
        postponed = (bool(raw.get("postponed", False))
                     or marker in {"P", "POSTPONED"}
                     or status_label in {"postponed", "postponed game"})
        rescheduled = (bool(raw.get("rescheduled", False))
                       or marker in {"R", "RESCHEDULED"})
        cancelled = (marker in CANCELLED_STATUSES
                     or "CANCEL" in status_upper
                     or status_label in {"cancelled", "canceled",
                                         "cancelled game", "canceled game"}
                     or bool(raw.get("cancelled") or raw.get("canceled")))
        normalized_game = {
            "gameId": game_id,
            "week": week,
            "weekNumber": week,
            "date": str(game_day) if game_day else None,
            "tipoff": scheduled.isoformat() if scheduled is not None else None,
            "scheduledTipoff": scheduled.isoformat() if scheduled is not None else None,
            "verifiedTipoff": verified.isoformat() if verified is not None else None,
            "status": int(raw.get("status") or 0),
            "statusText": raw.get("statusText"),
            "postponedStatus": status_text,
            "postponed": postponed,
            "rescheduled": rescheduled,
            "cancelled": cancelled,
            "canceled": cancelled,
            "replacesGameId": (str(raw.get("replacesGameId"))
                               if raw.get("replacesGameId") is not None else None),
            "identityVerified": raw.get("identityVerified"),
            "identitySource": raw.get("identitySource"),
            "identityEvidence": raw.get("identityEvidence"),
            "weeklyEligibilityVerified": _preserve_eligibility_flag(
                raw.get("weeklyEligibilityVerified")),
            "weeklyEligibilitySource": raw.get("weeklyEligibilitySource"),
            "weeklyEligibilityEvidence": raw.get("weeklyEligibilityEvidence"),
            "authoritativeWeeklyEligibility": raw.get("authoritativeWeeklyEligibility"),
            "weeklyEligibilityConfirmed": raw.get("weeklyEligibilityConfirmed"),
            "movedGameRemainedEligible": raw.get("movedGameRemainedEligible"),
            "decisionWeekEligible": raw.get("decisionWeekEligible"),
            "home": raw.get("home"),
            "away": raw.get("away"),
            "homeName": raw.get("homeName"),
            "awayName": raw.get("awayName"),
            "homeTeamId": str(raw["homeTeamId"]) if raw.get("homeTeamId") is not None else None,
            "awayTeamId": str(raw["awayTeamId"]) if raw.get("awayTeamId") is not None else None,
            "weekAssignmentSource": assignment_source,
            "weekAssignmentVerified": bool(raw.get("weekAssignmentVerified", False)),
            "source": raw.get("source") or source,
            "season": season_norm,
        }
        if verification_suppressed:
            normalized_game["verifiedTipoffSuppressed"] = True
        result.append(normalized_game)
    result.sort(key=lambda game: (game["tipoff"] or "", game["gameId"]))
    return result


SCHEDULE_REVISION_CONTRACT_VERSION = "d25a-schedule-content-observation-1"


def _try_utc_instant(value):
    """Parse a stored timestamp to an aware UTC datetime, or None."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return parse_timestamp(value, "schedule timestamp")
    except (TypeError, ValueError):
        return None


def _schedule_content_id(season_norm, payload_hash):
    """Stable content identity independent of an observation's availability."""
    return f"sched-{season_norm}-{str(payload_hash)[:16]}"


def _schedule_revision_sort_key(known_from, recorded_at, revision_id):
    """Canonical UTC selection key for NBA schedule revisions.

    Effective availability (``known_from``) dominates; ``recorded_at`` and
    ``revision_id`` are deterministic tie-breaks for simultaneous payloads.
    Malformed timestamps sort below valid ones instead of raising.
    """
    known = _try_utc_instant(known_from)
    recorded = _try_utc_instant(recorded_at)
    floor = datetime.min.replace(tzinfo=timezone.utc)
    return (
        known is not None,
        known or floor,
        recorded is not None,
        recorded or floor,
        str(revision_id or ""),
    )


def _schedule_revision_metadata(row):
    """Build canonical selection metadata for a full schedule_revisions row."""
    revision_id, kind, source, known_from, season, payload_hash, payload, recorded_at = row
    known_dt = _try_utc_instant(known_from)
    recorded_dt = _try_utc_instant(recorded_at)
    return {
        "revisionId": revision_id,
        "source": source,
        "knownFrom": known_dt.isoformat() if known_dt is not None else known_from,
        "recordedAt": recorded_dt.isoformat() if recorded_dt is not None else recorded_at,
        "season": season,
        "payloadHash": payload_hash,
        "contentId": _schedule_content_id(season, payload_hash),
        "payload": _unpack(payload),
    }


def store_schedule_revision(db, schedule, *, source="nba_official_schedule", known_from,
                            season=None, kind="nba_schedule", revision_id=None,
                            recorded_at=None, allow_verified=True):
    """Store an idempotent schedule observation and return its metadata.

    Content identity (``payloadHash``/``contentId``) is separate from an
    observation's effective availability (``knownFrom``) and ingestion time
    (``recordedAt``).  If ``schedule`` is a raw NBA payload it is parsed with
    :func:`parse_nba_schedule`.  Normalized games payloads are accepted too.

    * A true duplicate import/retry of the same content at the same UTC
      availability instant returns the existing immutable revision
      (``duplicate=True``).
    * Recurring content (A -> B -> A) is retained as a new observation with a
      deterministic alternate revision ID derived from its canonical
      ``knownFrom``; the earlier revision ID and rows stay untouched.
    * An explicit ``revision_id`` is stable only for the exact same payload and
      availability instant; reusing it for a different payload or availability
      raises ``ValueError``.
    * Late backfills are recorded with their declared effective ``knownFrom``
      and actual ingestion ``recordedAt`` without rewriting later revisions;
      ``lateBackfill`` is True when a later-known observation already existed.
    """
    migrate(db)
    known = utc_text(known_from, "knownFrom")
    if known is None:
        raise ValueError("knownFrom is required")
    known_dt = parse_timestamp(known, "knownFrom")
    if isinstance(schedule, dict) and "leagueSchedule" in schedule:
        payload = parse_nba_schedule(schedule, source=source, allow_verified=allow_verified)
    else:
        if not isinstance(schedule, dict) or not isinstance(schedule.get("games"), list):
            raise ValueError("schedule must be an NBA payload or an object with games[]")
        payload = dict(schedule)
        payload["games"] = normalize_schedule_games(
            schedule.get("games") or [], source=source,
            season=season or schedule.get("season"), allow_verified=allow_verified)
    season_norm = normalize_season(season or payload.get("season")
                                   or (payload.get("seasonYear") or "").split("-")[0]
                                   or None)
    if season_norm is None:
        raise ValueError("season is required for a schedule revision")
    payload.setdefault("source", source)
    payload["season"] = season_norm
    _validate_schedule_identity(payload)
    digest = _hash(payload)
    content_id = _schedule_content_id(season_norm, digest)
    stamp = utc_text(recorded_at or datetime.now(timezone.utc), "recordedAt")

    def existing_row(candidate):
        return db.execute(
            "SELECT revision_id,kind,source,known_from,season,payload_hash,payload,"
            "recorded_at FROM schedule_revisions WHERE revision_id=?",
            (candidate,)).fetchone()

    def same_instant(stored_known):
        stored_dt = _try_utc_instant(stored_known)
        return stored_dt is not None and stored_dt == known_dt

    def has_later_known():
        rows = db.execute(
            "SELECT known_from FROM schedule_revisions WHERE kind=? AND season=?",
            (kind, season_norm)).fetchall()
        for (stored_known,) in rows:
            stored_dt = _try_utc_instant(stored_known)
            if stored_dt is not None and stored_dt > known_dt:
                return True
        return False

    def result(row, *, created, late_backfill=False):
        known_dt = _try_utc_instant(row[3])
        recorded_dt = _try_utc_instant(row[7]) if len(row) > 7 else None
        return {
            "revisionId": row[0], "kind": row[1], "source": row[2],
            "knownFrom": known_dt.isoformat() if known_dt is not None else row[3],
            "season": row[4], "payloadHash": row[5],
            "contentId": _schedule_content_id(row[4], row[5]),
            "recordedAt": (recorded_dt.isoformat() if recorded_dt is not None
                           else (row[7] if len(row) > 7 else None)),
            "created": bool(created), "duplicate": not created,
            "lateBackfill": bool(late_backfill), "payload": payload,
        }

    explicit_id = str(revision_id) if revision_id not in (None, "") else None
    if explicit_id is not None:
        existing = existing_row(explicit_id)
        if existing is not None:
            if existing[5] != digest:
                raise ValueError(
                    f"schedule revision {explicit_id} already exists with a different payload")
            if not same_instant(existing[3]):
                raise ValueError(
                    f"schedule revision {explicit_id} already exists with a different knownFrom")
            return result(existing, created=False)
        target_id = explicit_id
        existing = None
    else:
        # True duplicate retries of the same content at the same availability
        # instant resolve to the existing immutable observation (including a
        # legacy row whose stored known_from used a timezone offset spelling).
        equivalent = []
        for row in db.execute(
                "SELECT revision_id,kind,source,known_from,season,payload_hash,payload,"
                "recorded_at FROM schedule_revisions "
                "WHERE kind=? AND season=? AND payload_hash=?",
                (kind, season_norm, digest)).fetchall():
            if same_instant(row[3]):
                equivalent.append(row)
        if equivalent:
            equivalent.sort(key=lambda row: (row[0] != content_id, str(row[0])))
            return result(equivalent[0], created=False)
        target_id = content_id
        existing = existing_row(target_id)
        if existing is not None:
            if existing[5] != digest:
                raise ValueError(
                    f"schedule revision {target_id} already exists with a different payload")
            if not same_instant(existing[3]):
                alternate = (f"{target_id}-"
                             f"{hashlib.sha256(known.encode()).hexdigest()[:8]}")
                alternate_row = existing_row(alternate)
                if alternate_row is not None:
                    if alternate_row[5] != digest:
                        raise ValueError(
                            f"schedule revision {alternate} already exists with a different payload")
                    if not same_instant(alternate_row[3]):
                        raise ValueError(
                            f"schedule revision {alternate} already exists with a different knownFrom")
                    return result(alternate_row, created=False)
                target_id = alternate
                existing = None

    late_backfill = has_later_known()
    with _atomic_schedule_write(db, "schedule_revision"):
        db.execute("""INSERT INTO schedule_revisions
            (revision_id,kind,source,known_from,season,payload_hash,payload,recorded_at)
            VALUES (?,?,?,?,?,?,?,?)""",
                   (target_id, kind, source, known, season_norm, digest,
                    _pack(payload), stamp))
    row = (target_id, kind, source, known, season_norm, digest, None, stamp)
    return result(row, created=True, late_backfill=late_backfill)


def _latest_schedule_row(db, *, season=None, cutoff=None, kind="nba_schedule"):
    season_norm = normalize_season(season) if season is not None else None
    cutoff_dt = parse_timestamp(cutoff, "cutoff") if cutoff is not None else None
    if cutoff is not None and cutoff_dt is None:
        return None
    query = ("SELECT revision_id,kind,source,known_from,season,payload_hash,payload,"
             "recorded_at FROM schedule_revisions WHERE kind=?")
    args = [kind]
    if season_norm is not None:
        query += " AND season=?"
        args.append(season_norm)
    eligible = []
    for row in db.execute(query, args):
        known_dt = _try_utc_instant(row[3])
        if cutoff is not None and (known_dt is None or known_dt > cutoff_dt):
            continue
        eligible.append(row)
    if not eligible:
        return None
    best = max(eligible, key=lambda row: _schedule_revision_sort_key(
        row[3], row[7], row[0]))
    selected = _schedule_revision_metadata(best)
    # Expose simultaneous conflicting payloads alongside the deterministic
    # canonical winner (later recordedAt, then revisionId).
    best_known = _try_utc_instant(best[3])
    competing = sorted({
        str(row[0]) for row in eligible
        if row[0] != best[0] and row[5] != best[5] and row[4] == best[4]
        and best_known is not None and _try_utc_instant(row[3]) == best_known
    })
    selected["simultaneousConflict"] = bool(competing)
    selected["competingRevisionIds"] = competing
    return selected


def _schedule_table_exists(db, table):
    """Read-only table presence check (never creates or migrates schema)."""
    try:
        return bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (str(table),)).fetchone())
    except sqlite3.Error:
        return False


def latest_schedule_revision(db, *, season=None, cutoff=None):
    if not _schedule_table_exists(db, "schedule_revisions"):
        return None
    return _latest_schedule_row(db, season=season, cutoff=cutoff)


def _boundary_content_rows(rows):
    try:
        ordered = ordered_boundaries(rows)
    except Exception:
        ordered = list(rows or [])
    core = []
    for row in ordered:
        if not isinstance(row, dict):
            continue
        try:
            week = int(row["week"])
            start = utc_text(row.get("startAt", row.get("start_at")),
                             "boundary startAt")
            end = utc_text(row.get("endAt", row.get("end_at")),
                           "boundary endAt")
        except (TypeError, ValueError):
            continue
        raw_league = row.get("leagueId", row.get("league"))
        raw_season = row.get("season")
        try:
            season_value = (normalize_season(raw_season)
                            if raw_season is not None else None)
        except ValueError:
            season_value = str(raw_season)
        core.append({
            "week": week,
            "startAt": start,
            "endAt": end,
            "source": (str(row.get("source"))
                       if row.get("source") is not None else None),
            "verified": bool(row.get("verified")),
            "leagueId": (str(raw_league)
                         if raw_league is not None else None),
            "season": season_value,
            "timezone": row.get("timezone"),
            "inputStartAt": row.get("inputStartAt"),
            "inputEndAt": row.get("inputEndAt"),
        })
    return core


def boundary_content_digest(*, league, season, source, source_version, rows):
    """Canonical digest binding publication proof to boundary content."""
    return _hash({
        "contract": "d03-boundary-content-1",
        "leagueId": str(league),
        "season": normalize_season(season),
        "source": str(source),
        "sourceVersion": source_version,
        "boundaries": _boundary_content_rows(rows),
    })


def _verification_timestamp(value, label):
    if value in (None, ""):
        return None
    return parse_timestamp(value, label)


def _normalize_verifier_disposition(disposition, *, content_digest, known_dt,
                                    observed_dt):
    """Validate a trusted publication-verifier disposition for import.

    A verified earlier-publication disposition is persisted only when the
    trusted verifier returned a structurally valid, independently verified,
    non-fixture record bound to the exact boundary content digest with a
    publication time no later than the claimed availability or observation.
    Contradictory or malformed claimed verification rejects the import.
    """
    if not isinstance(disposition, dict):
        raise ValueError("publication verifier must return a disposition object")
    missing = [key for key in PUBLICATION_VERIFICATION_REQUIRED_KEYS
               if key not in disposition]
    if missing:
        raise ValueError(
            "publication verifier disposition missing keys: "
            + ", ".join(missing))
    for key in ("structurallyValid", "independentVerified", "fixtureOnly"):
        if not isinstance(disposition.get(key), bool):
            raise ValueError(
                f"publication verifier disposition {key} must be a boolean")
    blockers = disposition.get("blockers")
    if not isinstance(blockers, (list, tuple)):
        raise ValueError(
            "publication verifier disposition blockers must be a list")
    try:
        published = _verification_timestamp(
            disposition.get("publishedAt"),
            "publication verifier publishedAt")
        observed = _verification_timestamp(
            disposition.get("observedAt"),
            "publication verifier observedAt")
        verified = _verification_timestamp(
            disposition.get("verifiedAt"),
            "publication verifier verifiedAt")
    except (TypeError, ValueError) as error:
        raise ValueError(str(error)) from error
    source_record = disposition.get("sourceRecordId")
    method = disposition.get("method")
    digest = disposition.get("artifactDigest")
    normalized = {
        "contractVersion": BOUNDARY_PUBLICATION_VERIFICATION_CONTRACT_VERSION,
        "status": "refused",
        "structurallyValid": disposition["structurallyValid"],
        "independentVerified": disposition["independentVerified"],
        "sourceRecordId": (str(source_record).strip()
                           if source_record not in (None, "") else None),
        "captureId": (disposition.get("captureId")
                      if disposition.get("captureId") not in (None, "")
                      else None),
        "artifactDigest": str(digest) if digest not in (None, "") else None,
        "contentDigest": content_digest,
        "publishedAt": published.isoformat() if published else None,
        "observedAt": observed.isoformat() if observed else None,
        "verifiedAt": verified.isoformat() if verified else None,
        "method": (str(method).strip()
                   if method not in (None, "") else None),
        "blockers": [str(item) for item in blockers],
        "fixtureOnly": disposition["fixtureOnly"],
        "verifierVersion": (str(disposition.get("verifierVersion"))
                            if disposition.get("verifierVersion")
                            not in (None, "") else None),
    }
    if not disposition["independentVerified"]:
        return normalized
    if not disposition["structurallyValid"]:
        raise ValueError(
            "contradictory publication verification: disposition reports "
            "independentVerified without structurallyValid")
    if blockers:
        raise ValueError(
            "contradictory publication verification: disposition reports "
            "independentVerified with blockers")
    if disposition["fixtureOnly"]:
        raise ValueError(
            "contradictory publication verification: fixture-only evidence "
            "cannot independently verify earlier publication")
    if published is None or observed is None or verified is None:
        raise ValueError(
            "contradictory publication verification: independently verified "
            "disposition requires publishedAt, observedAt and verifiedAt")
    if not normalized["sourceRecordId"] or not normalized["method"]:
        raise ValueError(
            "contradictory publication verification: independently verified "
            "disposition requires sourceRecordId and method")
    if normalized["artifactDigest"] != content_digest:
        raise ValueError(
            "contradictory publication verification: artifactDigest does not "
            "match boundary content digest")
    if known_dt is not None and published > known_dt:
        raise ValueError(
            "contradictory publication verification: publishedAt is after "
            "claimed knownFrom")
    if observed_dt is not None and published > observed_dt:
        raise ValueError(
            "contradictory publication verification: publishedAt is after "
            "observation time")
    normalized["status"] = "independently_verified"
    return normalized


def _validate_stored_publication_verification(proof, *, content_digest,
                                              known_dt, observed_dt):
    """Classify a persisted proof without ever promoting invalid evidence."""
    if proof is None:
        return "missing", None, None
    if not isinstance(proof, dict):
        return "invalid", "PUBLICATION_VERIFICATION_MALFORMED", None
    if any(key not in proof for key in PUBLICATION_VERIFICATION_REQUIRED_KEYS):
        return "invalid", "PUBLICATION_VERIFICATION_INCOMPLETE", None
    try:
        published = _verification_timestamp(
            proof.get("publishedAt"), "publicationVerification.publishedAt")
        observed = _verification_timestamp(
            proof.get("observedAt"), "publicationVerification.observedAt")
        verified = _verification_timestamp(
            proof.get("verifiedAt"), "publicationVerification.verifiedAt")
    except (TypeError, ValueError):
        return "invalid", "PUBLICATION_VERIFICATION_TIMESTAMP_INVALID", None
    blockers = proof.get("blockers")
    if not isinstance(blockers, (list, tuple)):
        return "invalid", "PUBLICATION_VERIFICATION_BLOCKERS_INVALID", None
    independently = proof.get("independentVerified")
    structurally = proof.get("structurallyValid")
    fixture_only = proof.get("fixtureOnly")
    if (not isinstance(independently, bool)
            or not isinstance(structurally, bool)
            or not isinstance(fixture_only, bool)):
        return "invalid", "PUBLICATION_VERIFICATION_FLAGS_INVALID", None
    source_record = proof.get("sourceRecordId")
    method = proof.get("method")
    digest = proof.get("artifactDigest")
    normalized = {
        "contractVersion": BOUNDARY_PUBLICATION_VERIFICATION_CONTRACT_VERSION,
        "status": "refused",
        "structurallyValid": structurally,
        "independentVerified": independently,
        "sourceRecordId": (str(source_record).strip()
                           if source_record not in (None, "") else None),
        "captureId": (proof.get("captureId")
                      if proof.get("captureId") not in (None, "") else None),
        "artifactDigest": str(digest) if digest not in (None, "") else None,
        "contentDigest": content_digest,
        "publishedAt": published.isoformat() if published else None,
        "observedAt": observed.isoformat() if observed else None,
        "verifiedAt": verified.isoformat() if verified else None,
        "method": (str(method).strip()
                   if method not in (None, "") else None),
        "blockers": [str(item) for item in blockers],
        "fixtureOnly": fixture_only,
        "verifierVersion": (str(proof.get("verifierVersion"))
                            if proof.get("verifierVersion") not in (None, "")
                            else None),
    }
    if not independently:
        return "refused", "EARLIER_PUBLICATION_NOT_INDEPENDENTLY_VERIFIED", normalized
    if not structurally:
        return ("invalid", "PUBLICATION_VERIFICATION_NOT_STRUCTURALLY_VALID",
                normalized)
    if blockers:
        return "invalid", "PUBLICATION_VERIFICATION_HAS_BLOCKERS", normalized
    if fixture_only:
        return "invalid", "PUBLICATION_VERIFICATION_FIXTURE_ONLY", normalized
    if published is None or observed is None or verified is None:
        return ("invalid", "PUBLICATION_VERIFICATION_TIMESTAMP_MISSING",
                normalized)
    if not normalized["sourceRecordId"] or not normalized["method"]:
        return ("invalid", "PUBLICATION_VERIFICATION_IDENTITY_MISSING",
                normalized)
    if digest != content_digest:
        return ("invalid", "PUBLICATION_VERIFICATION_DIGEST_MISMATCH",
                normalized)
    if known_dt is not None and published > known_dt:
        return ("invalid",
                "PUBLICATION_VERIFICATION_AFTER_CLAIMED_AVAILABILITY",
                normalized)
    if observed_dt is not None and published > observed_dt:
        return "invalid", "PUBLICATION_VERIFICATION_AFTER_OBSERVATION", normalized
    normalized["status"] = "independently_verified"
    return "independently_verified", None, normalized


def _boundary_availability(payload, *, known_from, recorded_at, league=None,
                           season=None, source=None):
    """Compute conservative observed availability for a boundary revision.

    ``knownFrom`` stays the documented/claimed availability and ``recordedAt``
    stays the ingestion time.  ``effectiveAvailableAt`` is the canonical UTC
    instant used for point-in-time selection: when an explicit observation is
    later than the claimed availability, the observation time governs unless a
    trusted persisted publication proof independently verifies earlier
    publication of the exact content.  Revisions with no explicit observation
    retain documented availability for legacy compatibility and expose that
    fact explicitly.
    """
    payload = payload if isinstance(payload, dict) else {}
    known_dt = parse_timestamp(known_from, "knownFrom")
    if known_dt is None:
        raise ValueError("knownFrom is required")
    try:
        recorded_dt = (parse_timestamp(recorded_at, "recordedAt")
                       if recorded_at not in (None, "") else None)
    except (TypeError, ValueError):
        recorded_dt = None
    observed_raw = payload.get("observedAt")
    observed_present = observed_raw not in (None, "")
    observed_dt = None
    observed_invalid = False
    if observed_present:
        try:
            observed_dt = parse_timestamp(observed_raw, "observedAt")
        except (TypeError, ValueError):
            observed_dt = None
            observed_invalid = True
    explicit_flag = bool(payload.get("observedAtExplicit"))
    observation_missing = (
        not observed_present
        or (not explicit_flag and observed_dt == known_dt))
    backdated_claim = bool(
        observed_present and not observed_invalid and observed_dt is not None
        and observed_dt > known_dt)
    proof = payload.get("publicationVerification")
    proof_status = "missing"
    proof_reason = None
    normalized_proof = None
    earlier_verified = False
    if observed_invalid:
        effective_dt = (max(known_dt, recorded_dt)
                        if recorded_dt is not None else known_dt)
        observed_out = observed_raw if isinstance(observed_raw, str) else known_dt.isoformat()
        basis = "ingestion_time_fallback"
        reason = "INVALID_OBSERVED_AT_USES_RECORDED_AT"
        observation_missing = False
    elif observation_missing:
        observed_dt = observed_dt or known_dt
        observed_out = known_dt.isoformat()
        effective_dt = known_dt
        basis = "documented_availability"
        reason = "OBSERVATION_MISSING_USES_DOCUMENTED_AVAILABILITY"
        if proof is not None:
            try:
                content_digest = boundary_content_digest(
                    league=payload.get("leagueId") or league,
                    season=payload.get("season") or season,
                    source=payload.get("source") or source,
                    source_version=payload.get("sourceVersion"),
                    rows=payload.get("boundaries") or [])
            except Exception:
                content_digest = None
            if content_digest is not None:
                proof_status, proof_reason, normalized_proof = (
                    _validate_stored_publication_verification(
                        proof, content_digest=content_digest,
                        known_dt=known_dt, observed_dt=observed_dt))
    elif backdated_claim:
        observed_out = observed_dt.isoformat()
        try:
            content_digest = boundary_content_digest(
                league=payload.get("leagueId") or league,
                season=payload.get("season") or season,
                source=payload.get("source") or source,
                source_version=payload.get("sourceVersion"),
                rows=payload.get("boundaries") or [])
        except Exception:
            content_digest = None
        if proof is not None and content_digest is None:
            proof_status = "invalid"
            proof_reason = "PUBLICATION_VERIFICATION_CONTENT_UNREADABLE"
        elif proof is not None:
            proof_status, proof_reason, normalized_proof = (
                _validate_stored_publication_verification(
                    proof, content_digest=content_digest,
                    known_dt=known_dt, observed_dt=observed_dt))
        if proof_status == "independently_verified":
            effective_dt = known_dt
            basis = "verified_earlier_publication"
            reason = None
            earlier_verified = True
        else:
            effective_dt = observed_dt
            basis = "observed_availability"
            if proof_status == "refused":
                reason = ("EARLIER_PUBLICATION_NOT_INDEPENDENTLY_VERIFIED_"
                          "USES_OBSERVATION_TIME")
            elif proof_status == "invalid":
                reason = ((proof_reason or "PUBLICATION_VERIFICATION_INVALID")
                          + "_USES_OBSERVATION_TIME")
            else:
                reason = "SUPPLIED_BACKDATE_USES_OBSERVATION_TIME"
    else:
        observed_dt = observed_dt or known_dt
        observed_out = observed_dt.isoformat()
        effective_dt = known_dt
        basis = "documented_availability"
        reason = None
        if proof is not None:
            try:
                content_digest = boundary_content_digest(
                    league=payload.get("leagueId") or league,
                    season=payload.get("season") or season,
                    source=payload.get("source") or source,
                    source_version=payload.get("sourceVersion"),
                    rows=payload.get("boundaries") or [])
            except Exception:
                content_digest = None
            if content_digest is not None:
                proof_status, proof_reason, normalized_proof = (
                    _validate_stored_publication_verification(
                        proof, content_digest=content_digest,
                        known_dt=known_dt, observed_dt=observed_dt))
                if proof_status == "independently_verified":
                    earlier_verified = True
                    basis = "verified_earlier_publication"
    return {
        "knownFrom": known_dt.isoformat(),
        "recordedAt": recorded_dt.isoformat() if recorded_dt else None,
        "observedAt": observed_out,
        "observedAtExplicit": explicit_flag,
        "observationMissing": bool(observation_missing),
        "effectiveAvailableAt": effective_dt.isoformat(),
        "availabilityBasis": basis,
        "availabilityReason": reason,
        "availabilityBackdatedClaim": bool(
            backdated_claim and not earlier_verified),
        "earlierPublicationVerified": bool(earlier_verified),
        "publicationVerification": normalized_proof,
        "publicationVerificationStatus": proof_status,
        "availabilityContractVersion": BOUNDARY_AVAILABILITY_CONTRACT_VERSION,
        "_knownDt": known_dt,
        "_observedDt": observed_dt or known_dt,
        "_effectiveDt": effective_dt,
        "_recordedDt": recorded_dt,
    }


def _public_availability(availability):
    return {key: value for key, value in availability.items()
            if not key.startswith("_")}


def _boundary_revision_availability_from_row(row):
    try:
        payload = _unpack(row[5])
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    availability = _boundary_availability(
        payload, known_from=row[2], recorded_at=row[6],
        league=row[3], season=row[3], source=row[1])
    return payload, availability


def _boundary_revision_rows_for_scope(db, *, league=None, season=None):
    if not all(_schedule_table_exists(db, table) for table in (
            "schedule_revisions", "matchup_week_boundaries")):
        return []
    query = ("SELECT DISTINCT s.revision_id,s.source,s.known_from,s.season,"
             "s.payload_hash,s.payload,s.recorded_at "
             "FROM matchup_week_boundaries b "
             "JOIN schedule_revisions s ON s.revision_id=b.revision_id "
             "WHERE s.kind='sleeper_matchup_boundaries'")
    args = []
    if league is not None:
        query += " AND b.league=?"
        args.append(str(league))
    if season is not None:
        query += " AND b.season=?"
        args.append(normalize_season(season))
    return db.execute(query, args).fetchall()


def boundary_revision_eligibility_at(revision, cutoff):
    """Return (eligible, reason) for a boundary revision at an inclusive UTC cutoff."""
    if not isinstance(revision, dict):
        return False, "NO_BOUNDARY_REVISION"
    effective = revision.get("effectiveAvailableAt")
    if effective in (None, ""):
        return False, "BOUNDARY_EFFECTIVE_AVAILABILITY_MISSING"
    try:
        cutoff_dt = parse_timestamp(cutoff, "cutoff")
        effective_dt = parse_timestamp(effective, "effectiveAvailableAt")
    except (TypeError, ValueError):
        return False, "BOUNDARY_AVAILABILITY_TIMESTAMP_INVALID"
    if cutoff_dt is None:
        return True, None
    if effective_dt > cutoff_dt:
        return False, "BOUNDARY_NOT_ELIGIBLE_AT_CUTOFF"
    return True, None


def boundary_seasons_for_cutoff(db, *, league, cutoff=None):
    """Return seasons with at least one observed-available boundary revision."""
    cutoff_dt = parse_timestamp(cutoff, "cutoff") if cutoff is not None else None
    seasons = set()
    for row in _boundary_revision_rows_for_scope(db, league=league):
        payload, availability = _boundary_revision_availability_from_row(row)
        effective_dt = availability.get("_effectiveDt")
        if cutoff_dt is not None and (effective_dt is None
                                      or effective_dt > cutoff_dt):
            continue
        raw_season = row[3] or payload.get("season")
        if raw_season not in (None, ""):
            try:
                seasons.add(str(normalize_season(raw_season)))
            except ValueError:
                seasons.add(str(raw_season))
    return sorted(seasons)


def boundary_revision_availability_inventory(db, *, league=None, season=None):
    """Return deterministic revision-level observed-availability provenance."""
    inventory = []
    for row in _boundary_revision_rows_for_scope(db, league=league,
                                                 season=season):
        payload, availability = _boundary_revision_availability_from_row(row)
        inventory.append({
            "revisionId": row[0],
            "leagueId": payload.get("leagueId"),
            "season": (normalize_season(row[3]) if row[3] is not None else None),
            "source": row[1],
            "sourceVersion": payload.get("sourceVersion"),
            "payloadHash": row[4],
            "knownFrom": availability.get("knownFrom"),
            "recordedAt": availability.get("recordedAt"),
            "observedAt": availability.get("observedAt"),
            "observedAtExplicit": availability.get("observedAtExplicit"),
            "observationMissing": availability.get("observationMissing"),
            "effectiveAvailableAt": availability.get("effectiveAvailableAt"),
            "availabilityBasis": availability.get("availabilityBasis"),
            "availabilityReason": availability.get("availabilityReason"),
            "availabilityBackdatedClaim": availability.get(
                "availabilityBackdatedClaim"),
            "earlierPublicationVerified": availability.get(
                "earlierPublicationVerified"),
            "publicationVerificationStatus": availability.get(
                "publicationVerificationStatus"),
            "availabilityContractVersion": availability.get(
                "availabilityContractVersion"),
        })
    inventory.sort(key=lambda item: str(item.get("revisionId") or ""))
    return inventory


def _store_boundary_revision(db, *, league, season, rows, source, known_from,
                             revision_id=None, recorded_at=None, observed_at=None,
                             source_version=None, timezone=None, allow_gaps=False,
                             source_observation=None, publication_verifier=None):
    migrate(db)
    league_id = str(league)
    season_norm = normalize_season(season)
    known = utc_text(known_from, "knownFrom")
    if known is None:
        raise ValueError("knownFrom is required")
    observed = utc_text(observed_at, "observedAt") if observed_at is not None else known
    if source_version is not None:
        if (isinstance(source_version, bool)
                or not isinstance(source_version, (str, int, float))
                or not str(source_version).strip()):
            raise ValueError("sourceVersion must be a non-empty string")
        source_version = str(source_version).strip()
    if source_observation is not None and not isinstance(source_observation, dict):
        raise ValueError("sourceObservation must be an object")
    content_digest = boundary_content_digest(
        league=league_id, season=season_norm, source=source,
        source_version=source_version, rows=rows)
    publication_verification = None
    if publication_verifier is not None:
        target = getattr(publication_verifier, "verify", publication_verifier)
        if not callable(target):
            raise ValueError(
                "publication_verifier must be callable or expose verify()")
        verification_record = {
            "kind": "sleeper_matchup_boundaries",
            "leagueId": league_id,
            "season": season_norm,
            "source": source,
            "sourceVersion": source_version,
            "knownFrom": known,
            "observedAt": observed,
            "observedAtExplicit": observed_at is not None,
            "contentDigest": content_digest,
            "boundaries": _boundary_content_rows(rows),
        }
        try:
            disposition = target(verification_record)
        except Exception as error:
            raise ValueError(
                f"publication verifier failed: {type(error).__name__}: {error}"
            ) from error
        publication_verification = _normalize_verifier_disposition(
            disposition, content_digest=content_digest,
            known_dt=parse_timestamp(known, "knownFrom"),
            observed_dt=parse_timestamp(observed, "observedAt"))
    gaps = boundary_gaps(rows)
    payload = {
        "leagueId": league_id,
        "season": season_norm,
        "source": source,
        "observedAt": observed,
        "observedAtExplicit": observed_at is not None,
        "sourceVersion": source_version,
        "timezone": timezone or (rows[0].get("timezone") if rows else None),
        "allowGaps": bool(allow_gaps),
        "gaps": gaps,
        "boundaries": rows,
    }
    if source_observation is not None:
        payload["sourceObservation"] = source_observation
    if publication_verification is not None:
        payload["publicationVerification"] = publication_verification
    payload_hash = _hash(payload)
    stamp = utc_text(recorded_at or datetime.now(dt_timezone.utc), "recordedAt")

    def existing_row(candidate):
        return db.execute(
            "SELECT revision_id,source,known_from,season,payload_hash,recorded_at "
            "FROM schedule_revisions WHERE revision_id=?", (candidate,)).fetchone()

    derived_id = revision_id or f"bnd-{season_norm}-{payload_hash[:16]}"
    chosen_id = derived_id
    existing = existing_row(chosen_id)
    if existing is not None:
        if existing[4] != payload_hash:
            raise ValueError(f"boundary revision {chosen_id} already exists with a different payload")
        if existing[2] != known:
            if revision_id is not None:
                raise ValueError(
                    f"boundary revision {chosen_id} already exists with a different knownFrom")
            alternate = f"{chosen_id}-{hashlib.sha256(known.encode()).hexdigest()[:8]}"
            existing_alt = existing_row(alternate)
            if existing_alt is not None:
                if existing_alt[4] != payload_hash:
                    raise ValueError(
                        f"boundary revision {alternate} already exists with a different payload")
                if existing_alt[2] != known:
                    raise ValueError(
                        f"boundary revision {alternate} already exists with a different knownFrom")
                chosen_id = alternate
                existing = existing_alt
            else:
                chosen_id = alternate
                existing = None
    created = False
    if existing is None:
        with _atomic_schedule_write(db, "schedule_boundary_revision"):
            db.execute("""INSERT INTO schedule_revisions
                (revision_id,kind,source,known_from,season,payload_hash,payload,recorded_at)
                VALUES (?,?,?,?,?,?,?,?)""",
                       (chosen_id, "sleeper_matchup_boundaries", source, known,
                        season_norm, payload_hash, _pack(payload), stamp))
            for row in rows:
                db.execute("""INSERT INTO matchup_week_boundaries
                    (league,season,week,start_at,end_at,source,verified,revision_id,recorded_at)
                    VALUES (?,?,?,?,?,?,?,?,?)""",
                           (league_id, season_norm, row["week"], row["startAt"], row["endAt"],
                            row["source"], int(row["verified"]), chosen_id, stamp))
        row = (chosen_id, source, known, season_norm, payload_hash, stamp)
        created = True
    else:
        row = existing
    verified = bool(rows) and all(row["verified"] for row in rows)
    availability = _boundary_availability(
        payload, known_from=row[2], recorded_at=row[5],
        league=league_id, season=season_norm, source=source)
    result = {
        "revisionId": row[0], "leagueId": league_id, "season": row[3],
        "source": row[1], "knownFrom": row[2], "payloadHash": payload_hash,
        "sourceHash": payload_hash, "observedAt": observed,
        "observedAtExplicit": observed_at is not None,
        "sourceVersion": source_version, "recordedAt": row[5],
        "timezone": payload["timezone"], "allowGaps": bool(allow_gaps),
        "gaps": gaps, "boundaries": rows, "verified": verified,
        "provisional": not verified, "created": created,
        "duplicate": not created, "sourceObservation": source_observation,
    }
    result.update(_public_availability(availability))
    return result


def import_boundaries(db, *, league, season, boundaries, known_from, source=None,
                      verified=None, revision_id=None, observed_at=None,
                      source_version=None, timezone=None, allow_gaps=False,
                      source_observation=None, publication_verifier=None,
                      recorded_at=None):
    """Import validated matchup-week boundaries as a new revision.

    ``known_from`` is when this evidence became available for point-in-time
    reads; ``observed_at`` records when the source was actually observed (it
    defaults to ``known_from`` when no separate observation timestamp is
    supplied).  Re-importing identical boundaries at a later known/observation
    time preserves the earlier revision instead of rewriting it.
    """
    if league is None or str(league).strip() == "":
        raise ValueError("league is required")
    season_norm = normalize_season(season)
    source = source or "sleeper_matchup_boundaries_transcription"
    rows = normalize_boundaries(
        boundaries, league=str(league), season=season_norm, default_source=source,
        default_verified=bool(verified) if verified is not None else False,
        timezone=timezone, allow_gaps=allow_gaps)
    return _store_boundary_revision(
        db, league=str(league), season=season_norm, rows=rows, source=source,
        known_from=known_from, revision_id=revision_id, observed_at=observed_at,
        source_version=source_version, timezone=timezone, allow_gaps=allow_gaps,
        source_observation=source_observation,
        publication_verifier=publication_verifier, recorded_at=recorded_at)


def _boundary_revision_details(db, revision_id):
    rev = db.execute(
        "SELECT revision_id,source,known_from,season,payload_hash,payload,recorded_at "
        "FROM schedule_revisions WHERE revision_id=? AND kind='sleeper_matchup_boundaries'",
        (str(revision_id),)).fetchone()
    if not rev:
        return None
    try:
        payload = _unpack(rev[5])
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    payload_rows = {}
    for row in payload.get("boundaries") or []:
        try:
            payload_rows[int(row.get("week"))] = row
        except (TypeError, ValueError, AttributeError):
            continue
    rows = db.execute("""SELECT league,season,week,start_at,end_at,source,verified,recorded_at
                         FROM matchup_week_boundaries WHERE revision_id=? ORDER BY week""",
                      (str(revision_id),)).fetchall()
    if not rows:
        return None
    availability = _boundary_availability(
        payload, known_from=rev[2], recorded_at=rev[6],
        league=rows[0][0], season=rows[0][1], source=rev[1])
    selected = []
    for row in rows:
        week = int(row[2])
        original = payload_rows.get(week, {})
        selected.append({
            "week": week, "startAt": row[3], "endAt": row[4],
            "source": row[5], "verified": bool(row[6]),
            "leagueId": str(row[0]), "season": row[1],
            "revisionId": rev[0], "knownFrom": rev[2], "recordedAt": row[7],
            "timezone": original.get("timezone"),
            "inputStartAt": original.get("inputStartAt"),
            "inputEndAt": original.get("inputEndAt"),
            "observedAt": availability.get("observedAt"),
            "observedAtExplicit": bool(availability.get("observedAtExplicit")),
            "effectiveAvailableAt": availability.get("effectiveAvailableAt"),
            "availabilityBasis": availability.get("availabilityBasis"),
            "availabilityReason": availability.get("availabilityReason"),
        })
    selected.sort(key=lambda row: (parse_timestamp(row["startAt"], "boundary startAt"),
                                   int(row["week"])))
    verified = all(row["verified"] for row in selected)
    gaps = payload.get("gaps")
    if gaps is None:
        gaps = boundary_gaps(selected)
    result = {
        "revisionId": rev[0], "leagueId": selected[0]["leagueId"],
        "season": selected[0]["season"], "knownFrom": rev[2],
        "recordedAt": rev[6], "source": rev[1] or selected[0]["source"],
        "payloadHash": rev[4], "sourceHash": rev[4],
        "sourceVersion": payload.get("sourceVersion"),
        "observedAt": payload.get("observedAt") or rev[2],
        "observedAtExplicit": bool(payload.get("observedAtExplicit")),
        "timezone": payload.get("timezone") or selected[0].get("timezone"),
        "allowGaps": bool(payload.get("allowGaps")),
        "gaps": gaps, "verified": verified, "provisional": not verified,
        "sourceObservation": payload.get("sourceObservation"),
        "boundaries": selected,
    }
    result.update(_public_availability(availability))
    return result


def boundary_revision_by_id(db, revision_id):
    """Return one stored boundary revision with source/observation metadata."""
    if revision_id is None:
        return None
    if not (_schedule_table_exists(db, "schedule_revisions")
            and _schedule_table_exists(db, "matchup_week_boundaries")):
        return None
    return _boundary_revision_details(db, revision_id)


def boundary_revision_for_cutoff(db, *, league, season=None, cutoff=None):
    if not (_schedule_table_exists(db, "schedule_revisions")
            and _schedule_table_exists(db, "matchup_week_boundaries")):
        return None
    cutoff_dt = parse_timestamp(cutoff, "cutoff") if cutoff is not None else None
    candidates = []
    for row in _boundary_revision_rows_for_scope(db, league=league,
                                                 season=season):
        payload, availability = _boundary_revision_availability_from_row(row)
        candidates.append({
            "row": row,
            "payload": payload,
            "availability": availability,
            "effectiveDt": availability.get("_effectiveDt"),
            "recordedDt": availability.get("_recordedDt"),
        })
    eligible = []
    ineligible = []
    for item in candidates:
        effective_dt = item["effectiveDt"]
        if cutoff_dt is None or (effective_dt is not None
                                 and effective_dt <= cutoff_dt):
            eligible.append(item)
        else:
            ineligible.append(item)
    if not eligible:
        return None

    def _sort_key(item):
        effective_dt = item["effectiveDt"] or datetime.min.replace(
            tzinfo=timezone.utc)
        recorded_dt = item["recordedDt"] or datetime.min.replace(
            tzinfo=timezone.utc)
        return (effective_dt, recorded_dt, str(item["row"][0]))

    selected = max(eligible, key=_sort_key)
    skipped = []
    for item in sorted(
            ineligible,
            key=lambda entry: (str(entry["availability"].get("knownFrom") or ""),
                               str(entry["row"][0])),
            reverse=True):
        availability = item["availability"]
        skipped.append({
            "revisionId": item["row"][0],
            "knownFrom": availability.get("knownFrom"),
            "observedAt": availability.get("observedAt"),
            "effectiveAvailableAt": availability.get("effectiveAvailableAt"),
            "availabilityBasis": availability.get("availabilityBasis"),
            "availabilityReason": availability.get("availabilityReason"),
        })
    details = _boundary_revision_details(db, selected["row"][0])
    if details is None:
        return None
    details["cutoff"] = cutoff_dt.isoformat() if cutoff_dt is not None else None
    details["selection"] = {
        "contractVersion": BOUNDARY_AVAILABILITY_CONTRACT_VERSION,
        "selectedRevisionId": selected["row"][0],
        "selectedEffectiveAvailableAt": selected["availability"].get(
            "effectiveAvailableAt"),
        "selectedAvailabilityBasis": selected["availability"].get(
            "availabilityBasis"),
        "cutoff": cutoff_dt.isoformat() if cutoff_dt is not None else None,
        "eligibleRevisionCount": len(eligible),
        "ineligibleRevisionCount": len(ineligible),
        "skippedIneligibleRevisions": skipped,
    }
    return details


def boundaries_for_cutoff(db, *, league, season=None, cutoff=None):
    revision = boundary_revision_for_cutoff(db, league=league, season=season, cutoff=cutoff)
    return revision["boundaries"] if revision else []


BOUNDARY_SELECTION_VERSION = "d25b-snapshot-boundary-selection-1"


def _boundary_earlier_publication_verified(revision):
    """Whether an explicitly earlier publication is independently verified.

    Baseline retained revisions carry no independent earlier-publication proof,
    so a supplied backdate alongside a later explicit observation stays
    conservative.  Additive D03 verification metadata is honored when present.
    """
    if not isinstance(revision, dict):
        return False
    for key in (
            "verifiedEarlierPublication", "earlierPublicationVerified",
            "publicationVerified", "earlierPublicationIndependentlyVerified",
            "availabilityVerified"):
        value = revision.get(key)
        if value is True:
            return True
        if isinstance(value, dict) and value.get("verified") is True:
            return True
    observation = revision.get("sourceObservation")
    if isinstance(observation, dict):
        if (observation.get("verifiedEarlierPublication") is True
                or observation.get("verifiedPublication") is True):
            return True
    return False


def boundary_revision_availability(revision):
    """Return canonical cutoff-availability metadata for one boundary revision.

    Conservative observation-time rule shared with D03: boundary evidence may
    not become available before its explicit source observation time unless an
    independently verified earlier publication is present.  Ingestion time
    (``recordedAt``) is reported separately and never substitutes for source
    availability.  An explicit D03 effective-availability field is reused when
    present.
    """
    empty = {
        "effectiveAvailableAt": None, "claimedKnownFrom": None,
        "observedAt": None, "observedAtExplicit": None,
        "recordedAt": None, "availabilityBasis": "missing",
        "verifiedEarlierPublication": False,
    }
    if not isinstance(revision, dict):
        return empty

    def text(value, label):
        if value in (None, ""):
            return None
        try:
            return parse_timestamp(value, label).isoformat()
        except ValueError:
            return None

    recorded = text(revision.get("recordedAt") or revision.get("recorded_at"),
                    "boundary recordedAt")
    for key in ("effectiveAvailableAt", "effectiveAvailableFrom",
                "effectiveKnownFrom"):
        explicit = text(revision.get(key), key)
        if explicit is not None:
            return {
                "effectiveAvailableAt": explicit,
                "claimedKnownFrom": text(revision.get("knownFrom")
                                         or revision.get("known_from"),
                                         "boundary knownFrom"),
                "observedAt": text(revision.get("observedAt")
                                   or revision.get("observed_at"),
                                   "boundary observedAt"),
                "observedAtExplicit": revision.get("observedAtExplicit"),
                "recordedAt": recorded,
                "availabilityBasis": str(revision.get("availabilityBasis")
                                          or "d03_canonical_effective_availability"),
                "verifiedEarlierPublication": _boundary_earlier_publication_verified(
                    revision),
            }
    known = text(revision.get("knownFrom") or revision.get("known_from"),
                 "boundary knownFrom")
    observed = text(revision.get("observedAt") or revision.get("observed_at"),
                    "boundary observedAt")
    verified_earlier = _boundary_earlier_publication_verified(revision)
    known_dt = parse_timestamp(known, "boundary knownFrom") if known else None
    observed_dt = parse_timestamp(observed, "boundary observedAt") if observed else None
    if known_dt is None and observed_dt is None:
        effective = None
        basis = "missing"
    elif known_dt is None:
        effective = observed_dt.isoformat()
        basis = "observed_at"
    elif observed_dt is not None and observed_dt > known_dt:
        if verified_earlier:
            effective = known_dt.isoformat()
            basis = "verified_earlier_publication"
        else:
            effective = observed_dt.isoformat()
            basis = "conservative_observed_at"
    else:
        effective = known_dt.isoformat()
        basis = "known_from"
    return {
        "effectiveAvailableAt": effective,
        "claimedKnownFrom": known,
        "observedAt": observed,
        "observedAtExplicit": revision.get("observedAtExplicit"),
        "recordedAt": recorded,
        "availabilityBasis": basis,
        "verifiedEarlierPublication": verified_earlier,
    }


def boundary_revision_eligible_at(revision, cutoff):
    """Return ``(eligible, reason, availability)`` for a boundary revision."""
    availability = boundary_revision_availability(revision)
    if cutoff is None:
        return True, None, availability
    cutoff_text = utc_text(cutoff, "cutoff")
    effective = availability.get("effectiveAvailableAt")
    if effective is None:
        return False, "BOUNDARY_AVAILABILITY_UNKNOWN", availability
    if parse_timestamp(effective, "effective availability") > parse_timestamp(
            cutoff_text, "cutoff"):
        if availability.get("availabilityBasis") in (
                "conservative_observed_at", "observed_availability",
                "observed_at"):
            reason = "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF"
        else:
            reason = "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF"
        return False, reason, availability
    return True, None, availability


def _boundary_revision_summary(revision):
    if not isinstance(revision, dict):
        return None
    summary = {}
    for key in ("revisionId", "leagueId", "season", "source", "sourceVersion",
                "sourceHash", "payloadHash", "knownFrom", "observedAt",
                "observedAtExplicit", "recordedAt", "verified", "provisional"):
        if key in revision:
            summary[key] = revision.get(key)
    availability = boundary_revision_availability(revision)
    summary["effectiveAvailableAt"] = availability.get("effectiveAvailableAt")
    summary["availabilityBasis"] = availability.get("availabilityBasis")
    summary["verifiedEarlierPublication"] = availability.get(
        "verifiedEarlierPublication")
    return summary


def _boundary_scope_check(revision, *, league=None, season=None):
    expected_league = str(league) if league not in (None, "") else None
    season_norm = None
    if season not in (None, ""):
        try:
            season_norm = normalize_season(season)
        except ValueError:
            season_norm = str(season)
    candidate_league = None
    if isinstance(revision, dict) and revision.get("leagueId") not in (None, ""):
        candidate_league = str(revision.get("leagueId"))
    candidate_season = None
    if isinstance(revision, dict) and revision.get("season") not in (None, ""):
        try:
            candidate_season = normalize_season(revision.get("season"))
        except ValueError:
            candidate_season = str(revision.get("season"))
    if (expected_league is not None and candidate_league is not None
            and candidate_league != expected_league):
        return False, "BOUNDARY_SCOPE_LEAGUE_MISMATCH", False
    if (season_norm is not None and candidate_season is not None
            and candidate_season != season_norm):
        return False, "BOUNDARY_SCOPE_SEASON_MISMATCH", False
    validated = bool(
        (expected_league is None or candidate_league is not None)
        and (season_norm is None or candidate_season is not None))
    return True, None, validated


def _eligible_boundary_revision_for_cutoff(db, *, league, season=None, cutoff):
    """Select the newest cutoff-eligible boundary edition in one scope.

    Consults the canonical cutoff resolver first (D03 makes it observation-time
    aware) and verifies its candidate with :func:`boundary_revision_eligible_at`.
    If a legacy/latest edition is still ineligible, retained older editions in
    the same league/season are checked in deterministic reverse-chronological
    order.  Returns ``(revision, candidateRejections)``.
    """
    cutoff_text = utc_text(cutoff, "cutoff")
    rejections = []
    seen = set()
    canonical = boundary_revision_for_cutoff(
        db, league=league, season=season, cutoff=cutoff_text)
    if canonical is not None:
        revision_id = canonical.get("revisionId")
        if revision_id:
            seen.add(str(revision_id))
        eligible, reason, availability = boundary_revision_eligible_at(
            canonical, cutoff_text)
        if eligible:
            return canonical, rejections
        rejections.append({
            "revisionId": revision_id,
            "reason": reason,
            "effectiveAvailableAt": availability.get("effectiveAvailableAt"),
            "availabilityBasis": availability.get("availabilityBasis"),
        })
    if not all(_schedule_table_exists(db, table) for table in (
            "schedule_revisions", "matchup_week_boundaries")):
        return None, rejections
    query = """SELECT DISTINCT b.revision_id
               FROM matchup_week_boundaries b
               JOIN schedule_revisions s ON s.revision_id=b.revision_id
               WHERE b.league=?"""
    args = [str(league)]
    if season is not None:
        query += " AND b.season=?"
        args.append(normalize_season(season))
    query += (" ORDER BY s.known_from DESC, s.recorded_at DESC, "
              "b.revision_id DESC")
    for (revision_id,) in db.execute(query, args).fetchall():
        revision_id = str(revision_id)
        if revision_id in seen:
            continue
        seen.add(revision_id)
        candidate = _boundary_revision_details(db, revision_id)
        if candidate is None:
            continue
        eligible, reason, availability = boundary_revision_eligible_at(
            candidate, cutoff_text)
        if eligible:
            return candidate, rejections
        rejections.append({
            "revisionId": candidate.get("revisionId"),
            "reason": reason,
            "effectiveAvailableAt": availability.get("effectiveAvailableAt"),
            "availabilityBasis": availability.get("availabilityBasis"),
        })
    return None, rejections


def boundary_selection_provenance(selection):
    """Return the compact JSON-compatible provenance for a selection record."""
    if not isinstance(selection, dict):
        return None
    return {key: value for key, value in selection.items()
            if key != "selectedRevision"}


def boundary_revision_selection(db, *, league=None, season=None,
                                boundary_revision_id=None, timestamp=None,
                                embedded_revision=None):
    """Validate a snapshot boundary reference at one exact historical cutoff.

    An explicit revision ID is never trusted solely because it exists or its
    claimed ``knownFrom`` precedes the snapshot timestamp: scope (league and
    season) and the canonical observed-availability rule are both enforced.
    When the reference is invalid, the newest earlier eligible same-scope
    edition is returned with explicit fallback provenance; when none exists the
    result selects no boundaries and carries an explicit reason.
    """
    cutoff_text = None
    if timestamp is not None:
        try:
            cutoff_text = utc_text(timestamp, "snapshot timestamp")
        except ValueError:
            cutoff_text = None
            cutoff_invalid = True
        else:
            cutoff_invalid = False
    else:
        cutoff_invalid = False
    season_norm = None
    if season not in (None, ""):
        try:
            season_norm = normalize_season(season)
        except ValueError:
            season_norm = str(season)
    league_norm = str(league) if league not in (None, "") else None
    requested_id = (str(boundary_revision_id)
                    if boundary_revision_id not in (None, "") else None)
    embedded = dict(embedded_revision) if isinstance(embedded_revision, dict) else None
    embedded_id = None
    if embedded is not None:
        raw_embedded_id = embedded.get("revisionId")
        if raw_embedded_id not in (None, ""):
            embedded_id = str(raw_embedded_id)
    requested_rejection = None
    requested_rejected = False
    selected = None
    selected_source = None
    status = None
    scope_validated = False
    candidate_rejections = []
    cutoff_checked = bool(cutoff_text is not None and not cutoff_invalid)

    def reject_requested(reason):
        nonlocal requested_rejected, requested_rejection
        requested_rejected = True
        requested_rejection = reason
        candidate_rejections.append({
            "revisionId": requested_id or embedded_id,
            "reason": reason,
            "role": "requested",
        })

    def validate_candidate(candidate, *, role="requested"):
        nonlocal scope_validated
        scope_ok, scope_reason, validated = _boundary_scope_check(
            candidate, league=league_norm, season=season_norm)
        if not scope_ok:
            return False, scope_reason, validated
        status_scope_validated = validated
        if cutoff_invalid:
            return False, "BOUNDARY_CUTOFF_INVALID", status_scope_validated
        eligible, reason, _availability = boundary_revision_eligible_at(
            candidate, cutoff_text)
        if not eligible:
            return False, reason, status_scope_validated
        return True, None, status_scope_validated

    if requested_id is not None:
        candidate = None
        if db is not None:
            candidate = boundary_revision_by_id(db, requested_id)
        if candidate is None:
            if embedded is not None and (embedded_id == requested_id or embedded_id is None):
                # Legacy snapshots may carry a self-contained calendar when the
                # retained boundary row is absent; still validate scope/cutoff.
                candidate = embedded
                selected_source = "embedded_calendar"
            else:
                reject_requested("BOUNDARY_REVISION_NOT_FOUND")
        else:
            selected_source = "stored_boundary_revision"
        if candidate is not None:
            ok, reason, validated = validate_candidate(candidate)
            scope_validated = validated
            if ok and not cutoff_invalid:
                selected = candidate
                if cutoff_checked:
                    status = ("explicit_eligible" if selected_source == "stored_boundary_revision"
                              else "explicit_embedded_eligible")
                else:
                    status = "explicit_cutoff_unchecked"
            else:
                reject_requested(reason or "BOUNDARY_CUTOFF_INVALID")
    elif embedded is not None:
        candidate = embedded
        selected_source = "embedded_calendar"
        ok, reason, validated = validate_candidate(candidate)
        if ok:
            selected = candidate
            scope_validated = validated
            if cutoff_invalid:
                selected = None
                reject_requested("BOUNDARY_CUTOFF_INVALID")
            else:
                status = ("embedded_eligible" if cutoff_checked
                          else "embedded_cutoff_unchecked")
        else:
            scope_validated = validated
            reject_requested(reason)
    else:
        selected_source = "stored_boundary_revision"

    if selected is None and requested_rejection is None and cutoff_invalid:
        requested_rejected = True
        requested_rejection = "BOUNDARY_CUTOFF_INVALID"

    fallback_used = False
    if selected is None and (requested_id is not None or embedded is not None):
        # Explicit/embedded reference failed: prefer an earlier eligible
        # same-scope edition at the exact cutoff with explicit provenance.
        if (db is not None and league_norm is not None
                and season_norm is not None and cutoff_checked):
            fallback, rejections = _eligible_boundary_revision_for_cutoff(
                db, league=league_norm, season=season_norm, cutoff=cutoff_text)
            candidate_rejections.extend(rejections)
            if fallback is not None:
                selected = fallback
                selected_source = "stored_boundary_revision"
                fallback_used = True
                status = "fallback_eligible"
                scope_validated = True
            else:
                status = "invalid_reference_no_eligible_edition"
        elif requested_id is not None or embedded is not None:
            status = "invalid_reference_no_eligible_edition"
        reason = requested_rejection or "NO_ELIGIBLE_BOUNDARY_REVISION_AT_CUTOFF"
    elif selected is None:
        # Ordinary cutoff lookup (no explicit reference).  An unknown season
        # preserves the baseline league-wide cutoff lookup.
        if (db is not None and league_norm is not None
                and cutoff_checked):
            fallback, rejections = _eligible_boundary_revision_for_cutoff(
                db, league=league_norm, season=season_norm, cutoff=cutoff_text)
            candidate_rejections.extend(rejections)
            if fallback is not None:
                selected = fallback
                selected_source = "stored_boundary_revision"
                status = "cutoff_eligible"
                scope_validated = True
            else:
                status = "no_boundary_revision_available"
                reason = (rejections[0].get("reason") if rejections
                          else "NO_MATCHUP_BOUNDARY_REVISION")
        else:
            status = "no_boundary_revision_available"
            reason = None

    if selected is not None:
        if fallback_used:
            reason = requested_rejection
        else:
            reason = None
        if status is None:
            status = "explicit_eligible" if requested_id else "cutoff_eligible"
    deduped_rejections = []
    seen_rejections = set()
    for item in candidate_rejections:
        key = (item.get("revisionId"), item.get("reason"))
        if key in seen_rejections:
            continue
        seen_rejections.add(key)
        deduped_rejections.append(item)
    candidate_rejections = deduped_rejections
    selected_summary = _boundary_revision_summary(selected)
    selection = {
        "selectionVersion": BOUNDARY_SELECTION_VERSION,
        "requestedRevisionId": requested_id,
        "embeddedRevisionId": embedded_id,
        "selectedRevisionId": (selected.get("revisionId")
                               if isinstance(selected, dict) else None),
        "selectedRevisionSource": selected_source if selected is not None else None,
        "status": status,
        "fallbackUsed": bool(fallback_used),
        "requestedRejected": bool(requested_rejected),
        "rejectionReason": requested_rejection,
        "reason": reason,
        "evidenceReason": reason,
        "cutoff": cutoff_text,
        "cutoffChecked": cutoff_checked,
        "cutoffInvalid": bool(cutoff_invalid),
        "scope": {
            "leagueId": league_norm,
            "season": season_norm,
            "scopeValidated": bool(scope_validated),
        },
        "selectedVerified": bool(selected and selected.get("verified")),
        "selectedProvisional": (bool(selected and not selected.get("verified"))
                                if selected is not None else True),
        "requested": (_boundary_revision_summary(embedded)
                      if (requested_id is None and embedded is not None)
                      else None),
        "selected": selected_summary,
        "effectiveAvailableAt": ((selected_summary or {}).get("effectiveAvailableAt")),
        "availabilityBasis": ((selected_summary or {}).get("availabilityBasis")),
        "candidateRejections": candidate_rejections,
        "selectedRevision": selected,
    }
    if requested_id is not None and requested_rejected:
        # Preserve a summary of the rejected requested edition when available.
        rejected = None
        if db is not None:
            rejected = boundary_revision_by_id(db, requested_id)
        if rejected is None and embedded is not None and (
                embedded_id == requested_id or embedded_id is None):
            rejected = embedded
        if rejected is not None:
            selection["requested"] = _boundary_revision_summary(rejected)
    return selection


def week_for_timestamp(boundaries, timestamp):
    """Return the boundary containing ``timestamp`` using [start, end)."""
    parsed = parse_timestamp(timestamp, "timestamp")
    if parsed is None:
        return None
    for boundary in boundaries or []:
        start = parse_timestamp(boundary.get("startAt"), "boundary startAt")
        end = parse_timestamp(boundary.get("endAt"), "boundary endAt")
        if start is not None and end is not None and start <= parsed < end:
            return boundary
    return None


def next_week_in_calendar(boundaries, week):
    """Return the week following ``week`` in start-time order, or None.

    This intentionally does not assume numeric consecutive weeks: shortened,
    extended, skipped and final-season week numbers all follow the ordered
    calendar.  An unknown week returns None.
    """
    if week is None:
        return None
    ordered = ordered_boundaries(boundaries)
    for index, row in enumerate(ordered):
        if int(row["week"]) == int(week):
            return int(ordered[index + 1]["week"]) if index + 1 < len(ordered) else None
    return None


def calendar_week_context(boundaries, timestamp=None, *, fallback_week=None):
    """Resolve current and next weeks from the ordered boundary calendar.

    When ``timestamp`` falls in a boundary interval ``[startAt, endAt)``, both
    weeks come from the ordered calendar (``nextWeek`` is None after the final
    week).  Without boundaries, or when a timestamp falls outside them, the
    numeric fallback preserves provisional NBA-week behavior and is labelled
    as not ordered/verified.
    """
    ordered = ordered_boundaries(boundaries)
    week_order = [int(row["week"]) for row in ordered]
    boundary = week_for_timestamp(ordered, timestamp) if timestamp is not None else None
    if boundary is not None:
        current = int(boundary["week"])
        index = week_order.index(current)
        next_week = week_order[index + 1] if index + 1 < len(week_order) else None
        return {
            "currentWeek": current, "nextWeek": next_week,
            "forecastWeeks": [current] + ([next_week] if next_week is not None else []),
            "weekOrder": week_order, "orderedCalendar": True,
            "currentWeekSource": boundary_assignment_source(
                boundary.get("source"), boundary.get("verified")),
            "currentWeekVerified": bool(boundary.get("verified")),
            "boundaryWeek": current,
        }
    current = int(fallback_week) if fallback_week is not None else None
    if current is None:
        return {
            "currentWeek": None, "nextWeek": None, "forecastWeeks": [],
            "weekOrder": week_order, "orderedCalendar": False,
            "currentWeekSource": None, "currentWeekVerified": False,
            "boundaryWeek": None,
        }
    if current in week_order:
        index = week_order.index(current)
        next_week = week_order[index + 1] if index + 1 < len(week_order) else None
        ordered_flag = True
    else:
        next_week = current + 1
        ordered_flag = False
    return {
        "currentWeek": current, "nextWeek": next_week,
        "forecastWeeks": [current] + ([next_week] if next_week is not None else []),
        "weekOrder": week_order, "orderedCalendar": ordered_flag,
        "currentWeekSource": "numerical_nba_week_fallback",
        "currentWeekVerified": False, "boundaryWeek": None,
    }


def assign_game_week(game, boundaries, *, timestamp=None):
    """Assign a game to a matchup week using boundaries when available."""
    timestamp = timestamp or game.get("verifiedTipoff") or game.get("tipoff")
    if boundaries and timestamp:
        boundary = week_for_timestamp(boundaries, timestamp)
        if boundary is not None:
            verified = bool(boundary.get("verified", False))
            return {
                "week": int(boundary["week"]),
                "weekAssignmentSource": boundary_assignment_source(
                    boundary.get("source"), verified),
                "weekAssignmentVerified": verified,
                "boundary": boundary,
            }
    if game.get("week"):
        source = game.get("weekAssignmentSource") or "nba_schedule_week"
        return {
            "week": int(game["week"]),
            "weekAssignmentSource": source,
            "weekAssignmentVerified": bool(game.get("weekAssignmentVerified", False)),
            "boundary": None,
        }
    return {"week": None, "weekAssignmentSource": "unknown",
            "weekAssignmentVerified": False, "boundary": None}




def _normalize_date_text(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
        return text[:10]
    try:
        return parse_timestamp(text, "date").date().isoformat()
    except ValueError:
        return text


def _normalize_tipoff_text(value, label="tipoff"):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return utc_text(text, label)
    except ValueError:
        return text


def _identity_verified(source, verified_flag, payload_source):
    """Validate explicit identity evidence without granting user-only guesses."""
    source_text = str(source).strip() if source not in (None, "") else None
    payload_text = str(payload_source).strip() if payload_source not in (None, "") else None
    if source_text is not None:
        if verified_flag is False or source_text not in VERIFIED_IDENTITY_SOURCES:
            return False, source_text
        return True, source_text
    if payload_text is not None:
        if verified_flag is False or payload_text not in VERIFIED_IDENTITY_SOURCES:
            return False, payload_text
        return True, payload_text
    return False, None


def _identity_alias_entries(payload, requested):
    """Yield explicit aliases from payload alias maps/lists to existing games."""
    requested = str(requested)
    return _schedule_replacement_candidates(payload, requested,
                                            include_replaces=False)


def _identity_record(requested, game, *, revision_source, alias_entry=None):
    resolved_id = str(game.get("gameId")) if game is not None else requested
    changed = bool(game is not None and resolved_id != requested)
    if not changed:
        return {
            "requestedGameId": requested,
            "resolvedGameId": resolved_id,
            "changedGameId": False,
            "identityVerified": True,
            "identitySource": "schedule_game_id",
            "identityEvidence": "exact gameId match" if game is not None else None,
            "identityStatus": "unchanged" if game is not None else "not_in_schedule",
        }
    if alias_entry is not None:
        source = alias_entry.get("identitySource", alias_entry.get("source"))
        if source is None:
            source = alias_entry.get("evidenceSource")
        verified_flag = alias_entry.get("identityVerified", alias_entry.get("verified"))
        evidence = alias_entry.get("identityEvidence", alias_entry.get("evidence"))
    else:
        source = game.get("identitySource")
        verified_flag = game.get("identityVerified")
        evidence = game.get("identityEvidence")
    verified, effective_source = _identity_verified(
        source, verified_flag, revision_source)
    if evidence is None and alias_entry is not None:
        evidence = alias_entry
    return {
        "requestedGameId": requested,
        "resolvedGameId": resolved_id,
        "changedGameId": True,
        "identityVerified": verified,
        "identitySource": effective_source,
        "identityEvidence": evidence,
        "identityStatus": "verified_alias" if verified else "unverified_alias",
    }


def _matchup_key(game):
    teams = frozenset(str(value) for value in (
        game.get("homeTeamId"), game.get("awayTeamId"))
        if value not in (None, ""))
    if len(teams) != 2:
        teams = frozenset(str(value).upper() for value in (
            game.get("home"), game.get("away"))
            if value not in (None, ""))
    if len(teams) != 2 or not game.get("date"):
        return None
    return teams, str(game.get("date"))[:10]


def _merge_identity_records(records):
    """Pick one deterministic identity record for repeated equivalent aliases."""
    records = [record for record in records if isinstance(record, dict)]
    if not records:
        return None
    verified = [record for record in records if record.get("identityVerified")]
    pool = verified or records
    return sorted(pool, key=lambda record: (
        str(record.get("identitySource") or ""),
        _canonical(record.get("identityEvidence")),
        str(record.get("resolvedGameId") or ""),
        str(record.get("identityStatus") or "")))[0]


def _conflicting_identity(requested, targets, claims, *, revision=None,
                          reason="multiple_distinct_replacements"):
    """Build an order-independent unverified identity for rival replacements."""
    candidate_records = []
    for target in sorted(str(item) for item in targets):
        records = []
        for claim in claims:
            if str(claim[0]) != target:
                continue
            claim_revision = claim[1]
            claim_game = claim[2]
            alias_entry = claim[3]
            record = _identity_record(
                requested, claim_game,
                revision_source=claim_revision["source"],
                alias_entry=alias_entry)
            records.append(record)
        chosen = _merge_identity_records(records) or {}
        candidate_records.append({
            "resolvedGameId": target,
            "identityVerified": bool(chosen.get("identityVerified")),
            "identitySource": chosen.get("identitySource"),
            "identityStatus": chosen.get("identityStatus"),
            "identityEvidence": chosen.get("identityEvidence"),
        })
    candidate_records.sort(key=lambda item: (
        str(item.get("resolvedGameId") or ""),
        bool(item.get("identityVerified")),
        str(item.get("identitySource") or ""),
        _canonical(item.get("identityEvidence"))))
    return {
        "requestedGameId": requested,
        "resolvedGameId": None,
        "changedGameId": True,
        "identityVerified": False,
        "identitySource": (revision or {}).get("source"),
        "identityEvidence": {
            "conflictReason": reason,
            "requestedGameId": requested,
            "candidateGameIds": sorted(str(item) for item in targets),
            "candidates": candidate_records,
        },
        "identityStatus": "conflicting_alias",
        "conflict": True,
        "candidateGameIds": sorted(str(item) for item in targets),
    }


def _conflicting_duplicate_identity(requested, revision, source_reason):
    return {
        "requestedGameId": requested,
        "resolvedGameId": None,
        "changedGameId": False,
        "identityVerified": False,
        "identitySource": (revision or {}).get("source"),
        "identityEvidence": {
            "conflictReason": source_reason,
            "requestedGameId": requested,
            "candidateGameIds": [requested],
        },
        "identityStatus": "conflicting_duplicate_game_id",
        "conflict": True,
        "candidateGameIds": [requested],
    }


def _season_scope_identity(requested, *, status, requested_season,
                           available_seasons, basis):
    return {
        "requestedGameId": requested,
        "resolvedGameId": None,
        "changedGameId": False,
        "identityVerified": False,
        "identitySource": "schedule_season_scope",
        "identityEvidence": {
            "requestedSeason": requested_season,
            "availableGameSeasons": sorted(
                str(item) for item in (available_seasons or [])),
            "matchBasis": basis,
        },
        "identityStatus": status,
        "conflict": False,
        "candidateGameIds": [],
    }


def _lookup_schedule_game(db, game_id, *, season=None, cutoff=None):
    """Find the newest revision/game and preserve any changed-ID evidence.

    Explicit aliases in the schedule payload or a game's ``replacesGameId``
    are honoured according to their source. If a newer revision no longer
    contains the requested game ID and shows a same-teams/date candidate
    instead, identity is *not* inferred from teams/date alone: the candidate
    is returned with ``identityVerified: False`` until explicit verified alias
    evidence exists.  Several distinct replacement claims for one old ID are
    reported as an unverified conflict deterministically instead of selecting
    by payload/list order.  Availability cutoffs and ordering use canonical UTC
    instants so legacy timestamp offset spellings and A -> B -> A observations
    select the same edition as :func:`latest_schedule_revision`.
    """
    game_id = str(game_id)
    if not _schedule_table_exists(db, "schedule_revisions"):
        return None, None, _identity_record(game_id, None, revision_source=None)
    query = ("SELECT revision_id,source,known_from,season,payload_hash,payload,"
             "recorded_at,kind FROM schedule_revisions WHERE kind='nba_schedule'")
    args = []
    season_norm = normalize_season(season) if season is not None else None
    if season_norm is not None:
        query += " AND season=?"
        args.append(season_norm)
    cutoff_dt = parse_timestamp(cutoff, "cutoff") if cutoff is not None else None
    if cutoff is not None and cutoff_dt is None:
        return None, None, _identity_record(game_id, None, revision_source=None)
    rows = []
    for row in db.execute(query, args):
        known_dt = _try_utc_instant(row[2])
        if cutoff is not None and (known_dt is None or known_dt > cutoff_dt):
            continue
        rows.append(row)
    rows.sort(key=lambda row: _schedule_revision_sort_key(row[2], row[6], row[0]),
              reverse=True)
    decoded = []
    for row in rows:
        payload = _unpack(row[5])
        revision = _schedule_revision_metadata(
            (row[0], row[7], row[1], row[2], row[3], row[4], row[5], row[6]))
        decoded.append((revision, payload))
    claim_details = []
    for revision, payload in decoded:
        games = payload.get("games") or []
        if any(isinstance(game, dict)
               and str(game.get("gameId")) == game_id for game in games):
            continue
        for game, alias_entry in _schedule_replacement_candidates(payload, game_id):
            claim_details.append((str(game.get("gameId")), revision, game,
                                  alias_entry))
    distinct_targets = sorted({item[0] for item in claim_details})
    if len(distinct_targets) > 1:
        primary_revision = None
        for revision, payload in decoded:
            if any(claim[1]["revisionId"] == revision["revisionId"]
                   for claim in claim_details):
                primary_revision = revision
                break
        identity = _conflicting_identity(
            game_id, distinct_targets, claim_details,
            revision=primary_revision,
            reason="multiple_distinct_replacements")
        return primary_revision, None, identity
    newer_revisions = []
    for revision, payload in decoded:
        games = payload.get("games") or []
        exact_games = [game for game in games if isinstance(game, dict)
                       and str(game.get("gameId")) == game_id]
        if exact_games:
            if len({_canonical(game) for game in exact_games}) > 1:
                return revision, None, _conflicting_duplicate_identity(
                    game_id, revision, "conflicting_duplicate_game_id")
            game = exact_games[0]
            # If a newer revision omitted this ID but carried a team/date
            # candidate, treat that as an unverified changed-ID candidate
            # instead of silently resolving the older revision.
            saved_key = _matchup_key(game)
            if saved_key is not None:
                for newer_revision, newer_games in newer_revisions:
                    for candidate in newer_games:
                        if str(candidate.get("gameId")) == game_id:
                            continue
                        if _matchup_key(candidate) != saved_key:
                            continue
                        identity = {
                            "requestedGameId": game_id,
                            "resolvedGameId": str(candidate.get("gameId")),
                            "changedGameId": True,
                            "identityVerified": False,
                            "identitySource": newer_revision["source"],
                            "identityEvidence": {
                                "candidateGameId": str(candidate.get("gameId")),
                                "matchBasis": "team_and_date_only",
                                "note": ("Changed game ID requires explicit verified "
                                         "identity evidence"),
                            },
                            "identityStatus": "unverified_alias",
                        }
                        return newer_revision, candidate, identity
            return (revision, game,
                    _identity_record(game_id, game,
                                     revision_source=revision["source"]))
        candidates = _schedule_replacement_candidates(payload, game_id)
        if candidates:
            grouped = {}
            for game, alias_entry in candidates:
                grouped.setdefault(str(game.get("gameId")), []).append(
                    (game, alias_entry))
            if len(grouped) > 1:
                claims = [
                    (target, revision, game, alias_entry)
                    for target, items in grouped.items()
                    for game, alias_entry in items
                ]
                return revision, None, _conflicting_identity(
                    game_id, sorted(grouped), claims, revision=revision,
                    reason="multiple_distinct_replacements")
            target = next(iter(grouped))
            items = grouped[target]
            records = [
                _identity_record(game_id, game,
                                 revision_source=revision["source"],
                                 alias_entry=alias_entry)
                for game, alias_entry in items
            ]
            identity = _merge_identity_records(records)
            return revision, items[0][0], identity
        newer_revisions.append((revision, games))
    return None, None, _identity_record(game_id, None, revision_source=None)


def _find_schedule_game(db, game_id, *, season=None, cutoff=None):
    """Newest NBA schedule revision known by cutoff that contains ``game_id``."""
    revision, game, _identity = _lookup_schedule_game(
        db, game_id, season=season, cutoff=cutoff)
    return revision, game


def _weekly_eligibility_evidence(raw, *, payload_source=None):
    """Extract explicit authoritative weekly eligibility evidence when present."""
    if not isinstance(raw, dict):
        return False, None, None
    flag = None
    for key in ("weeklyEligibilityVerified", "authoritativeWeeklyEligibility",
                "weeklyEligibilityConfirmed", "movedGameRemainedEligible",
                "decisionWeekEligible"):
        candidate = raw.get(key)
        if candidate in (None, False, "", 0):
            continue
        flag = candidate
        break
    evidence = raw.get("weeklyEligibilityEvidence")
    source = raw.get("weeklyEligibilitySource")
    if isinstance(flag, dict):
        source = source or flag.get("source")
        evidence = evidence or flag.get("evidence")
        flag = flag.get("verified", flag.get("value"))
    if isinstance(evidence, dict):
        source = source or evidence.get("source")
    if source is None and isinstance(flag, str):
        source = flag
        flag = True
    if not flag:
        return False, source, evidence
    authoritative_sources = VERIFIED_IDENTITY_SOURCES | frozenset({"sleeper_verified"})
    source_text = str(source).strip() if source not in (None, "") else None
    if source_text is not None:
        if source_text not in authoritative_sources:
            return False, source_text, evidence
        return True, source_text, evidence
    # With no explicit evidence source, only a verified schedule source can
    # make the flag authoritative; a bare boolean in a user/synthetic payload
    # is never enough.
    if payload_source is not None:
        payload_text = str(payload_source).strip()
        if payload_text in authoritative_sources:
            return True, payload_text, evidence
        return False, payload_text, evidence
    return False, None, evidence


def _provenance(saved_date, saved_week, saved_tipoff, resolved_date, resolved_week,
                resolved_tipoff, *, revision, boundary_revision, assignment,
                tipoff_source, timing_verified, identity, cancelled, postponed,
                cancelled_status=None, season_scope=None):
    boundary = assignment.get("boundary") if assignment else None
    return {
        "saved": {
            "date": saved_date, "week": saved_week, "tipoff": saved_tipoff,
            "source": "saved_decision_input",
        },
        "resolved": {
            "date": resolved_date, "week": resolved_week, "tipoff": resolved_tipoff,
            "source": tipoff_source,
        },
        "revision": {
            "id": (revision or {}).get("revisionId"),
            "source": (revision or {}).get("source"),
            "knownFrom": (revision or {}).get("knownFrom"),
            "season": (revision or {}).get("season"),
        },
        "boundary": {
            "revisionId": (boundary_revision or {}).get("revisionId"),
            "source": ((boundary or {}).get("source")
                       if boundary else (boundary_revision or {}).get("source")),
            "knownFrom": (boundary_revision or {}).get("knownFrom"),
            "recordedAt": (boundary_revision or {}).get("recordedAt"),
            "observedAt": (boundary_revision or {}).get("observedAt"),
            "effectiveAvailableAt": (boundary_revision or {}).get(
                "effectiveAvailableAt"),
            "availabilityBasis": (boundary_revision or {}).get(
                "availabilityBasis"),
            "availabilityReason": (boundary_revision or {}).get(
                "availabilityReason"),
            "earlierPublicationVerified": bool(
                (boundary_revision or {}).get("earlierPublicationVerified")),
            "observationMissing": bool(
                (boundary_revision or {}).get("observationMissing")),
            "availabilityContractVersion": (boundary_revision or {}).get(
                "availabilityContractVersion"),
            "week": (boundary or {}).get("week"),
            "verified": bool((boundary or {}).get("verified",
                                                  (boundary_revision or {}).get("verified", False))),
        },
        "weekAssignment": {
            "source": (assignment or {}).get("weekAssignmentSource"),
            "verified": bool((assignment or {}).get("weekAssignmentVerified", False)),
        },
        "timing": {
            "source": tipoff_source,
            "verified": bool(timing_verified),
        },
        "identity": identity,
        "season": season_scope or {},
        "cancellation": {
            "cancelled": bool(cancelled),
            "status": cancelled_status,
        },
        "postponed": bool(postponed),
    }


def resolve_game(db, league, game_id, *, cutoff=None, saved=None, season=None,
                 actual=False, as_of=None):
    """Resolve a game's actual date, matchup week and grading tipoff.

    Forecast-time resolution (``actual=False``) uses the newest schedule and
    boundary revisions known by ``cutoff``.  Grading resolution
    (``actual=True``) uses the newest revisions known by ``as_of`` (or the
    latest stored revision) while keeping the saved snapshot fields visible in
    the result.  Saved and resolved date/week/tipoff are returned separately
    with provenance, timing/assignment verification, identity/cancellation
    status and a resolution status.  Scheduled time and verified actual start
    remain separate, and mismatches with the saved forecast/decision metadata
    are surfaced as ``discrepancies`` and ``coverageGaps`` without rewriting
    saved fields.
    """
    saved = saved or {}
    game_id = str(game_id)
    lookup_cutoff = None if actual else cutoff
    if actual and as_of is not None:
        lookup_cutoff = as_of
    explicit_season = normalize_season(season) if season is not None else None
    inferred_candidates = []
    if explicit_season is None:
        for candidate in (saved.get("date"), saved.get("tipoff"), lookup_cutoff):
            if not candidate:
                continue
            try:
                inferred = season_for_timestamp(candidate)
            except ValueError:
                continue
            if inferred and inferred not in inferred_candidates:
                inferred_candidates.append(inferred)
    inferred_guess = inferred_candidates[0] if inferred_candidates else None
    requested_season = explicit_season or inferred_guess
    selected_season = None
    matching_seasons = []
    season_ambiguous = False
    season_mismatch = False
    season_matched = None
    inferred_fallback = False
    revision = None
    game = None
    if explicit_season is not None:
        revision, game, identity = _lookup_schedule_game(
            db, game_id, season=explicit_season, cutoff=lookup_cutoff)
        if revision is not None:
            selected_season = explicit_season
            matching_seasons = [explicit_season]
            season_matched = True
        else:
            matching_seasons = _matching_schedule_seasons(
                db, game_id, cutoff=lookup_cutoff)
            foreign = [item for item in matching_seasons
                       if item != explicit_season]
            if foreign or matching_seasons:
                season_mismatch = True
                season_matched = False
                matching_seasons = foreign or matching_seasons
                identity = _season_scope_identity(
                    game_id, status="season_scope_mismatch",
                    requested_season=explicit_season,
                    available_seasons=matching_seasons,
                    basis="explicit_season_missing")
            else:
                season_matched = False
    else:
        matching_seasons = _matching_schedule_seasons(
            db, game_id, cutoff=lookup_cutoff)
        if matching_seasons:
            candidate_set = set(inferred_candidates)
            candidate_matches = [item for item in matching_seasons
                                 if item in candidate_set]
            if len(matching_seasons) == 1:
                selected_season = matching_seasons[0]
            elif len(candidate_matches) == 1:
                selected_season = candidate_matches[0]
            else:
                season_ambiguous = True
                identity = _season_scope_identity(
                    game_id, status="season_scope_ambiguous",
                    requested_season=requested_season,
                    available_seasons=matching_seasons,
                    basis="multiple_seasons_match_game_identity")
        if selected_season is not None:
            revision, game, identity = _lookup_schedule_game(
                db, game_id, season=selected_season, cutoff=lookup_cutoff)
            season_matched = bool(selected_season in set(inferred_candidates))
            inferred_fallback = bool(
                inferred_candidates
                and selected_season not in set(inferred_candidates))
        elif not season_ambiguous:
            identity = _identity_record(game_id, None, revision_source=None)
    if season_ambiguous:
        revision, game = None, None
    effective_season = (selected_season
                        or (revision or {}).get("season")
                        or requested_season)
    season_scope = {
        "scope": "explicit" if explicit_season is not None else "inferred",
        "requestedSeason": requested_season,
        "resolvedSeason": selected_season or (revision or {}).get("season"),
        "inferredCandidateSeasons": list(inferred_candidates),
        "inferredFallback": bool(inferred_fallback),
        "matched": season_matched,
        "mismatch": bool(season_mismatch),
        "ambiguous": bool(season_ambiguous),
        "availableGameSeasons": list(matching_seasons),
    }
    boundary_season = (revision or {}).get("season") or effective_season
    boundary_revision = None
    if boundary_season is not None:
        boundary_revision = boundary_revision_for_cutoff(
            db, league=league, season=boundary_season, cutoff=lookup_cutoff)
    elif league is not None:
        # Resolve through the newest boundary revision for this league.
        boundary_revision = boundary_revision_for_cutoff(
            db, league=league, season=None, cutoff=lookup_cutoff)
    boundaries = boundary_revision["boundaries"] if boundary_revision else []
    saved_tipoff = _normalize_tipoff_text(saved.get("tipoff"), "saved tipoff")
    saved_date = _normalize_date_text(saved.get("date"))
    saved_week = saved.get("week")
    saved_week_int = None
    if saved_week is not None:
        try:
            saved_week_int = int(saved_week)
        except (TypeError, ValueError):
            saved_week_int = None
    boundary_fields = {
        "boundaryRevisionId": boundary_revision["revisionId"] if boundary_revision else None,
        "boundaryRevisionKnownFrom": boundary_revision["knownFrom"] if boundary_revision else None,
        "boundaryRevisionSource": boundary_revision["source"] if boundary_revision else None,
        "boundaryRevisionVerified": (bool(boundary_revision.get("verified"))
                                     if boundary_revision else None),
        "boundaryRevisionObservedAt": (boundary_revision.get("observedAt")
                                       if boundary_revision else None),
        "boundaryRevisionSourceVersion": (boundary_revision.get("sourceVersion")
                                          if boundary_revision else None),
        "boundaryRevisionRecordedAt": (boundary_revision.get("recordedAt")
                                       if boundary_revision else None),
        "boundaryRevisionEffectiveAvailableAt": (
            boundary_revision.get("effectiveAvailableAt")
            if boundary_revision else None),
        "boundaryRevisionAvailabilityBasis": (
            boundary_revision.get("availabilityBasis")
            if boundary_revision else None),
        "boundaryRevisionAvailabilityReason": (
            boundary_revision.get("availabilityReason")
            if boundary_revision else None),
        "boundaryRevisionEarlierPublicationVerified": (
            bool(boundary_revision.get("earlierPublicationVerified"))
            if boundary_revision else False),
        "boundaryRevisionObservationMissing": (
            bool(boundary_revision.get("observationMissing"))
            if boundary_revision else None),
        "boundaryRevisionAvailabilityContractVersion": (
            boundary_revision.get("availabilityContractVersion")
            if boundary_revision else None),
    }
    if game is not None:
        scheduled_tipoff = _normalize_tipoff_text(
            game.get("scheduledTipoff") or game.get("tipoff"), "scheduled tipoff")
        verified_tipoff = _normalize_tipoff_text(
            game.get("verifiedTipoff"), "verified tipoff")
        # Saved timing remains visible under savedTipoff but never substitutes
        # for a missing resolved tipoff when a schedule revision exists.
        effective_tipoff = verified_tipoff or scheduled_tipoff
        assignment = assign_game_week(game, boundaries)
        week = assignment["week"]
        if week is None and saved_week_int is not None:
            week = saved_week_int
        game_date = _normalize_date_text(game.get("date"))
        if not game_date and verified_tipoff:
            game_date = parse_timestamp(verified_tipoff).date().isoformat()
        if not game_date and scheduled_tipoff:
            game_date = parse_timestamp(scheduled_tipoff).date().isoformat()
        status_text = str(game.get("postponedStatus") or "")
        status_label = str(game.get("statusText") or "").strip().lower()
        status_upper = status_label.upper()
        marker = status_text.strip().upper() or status_upper
        postponed = (bool(game.get("postponed")) or marker in {"P", "POSTPONED"}
                     or status_label in {"postponed", "postponed game"})
        cancelled = bool(game.get("cancelled") or game.get("canceled")
                         or marker in CANCELLED_STATUSES
                         or "CANCEL" in status_upper
                         or status_label in {"cancelled", "canceled",
                                             "cancelled game", "canceled game"})
        explicit_rescheduled = bool(game.get("rescheduled"))
        date_changed = bool(saved_date and game_date
                            and str(saved_date)[:10] != str(game_date)[:10])
        week_changed = bool(saved_week_int is not None and week is not None
                            and int(week) != saved_week_int)
        scheduled_changed = bool(saved_tipoff and scheduled_tipoff
                                 and saved_tipoff != scheduled_tipoff)
        resolved_start = verified_tipoff or scheduled_tipoff
        tipoff_changed = bool(saved_tipoff and resolved_start
                              and saved_tipoff != resolved_start)
        discrepancies = []
        if saved_week is not None and week is not None and int(week) != int(saved_week):
            discrepancies.append({"field": "week", "saved": saved_week,
                                  "resolved": week, "type": "week_changed"})
        if date_changed:
            discrepancies.append({"field": "date", "saved": saved_date,
                                  "resolved": game_date, "type": "date_changed"})
        if scheduled_changed:
            discrepancies.append({"field": "scheduledTipoff", "saved": saved_tipoff,
                                  "resolved": scheduled_tipoff,
                                  "type": "scheduled_tipoff_changed"})
        if (saved_tipoff and verified_tipoff and saved_tipoff != verified_tipoff
                and saved_tipoff == scheduled_tipoff):
            discrepancies.append({"field": "verifiedTipoff", "saved": saved_tipoff,
                                  "resolved": verified_tipoff,
                                  "type": "verified_tipoff_changed"})
        rescheduled = bool(explicit_rescheduled or date_changed or week_changed
                           or scheduled_changed or tipoff_changed)
        disputed_move = rescheduled
        unresolved = bool(False if cancelled else
                          ((postponed or not scheduled_tipoff) and not verified_tipoff))
        timing_verified = bool(verified_tipoff)
        tipoff_source = ("verified_actual_start" if verified_tipoff else
                         "scheduled_time_fallback" if effective_tipoff else "missing")
        assignment_verified = bool(assignment["weekAssignmentVerified"])
        if not identity["identityVerified"]:
            resolution_status = "identity_unverified"
        elif cancelled:
            resolution_status = "cancelled"
        elif unresolved:
            resolution_status = "postponed_unresolved" if postponed else "missing_tipoff"
        elif timing_verified:
            resolution_status = "verified"
        else:
            resolution_status = "scheduled_time_fallback"
        changed_boundary_assignment = bool(week_changed and not assignment_verified)
        grading_eligible = bool(not unresolved and not cancelled
                                and identity["identityVerified"])
        weekly_verified, weekly_source, weekly_evidence = _weekly_eligibility_evidence(
            game, payload_source=(revision or {}).get("source"))
        provenance = _provenance(
            saved_date, saved_week, saved_tipoff, game_date, week, effective_tipoff,
            revision=revision, boundary_revision=boundary_revision,
            assignment=assignment, tipoff_source=tipoff_source,
            timing_verified=timing_verified, identity=identity,
            cancelled=cancelled, postponed=postponed,
            cancelled_status=(status_text or status_label or None),
            season_scope=season_scope)
        provenance["identity"] = identity
        coverage = []
        if boundary_revision is None and league is not None:
            coverage.append("NO_MATCHUP_BOUNDARY_REVISION")
        elif boundary_revision is not None and not boundary_revision.get("verified"):
            coverage.append("UNVERIFIED_MATCHUP_BOUNDARIES")
        if not assignment_verified:
            coverage.append("WEEK_ASSIGNMENT_UNVERIFIED")
        if cancelled:
            coverage.append("GAME_CANCELED")
        if postponed:
            coverage.append("GAME_POSTPONED")
        if not scheduled_tipoff and not verified_tipoff:
            coverage.append("MISSING_GAME_TIPOFF")
        if not verified_tipoff:
            coverage.append("ACTUAL_TIPOFF_UNVERIFIED")
        if unresolved:
            coverage.append("RESCHEDULE_UNRESOLVED")
        for item in discrepancies:
            coverage.append("SAVED_" + item["type"].upper())
        result = {
            "gameId": game_id,
            "resolvedGameId": identity["resolvedGameId"],
            "leagueId": str(league) if league is not None else None,
            "season": (revision or {}).get("season") or effective_season,
            "seasonScope": season_scope["scope"],
            "seasonScopeDetail": season_scope,
            "seasonRequested": season_scope["requestedSeason"],
            "seasonMatched": season_scope["matched"],
            "seasonAmbiguous": season_scope["ambiguous"],
            "seasonMismatch": season_scope["mismatch"],
            "availableGameSeasons": season_scope["availableGameSeasons"],
            "inferredSeasonFallback": season_scope["inferredFallback"],
            "revisionId": (revision or {}).get("revisionId"),
            "revisionKnownFrom": (revision or {}).get("knownFrom"),
            "revisionSource": (revision or {}).get("source"),
            **boundary_fields,
            "boundarySource": (assignment.get("boundary") or {}).get("source")
                              if assignment.get("boundary") else (
                                  (boundary_revision or {}).get("source")),
            "boundaryKnownFrom": (boundary_revision or {}).get("knownFrom"),
            "date": game_date,
            "week": week,
            "resolvedDate": game_date,
            "resolvedWeek": week,
            "resolvedTipoff": effective_tipoff,
            "weekAssignmentSource": assignment["weekAssignmentSource"],
            "weekAssignmentVerified": assignment_verified,
            "scheduledTipoff": scheduled_tipoff,
            "verifiedTipoff": verified_tipoff,
            "tipoff": effective_tipoff,
            "tipoffSource": tipoff_source,
            "timingVerified": timing_verified,
            "scheduledTimeFallback": bool(not verified_tipoff and scheduled_tipoff),
            "postponed": postponed,
            "postponedStatus": game.get("postponedStatus") or "",
            "rescheduled": rescheduled,
            "disputedMove": disputed_move,
            "weekAssignmentChanged": week_changed,
            "changedBoundaryAssignment": changed_boundary_assignment,
            "rescheduleUnresolved": unresolved,
            "gradingEligible": grading_eligible,
            "cancelled": cancelled,
            "canceled": cancelled,
            "changedGameId": identity["changedGameId"],
            "identityVerified": identity["identityVerified"],
            "identitySource": identity["identitySource"],
            "identityEvidence": identity["identityEvidence"],
            "identityStatus": identity["identityStatus"],
            "identityConflict": bool(identity.get("conflict")),
            "candidateGameIds": identity.get("candidateGameIds"),
            "resolutionStatus": resolution_status,
            "weeklyEligibilityVerified": weekly_verified,
            "weeklyEligibilitySource": weekly_source,
            "weeklyEligibilityEvidence": weekly_evidence,
            "savedDate": saved_date, "savedWeek": saved_week, "savedTipoff": saved_tipoff,
            "provenance": provenance,
            "discrepancies": discrepancies,
            "coverageGaps": coverage,
        }
        return result
    effective_tipoff = saved_tipoff
    saved_verified = _normalize_tipoff_text(saved.get("verifiedTipoff"), "saved verified tipoff")
    timing_verified = bool(saved_verified)
    cancelled = bool(saved.get("cancelled", saved.get("canceled", False)))
    canceled = cancelled
    tipoff_source = ("verified_actual_start" if saved_verified else
                     "saved_snapshot_fallback" if effective_tipoff else "missing")
    assignment = {
        "weekAssignmentSource": saved.get("weekAssignmentSource") or "saved_snapshot_week",
        "weekAssignmentVerified": bool(saved.get("weekAssignmentVerified", False)),
        "boundary": None,
    }
    weekly_verified, weekly_source, weekly_evidence = _weekly_eligibility_evidence(
        saved, payload_source=None)
    saved_status_text = str(saved.get("postponedStatus") or "")
    saved_status_label = str(saved.get("statusText") or "").strip().lower()
    identity_verified = identity.get("identityVerified") is not False
    identity_conflict = bool(identity.get("conflict"))
    if identity_verified:
        fallback_identity = {
            "requestedGameId": game_id,
            "resolvedGameId": game_id,
            "changedGameId": False,
            "identityVerified": True,
            "identitySource": "saved_snapshot",
            "identityEvidence": None,
            "identityStatus": "unchanged",
        }
    else:
        fallback_identity = {
            "requestedGameId": game_id,
            "resolvedGameId": identity.get("resolvedGameId"),
            "changedGameId": bool(identity.get("changedGameId")),
            "identityVerified": False,
            "identitySource": identity.get("identitySource"),
            "identityEvidence": identity.get("identityEvidence"),
            "identityStatus": identity.get("identityStatus"),
        }
    provenance = _provenance(
        saved_date, saved_week, saved_tipoff, saved_date, saved_week_int
        if saved_week_int is not None else saved_week, effective_tipoff,
        revision=revision, boundary_revision=boundary_revision, assignment=assignment,
        tipoff_source=tipoff_source, timing_verified=timing_verified,
        identity=identity, cancelled=cancelled, postponed=False,
        cancelled_status=(saved_status_text or saved_status_label or None),
        season_scope=season_scope)
    provenance["identity"] = identity
    coverage = []
    if identity_conflict:
        coverage.append("IDENTITY_CONFLICT")
        if identity.get("identityStatus") == "conflicting_duplicate_game_id":
            coverage.append("CONFLICTING_DUPLICATE_GAME_ID")
        else:
            coverage.append("CONFLICTING_ALIAS_IDENTITY")
    elif identity.get("identityStatus") == "season_scope_mismatch":
        coverage.append("SEASON_SCOPE_MISMATCH")
        if season_scope["availableGameSeasons"]:
            coverage.append("GAME_FOUND_IN_OTHER_SEASON")
    elif identity.get("identityStatus") == "season_scope_ambiguous":
        coverage.append("AMBIGUOUS_SCHEDULE_SEASON_SCOPE")
    elif revision is None:
        coverage.append("NO_SCHEDULE_REVISION")
    else:
        coverage.append("GAME_NOT_IN_SCHEDULE_REVISION")
    if boundary_revision is None and league is not None:
        coverage.append("NO_MATCHUP_BOUNDARY_REVISION")
    elif boundary_revision is not None and not boundary_revision.get("verified"):
        coverage.append("UNVERIFIED_MATCHUP_BOUNDARIES")
    if not saved.get("weekAssignmentVerified", False):
        coverage.append("WEEK_ASSIGNMENT_UNVERIFIED")
    if cancelled:
        coverage.append("GAME_CANCELED")
    if not saved_verified:
        coverage.append("ACTUAL_TIPOFF_UNVERIFIED")
    return {
        "gameId": game_id,
        "resolvedGameId": fallback_identity["resolvedGameId"],
        "leagueId": str(league) if league is not None else None,
        "season": (revision or {}).get("season") or effective_season,
        "seasonScope": season_scope["scope"],
        "seasonScopeDetail": season_scope,
        "seasonRequested": season_scope["requestedSeason"],
        "seasonMatched": season_scope["matched"],
        "seasonAmbiguous": season_scope["ambiguous"],
        "seasonMismatch": season_scope["mismatch"],
        "availableGameSeasons": season_scope["availableGameSeasons"],
        "inferredSeasonFallback": season_scope["inferredFallback"],
        "revisionId": (revision or {}).get("revisionId"),
        "revisionKnownFrom": (revision or {}).get("knownFrom"),
        "revisionSource": (revision or {}).get("source"),
        **boundary_fields,
        "boundarySource": (boundary_revision or {}).get("source"),
        "boundaryKnownFrom": (boundary_revision or {}).get("knownFrom"),
        "date": saved_date,
        "week": saved_week_int if saved_week_int is not None else saved_week,
        "resolvedDate": saved_date,
        "resolvedWeek": saved_week_int if saved_week_int is not None else saved_week,
        "resolvedTipoff": effective_tipoff,
        "weekAssignmentSource": saved.get("weekAssignmentSource") or "saved_snapshot_week",
        "weekAssignmentVerified": bool(saved.get("weekAssignmentVerified", False)),
        "scheduledTipoff": saved.get("scheduledTipoff") or saved_tipoff,
        "verifiedTipoff": saved_verified,
        "tipoff": effective_tipoff,
        "tipoffSource": tipoff_source,
        "timingVerified": timing_verified,
        "scheduledTimeFallback": bool(not saved_verified and effective_tipoff),
        "postponed": False,
        "postponedStatus": "",
        "canceled": canceled,
        "rescheduled": False,
        "disputedMove": False,
        "weekAssignmentChanged": False,
        "changedBoundaryAssignment": False,
        "rescheduleUnresolved": False,
        "gradingEligible": bool(not cancelled and identity_verified),
        "cancelled": cancelled,
        "canceled": cancelled,
        "changedGameId": fallback_identity["changedGameId"],
        "identityVerified": fallback_identity["identityVerified"],
        "identitySource": fallback_identity["identitySource"],
        "identityEvidence": fallback_identity["identityEvidence"],
        "identityStatus": fallback_identity["identityStatus"],
        "identityConflict": identity_conflict,
        "candidateGameIds": identity.get("candidateGameIds"),
        "resolutionStatus": ("cancelled" if cancelled
                            else "identity_unverified" if not identity_verified
                            else "saved_snapshot_fallback"),
        "weeklyEligibilityVerified": weekly_verified,
        "weeklyEligibilitySource": weekly_source,
        "weeklyEligibilityEvidence": weekly_evidence,
        "savedDate": saved_date, "savedWeek": saved_week, "savedTipoff": saved_tipoff,
        "provenance": provenance,
        "discrepancies": [],
        "coverageGaps": coverage,
    }


def resolved_schedule_games(db, *, league=None, season=None, cutoff=None):
    """Return schedule games with boundary/resolver week assignments applied."""
    revision = latest_schedule_revision(db, season=season, cutoff=cutoff)
    if not revision:
        return None
    boundary_revision = None
    if league is not None:
        boundary_revision, _rejections = _eligible_boundary_revision_for_cutoff(
            db, league=league, season=season or revision["season"], cutoff=cutoff)
    boundaries = boundary_revision["boundaries"] if boundary_revision else []
    games = []
    for game in revision["payload"].get("games") or []:
        assignment = assign_game_week(game, boundaries)
        item = dict(game)
        item["week"] = (assignment["week"] if assignment["week"] is not None
                        else game.get("week"))
        item["weekAssignmentSource"] = assignment["weekAssignmentSource"]
        item["weekAssignmentVerified"] = assignment["weekAssignmentVerified"]
        item["timingVerified"] = bool(game.get("verifiedTipoff"))
        item["effectiveTipoff"] = game.get("verifiedTipoff") or game.get("tipoff")
        item["canceled"] = bool(game.get("canceled", False))
        games.append(item)
    coverage = {
        "scheduleAvailable": True,
        "boundariesAvailable": bool(boundary_revision),
        "boundariesVerified": bool(boundary_revision and boundary_revision.get("verified")),
        "boundaryRevisionId": boundary_revision["revisionId"] if boundary_revision else None,
        "provisionalBoundaries": bool(boundary_revision
                                      and not boundary_revision.get("verified")),
        "gameCount": len(games),
        "boundaryAssignedGames": sum(
            1 for game in games if game.get("weekAssignmentSource") in
            BOUNDARY_ASSIGNMENT_SOURCES),
        "verifiedWeekAssignments": sum(
            1 for game in games if game.get("weekAssignmentVerified")),
        "unverifiedWeekAssignments": sum(
            1 for game in games if not game.get("weekAssignmentVerified")),
        "verifiedTipoffs": sum(1 for game in games if game.get("verifiedTipoff")),
        "unverifiedTipoffs": sum(1 for game in games if not game.get("verifiedTipoff")),
        "postponedGameIds": [game["gameId"] for game in games if game.get("postponed")],
        "canceledGameIds": [game["gameId"] for game in games if game.get("canceled")],
        "unresolvedRescheduleGameIds": [
            game["gameId"] for game in games
            if (game.get("postponed") or not (game.get("scheduledTipoff") or game.get("tipoff")))
            and not game.get("verifiedTipoff") and not game.get("canceled")],
        "gaps": boundary_revision.get("gaps") if boundary_revision else [],
    }
    return {
        "revisionId": revision["revisionId"],
        "knownFrom": revision["knownFrom"],
        "season": revision["season"],
        "source": revision["source"],
        "boundaryRevisionId": boundary_revision["revisionId"] if boundary_revision else None,
        "boundaryRevision": boundary_revision,
        "boundaryEffectiveAvailableAt": (
            boundary_revision.get("effectiveAvailableAt")
            if boundary_revision else None),
        "boundaryAvailabilityBasis": (
            boundary_revision.get("availabilityBasis")
            if boundary_revision else None),
        "boundaryAvailabilityReason": (
            boundary_revision.get("availabilityReason")
            if boundary_revision else None),
        "boundaryEarlierPublicationVerified": bool(
            boundary_revision.get("earlierPublicationVerified"))
        if boundary_revision else False,
        "scheduleVersion": revision["revisionId"],
        "games": games,
        "boundaries": boundaries,
        "coverage": coverage,
    }


def current_week_for_timestamp(boundaries, timestamp):
    boundary = week_for_timestamp(boundaries, timestamp)
    return int(boundary["week"]) if boundary else None


def schedule_fixture_for_snapshot(db, *, league=None, schedule_version=None,
                                  boundary_revision_id=None, timestamp=None,
                                  season=None):
    """Build a contract-shaped schedule view for one stored snapshot revision.

    Uses the exact stored schedule version and validates the snapshot's explicit
    boundary reference at its exact historical cutoff.  An invalid future,
    foreign or observed-late boundary reference is never used: the selection
    either falls back to the newest earlier eligible same-scope boundary edition
    with explicit provenance or returns an explicit invalid/missing evidence
    reason.  Returns None when the schedule revision is absent, foreign, future
    or outside its requested season.
    """
    if not _schedule_table_exists(db, "schedule_revisions"):
        return None
    timestamp_text = None
    if timestamp is not None:
        try:
            timestamp_text = utc_text(timestamp, "snapshot timestamp")
        except ValueError:
            return None
    season_norm = None
    if season not in (None, ""):
        try:
            season_norm = normalize_season(season)
        except ValueError:
            season_norm = str(season)
    rev_row = None
    if schedule_version:
        rev_row = db.execute(
            "SELECT revision_id,source,known_from,season,payload_hash,payload "
            "FROM schedule_revisions WHERE revision_id=? AND kind='nba_schedule'",
            (str(schedule_version),)).fetchone()
    elif timestamp is not None:
        latest = _latest_schedule_row(db, season=season_norm, cutoff=timestamp_text)
        if latest:
            rev_row = (latest["revisionId"], latest["source"], latest["knownFrom"],
                       latest["season"], latest["payloadHash"], _pack(latest["payload"]))
    if not rev_row:
        return None
    payload = _unpack(rev_row[5])
    row_season = None
    if rev_row[3] not in (None, ""):
        try:
            row_season = normalize_season(rev_row[3])
        except ValueError:
            row_season = str(rev_row[3])
    payload_league = payload.get("leagueId")
    if season_norm is not None and row_season is not None and row_season != season_norm:
        return None
    if season_norm is not None and row_season is None:
        payload_season = payload.get("season")
        if payload_season not in (None, ""):
            try:
                payload_season = normalize_season(payload_season)
            except ValueError:
                payload_season = str(payload_season)
            if payload_season != season_norm:
                return None
    if (league is not None and payload_league not in (None, "")
            and str(payload_league) != str(league)):
        return None
    if timestamp_text is not None:
        schedule_revision = {
            "knownFrom": rev_row[2],
            "observedAt": payload.get("observedAt") or payload.get("observed_at"),
            "observedAtExplicit": payload.get("observedAtExplicit"),
            "effectiveAvailableAt": (payload.get("effectiveAvailableAt")
                                     or payload.get("effectiveAvailableFrom")),
            "availabilityBasis": payload.get("availabilityBasis"),
            "verifiedEarlierPublication": payload.get("verifiedEarlierPublication"),
            "sourceObservation": payload.get("sourceObservation"),
        }
        try:
            eligible, _reason, _availability = boundary_revision_eligible_at(
                schedule_revision, timestamp_text)
        except ValueError:
            return None
        if not eligible:
            return None
        if not rev_row[2]:
            return None
        try:
            if parse_timestamp(rev_row[2], "schedule knownFrom") > parse_timestamp(
                    timestamp_text, "snapshot timestamp"):
                return None
        except ValueError:
            return None
    season = row_season or payload.get("season")
    expected_league = str(league) if league is not None else payload_league
    selection = boundary_revision_selection(
        db, league=expected_league, season=season,
        boundary_revision_id=boundary_revision_id, timestamp=timestamp_text)
    boundary_revision = selection.get("selectedRevision")
    selection_public = boundary_selection_provenance(selection)
    boundaries = boundary_revision["boundaries"] if boundary_revision else []
    requested_rejected = bool(selection_public.get("requestedRejected"))
    mismatch_unresolved = bool(requested_rejected and boundary_revision is None)
    games = []
    for raw_game in payload.get("games") or []:
        item = dict(raw_game)
        assignment = assign_game_week(raw_game, boundaries)
        item["week"] = (assignment["week"] if assignment["week"] is not None
                        else raw_game.get("week"))
        source = assignment["weekAssignmentSource"]
        verified = bool(assignment["weekAssignmentVerified"])
        if mismatch_unresolved:
            # An invalid boundary reference without an eligible fallback must
            # not confer verified week membership through raw game labels.
            verified = False
            if source in BOUNDARY_ASSIGNMENT_SOURCES:
                source = "boundary_reference_invalid_provisional"
        item["weekAssignmentSource"] = source
        item["weekAssignmentVerified"] = verified
        item.setdefault("verifiedTipoff", None)
        item["timingVerified"] = bool(raw_game.get("verifiedTipoff"))
        item["effectiveTipoff"] = raw_game.get("verifiedTipoff") or raw_game.get("tipoff")
        games.append(item)
    provisional = bool(
        boundary_revision is None or not boundary_revision.get("verified"))
    return {
        "scheduleVersion": rev_row[0], "knownFrom": rev_row[2],
        "season": season,
        "leagueId": (str(league) if league is not None
                     else (str(payload_league) if payload_league is not None
                           else selection_public.get("scope", {}).get("leagueId"))),
        "source": rev_row[1],
        "provisional": provisional,
        "boundaries": boundaries, "games": games,
        "teams": payload.get("teams") or {},
        "nbaWeeks": payload.get("nbaWeeks") or [],
        "boundaryRevisionId": (boundary_revision["revisionId"]
                               if boundary_revision else None),
        "boundaryRevisionRequestedId": selection_public.get("requestedRevisionId"),
        "boundarySelection": selection_public,
        "boundaryEvidenceReason": selection_public.get("reason"),
        "boundaryFallbackUsed": bool(selection_public.get("fallbackUsed")),
        "boundaryRequestedRejected": requested_rejected,
        "boundaryRejectionReason": selection_public.get("rejectionReason"),
        "scheduleCalendar": boundary_revision,
    }


def import_contract_schedule(db, data, *, league=None, known_from=None,
                             source="contract_fixture"):
    """Import Task 6 contract-shaped ``schedule.json`` (boundaries + games).

    The explicit ``scheduleVersion`` and ``knownFrom`` are preserved.  Boundary
    verification follows the same source rule as direct imports; synthetic
    rows with ``verified: true`` are rejected unless they name an allowed
    transcribed calendar source.

    Boundary and game payloads are validated before any row is written, and
    both stores run inside one savepoint using the existing transaction
    helpers.  A rejected import (including a failure between the two stores)
    rolls back the entire compound import and leaves accepted prior revisions,
    boundaries and selection pointers intact.
    """
    if isinstance(data, (str, Path)):
        with Path(data).open() as stream:
            data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("schedule fixture must be a JSON object")
    migrate(db)
    known = utc_text(known_from or data.get("knownFrom"), "knownFrom")
    if known is None:
        raise ValueError("schedule fixture needs knownFrom")
    boundary_rows = data.get("boundaries")
    if boundary_rows is None:
        boundary_rows = []
    if not isinstance(boundary_rows, list):
        raise ValueError("schedule fixture boundaries must be a list")
    raw_games = data.get("games")
    if raw_games is None:
        raw_games = []
    if not isinstance(raw_games, (list, tuple)):
        raise ValueError("schedule fixture games must be a list")
    raw_games = list(raw_games)
    season = normalize_season(data.get("season"))
    if season is None:
        for row in boundary_rows:
            if isinstance(row, dict) and row.get("season"):
                season = normalize_season(row["season"])
                break
    if season is None:
        for game in raw_games:
            if not isinstance(game, dict):
                continue
            stamp = game.get("tipoff") or game.get("verifiedTipoff")
            if stamp:
                season = season_for_timestamp(stamp)
                break
    if season is None:
        raise ValueError("schedule fixture needs a season")
    fixture_source = data.get("source") or source
    boundary_kwargs = None
    if boundary_rows:
        fixture_league = league
        if fixture_league is None:
            fixture_league = data.get("leagueId")
        if fixture_league is None:
            fixture_league = next((row.get("leagueId") for row in boundary_rows
                                   if isinstance(row, dict) and row.get("leagueId")),
                                  None)
        if fixture_league is None:
            raise ValueError("schedule fixture boundaries need leagueId")
        boundary_kwargs = {
            "league": str(fixture_league), "season": season,
            "boundaries": boundary_rows, "known_from": known,
            "source": data.get("boundarySource") or fixture_source,
            "observed_at": data.get("observedAt") or data.get("observed_at"),
            "source_version": data.get("sourceVersion") or data.get("source_version"),
            "timezone": data.get("timezone"),
            "allow_gaps": bool(data.get("allowGaps") or data.get("allow_gaps")),
        }
        # Validate boundaries before touching the store; import_boundaries
        # repeats the same validation inside the savepoint.
        normalize_boundaries(
            boundary_rows, league=boundary_kwargs["league"], season=season,
            default_source=boundary_kwargs["source"], default_verified=False,
            timezone=boundary_kwargs["timezone"], allow_gaps=boundary_kwargs["allow_gaps"])
    games = normalize_schedule_games(raw_games, source=fixture_source, season=season)
    payload = {
        "season": season,
        "seasonYear": data.get("seasonYear"),
        "source": fixture_source,
        "leagueId": str(data["leagueId"]) if data.get("leagueId") is not None else None,
        "scheduleVersion": data.get("scheduleVersion"),
        "knownFrom": known,
        "boundariesRevisionId": None,
        "games": games,
        "teams": data.get("teams") or {},
        "nbaWeeks": data.get("nbaWeeks") or [],
    }
    for key in ("gameIdAliases", "identityAliases", "gameIdReplacements"):
        if data.get(key) is not None:
            payload[key] = data[key]
    boundary_revision = None
    with _atomic_schedule_write(db, "schedule_contract_import"):
        write_db = revision_store.deferred_commit(db)
        if boundary_kwargs is not None:
            boundary_revision = import_boundaries(write_db, **boundary_kwargs)
            payload["boundariesRevisionId"] = boundary_revision["revisionId"]
        revision = store_schedule_revision(
            write_db, payload, source=fixture_source, known_from=known, season=season,
            kind="nba_schedule", revision_id=data.get("scheduleVersion"))
    return {
        "scheduleVersion": revision["revisionId"],
        "knownFrom": revision["knownFrom"],
        "season": revision["season"],
        "source": revision["source"],
        "games": len(games),
        "boundaries": len(boundary_rows),
        "boundaryRevisionId": boundary_revision["revisionId"] if boundary_revision else None,
    }


def _bka_epoch_seconds_pair(value, week):
    """Validate a BKA ``week_span`` pair of Unix epoch seconds."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(
            f"BKA week {week} week_span must be [startEpochSeconds, endEpochSeconds]")
    numbers = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(
                f"BKA week {week} week_span[{index}] must be Unix epoch seconds")
        if not (1_000_000_000 <= item < 100_000_000_000):
            raise ValueError(
                f"BKA week {week} week_span[{index}] must be Unix epoch seconds, "
                f"got {item!r}")
        numbers.append(item)
    start, end = numbers
    if start >= end:
        raise ValueError(f"BKA week {week} week_span start must be before end")
    return start, end


def _bka_observation_record(observation, *, index, league=None, season=None,
                            observed_at=None):
    """Extract one compact BKA league-week observation without inferring fields."""
    if not isinstance(observation, dict):
        raise ValueError(f"BKA observation {index} must be a JSON object")
    wrapper = observation
    league_week = observation
    if isinstance(observation.get("raw"), dict) and isinstance(
            observation["raw"].get("leagueWeek"), dict):
        league_week = observation["raw"]["leagueWeek"]
    elif isinstance(observation.get("leagueWeek"), dict):
        league_week = observation["leagueWeek"]
    observed_league = wrapper.get("leagueId") or league_week.get("leagueId")
    observed_season = (wrapper.get("season") or wrapper.get("seasonYear")
                       or league_week.get("season"))
    if (league is not None and observed_league is not None
            and str(league).strip() != str(observed_league).strip()):
        raise ValueError(
            f"BKA observation {index} league {observed_league!r} does not match {league!r}")
    if season is not None and observed_season is not None:
        if normalize_season(season) != normalize_season(observed_season):
            raise ValueError(
                f"BKA observation {index} season {observed_season!r} does not match {season!r}")
    row_league = league or observed_league
    row_season = season or observed_season
    if row_league is None or str(row_league).strip() == "":
        raise ValueError(
            f"BKA observation {index} needs a leagueId (use --league if absent)")
    if row_season is None or str(row_season).strip() == "":
        raise ValueError(
            f"BKA observation {index} needs a season (use --season if absent)")
    week_raw = league_week.get("week", wrapper.get("week"))
    if isinstance(week_raw, bool) or week_raw is None:
        raise ValueError(f"BKA observation {index} needs a positive integer week")
    try:
        week = int(week_raw)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"BKA observation {index} needs a positive integer week") from error
    if week <= 0 or (isinstance(week_raw, str) and week_raw.strip() != str(week)):
        raise ValueError(f"BKA observation {index} needs a positive integer week")
    span = league_week.get("week_span")
    if span is None:
        span = wrapper.get("week_span")
    if span is None or span == [] or span == ():
        raise ValueError(
            f"BKA observation {index} has no week_span; provider omitted the week interval")
    start_epoch, end_epoch = _bka_epoch_seconds_pair(span, week)
    as_of_raw = observed_at or league_week.get("as_of") or wrapper.get("as_of")
    if as_of_raw is None:
        as_of_raw = wrapper.get("observedAt")
    if as_of_raw is None:
        raise ValueError(
            f"BKA observation {index} needs an as_of/observedAt timestamp")
    as_of = utc_text(as_of_raw, f"BKA observation {index} as_of")
    captured_raw = wrapper.get("capturedAt") or wrapper.get("fetchedAt")
    captured_at = (utc_text(captured_raw, f"BKA observation {index} capturedAt")
                   if captured_raw else None)
    start_moment = datetime.fromtimestamp(float(start_epoch), timezone.utc)
    end_moment = datetime.fromtimestamp(float(end_epoch), timezone.utc)
    provenance = wrapper.get("provenance")
    compact_provenance = None
    if isinstance(provenance, dict):
        compact_provenance = {
            key: provenance[key] for key in
            ("sourceFile", "sourceSha256", "sourceBytes", "note")
            if key in provenance
        } or None
    return {
        "week": week,
        "startEpochSeconds": start_epoch,
        "endEpochSeconds": end_epoch,
        "startAt": start_moment.isoformat(),
        "endAt": end_moment.isoformat(),
        "asOf": as_of,
        "capturedAt": captured_at,
        "leagueId": str(row_league).strip(),
        "season": normalize_season(row_season),
        "provenance": compact_provenance,
    }


def bka_league_week_boundary_payload(observations, *, league=None, season=None,
                                     known_from=None, observed_at=None,
                                     source_version=None):
    """Build a provisional boundary payload from saved BKA league-week responses.

    BKA is a third-party timing source, not an authoritative Sleeper matchup
    calendar.  Its ``/api/league-week`` response exposes the current week's
    ``week_span`` as ``[startEpochSeconds, endEpochSeconds]``.  One response
    or a list of dated responses (for example week 4 and week 5 observations)
    may be supplied.  Missing, empty, malformed or conflicting spans raise
    ``ValueError`` instead of fabricating boundaries.  The returned payload is
    always provisional (``verified: False``); importing it with ``verified``
    or ``--verified`` is rejected by the normal boundary source allowlist.
    """
    if isinstance(observations, dict):
        items = [observations]
    elif isinstance(observations, (list, tuple)) and observations:
        items = list(observations)
    else:
        raise ValueError("BKA league-week observation or non-empty list is required")
    records = [
        _bka_observation_record(item, index=index, league=league, season=season,
                                observed_at=observed_at)
        for index, item in enumerate(items)
    ]
    first = records[0]
    for record in records[1:]:
        if record["leagueId"] != first["leagueId"]:
            raise ValueError("BKA observations belong to different leagues")
        if record["season"] != first["season"]:
            raise ValueError("BKA observations belong to different seasons")
    boundaries_by_week = {}
    for record in sorted(records, key=lambda row: (row["week"], row["asOf"])):
        existing = boundaries_by_week.get(record["week"])
        if existing is not None:
            if (existing["startAt"] != record["startAt"]
                    or existing["endAt"] != record["endAt"]):
                raise ValueError(
                    f"conflicting week_span observations for week {record['week']}")
            continue
        boundaries_by_week[record["week"]] = {
            "week": record["week"],
            "startAt": record["startAt"],
            "endAt": record["endAt"],
            "source": BKA_WEEK_SPAN_SOURCE,
            "verified": False,
            "timezone": "UTC",
        }
    boundaries = [boundaries_by_week[week] for week in sorted(boundaries_by_week)]
    observed_final = max(parse_timestamp(record["asOf"]) for record in records).isoformat()
    if known_from is not None:
        known_final = utc_text(known_from, "knownFrom")
        if parse_timestamp(known_final) < parse_timestamp(observed_final):
            raise ValueError(
                "knownFrom cannot precede the latest BKA observation as_of")
    else:
        captured = [parse_timestamp(record["capturedAt"])
                    for record in records if record["capturedAt"]]
        known_final = max(captured).isoformat() if captured else observed_final
    if source_version is None:
        source_version = "bka-league-week:" + ",".join(
            f"{record['week']}@{record['asOf']}"
            for record in sorted(records, key=lambda row: (row["week"], row["asOf"])))
    observation_metadata = []
    for record in records:
        item = {
            "provider": "ballknowersalmanac",
            "endpoint": "/api/league-week",
            "field": "week_span",
            "unit": "unix_epoch_seconds",
            "week": record["week"],
            "weekSpan": [record["startEpochSeconds"], record["endEpochSeconds"]],
            "startAt": record["startAt"],
            "endAt": record["endAt"],
            "asOf": record["asOf"],
        }
        if record["capturedAt"]:
            item["capturedAt"] = record["capturedAt"]
        if record["provenance"]:
            item["provenance"] = record["provenance"]
        observation_metadata.append(item)
    return {
        "leagueId": first["leagueId"],
        "season": first["season"],
        "source": BKA_WEEK_SPAN_SOURCE,
        "verified": False,
        "provisional": True,
        "knownFrom": known_final,
        "observedAt": observed_final,
        "sourceVersion": source_version,
        "timezone": "UTC",
        "allowGaps": False,
        "boundaries": boundaries,
        "sourceObservation": {
            "provider": "ballknowersalmanac",
            "endpoint": "/api/league-week",
            "field": "week_span",
            "unit": "unix_epoch_seconds",
            "authoritativeSleeperCalendar": False,
            "observations": observation_metadata,
        },
    }


def load_bka_league_week_observations(paths):
    """Read saved BKA observation JSON files and attach local file lineage."""
    observations = []
    for path in paths:
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        if isinstance(data, dict) and "provenance" not in data:
            data = {**data, "provenance": {
                "sourceFile": str(path),
                "sourceSha256": hashlib.sha256(raw).hexdigest(),
                "sourceBytes": len(raw),
            }}
        observations.append(data)
    return observations


def _boundary_payload_fields(payload, *, league=None, season=None, known_from=None,
                             source=None, observed_at=None, source_version=None,
                             timezone=None, allow_gaps=None, verified=None):
    boundaries = payload.get("boundaries") if isinstance(payload, dict) else payload
    if isinstance(payload, dict):
        if league is None:
            league = payload.get("leagueId")
        if league is None and isinstance(boundaries, list):
            league = next((row.get("leagueId") for row in boundaries
                           if isinstance(row, dict) and row.get("leagueId")), None)
        if season is None:
            season = payload.get("season")
        if season is None and isinstance(boundaries, list):
            season = next((row.get("season") for row in boundaries
                           if isinstance(row, dict) and row.get("season")), None)
        if known_from is None:
            known_from = payload.get("knownFrom") or payload.get("known_from")
        if source is None:
            source = payload.get("source")
        if observed_at is None:
            observed_at = payload.get("observedAt") or payload.get("observed_at")
        if source_version is None:
            source_version = payload.get("sourceVersion") or payload.get("source_version")
        if timezone is None:
            timezone = payload.get("timezone")
        if allow_gaps is None:
            allow_gaps = payload.get("allowGaps", payload.get("allow_gaps"))
        if verified is None and isinstance(payload.get("verified"), bool):
            verified = payload.get("verified")
    source_observation = (payload.get("sourceObservation", payload.get("source_observation"))
                          if isinstance(payload, dict) else None)
    return {
        "boundaries": boundaries, "league": league, "season": season,
        "known_from": known_from, "source": source, "observed_at": observed_at,
        "source_version": source_version, "timezone": timezone,
        "allow_gaps": bool(allow_gaps), "verified": verified,
        "source_observation": source_observation,
    }


def import_boundary_payload(db, payload, *, league=None, season=None, known_from=None,
                            source=None, verified=None, revision_id=None,
                            observed_at=None, source_version=None, timezone=None,
                            allow_gaps=None, publication_verifier=None,
                            recorded_at=None):
    """Import a boundary JSON payload (or bare list), honoring its metadata."""
    fields = _boundary_payload_fields(
        payload, league=league, season=season, known_from=known_from, source=source,
        observed_at=observed_at, source_version=source_version, timezone=timezone,
        allow_gaps=allow_gaps, verified=verified)
    if fields["league"] is None:
        raise ValueError("boundary fixture needs a leagueId or --league")
    if fields["season"] is None:
        raise ValueError("boundary fixture needs a season or --season")
    return import_boundaries(
        db, league=str(fields["league"]), season=fields["season"],
        boundaries=fields["boundaries"], known_from=fields["known_from"],
        source=fields["source"] or "sleeper_matchup_boundaries_transcription",
        verified=fields["verified"], revision_id=revision_id,
        observed_at=fields["observed_at"], source_version=fields["source_version"],
        timezone=fields["timezone"], allow_gaps=fields["allow_gaps"],
        source_observation=fields["source_observation"],
        publication_verifier=publication_verifier,
        recorded_at=recorded_at)


def validate_boundary_payload(payload, *, league=None, season=None, timezone=None,
                              allow_gaps=None, source=None):
    """Validate boundary JSON without writing; report ordered weeks and gaps."""
    fields = _boundary_payload_fields(
        payload, league=league, season=season, source=source,
        timezone=timezone, allow_gaps=allow_gaps)
    rows = normalize_boundaries(
        fields["boundaries"], league=fields["league"], season=fields["season"],
        default_source=fields["source"] or "sleeper_matchup_boundaries_transcription",
        timezone=fields["timezone"], allow_gaps=fields["allow_gaps"])
    return {
        "valid": True,
        "weeks": [row["week"] for row in ordered_boundaries(rows)],
        "weekOrder": [row["week"] for row in ordered_boundaries(rows)],
        "gaps": boundary_gaps(rows),
        "allowGaps": fields["allow_gaps"],
        "timezone": fields["timezone"] or (rows[0].get("timezone") if rows else None),
        "boundaries": rows,
    }


def load_fixture(db, path, *, league=None, known_from=None):
    """Load a Task 5 schedule, boundary or raw NBA fixture by shape."""
    with Path(path).open() as stream:
        data = json.load(stream)
    if isinstance(data, dict) and "leagueSchedule" in data:
        return store_schedule_revision(db, data, known_from=known_from or data.get("knownFrom"))
    if isinstance(data, dict) and "games" in data:
        return import_contract_schedule(db, data, league=league, known_from=known_from)
    if isinstance(data, dict) and "boundaries" in data:
        return import_boundary_payload(
            db, data, league=league, known_from=known_from)
    raise ValueError("Unrecognized schedule fixture shape")


def schedule_state(db, *, league=None, season=None, cutoff=None, game_id=None):
    """Read-only summary used by CLI inspection and validation."""
    output = {"leagueId": str(league) if league is not None else None,
              "season": normalize_season(season) if season is not None else None,
              "cutoff": utc_text(cutoff, "cutoff") if cutoff is not None else None}
    season_norm = normalize_season(season) if season else None
    revision_query = ("SELECT revision_id,kind,source,known_from,season,payload_hash,"
                      "recorded_at,payload FROM schedule_revisions "
                      "WHERE (? IS NULL OR season=?) "
                      "AND (kind!='sleeper_matchup_boundaries' OR ? IS NULL "
                      "OR EXISTS (SELECT 1 FROM matchup_week_boundaries b "
                      "WHERE b.revision_id=schedule_revisions.revision_id AND b.league=?))")
    league_filter = str(league) if league is not None else None
    if (_schedule_table_exists(db, "schedule_revisions")
            and _schedule_table_exists(db, "matchup_week_boundaries")):
        revisions = sorted(
            db.execute(revision_query, (
                season_norm, season_norm, league_filter, league_filter)).fetchall(),
            key=lambda row: _schedule_revision_sort_key(row[3], row[6], row[0]),
            reverse=True)
    else:
        revisions = []
    revision_output = []
    for row in revisions:
        meta_payload = {}
        availability = None
        if row[1] == "sleeper_matchup_boundaries":
            try:
                unpacked = _unpack(row[7])
                meta_payload = unpacked if isinstance(unpacked, dict) else {}
            except Exception:
                meta_payload = {}
            availability = _boundary_availability(
                meta_payload, known_from=row[3], recorded_at=row[6],
                league=row[4], season=row[4], source=row[2])
        known_dt = _try_utc_instant(row[3])
        recorded_dt = _try_utc_instant(row[6])
        revision_item = {
            "revisionId": row[0], "kind": row[1], "source": row[2],
            "knownFrom": known_dt.isoformat() if known_dt is not None else row[3],
            "season": row[4], "payloadHash": row[5],
            "contentId": _schedule_content_id(row[4], row[5]),
            "recordedAt": recorded_dt.isoformat() if recorded_dt is not None else row[6],
            "observedAt": meta_payload.get("observedAt"),
            "sourceVersion": meta_payload.get("sourceVersion"),
            "sourceObservation": meta_payload.get("sourceObservation"),
        }
        if availability is not None:
            for key in (
                    "observedAt", "observedAtExplicit", "observationMissing",
                    "effectiveAvailableAt", "availabilityBasis",
                    "availabilityReason", "availabilityBackdatedClaim",
                    "earlierPublicationVerified",
                    "publicationVerificationStatus",
                    "availabilityContractVersion"):
                revision_item[key] = availability.get(key)
        revision_output.append(revision_item)
    output["revisions"] = revision_output
    resolved = None if game_id is not None else resolved_schedule_games(
        db, league=league, season=season_norm, cutoff=cutoff)
    boundary_revision = None
    if league is not None:
        if resolved is not None and resolved.get("boundaryRevision") is not None:
            boundary_revision = resolved["boundaryRevision"]
        else:
            boundary_revision, _rejections = _eligible_boundary_revision_for_cutoff(
                db, league=league, season=season_norm, cutoff=cutoff)
    if boundary_revision is not None:
        calendar = dict(boundary_revision)
        calendar["available"] = True
        calendar["weekOrder"] = [int(row["week"]) for row in ordered_boundaries(
            calendar.get("boundaries") or [])]
    else:
        calendar = {
            "available": False, "reason": "NO_MATCHUP_BOUNDARY_REVISION",
            "revisionId": None, "leagueId": str(league) if league is not None else None,
            "season": season_norm, "source": None, "verified": False,
            "provisional": True, "boundaries": [], "gaps": [], "weekOrder": [],
        }
    reference_time = output["cutoff"] or datetime.now(timezone.utc).isoformat()
    calendar["weekContext"] = calendar_week_context(
        calendar.get("boundaries") or [], reference_time)
    output["calendar"] = calendar
    output["boundaryRevisionId"] = calendar.get("revisionId")
    output["boundaryRevision"] = calendar if calendar.get("available") else None
    output["boundariesVerified"] = bool(calendar.get("verified"))
    output["provisional"] = not bool(calendar.get("verified"))
    output["boundaries"] = calendar.get("boundaries") or []
    output["coverageGaps"] = []
    if not calendar.get("available") and league is not None:
        output["coverageGaps"].append("NO_MATCHUP_BOUNDARY_REVISION")
    elif calendar.get("available") and not calendar.get("verified"):
        output["coverageGaps"].append("UNVERIFIED_MATCHUP_BOUNDARIES")
    if game_id is not None:
        output["resolution"] = resolve_game(
            db, league, game_id, cutoff=cutoff,
            season=season, actual=False)
        output["actualResolution"] = resolve_game(
            db, league, game_id, cutoff=cutoff, season=season, actual=True)
        output["games"] = []
        output["scheduleVersion"] = output["resolution"].get("revisionId")
        return output
    if resolved is not None:
        output["scheduleVersion"] = resolved["scheduleVersion"]
        output["games"] = resolved["games"]
        output["coverage"] = resolved["coverage"]
        output["coverageGaps"].extend(
            gap for gap in (
                "UNVERIFIED_MATCHUP_BOUNDARIES"
                if resolved["coverage"].get("provisionalBoundaries") else None,
                "UNRESOLVED_RESCHEDULES"
                if resolved["coverage"].get("unresolvedRescheduleGameIds") else None,
            ) if gap and gap not in output["coverageGaps"])
    else:
        output["scheduleVersion"] = None
        output["games"] = []
        output["coverage"] = {
            "scheduleAvailable": False,
            "boundariesAvailable": bool(calendar.get("available")),
            "boundariesVerified": bool(calendar.get("verified")),
            "boundaryRevisionId": calendar.get("revisionId"),
            "provisionalBoundaries": not bool(calendar.get("verified")),
            "gameCount": 0,
            "gaps": calendar.get("gaps") or [],
        }
    return output


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m fantasy_projections.schedule",
                                     description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/player-projections.sqlite3"))
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("migrate", help="Apply the idempotent schedule migration")
    import_nba = sub.add_parser("import-nba", help="Store an NBA schedule revision")
    import_nba.add_argument("--file", type=Path, required=True)
    import_nba.add_argument("--known-from", required=True)
    import_nba.add_argument("--source", default="nba_official_schedule")
    import_nba.add_argument("--season")
    import_nba.add_argument("--revision-id")
    import_bound = sub.add_parser("import-boundaries",
                                  help="Import explicit Sleeper matchup-week boundaries")
    import_bound.add_argument("--file", type=Path, required=True)
    import_bound.add_argument("--league", help="League ID (else payload leagueId)")
    import_bound.add_argument("--season", help="Season (else payload season)")
    import_bound.add_argument("--known-from", help="Known-from timestamp (else payload knownFrom)")
    import_bound.add_argument("--source", help="Boundary source (else payload source)")
    import_bound.add_argument("--observed-at", help="Source observation timestamp")
    import_bound.add_argument("--source-version", help="Source calendar version")
    import_bound.add_argument("--timezone", help="Explicit source timezone (for example America/New_York)")
    import_bound.add_argument("--allow-gaps", action="store_true",
                              help="Explicitly allow intentional gaps between week intervals")
    import_bound.add_argument("--verified", action="store_true",
                              help="Mark rows verified (requires sleeper_matchup_calendar)")
    import_bound.add_argument("--revision-id")
    import_bka = sub.add_parser(
        "import-bka-week",
        help="Import provisional week spans from saved BKA /api/league-week observations")
    import_bka.add_argument("--file", type=Path, action="append", required=True,
                            help="Saved BKA league-week observation JSON (repeatable)")
    import_bka.add_argument("--league", help="League ID (else observation leagueId)")
    import_bka.add_argument("--season", help="Season (else observation season)")
    import_bka.add_argument("--known-from", help="Known-from timestamp (else observation as_of)")
    import_bka.add_argument("--observed-at", help="Explicit as_of override for all observations")
    import_bka.add_argument("--source-version", help="Explicit source version label")
    import_bka.add_argument("--revision-id")
    import_fixture = sub.add_parser("import-fixture",
                                    help="Load Task 6 contract-shaped schedule fixture")
    import_fixture.add_argument("--file", type=Path, required=True)
    import_fixture.add_argument("--league")
    import_fixture.add_argument("--known-from")
    show = sub.add_parser("show", help="Show schedule revisions, boundaries and games")
    show.add_argument("--league")
    show.add_argument("--season")
    show.add_argument("--cutoff")
    show.add_argument("--game-id")
    validate = sub.add_parser("validate-boundaries",
                              help="Validate a boundary JSON file without storing it")
    validate.add_argument("--file", type=Path, required=True)
    validate.add_argument("--league")
    validate.add_argument("--season")
    validate.add_argument("--timezone")
    validate.add_argument("--allow-gaps", action="store_true")
    parse_nba = sub.add_parser("parse-nba",
                               help="Parse an NBA schedule file and report counts")
    parse_nba.add_argument("--file", type=Path, required=True)
    options = parser.parse_args(argv)
    if options.action in ("parse-nba", "validate-boundaries"):
        if options.action == "validate-boundaries":
            with options.file.open() as stream:
                payload = json.load(stream)
            result = validate_boundary_payload(
                payload, league=options.league, season=options.season,
                timezone=options.timezone,
                allow_gaps=True if options.allow_gaps else None)
        else:
            with options.file.open() as stream:
                raw = json.load(stream)
            parsed = parse_nba_schedule(raw)
            result = {"season": parsed["season"], "games": len(parsed["games"]),
                      "postponed": sum(game["postponed"] for game in parsed["games"]),
                      "gameIds": [game["gameId"] for game in parsed["games"][:5]],
                      "verifiedTipoffs": sum(bool(game["verifiedTipoff"])
                                             for game in parsed["games"])}
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return
    if options.action == "show":
        from .service import connect_readonly
        db = connect_readonly(options.db)
        try:
            result = schedule_state(
                db, league=options.league, season=options.season,
                cutoff=options.cutoff, game_id=options.game_id)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        finally:
            db.close()
        return
    db = sqlite3.connect(options.db, timeout=60)
    try:
        migrate(db)
        if options.action == "migrate":
            result = {"schemaVersion": 1,
                      "tables": [row[0] for row in db.execute(
                          "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
                          "('schedule_revisions','matchup_week_boundaries') ORDER BY name")]}
        elif options.action == "import-nba":
            with options.file.open() as stream:
                raw = json.load(stream)
            result = store_schedule_revision(
                db, raw, source=options.source, known_from=options.known_from,
                season=options.season, revision_id=options.revision_id)
            result.pop("payload", None)
        elif options.action == "import-boundaries":
            with options.file.open() as stream:
                payload = json.load(stream)
            result = import_boundary_payload(
                db, payload, league=options.league, season=options.season,
                known_from=options.known_from, source=options.source,
                verified=True if options.verified else None,
                revision_id=options.revision_id, observed_at=options.observed_at,
                source_version=options.source_version, timezone=options.timezone,
                allow_gaps=True if options.allow_gaps else None)
        elif options.action == "import-bka-week":
            observations = load_bka_league_week_observations(options.file)
            payload = bka_league_week_boundary_payload(
                observations, league=options.league, season=options.season,
                known_from=options.known_from, observed_at=options.observed_at,
                source_version=options.source_version)
            result = import_boundary_payload(
                db, payload, revision_id=options.revision_id)
        else:
            result = load_fixture(db, options.file, league=options.league,
                                  known_from=options.known_from)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    finally:
        db.close()


if __name__ == "__main__":
    _main()
